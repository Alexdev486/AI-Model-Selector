"""
Controller - Central orchestration component for the AI Model Selector.

The Controller is the brain of the system, responsible for:
1. Receiving and validating requests
2. Coordinating the classification → strategy → execution → evaluation pipeline
3. Making final decisions on strategy execution
4. Managing the feedback loop
5. Providing system-wide observability

This module sits above the Orchestrator and provides higher-level control
including retry logic, fallback strategies, and adaptive behavior.
"""
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional
from enum import Enum

from ..shared.types import (
    TaskRequest, ClassifiedTask, StrategyPlan, ExecutionResult, 
    EvaluatedResult, FeedbackRecord, StrategyType, Constraint, Complexity
)
from ..shared.protocols import IClassifier, IStrategySelector, IExecutor, IEvaluator, IFeedbackProcessor
from ..shared.utils import Timer
from ..core.config import Config
from ..core.exceptions import (
    AIModelSelectorError, ExecutionError, BudgetExceededError, ClassificationError
)

logger = logging.getLogger(__name__)


# =============================================================================
# Controller Configuration
# =============================================================================

class ExecutionMode(Enum):
    """Execution modes for the controller."""
    STANDARD = "standard"      # Normal execution
    FAST = "fast"             # Skip evaluation, minimal logging
    QUALITY = "quality"       # Multiple attempts, thorough evaluation
    DEBUG = "debug"           # Verbose logging, no caching


@dataclass
class ControllerConfig:
    """Configuration for the Controller."""
    
    # Retry configuration
    max_retries: int = 2
    retry_delay_ms: int = 100
    
    # Quality thresholds
    min_acceptable_quality: float = 0.5
    quality_retry_threshold: float = 0.6  # Retry if quality below this
    
    # Budget enforcement
    enforce_cost_budget: bool = True
    enforce_latency_budget: bool = True
    
    # Fallback behavior
    enable_fallback: bool = True
    fallback_strategy: StrategyType = StrategyType.DIRECT
    
    # Caching
    enable_caching: bool = True
    cache_ttl_seconds: int = 3600
    
    # Execution mode
    default_mode: ExecutionMode = ExecutionMode.STANDARD


@dataclass
class ControllerState:
    """Runtime state of the controller."""
    
    requests_processed: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_cost: float = 0.0
    total_latency_ms: int = 0
    
    # Moving averages
    avg_quality: float = 0.0
    avg_latency_ms: float = 0.0
    
    # Strategy usage counts
    strategy_counts: dict[str, int] = field(default_factory=dict)
    
    # Last updated
    last_request_at: Optional[datetime] = None


@dataclass 
class ExecutionContext:
    """Context for a single execution."""
    request: TaskRequest
    classified_task: Optional[ClassifiedTask] = None
    strategy_plan: Optional[StrategyPlan] = None
    execution_result: Optional[ExecutionResult] = None
    evaluated_result: Optional[EvaluatedResult] = None
    
    # Timing
    start_time: Optional[datetime] = None
    classification_time_ms: int = 0
    strategy_time_ms: int = 0
    execution_time_ms: int = 0
    evaluation_time_ms: int = 0
    
    # Retry tracking
    attempt: int = 1
    errors: list[str] = field(default_factory=list)


# =============================================================================
# Main Controller
# =============================================================================

class Controller:
    """
    Central controller that orchestrates the entire AI Model Selection system.
    
    The Controller provides:
    - High-level API for processing requests
    - Budget enforcement (cost and latency)
    - Retry logic with strategy escalation
    - Fallback mechanisms
    - System-wide metrics and monitoring
    - Adaptive behavior based on feedback
    
    Usage:
        controller = Controller(classifier, selector, executor, evaluator)
        result = await controller.process(request)
    """
    
    def __init__(
        self,
        classifier: IClassifier,
        strategy_selector: IStrategySelector,
        executor: IExecutor,
        evaluator: IEvaluator,
        feedback_processor: Optional[IFeedbackProcessor] = None,
        config: Optional[ControllerConfig] = None,
        app_config: Optional[Config] = None,
    ):
        self.classifier = classifier
        self.strategy_selector = strategy_selector
        self.executor = executor
        self.evaluator = evaluator
        self.feedback_processor = feedback_processor
        
        self.config = config or ControllerConfig()
        self.app_config = app_config or Config()
        
        # Runtime state
        self.state = ControllerState()
        
        # Hooks for extensibility
        self._pre_process_hooks: list[Callable] = []
        self._post_process_hooks: list[Callable] = []
        
        logger.info("Controller initialized")
    
    # =========================================================================
    # Main Processing API
    # =========================================================================
    
    async def process(
        self,
        request: TaskRequest,
        mode: Optional[ExecutionMode] = None,
    ) -> EvaluatedResult:
        """
        Process a task request through the complete pipeline.
        
        This is the main entry point for the system.
        
        Args:
            request: The user's task request
            mode: Execution mode (optional, uses default if not specified)
            
        Returns:
            EvaluatedResult with response, quality scores, and metrics
            
        Raises:
            BudgetExceededError: If cost or latency budget would be exceeded
            ExecutionError: If all execution attempts fail
        """
        mode = mode or self.config.default_mode
        context = ExecutionContext(request=request, start_time=datetime.now())
        
        logger.info(f"Processing request {request.request_id} in {mode.value} mode")
        
        try:
            # Run pre-process hooks
            await self._run_hooks(self._pre_process_hooks, context)
            
            # Main processing loop with retries
            result = await self._process_with_retries(context, mode)
            
            # Update state
            self._update_state(context, success=True)
            
            # Run post-process hooks
            await self._run_hooks(self._post_process_hooks, context)
            
            return result
            
        except Exception as e:
            self._update_state(context, success=False)
            logger.error(f"Request {request.request_id} failed: {e}")
            raise
    
    async def _process_with_retries(
        self,
        context: ExecutionContext,
        mode: ExecutionMode,
    ) -> EvaluatedResult:
        """Process with retry logic and strategy escalation."""
        
        last_error: Optional[Exception] = None
        
        for attempt in range(1, self.config.max_retries + 2):
            context.attempt = attempt
            
            try:
                result = await self._process_single_attempt(context, mode)
                
                # Check quality threshold
                if (result.quality_score < self.config.quality_retry_threshold 
                    and attempt < self.config.max_retries + 1
                    and mode != ExecutionMode.FAST):
                    
                    logger.warning(
                        f"Quality {result.quality_score:.2f} below threshold "
                        f"{self.config.quality_retry_threshold}, retrying with escalated strategy"
                    )
                    # Escalate strategy for next attempt
                    context.strategy_plan = self._escalate_strategy(context.strategy_plan)
                    continue
                
                return result
                
            except ExecutionError as e:
                last_error = e
                context.errors.append(str(e))
                logger.warning(f"Attempt {attempt} failed: {e}")
                
                if attempt < self.config.max_retries + 1:
                    await asyncio.sleep(self.config.retry_delay_ms / 1000)
                    # Try fallback strategy
                    if self.config.enable_fallback:
                        context.strategy_plan = self._get_fallback_plan(context)
                        
        # All attempts failed
        raise ExecutionError(f"All {self.config.max_retries + 1} attempts failed: {last_error}")
    
    async def _process_single_attempt(
        self,
        context: ExecutionContext,
        mode: ExecutionMode,
    ) -> EvaluatedResult:
        """Execute a single processing attempt."""
        
        request = context.request
        
        # Step 1: Classification
        if context.classified_task is None:
            with Timer() as t:
                context.classified_task = await self.classifier.classify(request)
            context.classification_time_ms = t.elapsed_ms
            
            if mode == ExecutionMode.DEBUG:
                logger.debug(f"Classification: {context.classified_task}")
        
        # Step 2: Strategy Selection
        if context.strategy_plan is None:
            with Timer() as t:
                context.strategy_plan = await self.strategy_selector.select(context.classified_task)
            context.strategy_time_ms = t.elapsed_ms
            
            # Budget check
            self._check_budget(request, context.strategy_plan)
        
        # Step 3: Execution
        with Timer() as t:
            context.execution_result = await self.executor.execute(
                context.classified_task,
                context.strategy_plan,
            )
        context.execution_time_ms = t.elapsed_ms
        
        # Step 4: Evaluation (skip in fast mode)
        if mode == ExecutionMode.FAST:
            context.evaluated_result = EvaluatedResult(
                execution_result=context.execution_result,
                quality_score=0.8,  # Assume good quality in fast mode
                metrics={'fast_mode': True},
            )
        else:
            with Timer() as t:
                context.evaluated_result = await self.evaluator.evaluate(
                    context.execution_result,
                    context.classified_task,
                )
            context.evaluation_time_ms = t.elapsed_ms
        
        # Log summary
        total_time = (
            context.classification_time_ms + 
            context.strategy_time_ms + 
            context.execution_time_ms + 
            context.evaluation_time_ms
        )
        logger.info(
            f"Request {request.request_id} completed | "
            f"strategy={context.strategy_plan.strategy_type.value} | "
            f"quality={context.evaluated_result.quality_score:.2f} | "
            f"time={total_time}ms | "
            f"cost=${context.execution_result.total_cost:.4f}"
        )
        
        return context.evaluated_result
    
    # =========================================================================
    # Budget Enforcement
    # =========================================================================
    
    def _check_budget(self, request: TaskRequest, plan: StrategyPlan) -> None:
        """Check if execution would exceed budget constraints."""
        
        if self.config.enforce_cost_budget and request.max_cost is not None:
            if plan.estimated_cost > request.max_cost:
                raise BudgetExceededError(
                    "cost", request.max_cost, plan.estimated_cost
                )
        
        if self.config.enforce_latency_budget and request.max_latency_ms is not None:
            if plan.estimated_latency_ms > request.max_latency_ms:
                raise BudgetExceededError(
                    "latency", request.max_latency_ms, plan.estimated_latency_ms
                )
    
    # =========================================================================
    # Strategy Escalation & Fallback
    # =========================================================================
    
    def _escalate_strategy(self, current_plan: Optional[StrategyPlan]) -> Optional[StrategyPlan]:
        """Escalate to a more capable strategy after quality failure."""
        
        if current_plan is None:
            return None
        
        # Strategy escalation order
        escalation = {
            StrategyType.DIRECT: StrategyType.CASCADE,
            StrategyType.CASCADE: StrategyType.ENSEMBLE,
            StrategyType.ENSEMBLE: StrategyType.CHAIN,
            StrategyType.CHAIN: None,  # Already at highest
        }
        
        next_strategy = escalation.get(current_plan.strategy_type)
        
        if next_strategy:
            logger.info(f"Escalating strategy: {current_plan.strategy_type.value} → {next_strategy.value}")
            return StrategyPlan(
                strategy_type=next_strategy,
                models=current_plan.models,  # Keep same models for now
                parameters=current_plan.parameters,
            )
        
        return current_plan
    
    def _get_fallback_plan(self, context: ExecutionContext) -> StrategyPlan:
        """Get fallback strategy plan after execution failure."""
        
        logger.info(f"Using fallback strategy: {self.config.fallback_strategy.value}")
        
        # Use simplest strategy with most reliable model
        return StrategyPlan(
            strategy_type=self.config.fallback_strategy,
            models=['mock'] if not context.strategy_plan else context.strategy_plan.models[:1],
            parameters={},
        )
    
    # =========================================================================
    # State Management
    # =========================================================================
    
    def _update_state(self, context: ExecutionContext, success: bool) -> None:
        """Update controller state after processing."""
        
        self.state.requests_processed += 1
        self.state.last_request_at = datetime.now()
        
        if success and context.evaluated_result:
            self.state.successful_requests += 1
            
            result = context.evaluated_result
            exec_result = context.execution_result
            
            self.state.total_cost += exec_result.total_cost if exec_result else 0
            self.state.total_latency_ms += exec_result.total_latency_ms if exec_result else 0
            
            # Update moving averages
            n = self.state.successful_requests
            if n == 1:
                self.state.avg_quality = result.quality_score
                self.state.avg_latency_ms = float(exec_result.total_latency_ms if exec_result else 0)
            else:
                self.state.avg_quality = (
                    self.state.avg_quality * (n - 1) + result.quality_score
                ) / n
                if exec_result:
                    self.state.avg_latency_ms = (
                        self.state.avg_latency_ms * (n - 1) + exec_result.total_latency_ms
                    ) / n
            
            # Track strategy usage
            if context.strategy_plan:
                strategy_name = context.strategy_plan.strategy_type.value
                self.state.strategy_counts[strategy_name] = (
                    self.state.strategy_counts.get(strategy_name, 0) + 1
                )
        else:
            self.state.failed_requests += 1
    
    # =========================================================================
    # Feedback Integration
    # =========================================================================
    
    async def submit_feedback(
        self,
        feedback: FeedbackRecord,
        result: EvaluatedResult,
    ) -> None:
        """Submit user feedback for learning."""
        
        if self.feedback_processor:
            await self.feedback_processor.process(feedback, result)
            logger.info(f"Feedback processed for request {feedback.request_id}")
        else:
            logger.warning("Feedback processor not configured")
    
    async def record_implicit_feedback(
        self,
        request_id: str,
        signals: dict[str, Any],
    ) -> None:
        """Record implicit feedback signals."""
        
        if self.feedback_processor:
            await self.feedback_processor.collect_implicit(request_id, signals)
    
    # =========================================================================
    # Hooks for Extensibility
    # =========================================================================
    
    def add_pre_process_hook(self, hook: Callable) -> None:
        """Add a hook to run before processing."""
        self._pre_process_hooks.append(hook)
    
    def add_post_process_hook(self, hook: Callable) -> None:
        """Add a hook to run after processing."""
        self._post_process_hooks.append(hook)
    
    async def _run_hooks(self, hooks: list[Callable], context: ExecutionContext) -> None:
        """Run a list of hooks."""
        for hook in hooks:
            try:
                if asyncio.iscoroutinefunction(hook):
                    await hook(context)
                else:
                    hook(context)
            except Exception as e:
                logger.warning(f"Hook {hook.__name__} failed: {e}")
    
    # =========================================================================
    # Observability
    # =========================================================================
    
    def get_state(self) -> dict[str, Any]:
        """Get current controller state."""
        return {
            'requests_processed': self.state.requests_processed,
            'successful_requests': self.state.successful_requests,
            'failed_requests': self.state.failed_requests,
            'success_rate': (
                self.state.successful_requests / max(1, self.state.requests_processed)
            ),
            'total_cost': self.state.total_cost,
            'total_latency_ms': self.state.total_latency_ms,
            'avg_quality': self.state.avg_quality,
            'avg_latency_ms': self.state.avg_latency_ms,
            'strategy_distribution': self.state.strategy_counts,
            'last_request_at': (
                self.state.last_request_at.isoformat() 
                if self.state.last_request_at else None
            ),
        }
    
    async def health_check(self) -> dict[str, Any]:
        """Perform health check."""
        return {
            'status': 'healthy',
            'requests_processed': self.state.requests_processed,
            'avg_quality': round(self.state.avg_quality, 3),
            'components': {
                'classifier': type(self.classifier).__name__,
                'strategy_selector': type(self.strategy_selector).__name__,
                'executor': type(self.executor).__name__,
                'evaluator': type(self.evaluator).__name__,
                'feedback_processor': (
                    type(self.feedback_processor).__name__ 
                    if self.feedback_processor else 'disabled'
                ),
            },
        }
    
    def get_metrics(self) -> dict[str, Any]:
        """Get metrics for monitoring systems (Prometheus, etc.)."""
        return {
            'ai_selector_requests_total': self.state.requests_processed,
            'ai_selector_requests_success': self.state.successful_requests,
            'ai_selector_requests_failed': self.state.failed_requests,
            'ai_selector_cost_total_usd': self.state.total_cost,
            'ai_selector_latency_avg_ms': self.state.avg_latency_ms,
            'ai_selector_quality_avg': self.state.avg_quality,
        }


# =============================================================================
# Convenience Factory
# =============================================================================

def create_controller(
    classifier: IClassifier,
    strategy_selector: IStrategySelector,
    executor: IExecutor,
    evaluator: IEvaluator,
    feedback_processor: Optional[IFeedbackProcessor] = None,
    **config_kwargs,
) -> Controller:
    """
    Factory function to create a configured Controller.
    
    Args:
        classifier: Task classifier
        strategy_selector: Strategy selector
        executor: Model executor
        evaluator: Result evaluator
        feedback_processor: Optional feedback processor
        **config_kwargs: Controller configuration options
        
    Returns:
        Configured Controller instance
    """
    config = ControllerConfig(**config_kwargs)
    
    return Controller(
        classifier=classifier,
        strategy_selector=strategy_selector,
        executor=executor,
        evaluator=evaluator,
        feedback_processor=feedback_processor,
        config=config,
    )
