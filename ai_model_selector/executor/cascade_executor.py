"""
Cascade Executor - Sequential Execution with Early Exit.

Executes models from cheapest to most expensive, stopping when confidence
threshold is met. Optimizes cost while maintaining quality.
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..shared.types import (
    ClassifiedTask, StrategyPlan, ExecutionResult, 
    StrategyType, ModelResponse
)
from ..shared.protocols import IModelRegistry
from ..shared.utils import Timer
from .base_executor import BaseExecutor

logger = logging.getLogger(__name__)


class ExitReason(Enum):
    """Reasons for cascade exit."""
    CONFIDENCE_MET = "confidence_threshold_met"
    ALL_STAGES_COMPLETE = "all_stages_complete"
    ERROR = "error_occurred"
    TIMEOUT = "timeout_exceeded"


@dataclass
class CascadeStageResult:
    """Result from a single cascade stage."""
    stage: int
    model_id: str
    response: ModelResponse
    latency_ms: int
    cost: float
    confidence: float
    passed_threshold: bool


@dataclass 
class CascadeMetrics:
    """Metrics collected during cascade execution."""
    stages_attempted: int = 0
    stages_succeeded: int = 0
    total_tokens: int = 0
    total_latency_ms: int = 0
    total_cost: float = 0.0
    exit_reason: ExitReason = ExitReason.ALL_STAGES_COMPLETE
    confidence_history: list[float] = field(default_factory=list)
    cost_saved_estimate: float = 0.0


class CascadeExecutor(BaseExecutor):
    """
    Cascade execution strategy with early exit.
    
    Executes models sequentially from smallest/cheapest to largest/most capable,
    with early exit when confidence threshold is met. This optimizes cost while
    maintaining quality for simpler tasks.
    
    Flow:
        Small Model → (check confidence) → Medium Model → (check) → Large Model
    
    Configuration parameters:
    - confidence_threshold: Minimum confidence to accept (default: 0.85)
    - min_stages: Minimum stages to execute regardless of confidence (default: 1)
    - max_cost: Maximum cumulative cost before stopping (default: None)
    - fallback_on_all_low: Use final response even if confidence low (default: True)
    """
    
    DEFAULT_CONFIDENCE_THRESHOLD = 0.85
    DEFAULT_MIN_STAGES = 1
    
    @property
    def strategy_type(self) -> StrategyType:
        return StrategyType.CASCADE
    
    async def execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """
        Execute models in cascade with early exit on confidence.
        
        Args:
            task: The classified task
            plan: Strategy plan with models ordered from cheap to expensive
            
        Returns:
            ExecutionResult from first model meeting confidence threshold,
            or last model if none meet threshold
        """
        if not plan.models:
            raise ValueError("No models specified in plan")
        
        # Configuration
        confidence_threshold = plan.parameters.get(
            'confidence_threshold', 
            self.DEFAULT_CONFIDENCE_THRESHOLD
        )
        min_stages = plan.parameters.get('min_stages', self.DEFAULT_MIN_STAGES)
        max_cost = plan.parameters.get('max_cost')
        fallback_on_all_low = plan.parameters.get('fallback_on_all_low', True)
        
        prompt = self._build_prompt(task)
        
        logger.info(
            f"Cascade execution: {len(plan.models)} models, "
            f"threshold={confidence_threshold:.2f}"
        )
        
        # Execute cascade
        metrics = CascadeMetrics()
        stage_results: list[CascadeStageResult] = []
        final_response: ModelResponse | None = None
        
        for stage_idx, model_id in enumerate(plan.models):
            # Check cost limit
            if max_cost and metrics.total_cost >= max_cost:
                logger.info(f"Cost limit ${max_cost:.4f} reached, stopping cascade")
                metrics.exit_reason = ExitReason.TIMEOUT
                break
            
            # Execute stage
            stage_result = await self._execute_stage(
                task, model_id, prompt, stage_idx, len(plan.models)
            )
            stage_results.append(stage_result)
            
            # Update metrics
            metrics.stages_attempted += 1
            metrics.stages_succeeded += 1
            metrics.total_tokens += stage_result.response.tokens_used
            metrics.total_latency_ms += stage_result.latency_ms
            metrics.total_cost += stage_result.cost
            metrics.confidence_history.append(stage_result.confidence)
            
            final_response = stage_result.response
            
            # Check early exit condition
            if stage_idx >= min_stages - 1:
                if stage_result.confidence >= confidence_threshold:
                    logger.info(
                        f"Early exit at stage {stage_idx + 1}: "
                        f"confidence {stage_result.confidence:.2f} >= {confidence_threshold:.2f}"
                    )
                    metrics.exit_reason = ExitReason.CONFIDENCE_MET
                    
                    # Estimate cost saved by not using remaining models
                    metrics.cost_saved_estimate = self._estimate_saved_cost(
                        plan.models[stage_idx + 1:]
                    )
                    break
            
            logger.debug(
                f"Stage {stage_idx + 1} confidence {stage_result.confidence:.2f} "
                f"< threshold {confidence_threshold:.2f}, continuing"
            )
        
        # Handle case where no response met threshold
        if final_response is None:
            raise RuntimeError("Cascade produced no response")
        
        if (metrics.exit_reason == ExitReason.ALL_STAGES_COMPLETE 
            and final_response.confidence < confidence_threshold):
            logger.warning(
                f"Cascade exhausted: final confidence {final_response.confidence:.2f} "
                f"below threshold {confidence_threshold:.2f}"
            )
        
        # Build result
        return ExecutionResult(
            response=final_response.content,
            models_used=[sr.model_id for sr in stage_results],
            strategy_used=StrategyType.CASCADE,
            total_tokens=metrics.total_tokens,
            total_latency_ms=metrics.total_latency_ms,
            total_cost=metrics.total_cost,
            intermediate_results=[sr.response for sr in stage_results],
            metadata={
                'stages_executed': metrics.stages_attempted,
                'total_stages': len(plan.models),
                'early_exit': metrics.exit_reason == ExitReason.CONFIDENCE_MET,
                'exit_reason': metrics.exit_reason.value,
                'final_confidence': final_response.confidence,
                'confidence_threshold': confidence_threshold,
                'confidence_history': metrics.confidence_history,
                'cost_saved_estimate': metrics.cost_saved_estimate,
                'quality_estimate': self._estimate_quality(final_response, stage_results),
            }
        )
    
    async def _execute_stage(
        self,
        task: ClassifiedTask,
        model_id: str,
        prompt: str,
        stage_idx: int,
        total_stages: int
    ) -> CascadeStageResult:
        """Execute a single cascade stage."""
        logger.info(f"Cascade stage {stage_idx + 1}/{total_stages}: {model_id}")
        
        model = self._get_model(model_id)
        
        with Timer() as timer:
            response = await model.invoke(prompt)
        
        cost = model.get_cost(response.tokens_used, response.tokens_used // 2)
        
        return CascadeStageResult(
            stage=stage_idx,
            model_id=model_id,
            response=response,
            latency_ms=timer.elapsed_ms,
            cost=cost,
            confidence=response.confidence,
            passed_threshold=False  # Will be set by caller
        )
    
    def _estimate_saved_cost(self, remaining_models: list[str]) -> float:
        """Estimate cost saved by not executing remaining models."""
        # Rough estimate based on typical model costs
        cost_estimates = {
            'gpt-4o': 0.01,
            'gpt-4o-mini': 0.001,
            'claude-3-opus': 0.015,
            'claude-3-sonnet': 0.005,
            'claude-3-haiku': 0.001,
            'mock': 0.0001,
        }
        
        return sum(cost_estimates.get(m, 0.002) for m in remaining_models)
    
    def _estimate_quality(
        self, 
        final_response: ModelResponse, 
        stage_results: list[CascadeStageResult]
    ) -> float:
        """
        Estimate quality based on cascade results.
        
        Quality improves with:
        - Higher final confidence
        - Using more capable models (later stages)
        """
        base_quality = 0.7 + (0.1 * len(stage_results) / 3)  # More stages = better
        confidence_factor = final_response.confidence
        
        return min(1.0, base_quality * confidence_factor)
