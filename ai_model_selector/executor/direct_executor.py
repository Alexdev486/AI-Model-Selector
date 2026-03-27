"""
Direct Executor - Single Model Execution Strategy.

The simplest execution strategy: route task to one model and return result.
Optimal for: simple tasks, low-latency requirements, cost-sensitive scenarios.
"""
import logging
from dataclasses import dataclass, field
from typing import Any

from ..shared.types import (
    ClassifiedTask, StrategyPlan, ExecutionResult, 
    StrategyType, ModelResponse
)
from ..shared.protocols import IModelRegistry
from ..shared.utils import Timer
from .base_executor import BaseExecutor

logger = logging.getLogger(__name__)


@dataclass
class DirectExecutionMetrics:
    """Metrics collected during direct execution."""
    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    cost: float = 0.0
    confidence: float = 0.0
    success: bool = True
    error: str | None = None


class DirectExecutor(BaseExecutor):
    """
    Direct execution strategy.
    
    Executes a single model and returns the result directly.
    This is the fastest and cheapest strategy, suitable for:
    - Simple, well-defined tasks
    - Low-latency requirements
    - Cost-sensitive scenarios
    - Tasks where a single model suffices
    
    Configuration parameters:
    - timeout_ms: Maximum execution time (default: 30000)
    - retry_on_error: Whether to retry on transient errors (default: False)
    """
    
    DEFAULT_TIMEOUT_MS = 30000
    
    @property
    def strategy_type(self) -> StrategyType:
        return StrategyType.DIRECT
    
    async def execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """
        Execute task with a single model.
        
        Args:
            task: The classified task to execute
            plan: Strategy plan containing model selection
            
        Returns:
            ExecutionResult with model response and metrics
            
        Raises:
            ValueError: If no models specified in plan
            RuntimeError: If model execution fails
        """
        if not plan.models:
            raise ValueError("No models specified in plan")
        
        model_id = plan.models[0]
        timeout_ms = plan.parameters.get('timeout_ms', self.DEFAULT_TIMEOUT_MS)
        
        logger.info(f"Direct execution with model: {model_id}")
        
        metrics = DirectExecutionMetrics(model_id=model_id)
        
        try:
            result = await self._execute_model(task, model_id, metrics)
            return result
        except Exception as e:
            logger.error(f"Direct execution failed: {e}")
            metrics.success = False
            metrics.error = str(e)
            
            return ExecutionResult(
                response=f"Error: {e}",
                models_used=[model_id],
                strategy_used=StrategyType.DIRECT,
                total_tokens=metrics.total_tokens,
                total_latency_ms=metrics.latency_ms,
                total_cost=metrics.cost,
                intermediate_results=[],
                metadata={
                    'model': model_id,
                    'success': False,
                    'error': str(e),
                }
            )
    
    async def _execute_model(
        self, 
        task: ClassifiedTask, 
        model_id: str,
        metrics: DirectExecutionMetrics
    ) -> ExecutionResult:
        """Execute a single model and collect metrics."""
        model = self._get_model(model_id)
        prompt = self._build_prompt(task)
        
        with Timer() as timer:
            response = await model.invoke(prompt)
        
        # Collect metrics
        metrics.latency_ms = timer.elapsed_ms
        metrics.total_tokens = response.tokens_used
        metrics.prompt_tokens = len(prompt.split()) * 2  # Estimate
        metrics.completion_tokens = metrics.total_tokens - metrics.prompt_tokens
        metrics.confidence = response.confidence
        metrics.cost = model.get_cost(
            metrics.prompt_tokens, 
            max(0, metrics.completion_tokens)
        )
        
        # Build quality estimate based on confidence and model tier
        quality_estimate = self._estimate_quality(response, model_id)
        
        return ExecutionResult(
            response=response.content,
            models_used=[model_id],
            strategy_used=StrategyType.DIRECT,
            total_tokens=metrics.total_tokens,
            total_latency_ms=metrics.latency_ms,
            total_cost=metrics.cost,
            intermediate_results=[response],
            metadata={
                'model': model_id,
                'confidence': metrics.confidence,
                'quality_estimate': quality_estimate,
                'prompt_tokens': metrics.prompt_tokens,
                'completion_tokens': metrics.completion_tokens,
                'success': True,
            }
        )
    
    def _estimate_quality(self, response: ModelResponse, model_id: str) -> float:
        """
        Estimate response quality based on model and confidence.
        
        Quality = base_quality * confidence_factor
        """
        # Model tier affects base quality
        model_quality_map = {
            'gpt-4o': 0.95,
            'gpt-4o-mini': 0.85,
            'claude-3-opus': 0.95,
            'claude-3-sonnet': 0.90,
            'claude-3-haiku': 0.80,
            'mock': 0.70,
        }
        
        base_quality = model_quality_map.get(model_id, 0.75)
        confidence_factor = 0.5 + (response.confidence * 0.5)
        
        return min(1.0, base_quality * confidence_factor)
