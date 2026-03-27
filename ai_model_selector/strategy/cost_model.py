"""Cost modeling for strategies and models."""
from dataclasses import dataclass
from typing import Any

from ..shared.types import StrategyType, StrategyPlan


@dataclass
class ModelCost:
    """Cost structure for a model."""
    model_id: str
    cost_per_1k_input_tokens: float
    cost_per_1k_output_tokens: float
    avg_latency_ms: int
    
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost for given token counts."""
        input_cost = (input_tokens / 1000) * self.cost_per_1k_input_tokens
        output_cost = (output_tokens / 1000) * self.cost_per_1k_output_tokens
        return input_cost + output_cost


class CostModel:
    """
    Cost estimation for different strategies and models.
    """
    
    # Default cost profiles (can be overridden)
    DEFAULT_COSTS: dict[str, ModelCost] = {
        'gpt-4o': ModelCost('gpt-4o', 0.005, 0.015, 800),
        'gpt-4o-mini': ModelCost('gpt-4o-mini', 0.00015, 0.0006, 400),
        'claude-3-5-sonnet': ModelCost('claude-3-5-sonnet', 0.003, 0.015, 600),
        'claude-3-haiku': ModelCost('claude-3-haiku', 0.00025, 0.00125, 300),
        'mock': ModelCost('mock', 0.0, 0.0, 10),
    }
    
    def __init__(self, custom_costs: dict[str, ModelCost] | None = None):
        self.costs = {**self.DEFAULT_COSTS}
        if custom_costs:
            self.costs.update(custom_costs)
    
    def estimate_strategy_cost(
        self,
        plan: StrategyPlan,
        estimated_input_tokens: int = 500,
        estimated_output_tokens: int = 500,
    ) -> tuple[float, int]:
        """
        Estimate total cost and latency for a strategy plan.
        
        Args:
            plan: Strategy execution plan
            estimated_input_tokens: Expected input tokens
            estimated_output_tokens: Expected output tokens per model
            
        Returns:
            Tuple of (estimated_cost, estimated_latency_ms)
        """
        if plan.strategy_type == StrategyType.DIRECT:
            return self._estimate_direct(plan, estimated_input_tokens, estimated_output_tokens)
        elif plan.strategy_type == StrategyType.CASCADE:
            return self._estimate_cascade(plan, estimated_input_tokens, estimated_output_tokens)
        elif plan.strategy_type == StrategyType.ENSEMBLE:
            return self._estimate_ensemble(plan, estimated_input_tokens, estimated_output_tokens)
        elif plan.strategy_type == StrategyType.CHAIN:
            return self._estimate_chain(plan, estimated_input_tokens, estimated_output_tokens)
        
        return 0.0, 0
    
    def _get_model_cost(self, model_id: str) -> ModelCost:
        """Get cost structure for a model."""
        return self.costs.get(model_id, self.DEFAULT_COSTS['mock'])
    
    def _estimate_direct(
        self, plan: StrategyPlan, input_tokens: int, output_tokens: int
    ) -> tuple[float, int]:
        """Estimate for direct strategy (single model)."""
        if not plan.models:
            return 0.0, 0
        
        model_cost = self._get_model_cost(plan.models[0])
        cost = model_cost.estimate_cost(input_tokens, output_tokens)
        return cost, model_cost.avg_latency_ms
    
    def _estimate_cascade(
        self, plan: StrategyPlan, input_tokens: int, output_tokens: int
    ) -> tuple[float, int]:
        """Estimate for cascade strategy (sequential with early exit)."""
        # Assume 70% chance of early exit after first model
        total_cost = 0.0
        total_latency = 0
        exit_probs = [0.7, 0.2, 0.1]  # Probability of completing at each stage
        
        for i, model_id in enumerate(plan.models):
            model_cost = self._get_model_cost(model_id)
            prob = exit_probs[i] if i < len(exit_probs) else 0.1
            
            # Expected cost = actual cost * probability of reaching this stage
            stage_prob = 1.0 - sum(exit_probs[:i])
            total_cost += model_cost.estimate_cost(input_tokens, output_tokens) * stage_prob
            total_latency += int(model_cost.avg_latency_ms * stage_prob)
        
        return total_cost, total_latency
    
    def _estimate_ensemble(
        self, plan: StrategyPlan, input_tokens: int, output_tokens: int
    ) -> tuple[float, int]:
        """Estimate for ensemble strategy (parallel execution)."""
        total_cost = 0.0
        max_latency = 0
        
        for model_id in plan.models:
            model_cost = self._get_model_cost(model_id)
            total_cost += model_cost.estimate_cost(input_tokens, output_tokens)
            max_latency = max(max_latency, model_cost.avg_latency_ms)
        
        return total_cost, max_latency
    
    def _estimate_chain(
        self, plan: StrategyPlan, input_tokens: int, output_tokens: int
    ) -> tuple[float, int]:
        """Estimate for chain strategy (sequential pipeline)."""
        total_cost = 0.0
        total_latency = 0
        
        for model_id in plan.models:
            model_cost = self._get_model_cost(model_id)
            total_cost += model_cost.estimate_cost(input_tokens, output_tokens)
            total_latency += model_cost.avg_latency_ms
        
        return total_cost, total_latency
    
    def get_cheapest_model(self, models: list[str]) -> str:
        """Get the cheapest model from a list."""
        if not models:
            return 'mock'
        
        return min(
            models,
            key=lambda m: self._get_model_cost(m).cost_per_1k_input_tokens
        )
    
    def get_fastest_model(self, models: list[str]) -> str:
        """Get the fastest model from a list."""
        if not models:
            return 'mock'
        
        return min(
            models,
            key=lambda m: self._get_model_cost(m).avg_latency_ms
        )
