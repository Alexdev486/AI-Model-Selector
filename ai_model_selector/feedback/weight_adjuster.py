"""Weight adjustment for strategy optimization."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StrategyWeights:
    """Weights for strategy scoring factors."""
    complexity_weight: float = 0.3
    domain_weight: float = 0.2
    cost_weight: float = 0.25
    latency_weight: float = 0.25
    
    def normalize(self) -> "StrategyWeights":
        """Normalize weights to sum to 1."""
        total = self.complexity_weight + self.domain_weight + self.cost_weight + self.latency_weight
        if total == 0:
            return StrategyWeights(0.25, 0.25, 0.25, 0.25)
        return StrategyWeights(
            complexity_weight=self.complexity_weight / total,
            domain_weight=self.domain_weight / total,
            cost_weight=self.cost_weight / total,
            latency_weight=self.latency_weight / total,
        )


class WeightAdjuster:
    """
    Adjusts weights for strategy selection based on feedback.
    
    Uses gradient-like updates to improve selection over time.
    """
    
    def __init__(self, initial_weights: StrategyWeights | None = None):
        self.weights = initial_weights or StrategyWeights()
        self._learning_rate = 0.05
        self._history: list[dict[str, Any]] = []
    
    def adjust(
        self,
        feedback_satisfaction: float,
        actual_cost: float,
        actual_latency_ms: int,
        expected_cost: float,
        expected_latency_ms: int,
        complexity_matched: bool,
        domain_matched: bool,
    ) -> StrategyWeights:
        """
        Adjust weights based on outcome.
        
        Args:
            feedback_satisfaction: User satisfaction (0-1)
            actual_cost: Actual cost incurred
            actual_latency_ms: Actual latency
            expected_cost: Expected cost from planning
            expected_latency_ms: Expected latency from planning
            complexity_matched: Whether complexity estimate was accurate
            domain_matched: Whether domain detection was accurate
            
        Returns:
            Updated weights
        """
        # Record for history
        self._history.append({
            'satisfaction': feedback_satisfaction,
            'cost_error': abs(actual_cost - expected_cost),
            'latency_error': abs(actual_latency_ms - expected_latency_ms),
            'complexity_matched': complexity_matched,
            'domain_matched': domain_matched,
        })
        
        # Calculate adjustment factors
        satisfaction_delta = feedback_satisfaction - 0.5  # Centered at neutral
        
        # Adjust complexity weight if mismatch hurts satisfaction
        if not complexity_matched and feedback_satisfaction < 0.5:
            self.weights.complexity_weight += self._learning_rate
        elif complexity_matched and feedback_satisfaction > 0.7:
            self.weights.complexity_weight += self._learning_rate * 0.5
        
        # Adjust domain weight similarly
        if not domain_matched and feedback_satisfaction < 0.5:
            self.weights.domain_weight += self._learning_rate
        
        # Adjust cost weight if cost predictions were poor
        cost_error_ratio = abs(actual_cost - expected_cost) / (expected_cost + 0.001)
        if cost_error_ratio > 0.5:
            self.weights.cost_weight -= self._learning_rate * 0.5
        
        # Adjust latency weight if latency predictions were poor
        latency_error_ratio = abs(actual_latency_ms - expected_latency_ms) / (expected_latency_ms + 1)
        if latency_error_ratio > 0.5:
            self.weights.latency_weight -= self._learning_rate * 0.5
        
        # Ensure weights stay positive
        self.weights.complexity_weight = max(0.1, self.weights.complexity_weight)
        self.weights.domain_weight = max(0.1, self.weights.domain_weight)
        self.weights.cost_weight = max(0.1, self.weights.cost_weight)
        self.weights.latency_weight = max(0.1, self.weights.latency_weight)
        
        # Normalize
        self.weights = self.weights.normalize()
        
        return self.weights
    
    def get_weights(self) -> StrategyWeights:
        """Get current weights."""
        return self.weights
    
    def get_adjustment_history(self) -> list[dict[str, Any]]:
        """Get history of adjustments."""
        return self._history
    
    def reset(self) -> None:
        """Reset to default weights."""
        self.weights = StrategyWeights()
        self._history.clear()
