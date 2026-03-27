"""Multi-objective optimization for strategy selection."""
from dataclasses import dataclass
from typing import Any

from ..shared.types import ClassifiedTask, StrategyType, StrategyPlan


@dataclass
class ObjectiveWeights:
    """Weights for multi-objective optimization."""
    accuracy: float = 0.4
    cost: float = 0.3
    latency: float = 0.3
    
    def normalize(self) -> "ObjectiveWeights":
        """Normalize weights to sum to 1."""
        total = self.accuracy + self.cost + self.latency
        if total == 0:
            return ObjectiveWeights(1/3, 1/3, 1/3)
        return ObjectiveWeights(
            accuracy=self.accuracy / total,
            cost=self.cost / total,
            latency=self.latency / total,
        )


@dataclass
class StrategyScore:
    """Score breakdown for a strategy."""
    strategy: StrategyType
    accuracy_score: float
    cost_score: float
    latency_score: float
    total_score: float
    pareto_optimal: bool = False


class StrategyOptimizer:
    """
    Multi-objective optimizer using Pareto optimization.
    
    Balances:
    - Accuracy (quality of results)
    - Cost (API costs)
    - Latency (response time)
    """
    
    # Base scores for each strategy on each objective (0-1, higher is better)
    STRATEGY_PROFILES = {
        StrategyType.DIRECT: {
            'accuracy': 0.6,
            'cost': 0.9,  # Cheapest
            'latency': 0.95,  # Fastest
        },
        StrategyType.CASCADE: {
            'accuracy': 0.8,
            'cost': 0.7,  # Medium cost (early exit helps)
            'latency': 0.6,  # Slower due to multiple calls
        },
        StrategyType.ENSEMBLE: {
            'accuracy': 0.95,  # Most accurate
            'cost': 0.3,  # Expensive (multiple models)
            'latency': 0.5,  # Parallel helps but still slow
        },
        StrategyType.CHAIN: {
            'accuracy': 0.85,
            'cost': 0.5,
            'latency': 0.4,  # Sequential = slowest
        },
    }
    
    def __init__(self, default_weights: ObjectiveWeights | None = None):
        self.default_weights = default_weights or ObjectiveWeights()
    
    def optimize(
        self,
        task: ClassifiedTask,
        candidate_strategies: list[StrategyType],
        weights: ObjectiveWeights | None = None,
    ) -> list[StrategyScore]:
        """
        Optimize strategy selection based on multiple objectives.
        
        Args:
            task: Classified task
            candidate_strategies: Strategies to consider
            weights: Objective weights (uses defaults if None)
            
        Returns:
            List of StrategyScore sorted by total score descending
        """
        weights = (weights or self.default_weights).normalize()
        
        # Calculate scores for each strategy
        scores = []
        for strategy in candidate_strategies:
            profile = self.STRATEGY_PROFILES.get(strategy, self.STRATEGY_PROFILES[StrategyType.DIRECT])
            
            # Adjust scores based on task characteristics
            adjusted = self._adjust_for_task(profile, task)
            
            # Calculate weighted total
            total = (
                adjusted['accuracy'] * weights.accuracy +
                adjusted['cost'] * weights.cost +
                adjusted['latency'] * weights.latency
            )
            
            scores.append(StrategyScore(
                strategy=strategy,
                accuracy_score=adjusted['accuracy'],
                cost_score=adjusted['cost'],
                latency_score=adjusted['latency'],
                total_score=total,
            ))
        
        # Mark Pareto-optimal solutions
        scores = self._mark_pareto_optimal(scores)
        
        # Sort by total score
        return sorted(scores, key=lambda s: s.total_score, reverse=True)
    
    def _adjust_for_task(self, profile: dict[str, float], task: ClassifiedTask) -> dict[str, float]:
        """Adjust strategy profile based on task characteristics."""
        adjusted = profile.copy()
        
        # Complex tasks benefit more from sophisticated strategies
        complexity_bonus = {
            'trivial': -0.1,
            'simple': 0,
            'moderate': 0.05,
            'complex': 0.1,
            'expert': 0.15,
        }
        bonus = complexity_bonus.get(task.complexity.value, 0)
        adjusted['accuracy'] = min(1.0, adjusted['accuracy'] + bonus)
        
        return adjusted
    
    def _mark_pareto_optimal(self, scores: list[StrategyScore]) -> list[StrategyScore]:
        """Mark Pareto-optimal solutions (not dominated by any other)."""
        for i, score in enumerate(scores):
            is_dominated = False
            for j, other in enumerate(scores):
                if i != j:
                    if (other.accuracy_score >= score.accuracy_score and
                        other.cost_score >= score.cost_score and
                        other.latency_score >= score.latency_score and
                        (other.accuracy_score > score.accuracy_score or
                         other.cost_score > score.cost_score or
                         other.latency_score > score.latency_score)):
                        is_dominated = True
                        break
            score.pareto_optimal = not is_dominated
        return scores
    
    def get_pareto_front(self, scores: list[StrategyScore]) -> list[StrategyScore]:
        """Get only Pareto-optimal solutions."""
        return [s for s in scores if s.pareto_optimal]
