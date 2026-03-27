"""Learning user preferences from feedback."""
from dataclasses import dataclass, field
from typing import Any

from ..shared.types import Domain, Complexity, TaskType, StrategyType


@dataclass
class UserPreferences:
    """Learned user preferences."""
    preferred_strategies: dict[str, float] = field(default_factory=dict)
    preferred_models: dict[str, float] = field(default_factory=dict)
    quality_threshold: float = 0.7
    cost_sensitivity: float = 0.5  # 0 = not sensitive, 1 = very sensitive
    latency_sensitivity: float = 0.5


class PreferenceLearner:
    """
    Learns user preferences from feedback.
    
    Adapts strategy and model selection based on historical feedback.
    """
    
    def __init__(self):
        self.preferences = UserPreferences()
        self._feedback_history: list[dict[str, Any]] = []
        self._learning_rate = 0.1
    
    def learn_from_feedback(
        self,
        strategy: StrategyType,
        models: list[str],
        satisfaction: float,
        cost: float,
        latency_ms: int,
        task_domain: Domain,
        task_complexity: Complexity,
    ) -> None:
        """
        Update preferences based on feedback.
        
        Args:
            strategy: Strategy used
            models: Models used
            satisfaction: Satisfaction score (0-1)
            cost: Cost incurred
            latency_ms: Latency observed
            task_domain: Task domain
            task_complexity: Task complexity
        """
        # Record history
        self._feedback_history.append({
            'strategy': strategy.value,
            'models': models,
            'satisfaction': satisfaction,
            'cost': cost,
            'latency_ms': latency_ms,
            'domain': task_domain.value,
            'complexity': task_complexity.value,
        })
        
        # Update strategy preferences
        key = f"{task_domain.value}:{task_complexity.value}"
        current = self.preferences.preferred_strategies.get(key, {})
        
        if strategy.value not in current:
            current[strategy.value] = 0.5
        
        # Move toward satisfaction score
        current[strategy.value] += self._learning_rate * (satisfaction - current[strategy.value])
        self.preferences.preferred_strategies[key] = current
        
        # Update model preferences
        for model in models:
            if model not in self.preferences.preferred_models:
                self.preferences.preferred_models[model] = 0.5
            
            self.preferences.preferred_models[model] += \
                self._learning_rate * (satisfaction - self.preferences.preferred_models[model])
        
        # Update sensitivity based on feedback patterns
        self._update_sensitivities(satisfaction, cost, latency_ms)
    
    def _update_sensitivities(self, satisfaction: float, cost: float, latency_ms: int) -> None:
        """Update cost and latency sensitivity based on patterns."""
        # If low satisfaction with high cost, increase cost sensitivity
        if satisfaction < 0.5 and cost > 0.01:
            self.preferences.cost_sensitivity = min(1.0, 
                self.preferences.cost_sensitivity + self._learning_rate * 0.5)
        
        # If low satisfaction with high latency, increase latency sensitivity
        if satisfaction < 0.5 and latency_ms > 5000:
            self.preferences.latency_sensitivity = min(1.0,
                self.preferences.latency_sensitivity + self._learning_rate * 0.5)
    
    def get_preferred_strategy(self, domain: Domain, complexity: Complexity) -> StrategyType | None:
        """
        Get preferred strategy for a task profile.
        
        Args:
            domain: Task domain
            complexity: Task complexity
            
        Returns:
            Preferred strategy or None if no preference
        """
        key = f"{domain.value}:{complexity.value}"
        prefs = self.preferences.preferred_strategies.get(key, {})
        
        if not prefs:
            return None
        
        # Return strategy with highest preference
        best = max(prefs.items(), key=lambda x: x[1])
        if best[1] > 0.6:  # Only return if confidence is high enough
            return StrategyType(best[0])
        
        return None
    
    def get_model_preference(self, model_id: str) -> float:
        """Get preference score for a model."""
        return self.preferences.preferred_models.get(model_id, 0.5)
    
    def rank_models(self, model_ids: list[str]) -> list[str]:
        """Rank models by preference."""
        return sorted(
            model_ids,
            key=lambda m: self.preferences.preferred_models.get(m, 0.5),
            reverse=True
        )
    
    def export_preferences(self) -> dict[str, Any]:
        """Export preferences for persistence."""
        return {
            'preferred_strategies': self.preferences.preferred_strategies,
            'preferred_models': self.preferences.preferred_models,
            'quality_threshold': self.preferences.quality_threshold,
            'cost_sensitivity': self.preferences.cost_sensitivity,
            'latency_sensitivity': self.preferences.latency_sensitivity,
        }
    
    def import_preferences(self, data: dict[str, Any]) -> None:
        """Import preferences from persistence."""
        self.preferences = UserPreferences(
            preferred_strategies=data.get('preferred_strategies', {}),
            preferred_models=data.get('preferred_models', {}),
            quality_threshold=data.get('quality_threshold', 0.7),
            cost_sensitivity=data.get('cost_sensitivity', 0.5),
            latency_sensitivity=data.get('latency_sensitivity', 0.5),
        )
