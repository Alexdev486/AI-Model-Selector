"""Base strategy class."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..shared.types import ClassifiedTask, StrategyPlan, StrategyType


@dataclass
class StrategyConfig:
    """Configuration for a strategy."""
    name: str
    strategy_type: StrategyType
    parameters: dict[str, Any]
    applicable_domains: list[str] | None = None
    complexity_range: tuple[str, str] | None = None  # (min, max)


class BaseStrategy(ABC):
    """Abstract base class for execution strategies."""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
    
    @property
    def name(self) -> str:
        return self.config.name
    
    @property
    def strategy_type(self) -> StrategyType:
        return self.config.strategy_type
    
    @abstractmethod
    def is_applicable(self, task: ClassifiedTask) -> bool:
        """Check if this strategy is applicable for the given task."""
        pass
    
    @abstractmethod
    def calculate_score(self, task: ClassifiedTask) -> float:
        """Calculate suitability score for this strategy (0-1)."""
        pass
    
    @abstractmethod
    def build_plan(self, task: ClassifiedTask, models: list[str]) -> StrategyPlan:
        """Build execution plan for this strategy."""
        pass


class DirectStrategy(BaseStrategy):
    """Direct execution strategy - single model."""
    
    def __init__(self):
        super().__init__(StrategyConfig(
            name="direct",
            strategy_type=StrategyType.DIRECT,
            parameters={},
        ))
    
    def is_applicable(self, task: ClassifiedTask) -> bool:
        return True  # Always applicable as fallback
    
    def calculate_score(self, task: ClassifiedTask) -> float:
        # Prefer for simple tasks
        complexity_scores = {
            'trivial': 0.95,
            'simple': 0.85,
            'moderate': 0.6,
            'complex': 0.3,
            'expert': 0.2,
        }
        return complexity_scores.get(task.complexity.value, 0.5)
    
    def build_plan(self, task: ClassifiedTask, models: list[str]) -> StrategyPlan:
        return StrategyPlan(
            strategy_type=StrategyType.DIRECT,
            models=models[:1] if models else [],
            parameters={},
        )


class CascadeStrategy(BaseStrategy):
    """Cascade execution strategy - sequential with early exit."""
    
    def __init__(self, confidence_threshold: float = 0.85):
        super().__init__(StrategyConfig(
            name="cascade",
            strategy_type=StrategyType.CASCADE,
            parameters={'confidence_threshold': confidence_threshold},
        ))
    
    def is_applicable(self, task: ClassifiedTask) -> bool:
        return task.complexity.value in ('moderate', 'complex', 'expert')
    
    def calculate_score(self, task: ClassifiedTask) -> float:
        complexity_scores = {
            'trivial': 0.1,
            'simple': 0.3,
            'moderate': 0.7,
            'complex': 0.9,
            'expert': 0.85,
        }
        return complexity_scores.get(task.complexity.value, 0.5)
    
    def build_plan(self, task: ClassifiedTask, models: list[str]) -> StrategyPlan:
        return StrategyPlan(
            strategy_type=StrategyType.CASCADE,
            models=models[:3],  # small, medium, large
            parameters=self.config.parameters,
        )


class EnsembleStrategy(BaseStrategy):
    """Ensemble execution strategy - parallel with aggregation."""
    
    def __init__(self, min_models: int = 3, aggregation: str = "voting"):
        super().__init__(StrategyConfig(
            name="ensemble",
            strategy_type=StrategyType.ENSEMBLE,
            parameters={'min_models': min_models, 'aggregation': aggregation},
        ))
    
    def is_applicable(self, task: ClassifiedTask) -> bool:
        # Good for accuracy-critical tasks
        return task.complexity.value in ('complex', 'expert')
    
    def calculate_score(self, task: ClassifiedTask) -> float:
        if task.complexity.value in ('complex', 'expert'):
            return 0.85
        return 0.3
    
    def build_plan(self, task: ClassifiedTask, models: list[str]) -> StrategyPlan:
        min_models = self.config.parameters.get('min_models', 3)
        return StrategyPlan(
            strategy_type=StrategyType.ENSEMBLE,
            models=models[:min_models],
            parameters=self.config.parameters,
        )


class ChainStrategy(BaseStrategy):
    """Chain execution strategy - specialized pipeline."""
    
    def __init__(self):
        super().__init__(StrategyConfig(
            name="chain",
            strategy_type=StrategyType.CHAIN,
            parameters={},
        ))
    
    def is_applicable(self, task: ClassifiedTask) -> bool:
        # Good for decomposable tasks
        return task.task_type.value in ('transformation', 'generation')
    
    def calculate_score(self, task: ClassifiedTask) -> float:
        if task.task_type.value in ('transformation', 'generation'):
            return 0.7
        return 0.3
    
    def build_plan(self, task: ClassifiedTask, models: list[str]) -> StrategyPlan:
        return StrategyPlan(
            strategy_type=StrategyType.CHAIN,
            models=models,
            parameters={'stages': ['decompose', 'process', 'merge']},
        )
