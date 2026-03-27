"""Heuristic rules for strategy selection."""
from dataclasses import dataclass
from typing import Any

from ..shared.types import (
    ClassifiedTask, StrategyType, Complexity, Domain, TaskType, Constraint
)


@dataclass
class Rule:
    """A single selection rule."""
    name: str
    conditions: dict[str, Any]
    strategy: StrategyType
    priority: int
    weight: float = 1.0


class StrategyRules:
    """
    Rule-based strategy selection.
    
    Applies heuristic rules to determine the best strategy
    based on task classification.
    """
    
    def __init__(self):
        self.rules = self._build_default_rules()
    
    def _build_default_rules(self) -> list[Rule]:
        """Build default rule set."""
        return [
            # Cost-sensitive + simple → Direct (cheapest)
            Rule(
                name="cost_sensitive_simple",
                conditions={
                    'constraints': [Constraint.COST_SENSITIVE],
                    'complexity_max': Complexity.SIMPLE,
                },
                strategy=StrategyType.DIRECT,
                priority=10,
                weight=1.2,
            ),
            
            # Latency-sensitive → Direct (fastest)
            Rule(
                name="latency_sensitive",
                conditions={
                    'constraints': [Constraint.LATENCY_SENSITIVE],
                },
                strategy=StrategyType.DIRECT,
                priority=9,
                weight=1.1,
            ),
            
            # Accuracy-critical + complex → Ensemble (most accurate)
            Rule(
                name="accuracy_critical_complex",
                conditions={
                    'constraints': [Constraint.ACCURACY_CRITICAL],
                    'complexity_min': Complexity.COMPLEX,
                },
                strategy=StrategyType.ENSEMBLE,
                priority=8,
                weight=1.3,
            ),
            
            # Complex without cost constraint → Cascade
            Rule(
                name="complex_cascade",
                conditions={
                    'complexity_min': Complexity.COMPLEX,
                    'constraints_exclude': [Constraint.COST_SENSITIVE],
                },
                strategy=StrategyType.CASCADE,
                priority=7,
                weight=1.0,
            ),
            
            # Code generation → Chain (decompose → generate → review)
            Rule(
                name="code_generation_chain",
                conditions={
                    'task_type': TaskType.CODE,
                    'domain': Domain.SOFTWARE,
                    'complexity_min': Complexity.MODERATE,
                },
                strategy=StrategyType.CHAIN,
                priority=6,
                weight=1.1,
            ),
            
            # Trivial tasks → Always Direct
            Rule(
                name="trivial_direct",
                conditions={
                    'complexity_max': Complexity.TRIVIAL,
                },
                strategy=StrategyType.DIRECT,
                priority=5,
                weight=1.5,
            ),
            
            # Default fallback → Direct
            Rule(
                name="default_direct",
                conditions={},
                strategy=StrategyType.DIRECT,
                priority=0,
                weight=0.5,
            ),
        ]
    
    def evaluate(self, task: ClassifiedTask) -> list[tuple[Rule, float]]:
        """
        Evaluate all rules against a task.
        
        Args:
            task: Classified task to evaluate
            
        Returns:
            List of (rule, score) tuples, sorted by score descending
        """
        results = []
        
        for rule in self.rules:
            if self._matches(rule, task):
                score = rule.priority * rule.weight
                results.append((rule, score))
        
        return sorted(results, key=lambda x: x[1], reverse=True)
    
    def _matches(self, rule: Rule, task: ClassifiedTask) -> bool:
        """Check if a rule matches the task."""
        conditions = rule.conditions
        
        # Check complexity bounds
        if 'complexity_min' in conditions:
            min_complexity = conditions['complexity_min']
            if self._complexity_value(task.complexity) < self._complexity_value(min_complexity):
                return False
        
        if 'complexity_max' in conditions:
            max_complexity = conditions['complexity_max']
            if self._complexity_value(task.complexity) > self._complexity_value(max_complexity):
                return False
        
        # Check domain
        if 'domain' in conditions:
            if task.domain != conditions['domain']:
                return False
        
        # Check task type
        if 'task_type' in conditions:
            if task.task_type != conditions['task_type']:
                return False
        
        # Check constraints (must have all)
        if 'constraints' in conditions:
            request_constraints = set(task.original_request.constraints)
            required = set(conditions['constraints'])
            if not required.issubset(request_constraints):
                return False
        
        # Check excluded constraints
        if 'constraints_exclude' in conditions:
            request_constraints = set(task.original_request.constraints)
            excluded = set(conditions['constraints_exclude'])
            if request_constraints.intersection(excluded):
                return False
        
        return True
    
    def _complexity_value(self, complexity: Complexity) -> int:
        """Convert complexity to numeric value for comparison."""
        order = [
            Complexity.TRIVIAL,
            Complexity.SIMPLE,
            Complexity.MODERATE,
            Complexity.COMPLEX,
            Complexity.EXPERT,
        ]
        return order.index(complexity)
    
    def get_best_strategy(self, task: ClassifiedTask) -> StrategyType:
        """Get the best strategy for a task based on rules."""
        results = self.evaluate(task)
        if results:
            return results[0][0].strategy
        return StrategyType.DIRECT
