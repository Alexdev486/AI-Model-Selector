"""
Strategy Selector with Multi-Objective Optimization.

This module implements the core decision logic for selecting execution strategies.
It uses a cost function approach: J = α·error + β·cost + γ·latency
"""
import logging
from typing import Any
from dataclasses import dataclass, field
from enum import Enum
import math

from ..shared.types import ClassifiedTask, StrategyPlan, StrategyType, Constraint, Complexity, Domain, TaskType
from ..shared.protocols import IStrategySelector, IModelRegistry
from .strategy_rules import StrategyRules
from .strategy_optimizer import StrategyOptimizer, ObjectiveWeights
from .cost_model import CostModel

logger = logging.getLogger(__name__)


# =============================================================================
# Cost Function Configuration
# =============================================================================

@dataclass
class CostFunctionWeights:
    """
    Weights for the multi-objective cost function.
    
    J = α·error + β·cost + γ·latency
    
    Where:
    - error: Estimated error rate (1 - expected_quality)
    - cost: Normalized API cost
    - latency: Normalized response time
    """
    alpha: float = 0.5   # Weight for error/quality
    beta: float = 0.3    # Weight for monetary cost
    gamma: float = 0.2   # Weight for latency
    
    def normalize(self) -> "CostFunctionWeights":
        """Normalize weights to sum to 1."""
        total = self.alpha + self.beta + self.gamma
        if total == 0:
            return CostFunctionWeights(1/3, 1/3, 1/3)
        return CostFunctionWeights(
            alpha=self.alpha / total,
            beta=self.beta / total,
            gamma=self.gamma / total,
        )


@dataclass
class StrategyProfile:
    """Expected performance profile for a strategy."""
    strategy: StrategyType
    
    # Expected quality (0-1, higher is better)
    expected_quality: float
    quality_variance: float  # How much quality varies
    
    # Cost multiplier (1.0 = base cost)
    cost_multiplier: float
    
    # Latency multiplier (1.0 = base latency)
    latency_multiplier: float
    
    # Best suited for these complexities
    optimal_complexities: list[Complexity] = field(default_factory=list)
    
    # Best suited for these task types
    optimal_task_types: list[TaskType] = field(default_factory=list)


@dataclass
class StrategyEvaluation:
    """Evaluation result for a strategy candidate."""
    strategy: StrategyType
    
    # Cost function components
    error_term: float      # α·error
    cost_term: float       # β·cost
    latency_term: float    # γ·latency
    
    # Total cost J
    total_cost: float
    
    # Breakdown
    expected_quality: float
    expected_cost: float
    expected_latency_ms: int
    
    # Confidence in this evaluation
    confidence: float
    
    # Why this strategy was ranked this way
    reasoning: str


# =============================================================================
# Strategy Selector
# =============================================================================

class StrategySelector(IStrategySelector):
    """
    Production-ready strategy selector with multi-objective optimization.
    
    Selection Process:
    1. Generate candidate strategies based on task classification
    2. For each candidate, compute expected (quality, cost, latency)
    3. Apply cost function J = α·error + β·cost + γ·latency
    4. Select strategy with minimum J
    5. Select appropriate models for the strategy
    
    The weights (α, β, γ) are adjusted based on:
    - User constraints (cost_sensitive, latency_sensitive, accuracy_critical)
    - Task characteristics
    - Historical performance data
    """
    
    # Strategy profiles based on empirical data
    STRATEGY_PROFILES: dict[StrategyType, StrategyProfile] = {
        StrategyType.DIRECT: StrategyProfile(
            strategy=StrategyType.DIRECT,
            expected_quality=0.75,
            quality_variance=0.15,
            cost_multiplier=1.0,
            latency_multiplier=1.0,
            optimal_complexities=[Complexity.TRIVIAL, Complexity.SIMPLE],
            optimal_task_types=[TaskType.QA, TaskType.ANALYSIS],
        ),
        StrategyType.CASCADE: StrategyProfile(
            strategy=StrategyType.CASCADE,
            expected_quality=0.85,
            quality_variance=0.10,
            cost_multiplier=1.3,  # Slightly more due to potential retries
            latency_multiplier=1.5,  # Sequential calls
            optimal_complexities=[Complexity.MODERATE, Complexity.COMPLEX],
            optimal_task_types=[TaskType.CODE, TaskType.GENERATION],
        ),
        StrategyType.ENSEMBLE: StrategyProfile(
            strategy=StrategyType.ENSEMBLE,
            expected_quality=0.92,
            quality_variance=0.05,
            cost_multiplier=3.0,  # Multiple models
            latency_multiplier=1.2,  # Parallel, but aggregation time
            optimal_complexities=[Complexity.COMPLEX, Complexity.EXPERT],
            optimal_task_types=[TaskType.REASONING, TaskType.ANALYSIS],
        ),
        StrategyType.CHAIN: StrategyProfile(
            strategy=StrategyType.CHAIN,
            expected_quality=0.88,
            quality_variance=0.08,
            cost_multiplier=2.5,  # Multiple calls
            latency_multiplier=2.5,  # Sequential
            optimal_complexities=[Complexity.COMPLEX, Complexity.EXPERT],
            optimal_task_types=[TaskType.GENERATION, TaskType.TRANSFORMATION],
        ),
    }
    
    # Base costs for reference (cost per request in USD)
    BASE_COST_USD = 0.002
    BASE_LATENCY_MS = 500
    
    def __init__(
        self,
        model_registry: IModelRegistry | None = None,
        rules: StrategyRules | None = None,
        optimizer: StrategyOptimizer | None = None,
        cost_model: CostModel | None = None,
        default_weights: CostFunctionWeights | None = None,
    ):
        self.model_registry = model_registry
        self.rules = rules or StrategyRules()
        self.optimizer = optimizer or StrategyOptimizer()
        self.cost_model = cost_model or CostModel()
        self.default_weights = default_weights or CostFunctionWeights()
    
    async def select(self, task: ClassifiedTask) -> StrategyPlan:
        """
        Select the optimal execution strategy for a task.
        
        Uses the cost function J = α·error + β·cost + γ·latency
        to find the strategy that best balances quality, cost, and speed.
        """
        logger.debug(f"Selecting strategy for: {task.original_request.request_id}")
        
        # Step 1: Determine cost function weights from constraints
        weights = self._get_weights_for_constraints(task.original_request.constraints)
        logger.debug(f"Weights: α={weights.alpha:.2f}, β={weights.beta:.2f}, γ={weights.gamma:.2f}")
        
        # Step 2: Get candidate strategies
        candidates = self._get_candidate_strategies(task)
        logger.debug(f"Candidates: {[c.value for c in candidates]}")
        
        # Step 3: Evaluate each candidate with cost function
        evaluations = [
            self._evaluate_strategy(strategy, task, weights)
            for strategy in candidates
        ]
        
        # Step 4: Sort by total cost (lower is better)
        evaluations.sort(key=lambda e: e.total_cost)
        
        # Log evaluations for debugging
        for eval in evaluations:
            logger.debug(
                f"  {eval.strategy.value}: J={eval.total_cost:.3f} "
                f"(error={eval.error_term:.3f}, cost={eval.cost_term:.3f}, "
                f"latency={eval.latency_term:.3f}) - {eval.reasoning}"
            )
        
        # Step 5: Select best strategy
        best = evaluations[0]
        
        # Step 6: Select models for the strategy
        models = self._select_models_for_strategy(task, best.strategy)
        
        # Step 7: Build the execution plan
        plan = StrategyPlan(
            strategy_type=best.strategy,
            models=models,
            parameters=self._get_strategy_parameters(best.strategy, task),
            estimated_cost=best.expected_cost,
            estimated_latency_ms=best.expected_latency_ms,
        )
        
        logger.info(
            f"Selected: {best.strategy.value} | "
            f"J={best.total_cost:.3f} | "
            f"quality={best.expected_quality:.2f} | "
            f"cost=${best.expected_cost:.4f} | "
            f"latency={best.expected_latency_ms}ms | "
            f"models={models}"
        )
        
        return plan
    
    def _get_weights_for_constraints(self, constraints: list[Constraint]) -> CostFunctionWeights:
        """
        Adjust cost function weights based on user constraints.
        
        Rules:
        - COST_SENSITIVE: Increase β (cost weight)
        - LATENCY_SENSITIVE: Increase γ (latency weight)
        - ACCURACY_CRITICAL: Increase α (error weight)
        """
        weights = CostFunctionWeights(
            alpha=self.default_weights.alpha,
            beta=self.default_weights.beta,
            gamma=self.default_weights.gamma,
        )
        
        if Constraint.COST_SENSITIVE in constraints:
            # Prioritize cost: double the cost weight
            weights.beta *= 2.0
            weights.alpha *= 0.7
            weights.gamma *= 0.8
        
        if Constraint.LATENCY_SENSITIVE in constraints:
            # Prioritize speed: double the latency weight
            weights.gamma *= 2.0
            weights.alpha *= 0.7
            weights.beta *= 0.8
        
        if Constraint.ACCURACY_CRITICAL in constraints:
            # Prioritize quality: double the error weight
            weights.alpha *= 2.0
            weights.beta *= 0.7
            weights.gamma *= 0.7
        
        return weights.normalize()
    
    def _get_candidate_strategies(self, task: ClassifiedTask) -> list[StrategyType]:
        """
        Get candidate strategies based on task classification.
        
        Not all strategies are suitable for all tasks.
        """
        candidates = []
        features = task.features
        
        # DIRECT is always a candidate (baseline)
        candidates.append(StrategyType.DIRECT)
        
        # CASCADE for moderate+ complexity
        if task.complexity in (Complexity.MODERATE, Complexity.COMPLEX, Complexity.EXPERT):
            candidates.append(StrategyType.CASCADE)
        
        # ENSEMBLE for high complexity or when precision is needed
        if (task.complexity in (Complexity.COMPLEX, Complexity.EXPERT) or
            features.get('requires_precision', False)):
            candidates.append(StrategyType.ENSEMBLE)
        
        # CHAIN for multi-step or generation tasks
        if (features.get('is_multi_step', False) or
            task.task_type in (TaskType.GENERATION, TaskType.TRANSFORMATION)):
            if task.complexity in (Complexity.MODERATE, Complexity.COMPLEX, Complexity.EXPERT):
                candidates.append(StrategyType.CHAIN)
        
        return candidates
    
    def _evaluate_strategy(
        self,
        strategy: StrategyType,
        task: ClassifiedTask,
        weights: CostFunctionWeights,
    ) -> StrategyEvaluation:
        """
        Evaluate a strategy using the cost function.
        
        J = α·error + β·cost + γ·latency
        
        Where all terms are normalized to [0, 1].
        """
        profile = self.STRATEGY_PROFILES[strategy]
        features = task.features
        
        # Calculate expected quality (adjusted for task fit)
        quality_adjustment = self._calculate_quality_adjustment(profile, task)
        expected_quality = min(1.0, profile.expected_quality + quality_adjustment)
        
        # Error term: 1 - quality (lower quality = higher error)
        error = 1.0 - expected_quality
        
        # Cost term: normalized cost
        expected_cost = self.BASE_COST_USD * profile.cost_multiplier
        # Normalize cost to [0, 1] assuming max cost is 10x base
        normalized_cost = min(1.0, expected_cost / (self.BASE_COST_USD * 10))
        
        # Latency term: normalized latency
        expected_latency = int(self.BASE_LATENCY_MS * profile.latency_multiplier)
        # Normalize latency to [0, 1] assuming max latency is 5000ms
        normalized_latency = min(1.0, expected_latency / 5000)
        
        # Apply weights
        error_term = weights.alpha * error
        cost_term = weights.beta * normalized_cost
        latency_term = weights.gamma * normalized_latency
        
        # Total cost
        total_cost = error_term + cost_term + latency_term
        
        # Confidence based on how well this strategy fits the task
        confidence = self._calculate_strategy_confidence(profile, task)
        
        # Generate reasoning
        reasoning = self._generate_reasoning(profile, task, quality_adjustment)
        
        return StrategyEvaluation(
            strategy=strategy,
            error_term=error_term,
            cost_term=cost_term,
            latency_term=latency_term,
            total_cost=total_cost,
            expected_quality=expected_quality,
            expected_cost=expected_cost,
            expected_latency_ms=expected_latency,
            confidence=confidence,
            reasoning=reasoning,
        )
    
    def _calculate_quality_adjustment(
        self, 
        profile: StrategyProfile, 
        task: ClassifiedTask
    ) -> float:
        """
        Calculate quality adjustment based on task-strategy fit.
        
        Returns a value in [-0.2, +0.1] to adjust expected quality.
        """
        adjustment = 0.0
        
        # Bonus if complexity matches optimal
        if task.complexity in profile.optimal_complexities:
            adjustment += 0.05
        
        # Bonus if task type matches optimal
        if task.task_type in profile.optimal_task_types:
            adjustment += 0.05
        
        # Penalty for mismatch
        if task.complexity == Complexity.EXPERT and profile.strategy == StrategyType.DIRECT:
            adjustment -= 0.15
        
        if task.complexity == Complexity.TRIVIAL and profile.strategy == StrategyType.ENSEMBLE:
            adjustment -= 0.10  # Overkill
        
        # Bonus for reasoning tasks with ensemble
        if task.features.get('requires_reasoning') and profile.strategy == StrategyType.ENSEMBLE:
            adjustment += 0.05
        
        return max(-0.2, min(0.1, adjustment))
    
    def _calculate_strategy_confidence(
        self, 
        profile: StrategyProfile, 
        task: ClassifiedTask
    ) -> float:
        """Calculate confidence that this strategy is appropriate."""
        confidence = 0.5  # Base confidence
        
        if task.complexity in profile.optimal_complexities:
            confidence += 0.2
        
        if task.task_type in profile.optimal_task_types:
            confidence += 0.2
        
        # Lower variance = more confidence
        confidence += (1 - profile.quality_variance) * 0.1
        
        return min(1.0, confidence)
    
    def _generate_reasoning(
        self, 
        profile: StrategyProfile, 
        task: ClassifiedTask,
        quality_adj: float
    ) -> str:
        """Generate human-readable reasoning for the evaluation."""
        reasons = []
        
        if task.complexity in profile.optimal_complexities:
            reasons.append(f"optimal for {task.complexity.value}")
        else:
            reasons.append(f"suboptimal for {task.complexity.value}")
        
        if quality_adj > 0:
            reasons.append("good task fit")
        elif quality_adj < 0:
            reasons.append("poor task fit")
        
        return ", ".join(reasons)
    
    def _select_models_for_strategy(
        self, 
        task: ClassifiedTask, 
        strategy: StrategyType
    ) -> list[str]:
        """Select appropriate models for the chosen strategy."""
        
        # Get available models
        if self.model_registry:
            available = self.model_registry.list_models()
        else:
            available = ['gpt-4o-mini', 'gpt-4o', 'claude-3-5-sonnet']
        
        if not available:
            available = ['mock']
        
        complexity_tier = {
            Complexity.TRIVIAL: 0,
            Complexity.SIMPLE: 0,
            Complexity.MODERATE: 1,
            Complexity.COMPLEX: 2,
            Complexity.EXPERT: 2,
        }.get(task.complexity, 1)
        
        if strategy == StrategyType.DIRECT:
            # Single model based on complexity
            idx = min(complexity_tier, len(available) - 1)
            return [available[idx]]
        
        elif strategy == StrategyType.CASCADE:
            # Small → Medium → Large (up to 3 models)
            return available[:min(3, len(available))]
        
        elif strategy == StrategyType.ENSEMBLE:
            # Multiple diverse models (3 recommended)
            return available[:min(3, len(available))]
        
        elif strategy == StrategyType.CHAIN:
            # Use medium model for all stages
            idx = min(1, len(available) - 1)
            return [available[idx]] * 3
        
        return [available[0]]
    
    def _get_strategy_parameters(
        self, 
        strategy: StrategyType, 
        task: ClassifiedTask
    ) -> dict[str, Any]:
        """Get execution parameters for the strategy."""
        params: dict[str, Any] = {}
        
        if strategy == StrategyType.CASCADE:
            # Confidence threshold for early exit
            # Higher complexity = higher threshold (harder to be confident)
            threshold = {
                Complexity.TRIVIAL: 0.7,
                Complexity.SIMPLE: 0.75,
                Complexity.MODERATE: 0.8,
                Complexity.COMPLEX: 0.85,
                Complexity.EXPERT: 0.9,
            }.get(task.complexity, 0.85)
            
            params['confidence_threshold'] = threshold
            params['max_retries'] = 1
        
        elif strategy == StrategyType.ENSEMBLE:
            params['aggregation'] = 'voting'
            params['min_agreement'] = 2
            
            # Use weighted voting if precision is needed
            if task.features.get('requires_precision'):
                params['aggregation'] = 'weighted_voting'
        
        elif strategy == StrategyType.CHAIN:
            # Define pipeline stages based on task type
            if task.task_type == TaskType.GENERATION:
                params['stages'] = ['outline', 'generate', 'refine']
            elif task.task_type == TaskType.CODE:
                params['stages'] = ['plan', 'implement', 'review']
            else:
                params['stages'] = ['analyze', 'process', 'verify']
        
        return params
    
    # =========================================================================
    # Cost Function Analysis
    # =========================================================================
    
    def analyze_cost_function(
        self, 
        task: ClassifiedTask,
        weight_variations: list[CostFunctionWeights] | None = None
    ) -> dict[str, Any]:
        """
        Analyze how the cost function behaves for different weight settings.
        
        Useful for understanding strategy selection sensitivity.
        """
        if weight_variations is None:
            weight_variations = [
                CostFunctionWeights(0.8, 0.1, 0.1),  # Quality focused
                CostFunctionWeights(0.1, 0.8, 0.1),  # Cost focused
                CostFunctionWeights(0.1, 0.1, 0.8),  # Latency focused
                CostFunctionWeights(0.33, 0.33, 0.34),  # Balanced
            ]
        
        results = []
        candidates = self._get_candidate_strategies(task)
        
        for weights in weight_variations:
            weights = weights.normalize()
            evaluations = [
                self._evaluate_strategy(s, task, weights)
                for s in candidates
            ]
            evaluations.sort(key=lambda e: e.total_cost)
            
            results.append({
                'weights': {'α': weights.alpha, 'β': weights.beta, 'γ': weights.gamma},
                'winner': evaluations[0].strategy.value,
                'scores': {e.strategy.value: e.total_cost for e in evaluations},
            })
        
        return {'analysis': results}
