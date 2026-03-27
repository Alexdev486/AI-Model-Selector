"""
Learning Module - Adaptive Weight Optimization via Feedback.

Implements the feedback loop that adjusts the cost function weights (α, β, γ)
based on user satisfaction and system performance.

J = α·error + β·cost + γ·latency

Learning signals:
- Explicit feedback (user ratings)
- Implicit feedback (regenerations, time-on-response)
- Performance metrics (quality scores, cost efficiency)
"""
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable

from ..shared.types import (
    Domain, Complexity, TaskType, StrategyType,
    FeedbackRecord, EvaluatedResult
)

logger = logging.getLogger(__name__)


class LearningSignal(Enum):
    """Types of learning signals."""
    EXPLICIT_POSITIVE = "explicit_positive"    # User gave positive feedback
    EXPLICIT_NEGATIVE = "explicit_negative"    # User gave negative feedback
    IMPLICIT_ACCEPT = "implicit_accept"        # User accepted response
    IMPLICIT_REGENERATE = "implicit_regenerate"  # User regenerated
    QUALITY_HIGH = "quality_high"              # Quality score > threshold
    QUALITY_LOW = "quality_low"                # Quality score < threshold
    COST_OVERRUN = "cost_overrun"              # Cost exceeded budget
    LATENCY_OVERRUN = "latency_overrun"        # Latency exceeded target


@dataclass
class WeightState:
    """Current state of cost function weights."""
    alpha: float = 0.50   # Error weight (quality)
    beta: float = 0.30    # Cost weight
    gamma: float = 0.20   # Latency weight
    
    def __post_init__(self):
        self._normalize()
    
    def _normalize(self):
        """Ensure weights sum to 1."""
        total = self.alpha + self.beta + self.gamma
        if total > 0:
            self.alpha /= total
            self.beta /= total
            self.gamma /= total
    
    def to_dict(self) -> dict[str, float]:
        return {'alpha': self.alpha, 'beta': self.beta, 'gamma': self.gamma}
    
    @classmethod
    def from_dict(cls, d: dict) -> "WeightState":
        return cls(d.get('alpha', 0.5), d.get('beta', 0.3), d.get('gamma', 0.2))


@dataclass
class LearningEvent:
    """A single learning event."""
    timestamp: datetime
    signal: LearningSignal
    context: dict[str, Any]
    weight_delta: dict[str, float]
    satisfaction: float


@dataclass
class ContextProfile:
    """Profile for a specific task context (domain + complexity)."""
    domain: Domain
    complexity: Complexity
    weights: WeightState = field(default_factory=WeightState)
    sample_count: int = 0
    avg_satisfaction: float = 0.5
    
    @property
    def key(self) -> str:
        return f"{self.domain.value}:{self.complexity.value}"


class AdaptiveLearner:
    """
    Adaptive learning system for cost function weight optimization.
    
    Features:
    - Per-context weight adaptation (different weights for different task types)
    - Exponential moving average for stability
    - Bounded updates to prevent oscillation
    - Satisfaction tracking for convergence detection
    """
    
    # Learning hyperparameters
    BASE_LEARNING_RATE = 0.05
    MIN_WEIGHT = 0.10          # Minimum weight value
    MAX_WEIGHT = 0.70          # Maximum weight value
    EMA_ALPHA = 0.3            # Exponential moving average factor
    SATISFACTION_THRESHOLD = 0.7  # Target satisfaction level
    
    def __init__(self, initial_weights: WeightState | None = None):
        self.global_weights = initial_weights or WeightState()
        self.context_profiles: dict[str, ContextProfile] = {}
        self.learning_history: list[LearningEvent] = []
        self._iteration = 0
    
    def get_weights_for_context(
        self, 
        domain: Domain, 
        complexity: Complexity
    ) -> WeightState:
        """
        Get optimized weights for a specific context.
        
        Uses context-specific weights if available, falls back to global.
        """
        key = f"{domain.value}:{complexity.value}"
        
        if key in self.context_profiles:
            profile = self.context_profiles[key]
            # Blend context weights with global (more samples = more trust)
            trust = min(1.0, profile.sample_count / 20)
            return self._blend_weights(profile.weights, self.global_weights, trust)
        
        return self.global_weights
    
    def learn_from_feedback(
        self,
        feedback: FeedbackRecord,
        result: EvaluatedResult,
        domain: Domain,
        complexity: Complexity,
    ) -> dict[str, float]:
        """
        Learn from user feedback and update weights.
        
        Args:
            feedback: User feedback record
            result: The evaluated result
            domain: Task domain
            complexity: Task complexity
            
        Returns:
            Weight deltas applied
        """
        self._iteration += 1
        
        # Calculate satisfaction signal
        satisfaction = self._calculate_satisfaction(feedback, result)
        
        # Determine learning signals
        signals = self._extract_signals(feedback, result, satisfaction)
        
        # Calculate weight updates
        deltas = self._calculate_weight_updates(
            signals, satisfaction, result, domain, complexity
        )
        
        # Apply updates
        self._apply_updates(deltas, domain, complexity)
        
        # Record event
        event = LearningEvent(
            timestamp=datetime.now(),
            signal=signals[0] if signals else LearningSignal.IMPLICIT_ACCEPT,
            context={'domain': domain.value, 'complexity': complexity.value},
            weight_delta=deltas,
            satisfaction=satisfaction,
        )
        self.learning_history.append(event)
        
        logger.debug(
            f"Learning update: satisfaction={satisfaction:.2f}, "
            f"deltas={deltas}, iteration={self._iteration}"
        )
        
        return deltas
    
    def _calculate_satisfaction(
        self, 
        feedback: FeedbackRecord, 
        result: EvaluatedResult
    ) -> float:
        """Calculate overall satisfaction score [0-1]."""
        # Combine explicit and implicit signals
        explicit_weight = 0.7
        implicit_weight = 0.3
        
        # Explicit satisfaction from rating
        explicit = 0.5  # Default neutral
        if feedback.user_rating is not None:
            explicit = feedback.user_rating / 5.0
        
        # Implicit satisfaction from quality and metrics
        quality = result.quality_score
        implicit = quality
        
        # Adjust for cost/latency if user complained
        if feedback.corrections:
            corrections_lower = feedback.corrections.lower()
            if 'slow' in corrections_lower or 'latency' in corrections_lower:
                implicit -= 0.2
            if 'expensive' in corrections_lower or 'cost' in corrections_lower:
                implicit -= 0.2
        
        return (explicit * explicit_weight + implicit * implicit_weight)
    
    def _extract_signals(
        self,
        feedback: FeedbackRecord,
        result: EvaluatedResult,
        satisfaction: float,
    ) -> list[LearningSignal]:
        """Extract learning signals from feedback."""
        signals = []
        
        # Explicit feedback signals
        if feedback.user_rating is not None:
            if feedback.user_rating >= 4:
                signals.append(LearningSignal.EXPLICIT_POSITIVE)
            elif feedback.user_rating <= 2:
                signals.append(LearningSignal.EXPLICIT_NEGATIVE)
        
        # Quality signals
        if result.quality_score >= 0.8:
            signals.append(LearningSignal.QUALITY_HIGH)
        elif result.quality_score < 0.5:
            signals.append(LearningSignal.QUALITY_LOW)
        
        # Resource signals
        exec_result = result.execution_result
        if exec_result.total_cost > 0.01:  # High cost threshold
            signals.append(LearningSignal.COST_OVERRUN)
        if exec_result.total_latency_ms > 5000:  # High latency threshold
            signals.append(LearningSignal.LATENCY_OVERRUN)
        
        return signals if signals else [LearningSignal.IMPLICIT_ACCEPT]
    
    def _calculate_weight_updates(
        self,
        signals: list[LearningSignal],
        satisfaction: float,
        result: EvaluatedResult,
        domain: Domain,
        complexity: Complexity,
    ) -> dict[str, float]:
        """Calculate weight updates based on signals."""
        deltas = {'alpha': 0.0, 'beta': 0.0, 'gamma': 0.0}
        
        # Adaptive learning rate (decreases over time for stability)
        lr = self.BASE_LEARNING_RATE / (1 + self._iteration * 0.01)
        
        # Satisfaction error from target
        sat_error = satisfaction - self.SATISFACTION_THRESHOLD
        
        for signal in signals:
            if signal == LearningSignal.EXPLICIT_NEGATIVE:
                # User unhappy - increase quality weight
                deltas['alpha'] += lr * 1.5
            
            elif signal == LearningSignal.EXPLICIT_POSITIVE:
                # User happy - small reinforcement of current weights
                deltas['alpha'] += lr * 0.2 * sat_error
            
            elif signal == LearningSignal.QUALITY_LOW:
                # Low quality - increase quality weight
                deltas['alpha'] += lr * 1.0
            
            elif signal == LearningSignal.COST_OVERRUN:
                # Cost too high - increase cost weight for future
                deltas['beta'] += lr * 0.5
            
            elif signal == LearningSignal.LATENCY_OVERRUN:
                # Latency too high - increase latency weight for future
                deltas['gamma'] += lr * 0.5
        
        # Global adjustment based on satisfaction gradient
        if satisfaction < self.SATISFACTION_THRESHOLD:
            # Below target - prioritize quality
            deltas['alpha'] += lr * 0.3
        elif satisfaction > self.SATISFACTION_THRESHOLD + 0.2:
            # Well above target - can afford to optimize cost/latency
            deltas['beta'] += lr * 0.1
            deltas['gamma'] += lr * 0.1
        
        return deltas
    
    def _apply_updates(
        self,
        deltas: dict[str, float],
        domain: Domain,
        complexity: Complexity,
    ) -> None:
        """Apply weight updates to global and context-specific weights."""
        # Update global weights
        self._update_weights(self.global_weights, deltas, weight=0.3)
        
        # Update context-specific weights
        key = f"{domain.value}:{complexity.value}"
        if key not in self.context_profiles:
            self.context_profiles[key] = ContextProfile(
                domain=domain,
                complexity=complexity,
            )
        
        profile = self.context_profiles[key]
        self._update_weights(profile.weights, deltas, weight=1.0)
        profile.sample_count += 1
    
    def _update_weights(
        self, 
        weights: WeightState, 
        deltas: dict[str, float],
        weight: float = 1.0
    ) -> None:
        """Apply deltas to weights with EMA smoothing and bounds."""
        # Apply updates with exponential moving average
        weights.alpha = self._bounded_update(
            weights.alpha, deltas['alpha'] * weight
        )
        weights.beta = self._bounded_update(
            weights.beta, deltas['beta'] * weight
        )
        weights.gamma = self._bounded_update(
            weights.gamma, deltas['gamma'] * weight
        )
        
        # Re-normalize
        weights._normalize()
    
    def _bounded_update(self, current: float, delta: float) -> float:
        """Apply bounded update with EMA smoothing."""
        # EMA smoothing
        new_value = (1 - self.EMA_ALPHA) * current + self.EMA_ALPHA * (current + delta)
        # Bound to valid range
        return max(self.MIN_WEIGHT, min(self.MAX_WEIGHT, new_value))
    
    def _blend_weights(
        self, 
        context: WeightState, 
        global_: WeightState,
        trust: float
    ) -> WeightState:
        """Blend context and global weights based on trust level."""
        return WeightState(
            alpha=trust * context.alpha + (1 - trust) * global_.alpha,
            beta=trust * context.beta + (1 - trust) * global_.beta,
            gamma=trust * context.gamma + (1 - trust) * global_.gamma,
        )
    
    def get_learning_summary(self) -> dict[str, Any]:
        """Get summary of learning progress."""
        if not self.learning_history:
            return {
                'iterations': 0,
                'global_weights': self.global_weights.to_dict(),
                'context_profiles': {},
            }
        
        recent = self.learning_history[-10:]
        avg_satisfaction = sum(e.satisfaction for e in recent) / len(recent)
        
        return {
            'iterations': self._iteration,
            'global_weights': self.global_weights.to_dict(),
            'recent_satisfaction': avg_satisfaction,
            'context_profiles': {
                k: {
                    'weights': v.weights.to_dict(),
                    'samples': v.sample_count,
                }
                for k, v in self.context_profiles.items()
            },
            'convergence': self._check_convergence(),
        }
    
    def _check_convergence(self) -> dict[str, Any]:
        """Check if learning has converged."""
        if len(self.learning_history) < 10:
            return {'converged': False, 'reason': 'insufficient_data'}
        
        recent = self.learning_history[-10:]
        older = self.learning_history[-20:-10] if len(self.learning_history) >= 20 else []
        
        # Check satisfaction stability
        recent_sat = sum(e.satisfaction for e in recent) / len(recent)
        
        if older:
            older_sat = sum(e.satisfaction for e in older) / len(older)
            sat_change = abs(recent_sat - older_sat)
            
            if sat_change < 0.05 and recent_sat >= self.SATISFACTION_THRESHOLD:
                return {
                    'converged': True,
                    'reason': 'stable_high_satisfaction',
                    'satisfaction': recent_sat,
                }
        
        return {
            'converged': False,
            'reason': 'still_learning',
            'current_satisfaction': recent_sat,
        }
    
    def export_state(self) -> dict[str, Any]:
        """Export learner state for persistence."""
        return {
            'global_weights': self.global_weights.to_dict(),
            'context_profiles': {
                k: {
                    'domain': v.domain.value,
                    'complexity': v.complexity.value,
                    'weights': v.weights.to_dict(),
                    'sample_count': v.sample_count,
                    'avg_satisfaction': v.avg_satisfaction,
                }
                for k, v in self.context_profiles.items()
            },
            'iteration': self._iteration,
        }
    
    def import_state(self, state: dict[str, Any]) -> None:
        """Import learner state from persistence."""
        self.global_weights = WeightState.from_dict(state.get('global_weights', {}))
        self._iteration = state.get('iteration', 0)
        
        for key, profile_data in state.get('context_profiles', {}).items():
            self.context_profiles[key] = ContextProfile(
                domain=Domain(profile_data['domain']),
                complexity=Complexity(profile_data['complexity']),
                weights=WeightState.from_dict(profile_data['weights']),
                sample_count=profile_data['sample_count'],
                avg_satisfaction=profile_data['avg_satisfaction'],
            )


class FeedbackLoop:
    """
    Complete feedback loop integrating learning with strategy selection.
    
    Connects:
    - User feedback
    - Quality evaluation
    - Weight optimization
    - Strategy adjustment
    """
    
    def __init__(
        self,
        learner: AdaptiveLearner | None = None,
        strategy_selector = None,  # Will be injected
    ):
        self.learner = learner or AdaptiveLearner()
        self.strategy_selector = strategy_selector
        self._feedback_count = 0
        self._total_satisfaction = 0.0
    
    def process_feedback(
        self,
        feedback: FeedbackRecord,
        result: EvaluatedResult,
        domain: Domain,
        complexity: Complexity,
    ) -> dict[str, Any]:
        """
        Process feedback and update system.
        
        Returns summary of updates made.
        """
        self._feedback_count += 1
        
        # Learn from feedback
        deltas = self.learner.learn_from_feedback(
            feedback, result, domain, complexity
        )
        
        # Get updated weights
        new_weights = self.learner.get_weights_for_context(domain, complexity)
        
        # Update strategy selector if available
        if self.strategy_selector is not None:
            self._update_strategy_selector(new_weights)
        
        # Track satisfaction
        satisfaction = feedback.user_rating / 5.0 if feedback.user_rating else 0.5
        self._total_satisfaction += satisfaction
        
        return {
            'weight_deltas': deltas,
            'new_weights': new_weights.to_dict(),
            'feedback_count': self._feedback_count,
            'avg_satisfaction': self._total_satisfaction / self._feedback_count,
            'learning_summary': self.learner.get_learning_summary(),
        }
    
    def _update_strategy_selector(self, weights: WeightState) -> None:
        """Update strategy selector with new weights."""
        if hasattr(self.strategy_selector, 'update_default_weights'):
            self.strategy_selector.update_default_weights(
                alpha=weights.alpha,
                beta=weights.beta,
                gamma=weights.gamma,
            )
    
    def get_status(self) -> dict[str, Any]:
        """Get feedback loop status."""
        return {
            'feedback_count': self._feedback_count,
            'avg_satisfaction': (
                self._total_satisfaction / self._feedback_count 
                if self._feedback_count > 0 else 0
            ),
            'learning_summary': self.learner.get_learning_summary(),
        }
