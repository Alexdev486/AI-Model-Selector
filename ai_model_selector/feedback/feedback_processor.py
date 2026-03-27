"""Main feedback processor combining all feedback components."""
import logging
from typing import Any

from ..shared.types import FeedbackRecord, EvaluatedResult
from ..shared.protocols import IFeedbackProcessor
from .feedback_collector import FeedbackCollector
from .preference_learner import PreferenceLearner
from .weight_adjuster import WeightAdjuster
from .drift_detector import DriftDetector

logger = logging.getLogger(__name__)


class FeedbackProcessor(IFeedbackProcessor):
    """
    Main feedback processor that combines:
    - Feedback collection
    - Preference learning
    - Weight adjustment
    - Drift detection
    """
    
    def __init__(
        self,
        collector: FeedbackCollector | None = None,
        learner: PreferenceLearner | None = None,
        adjuster: WeightAdjuster | None = None,
        drift_detector: DriftDetector | None = None,
    ):
        self.collector = collector or FeedbackCollector()
        self.learner = learner or PreferenceLearner()
        self.adjuster = adjuster or WeightAdjuster()
        self.drift_detector = drift_detector or DriftDetector()
    
    async def process(self, feedback: FeedbackRecord, result: EvaluatedResult) -> None:
        """
        Process user feedback.
        
        Args:
            feedback: User feedback record
            result: The evaluated result being rated
        """
        logger.debug(f"Processing feedback for request: {feedback.request_id}")
        
        # Collect explicit feedback
        self.collector.collect_explicit(feedback)
        
        # Calculate satisfaction score
        satisfaction = self.collector.calculate_satisfaction_score(feedback.request_id)
        
        # Extract execution details
        exec_result = result.execution_result
        
        # Learn from feedback
        # TODO: Get actual task classification from context
        from ..shared.types import Domain, Complexity
        self.learner.learn_from_feedback(
            strategy=exec_result.strategy_used,
            models=exec_result.models_used,
            satisfaction=satisfaction,
            cost=exec_result.total_cost,
            latency_ms=exec_result.total_latency_ms,
            task_domain=Domain.GENERAL,  # Would come from classified task
            task_complexity=Complexity.MODERATE,  # Would come from classified task
        )
        
        # Adjust weights based on outcome
        self.adjuster.adjust(
            feedback_satisfaction=satisfaction,
            actual_cost=exec_result.total_cost,
            actual_latency_ms=exec_result.total_latency_ms,
            expected_cost=exec_result.metadata.get('expected_cost', exec_result.total_cost),
            expected_latency_ms=exec_result.metadata.get('expected_latency', exec_result.total_latency_ms),
            complexity_matched=True,  # Would check actual match
            domain_matched=True,  # Would check actual match
        )
        
        # Record for drift detection
        drift_alerts = self.drift_detector.record(
            quality=result.quality_score,
            cost=exec_result.total_cost,
            latency_ms=exec_result.total_latency_ms,
        )
        
        if drift_alerts:
            for alert in drift_alerts:
                logger.warning(f"Drift detected: {alert.metric} changed {alert.change_percent:.1f}%")
        
        logger.info(f"Feedback processed: satisfaction={satisfaction:.2f}")
    
    async def collect_implicit(self, request_id: str, signals: dict) -> None:
        """
        Collect implicit feedback signals.
        
        Args:
            request_id: Request to record signals for
            signals: Implicit signal values
        """
        self.collector.collect_implicit(request_id, signals)
    
    def get_status(self) -> dict[str, Any]:
        """Get feedback system status."""
        return {
            'feedback_stats': self.collector.get_statistics(),
            'current_weights': {
                'complexity': self.adjuster.weights.complexity_weight,
                'domain': self.adjuster.weights.domain_weight,
                'cost': self.adjuster.weights.cost_weight,
                'latency': self.adjuster.weights.latency_weight,
            },
            'drift_status': self.drift_detector.get_status(),
            'preferences': self.learner.export_preferences(),
        }
