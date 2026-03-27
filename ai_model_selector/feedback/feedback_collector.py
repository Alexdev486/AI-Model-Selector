"""Feedback collection from users."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from ..shared.types import FeedbackRecord


@dataclass
class ImplicitFeedback:
    """Implicit feedback signals."""
    request_id: str
    time_on_response_ms: Optional[int] = None
    copied_response: bool = False
    regenerated: bool = False
    edited_response: bool = False
    follow_up_query: bool = False
    timestamp: datetime = field(default_factory=datetime.now)


class FeedbackCollector:
    """
    Collects explicit and implicit feedback.
    """
    
    def __init__(self):
        self.explicit_feedback: list[FeedbackRecord] = []
        self.implicit_feedback: list[ImplicitFeedback] = []
        self._feedback_by_request: dict[str, dict[str, Any]] = {}
    
    def collect_explicit(self, feedback: FeedbackRecord) -> None:
        """
        Collect explicit user feedback.
        
        Args:
            feedback: User-provided feedback record
        """
        self.explicit_feedback.append(feedback)
        
        # Index by request ID
        if feedback.request_id not in self._feedback_by_request:
            self._feedback_by_request[feedback.request_id] = {}
        
        self._feedback_by_request[feedback.request_id]['explicit'] = {
            'rating': feedback.user_rating,
            'corrections': feedback.corrections,
            'outcome': feedback.outcome,
            'timestamp': feedback.timestamp,
        }
    
    def collect_implicit(self, request_id: str, signals: dict[str, Any]) -> None:
        """
        Collect implicit feedback signals.
        
        Args:
            request_id: Request being tracked
            signals: Dict of implicit signal values
        """
        implicit = ImplicitFeedback(
            request_id=request_id,
            time_on_response_ms=signals.get('time_on_response_ms'),
            copied_response=signals.get('copied_response', False),
            regenerated=signals.get('regenerated', False),
            edited_response=signals.get('edited_response', False),
            follow_up_query=signals.get('follow_up_query', False),
        )
        
        self.implicit_feedback.append(implicit)
        
        # Index by request ID
        if request_id not in self._feedback_by_request:
            self._feedback_by_request[request_id] = {}
        
        self._feedback_by_request[request_id]['implicit'] = {
            'time_on_response_ms': implicit.time_on_response_ms,
            'copied': implicit.copied_response,
            'regenerated': implicit.regenerated,
            'edited': implicit.edited_response,
            'follow_up': implicit.follow_up_query,
        }
    
    def get_feedback(self, request_id: str) -> dict[str, Any]:
        """Get all feedback for a request."""
        return self._feedback_by_request.get(request_id, {})
    
    def calculate_satisfaction_score(self, request_id: str) -> float:
        """
        Calculate satisfaction score from feedback signals.
        
        Returns:
            Score from 0 (negative) to 1 (positive)
        """
        feedback = self.get_feedback(request_id)
        if not feedback:
            return 0.5  # Neutral if no feedback
        
        score = 0.5  # Start neutral
        
        # Explicit feedback (most weight)
        if 'explicit' in feedback:
            explicit = feedback['explicit']
            if explicit.get('rating'):
                # Convert 1-5 to 0-1
                score = (explicit['rating'] - 1) / 4
            if explicit.get('outcome') == 'success':
                score = min(1.0, score + 0.1)
            elif explicit.get('outcome') == 'failure':
                score = max(0.0, score - 0.2)
        
        # Implicit feedback (secondary)
        if 'implicit' in feedback:
            implicit = feedback['implicit']
            
            # Positive signals
            if implicit.get('copied'):
                score = min(1.0, score + 0.1)
            
            # Negative signals
            if implicit.get('regenerated'):
                score = max(0.0, score - 0.15)
            if implicit.get('edited'):
                score = max(0.0, score - 0.1)
        
        return score
    
    def get_statistics(self) -> dict[str, Any]:
        """Get feedback statistics."""
        total_explicit = len(self.explicit_feedback)
        total_implicit = len(self.implicit_feedback)
        
        ratings = [f.user_rating for f in self.explicit_feedback if f.user_rating]
        avg_rating = sum(ratings) / len(ratings) if ratings else 0
        
        regenerated_count = sum(1 for f in self.implicit_feedback if f.regenerated)
        copied_count = sum(1 for f in self.implicit_feedback if f.copied_response)
        
        return {
            'total_explicit': total_explicit,
            'total_implicit': total_implicit,
            'avg_rating': avg_rating,
            'regeneration_rate': regenerated_count / total_implicit if total_implicit else 0,
            'copy_rate': copied_count / total_implicit if total_implicit else 0,
        }
