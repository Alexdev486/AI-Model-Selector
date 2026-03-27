"""ORM models for database storage."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class RequestRecord:
    """Database record for a request."""
    id: str
    prompt: str
    context: Optional[str]
    constraints: list[str]
    created_at: datetime = field(default_factory=datetime.now)
    
    # Classification results
    domain: Optional[str] = None
    complexity: Optional[str] = None
    task_type: Optional[str] = None


@dataclass
class ResultRecord:
    """Database record for a result."""
    id: str
    request_id: str
    response: str
    
    # Execution details
    strategy_used: str
    models_used: list[str]
    
    # Metrics
    quality_score: float
    total_cost: float
    total_latency_ms: int
    total_tokens: int
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class FeedbackDBRecord:
    """Database record for feedback."""
    id: str
    request_id: str
    
    # Explicit feedback
    user_rating: Optional[int] = None
    corrections: Optional[str] = None
    outcome: str = "unknown"
    
    # Implicit signals
    implicit_signals: dict[str, Any] = field(default_factory=dict)
    
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ModelRatingRecord:
    """Database record for model ratings."""
    model_id: str
    elo_rating: float = 1500.0
    games_played: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class PreferenceRecord:
    """Database record for user preferences."""
    key: str
    value: str  # JSON serialized
    updated_at: datetime = field(default_factory=datetime.now)
