"""Pydantic schemas for API requests and responses."""
from pydantic import BaseModel, Field
from typing import Any, Optional
from datetime import datetime


# Request schemas
class TaskRequestSchema(BaseModel):
    """Schema for task request."""
    prompt: str = Field(..., min_length=1, description="The task prompt")
    context: Optional[str] = Field(None, description="Additional context")
    constraints: list[str] = Field(default_factory=list, description="Constraints (cost_sensitive, latency_sensitive, accuracy_critical)")
    max_cost: Optional[float] = Field(None, ge=0, description="Maximum allowed cost")
    max_latency_ms: Optional[int] = Field(None, ge=0, description="Maximum allowed latency in ms")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class FeedbackRequestSchema(BaseModel):
    """Schema for feedback submission."""
    request_id: str = Field(..., description="ID of the request being rated")
    rating: Optional[int] = Field(None, ge=1, le=5, description="User rating 1-5")
    corrections: Optional[str] = Field(None, description="User corrections to response")
    outcome: str = Field("unknown", description="Outcome: success, failure, partial, unknown")


class ImplicitFeedbackSchema(BaseModel):
    """Schema for implicit feedback signals."""
    request_id: str
    time_on_response_ms: Optional[int] = None
    copied_response: bool = False
    regenerated: bool = False
    edited_response: bool = False


# Response schemas
class QualityMetricsSchema(BaseModel):
    """Schema for quality metrics."""
    coherence: float
    relevance: float
    completeness: float
    accuracy: float
    overall: float


class ExecutionDetailsSchema(BaseModel):
    """Schema for execution details."""
    strategy_used: str
    models_used: list[str]
    total_tokens: int
    total_latency_ms: int
    total_cost: float


class TaskResponseSchema(BaseModel):
    """Schema for task response."""
    request_id: str
    response: str
    execution: ExecutionDetailsSchema
    quality: QualityMetricsSchema
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelInfoSchema(BaseModel):
    """Schema for model information."""
    id: str
    name: str
    provider: str
    capabilities: list[str]
    cost_per_1k_input: float
    cost_per_1k_output: float
    avg_latency_ms: int
    context_window: int
    elo_rating: float
    enabled: bool


class LeaderboardEntrySchema(BaseModel):
    """Schema for leaderboard entry."""
    rank: int
    model_id: str
    rating: float
    games: int
    win_rate: str


class StatisticsSchema(BaseModel):
    """Schema for system statistics."""
    total_requests: int
    avg_latency_ms: float
    avg_cost: float
    avg_quality: float


class HealthSchema(BaseModel):
    """Schema for health check response."""
    status: str
    classifier: str
    strategy_selector: str
    executor: str
    evaluator: str
    feedback_enabled: bool


class ErrorSchema(BaseModel):
    """Schema for error responses."""
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
