"""Core data types for the AI Model Selector system."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
from datetime import datetime


class Domain(Enum):
    """Task domain classification."""
    SOFTWARE = "software"
    HARDWARE = "hardware"
    DATA = "data"
    GENERAL = "general"


class Complexity(Enum):
    """Task complexity levels."""
    TRIVIAL = "trivial"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    EXPERT = "expert"


class TaskType(Enum):
    """Types of tasks."""
    GENERATION = "generation"
    ANALYSIS = "analysis"
    TRANSFORMATION = "transformation"
    QA = "qa"
    REASONING = "reasoning"
    CODE = "code"


class StrategyType(Enum):
    """Execution strategy types."""
    DIRECT = "direct"
    CASCADE = "cascade"
    ENSEMBLE = "ensemble"
    CHAIN = "chain"


class Constraint(Enum):
    """Task constraints."""
    LATENCY_SENSITIVE = "latency_sensitive"
    COST_SENSITIVE = "cost_sensitive"
    ACCURACY_CRITICAL = "accuracy_critical"


@dataclass
class TaskRequest:
    """Input request from user."""
    prompt: str
    context: Optional[str] = None
    constraints: list[Constraint] = field(default_factory=list)
    max_cost: Optional[float] = None
    max_latency_ms: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ClassifiedTask:
    """Task after classification."""
    original_request: TaskRequest
    domain: Domain
    complexity: Complexity
    task_type: TaskType
    features: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0


@dataclass
class StrategyPlan:
    """Execution strategy plan."""
    strategy_type: StrategyType
    models: list[str]
    parameters: dict[str, Any] = field(default_factory=dict)
    estimated_cost: float = 0.0
    estimated_latency_ms: int = 0
    fallback_strategy: Optional["StrategyPlan"] = None


@dataclass
class ModelResponse:
    """Response from a single model."""
    content: str
    model_id: str
    tokens_used: int = 0
    latency_ms: int = 0
    confidence: float = 1.0
    raw_response: Optional[dict] = None


@dataclass
class ExecutionResult:
    """Result after execution."""
    response: str
    models_used: list[str]
    strategy_used: StrategyType
    total_tokens: int = 0
    total_latency_ms: int = 0
    total_cost: float = 0.0
    intermediate_results: list[ModelResponse] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluatedResult:
    """Result after evaluation."""
    execution_result: ExecutionResult
    quality_score: float
    elo_deltas: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    ranking: int = 0


@dataclass
class FeedbackRecord:
    """User feedback record."""
    request_id: str
    user_rating: Optional[int] = None  # 1-5
    corrections: Optional[str] = None
    outcome: str = "unknown"  # success, failure, partial
    implicit_signals: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ModelRecommendation:
    """
    Recommendation of the optimal model for a task.
    
    This is the key output that tells the user which model is best for their task.
    """
    recommended_model: str
    model_name: str
    provider: str
    reason: str
    confidence: float
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    estimated_cost: float = 0.0
    estimated_latency_ms: int = 0
    strengths: list[str] = field(default_factory=list)
    
    def __str__(self) -> str:
        return (
            f"🎯 Modelo Óptimo: {self.model_name} ({self.provider})\n"
            f"   Razón: {self.reason}\n"
            f"   Confianza: {self.confidence:.0%}\n"
            f"   Costo estimado: ${self.estimated_cost:.6f}\n"
            f"   Latencia estimada: {self.estimated_latency_ms}ms"
        )


@dataclass
class SelectionResult:
    """
    Complete result of the model selection process.
    
    Contains the classification, recommendation, strategy plan, and execution result.
    """
    # Input
    original_request: TaskRequest
    
    # Classification
    classified_task: ClassifiedTask
    
    # Recommendation (the key output)
    recommendation: ModelRecommendation
    
    # Strategy
    strategy_plan: StrategyPlan
    
    # Execution (if executed)
    execution_result: Optional[ExecutionResult] = None
    
    # Quality (if evaluated)
    quality_score: float = 0.0
    
    # Metadata
    processing_time_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> str:
        """Generate a human-readable summary of the selection."""
        lines = [
            "=" * 70,
            "📊 RESULTADO DE SELECCIÓN DE MODELO",
            "=" * 70,
            "",
            f"📝 Tarea: {self.original_request.prompt[:100]}{'...' if len(self.original_request.prompt) > 100 else ''}",
            "",
            "📋 Clasificación:",
            f"   • Dominio: {self.classified_task.domain.value.upper()}",
            f"   • Complejidad: {self.classified_task.complexity.value.upper()}",
            f"   • Tipo: {self.classified_task.task_type.value.upper()}",
            f"   • Confianza: {self.classified_task.confidence:.0%}",
            "",
            str(self.recommendation),
            "",
            f"🎲 Estrategia: {self.strategy_plan.strategy_type.value.upper()}",
            f"   Modelos en plan: {', '.join(self.strategy_plan.models)}",
        ]
        
        if self.execution_result:
            lines.extend([
                "",
                "✅ Ejecución:",
                f"   • Tokens usados: {self.execution_result.total_tokens}",
                f"   • Latencia real: {self.execution_result.total_latency_ms}ms",
                f"   • Costo real: ${self.execution_result.total_cost:.6f}",
                f"   • Calidad: {self.quality_score:.2f}/1.0",
            ])
        
        lines.extend([
            "",
            "=" * 70,
        ])
        
        return "\n".join(lines)
