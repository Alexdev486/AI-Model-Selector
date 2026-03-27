"""Protocol definitions (interfaces) for the system."""
from typing import Protocol, runtime_checkable
from .types import (
    TaskRequest, ClassifiedTask, StrategyPlan, 
    ExecutionResult, EvaluatedResult, FeedbackRecord, ModelResponse
)


@runtime_checkable
class IClassifier(Protocol):
    """Interface for task classifiers."""
    
    async def classify(self, request: TaskRequest) -> ClassifiedTask:
        """Classify a task request."""
        ...


@runtime_checkable
class IStrategySelector(Protocol):
    """Interface for strategy selection."""
    
    async def select(self, task: ClassifiedTask) -> StrategyPlan:
        """Select optimal execution strategy."""
        ...


@runtime_checkable
class IExecutor(Protocol):
    """Interface for strategy executors."""
    
    async def execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """Execute the strategy plan."""
        ...


@runtime_checkable
class IEvaluator(Protocol):
    """Interface for result evaluators."""
    
    async def evaluate(self, result: ExecutionResult, task: ClassifiedTask) -> EvaluatedResult:
        """Evaluate execution result."""
        ...


@runtime_checkable
class IFeedbackProcessor(Protocol):
    """Interface for feedback processing."""
    
    async def process(self, feedback: FeedbackRecord, result: EvaluatedResult) -> None:
        """Process user feedback."""
        ...
    
    async def collect_implicit(self, request_id: str, signals: dict) -> None:
        """Collect implicit feedback signals."""
        ...


@runtime_checkable
class IModelAdapter(Protocol):
    """Interface for LLM model adapters."""
    
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        """Invoke the model with a prompt."""
        ...
    
    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for token usage."""
        ...
    
    @property
    def model_id(self) -> str:
        """Get model identifier."""
        ...
    
    @property
    def context_window(self) -> int:
        """Get maximum context window size."""
        ...


@runtime_checkable
class IModelRegistry(Protocol):
    """Interface for model registry."""
    
    def get_model(self, model_id: str) -> IModelAdapter:
        """Get model adapter by ID."""
        ...
    
    def list_models(self, capabilities: list[str] | None = None) -> list[str]:
        """List available models, optionally filtered by capabilities."""
        ...
    
    def get_model_info(self, model_id: str) -> dict:
        """Get model metadata and statistics."""
        ...


@runtime_checkable  
class ICache(Protocol):
    """Interface for caching layer."""
    
    async def get(self, key: str) -> str | None:
        """Get cached value."""
        ...
    
    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        """Set cached value with optional TTL."""
        ...
    
    async def delete(self, key: str) -> None:
        """Delete cached value."""
        ...
