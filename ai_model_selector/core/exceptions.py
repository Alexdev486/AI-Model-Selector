"""Custom exceptions for the AI Model Selector."""


class AIModelSelectorError(Exception):
    """Base exception for all system errors."""
    pass


class ClassificationError(AIModelSelectorError):
    """Error during task classification."""
    pass


class StrategySelectionError(AIModelSelectorError):
    """Error during strategy selection."""
    pass


class ExecutionError(AIModelSelectorError):
    """Error during model execution."""
    pass


class ModelNotFoundError(AIModelSelectorError):
    """Requested model not found in registry."""
    def __init__(self, model_id: str):
        self.model_id = model_id
        super().__init__(f"Model not found: {model_id}")


class ModelInvocationError(ExecutionError):
    """Error invoking a specific model."""
    def __init__(self, model_id: str, reason: str):
        self.model_id = model_id
        self.reason = reason
        super().__init__(f"Failed to invoke {model_id}: {reason}")


class BudgetExceededError(AIModelSelectorError):
    """Cost or latency budget exceeded."""
    def __init__(self, budget_type: str, limit: float, actual: float):
        self.budget_type = budget_type
        self.limit = limit
        self.actual = actual
        super().__init__(f"{budget_type} budget exceeded: {actual} > {limit}")


class EvaluationError(AIModelSelectorError):
    """Error during result evaluation."""
    pass


class FeedbackError(AIModelSelectorError):
    """Error processing feedback."""
    pass


class CacheError(AIModelSelectorError):
    """Error with cache operations."""
    pass


class ConfigurationError(AIModelSelectorError):
    """Invalid configuration."""
    pass
