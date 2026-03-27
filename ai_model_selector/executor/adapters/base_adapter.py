"""Base adapter class for LLM models."""
from abc import ABC, abstractmethod
from ...shared.types import ModelResponse
from ...shared.protocols import IModelAdapter


class BaseModelAdapter(ABC, IModelAdapter):
    """Abstract base class for model adapters."""
    
    def __init__(
        self,
        model_id: str,
        api_key: str = "",
        base_url: str = "",
        timeout: int = 30,
    ):
        self._model_id = model_id
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
    
    @property
    def model_id(self) -> str:
        return self._model_id
    
    @property
    @abstractmethod
    def context_window(self) -> int:
        """Maximum context window size."""
        pass
    
    @abstractmethod
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        """Invoke the model with a prompt."""
        pass
    
    @abstractmethod
    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for token usage."""
        pass
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation."""
        return len(text) // 4
