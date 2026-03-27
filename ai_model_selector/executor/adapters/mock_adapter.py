"""Mock adapter for testing."""
import asyncio
import random

from ...shared.types import ModelResponse
from .base_adapter import BaseModelAdapter


class MockModelAdapter(BaseModelAdapter):
    """Mock model adapter for testing without API calls."""
    
    def __init__(
        self,
        model_id: str = "mock",
        latency_ms: int = 100,
        confidence: float = 0.9,
    ):
        super().__init__(model_id)
        self.latency_ms = latency_ms
        self._confidence = confidence
    
    @property
    def context_window(self) -> int:
        return 8192
    
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        """Simulate model invocation."""
        # Simulate latency
        await asyncio.sleep(self.latency_ms / 1000)
        
        # Generate mock response
        response_templates = [
            f"This is a mock response to: {prompt[:50]}...",
            f"Mock model processed your request successfully.",
            f"Here's my analysis: The input contains {len(prompt.split())} words.",
        ]
        
        content = random.choice(response_templates)
        tokens = self._estimate_tokens(prompt) + self._estimate_tokens(content)
        
        # Add some variance to confidence
        confidence = self._confidence + random.uniform(-0.1, 0.1)
        confidence = max(0.5, min(1.0, confidence))
        
        return ModelResponse(
            content=content,
            model_id=self.model_id,
            tokens_used=tokens,
            latency_ms=self.latency_ms,
            confidence=confidence,
        )
    
    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Mock model is free."""
        return 0.0
