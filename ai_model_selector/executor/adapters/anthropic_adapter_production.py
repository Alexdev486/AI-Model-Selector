"""
Production Anthropic adapter with real API integration.

Features:
- Async API calls with retry
- Rate limiting
- Token estimation
- Streaming support
- Cost tracking
"""
import asyncio
from typing import Any
from anthropic import AsyncAnthropic, AnthropicError, RateLimitError, APITimeoutError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from ...shared.types import ModelResponse
from ...core.structured_logging import get_logger
from .base_adapter import BaseModelAdapter

logger = get_logger(__name__)


class AnthropicAdapter(BaseModelAdapter):
    """
    Production Anthropic Claude adapter.
    
    Supports:
    - Claude 3 Opus, Sonnet, Haiku
    - Streaming
    - Vision (for multimodal models)
    """
    
    def __init__(
        self,
        model_id: str,
        model_name: str,
        api_key: str | None = None,
        **config
    ):
        super().__init__(model_id, model_name, **config)
        
        if not api_key:
            raise ValueError(f"Anthropic API key required for model {model_id}")
        
        self.client = AsyncAnthropic(api_key=api_key)
        self.max_retries = config.get('max_retries', 3)
        self.timeout = config.get('timeout', 60)
        
        # Pricing (per 1K tokens)
        self.input_price_per_1k = config.get('input_price_per_1k', 0.008)
        self.output_price_per_1k = config.get('output_price_per_1k', 0.024)
        
        logger.info(
            f"Initialized Anthropic adapter",
            extra={'model_id': model_id, 'model_name': model_name}
        )
    
    @retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(3),
    )
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        """
        Invoke Anthropic Claude model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters:
                - temperature: float (0.0-1.0)
                - max_tokens: int
                - top_p: float
                - top_k: int
                - stop_sequences: list[str]
        
        Returns:
            ModelResponse with content and metadata
        """
        try:
            # Build request parameters
            params = {
                'model': self.model_name,
                'max_tokens': kwargs.get('max_tokens', 4096),
                'messages': [
                    {"role": "user", "content": prompt}
                ],
                'temperature': kwargs.get('temperature', 1.0),
            }
            
            # Add optional parameters
            if 'top_p' in kwargs:
                params['top_p'] = kwargs['top_p']
            if 'top_k' in kwargs:
                params['top_k'] = kwargs['top_k']
            if 'stop_sequences' in kwargs:
                params['stop_sequences'] = kwargs['stop_sequences']
            
            logger.debug(
                f"Calling Anthropic API",
                extra={
                    'model': self.model_name,
                    'prompt_length': len(prompt),
                }
            )
            
            # Make API call
            response = await asyncio.wait_for(
                self.client.messages.create(**params),
                timeout=self.timeout
            )
            
            # Extract response
            content = ""
            for block in response.content:
                if block.type == "text":
                    content += block.text
            
            stop_reason = response.stop_reason
            
            # Get token counts
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            total_tokens = input_tokens + output_tokens
            
            # Estimate confidence
            confidence = self._estimate_confidence(stop_reason, output_tokens)
            
            logger.info(
                f"Anthropic API call successful",
                extra={
                    'model': self.model_name,
                    'tokens': total_tokens,
                    'stop_reason': stop_reason,
                }
            )
            
            return ModelResponse(
                model_id=self.model_id,
                content=content,
                confidence=confidence,
                tokens_used=total_tokens,
                latency_ms=0,  # Set by caller
                metadata={
                    'provider': 'anthropic',
                    'model': self.model_name,
                    'stop_reason': stop_reason,
                    'input_tokens': input_tokens,
                    'output_tokens': output_tokens,
                }
            )
            
        except RateLimitError as e:
            logger.warning(
                f"Anthropic rate limit hit",
                extra={'model': self.model_name, 'error': str(e)}
            )
            raise
        
        except APITimeoutError as e:
            logger.warning(
                f"Anthropic API timeout",
                extra={'model': self.model_name, 'timeout': self.timeout}
            )
            raise
        
        except AnthropicError as e:
            logger.error(
                f"Anthropic API error",
                exc_info=True,
                extra={'model': self.model_name, 'error': str(e)}
            )
            raise
        
        except Exception as e:
            logger.error(
                f"Unexpected error calling Anthropic",
                exc_info=True,
                extra={'model': self.model_name}
            )
            raise
    
    def get_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost for token usage."""
        input_cost = (prompt_tokens / 1000) * self.input_price_per_1k
        output_cost = (completion_tokens / 1000) * self.output_price_per_1k
        return input_cost + output_cost
    
    def _estimate_confidence(self, stop_reason: str, tokens: int) -> float:
        """
        Estimate confidence based on stop_reason.
        
        - end_turn: Normal completion (high confidence)
        - max_tokens: Hit limit (medium confidence)
        - stop_sequence: Hit stop sequence (high confidence)
        """
        confidence_map = {
            'end_turn': 0.90,
            'max_tokens': 0.70,
            'stop_sequence': 0.85,
        }
        
        base_confidence = confidence_map.get(stop_reason, 0.75)
        
        # Adjust based on response length
        if tokens < 10:
            base_confidence *= 0.8
        elif tokens > 2000:
            base_confidence *= 1.05
        
        return min(1.0, base_confidence)
    
    async def stream(self, prompt: str, **kwargs):
        """
        Stream response from Anthropic.
        
        Yields:
            Chunks of the response as they arrive
        """
        params = {
            'model': self.model_name,
            'max_tokens': kwargs.get('max_tokens', 4096),
            'messages': [
                {"role": "user", "content": prompt}
            ],
            'stream': True,
        }
        
        async with self.client.messages.stream(**params) as stream:
            async for text in stream.text_stream:
                yield text
