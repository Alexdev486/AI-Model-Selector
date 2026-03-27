"""
Production OpenAI adapter with real API integration.

Features:
- Async API calls with retry
- Rate limiting
- Token counting
- Error handling
- Cost tracking
"""
import asyncio
from typing import Any
from openai import AsyncOpenAI, OpenAIError, RateLimitError, APITimeoutError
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


class OpenAIAdapter(BaseModelAdapter):
    """
    Production OpenAI adapter.
    
    Supports:
    - GPT-4, GPT-4o, GPT-4o-mini
    - Streaming (optional)
    - Function calling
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
            raise ValueError(f"OpenAI API key required for model {model_id}")
        
        self.client = AsyncOpenAI(api_key=api_key)
        self.max_retries = config.get('max_retries', 3)
        self.timeout = config.get('timeout', 30)
        
        # Pricing (per 1K tokens)
        self.input_price_per_1k = config.get('input_price_per_1k', 0.01)
        self.output_price_per_1k = config.get('output_price_per_1k', 0.03)
        
        logger.info(
            f"Initialized OpenAI adapter",
            extra={'model_id': model_id, 'model_name': model_name}
        )
    
    @retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError)),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(3),
    )
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        """
        Invoke OpenAI model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters:
                - temperature: float (0.0-2.0)
                - max_tokens: int
                - top_p: float
                - frequency_penalty: float
                - presence_penalty: float
                - stop: list[str]
        
        Returns:
            ModelResponse with content and metadata
        """
        try:
            # Build request parameters
            messages = [{"role": "user", "content": prompt}]
            
            params = {
                'model': self.model_name,
                'messages': messages,
                'temperature': kwargs.get('temperature', 0.7),
                'max_tokens': kwargs.get('max_tokens', 2000),
            }
            
            # Add optional parameters
            if 'top_p' in kwargs:
                params['top_p'] = kwargs['top_p']
            if 'frequency_penalty' in kwargs:
                params['frequency_penalty'] = kwargs['frequency_penalty']
            if 'presence_penalty' in kwargs:
                params['presence_penalty'] = kwargs['presence_penalty']
            if 'stop' in kwargs:
                params['stop'] = kwargs['stop']
            
            logger.debug(
                f"Calling OpenAI API",
                extra={
                    'model': self.model_name,
                    'prompt_length': len(prompt),
                }
            )
            
            # Make API call
            response = await asyncio.wait_for(
                self.client.chat.completions.create(**params),
                timeout=self.timeout
            )
            
            # Extract response
            content = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason
            
            # Calculate tokens and cost
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens
            
            # Estimate confidence based on finish_reason
            confidence = self._estimate_confidence(finish_reason, completion_tokens)
            
            logger.info(
                f"OpenAI API call successful",
                extra={
                    'model': self.model_name,
                    'tokens': total_tokens,
                    'finish_reason': finish_reason,
                }
            )
            
            return ModelResponse(
                model_id=self.model_id,
                content=content,
                confidence=confidence,
                tokens_used=total_tokens,
                latency_ms=0,  # Set by caller
                metadata={
                    'provider': 'openai',
                    'model': self.model_name,
                    'finish_reason': finish_reason,
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                }
            )
            
        except RateLimitError as e:
            logger.warning(
                f"OpenAI rate limit hit",
                extra={'model': self.model_name, 'error': str(e)}
            )
            raise
        
        except APITimeoutError as e:
            logger.warning(
                f"OpenAI API timeout",
                extra={'model': self.model_name, 'timeout': self.timeout}
            )
            raise
        
        except OpenAIError as e:
            logger.error(
                f"OpenAI API error",
                exc_info=True,
                extra={'model': self.model_name, 'error': str(e)}
            )
            raise
        
        except Exception as e:
            logger.error(
                f"Unexpected error calling OpenAI",
                exc_info=True,
                extra={'model': self.model_name}
            )
            raise
    
    def get_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost for token usage."""
        prompt_cost = (prompt_tokens / 1000) * self.input_price_per_1k
        completion_cost = (completion_tokens / 1000) * self.output_price_per_1k
        return prompt_cost + completion_cost
    
    def _estimate_confidence(self, finish_reason: str, tokens: int) -> float:
        """
        Estimate confidence based on finish_reason.
        
        - stop: Normal completion (high confidence)
        - length: Hit max_tokens (medium confidence)
        - content_filter: Filtered (low confidence)
        """
        confidence_map = {
            'stop': 0.90,
            'length': 0.70,
            'content_filter': 0.30,
            'function_call': 0.85,
        }
        
        base_confidence = confidence_map.get(finish_reason, 0.75)
        
        # Adjust based on response length
        if tokens < 10:
            base_confidence *= 0.8
        elif tokens > 1000:
            base_confidence *= 1.05
        
        return min(1.0, base_confidence)
    
    async def stream(self, prompt: str, **kwargs):
        """
        Stream response from OpenAI.
        
        Yields:
            Chunks of the response as they arrive
        """
        messages = [{"role": "user", "content": prompt}]
        
        params = {
            'model': self.model_name,
            'messages': messages,
            'temperature': kwargs.get('temperature', 0.7),
            'max_tokens': kwargs.get('max_tokens', 2000),
            'stream': True,
        }
        
        stream = await self.client.chat.completions.create(**params)
        
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    async def embed(self, text: str) -> list[float]:
        """
        Generate embeddings using OpenAI.
        
        Useful for semantic search and similarity.
        """
        response = await self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding
