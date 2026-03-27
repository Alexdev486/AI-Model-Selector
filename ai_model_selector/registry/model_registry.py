"""Model registry for managing available models."""
from typing import Any
import logging

from ..shared.protocols import IModelRegistry, IModelAdapter
from ..executor.adapters.mock_adapter import MockModelAdapter
from ..executor.adapters.openai_adapter import OpenAIAdapter
from ..executor.adapters.anthropic_adapter import AnthropicAdapter
from .model_entry import ModelEntry

logger = logging.getLogger(__name__)


class ModelRegistry(IModelRegistry):
    """
    Central registry of available models.
    
    Manages model entries and creates adapters on demand.
    """
    
    def __init__(self):
        self._entries: dict[str, ModelEntry] = {}
        self._adapters: dict[str, IModelAdapter] = {}
        self._api_keys: dict[str, str] = {}
        
        # Register default models
        self._register_defaults()
    
    def _register_defaults(self) -> None:
        """Register default model entries."""
        defaults = [
            ModelEntry(
                id='mock',
                name='Mock Model',
                provider='mock',
                capabilities=['general'],
                cost_per_1k_input_tokens=0.0,
                cost_per_1k_output_tokens=0.0,
                avg_latency_ms=50,
                context_window=8192,
            ),
            ModelEntry(
                id='gpt-4o-mini',
                name='GPT-4o Mini',
                provider='openai',
                capabilities=['code', 'reasoning', 'creative', 'multilingual'],
                cost_per_1k_input_tokens=0.00015,
                cost_per_1k_output_tokens=0.0006,
                avg_latency_ms=400,
                context_window=128000,
                specializations={'software': 0.8, 'general': 0.85},
            ),
            ModelEntry(
                id='gpt-4o',
                name='GPT-4o',
                provider='openai',
                capabilities=['code', 'reasoning', 'creative', 'multilingual', 'vision'],
                cost_per_1k_input_tokens=0.005,
                cost_per_1k_output_tokens=0.015,
                avg_latency_ms=800,
                context_window=128000,
                specializations={'software': 0.9, 'general': 0.9, 'data': 0.85},
            ),
            ModelEntry(
                id='claude-3-haiku',
                name='Claude 3 Haiku',
                provider='anthropic',
                capabilities=['code', 'reasoning', 'creative'],
                cost_per_1k_input_tokens=0.00025,
                cost_per_1k_output_tokens=0.00125,
                avg_latency_ms=300,
                context_window=200000,
                specializations={'general': 0.8, 'software': 0.75},
            ),
            ModelEntry(
                id='claude-3-5-sonnet',
                name='Claude 3.5 Sonnet',
                provider='anthropic',
                capabilities=['code', 'reasoning', 'creative', 'multilingual'],
                cost_per_1k_input_tokens=0.003,
                cost_per_1k_output_tokens=0.015,
                avg_latency_ms=600,
                context_window=200000,
                specializations={'software': 0.95, 'general': 0.9, 'data': 0.85},
            ),
        ]
        
        for entry in defaults:
            self._entries[entry.id] = entry
    
    def register(self, entry: ModelEntry) -> None:
        """Register a new model."""
        self._entries[entry.id] = entry
        logger.info(f"Registered model: {entry.id}")
    
    def unregister(self, model_id: str) -> None:
        """Unregister a model."""
        if model_id in self._entries:
            del self._entries[model_id]
            if model_id in self._adapters:
                del self._adapters[model_id]
            logger.info(f"Unregistered model: {model_id}")
    
    def set_api_key(self, provider: str, api_key: str) -> None:
        """Set API key for a provider."""
        self._api_keys[provider] = api_key
    
    def get_model(self, model_id: str) -> IModelAdapter:
        """
        Get model adapter by ID.
        
        Creates adapter on first access.
        """
        if model_id not in self._adapters:
            self._adapters[model_id] = self._create_adapter(model_id)
        return self._adapters[model_id]
    
    def _create_adapter(self, model_id: str) -> IModelAdapter:
        """Create adapter for a model."""
        entry = self._entries.get(model_id)
        if not entry:
            logger.warning(f"Model {model_id} not found, using mock")
            return MockModelAdapter(model_id)
        
        provider = entry.provider
        api_key = self._api_keys.get(provider, "")
        
        if provider == 'mock':
            return MockModelAdapter(model_id)
        elif provider == 'openai':
            return OpenAIAdapter(model_id, api_key=api_key)
        elif provider == 'anthropic':
            return AnthropicAdapter(model_id, api_key=api_key)
        else:
            logger.warning(f"Unknown provider {provider}, using mock")
            return MockModelAdapter(model_id)
    
    def list_models(self, capabilities: list[str] | None = None) -> list[str]:
        """
        List available models.
        
        Args:
            capabilities: Optional filter by required capabilities
            
        Returns:
            List of model IDs
        """
        models = []
        
        for model_id, entry in self._entries.items():
            if not entry.enabled:
                continue
            
            if capabilities:
                # Check if model has all required capabilities
                if all(cap in entry.capabilities for cap in capabilities):
                    models.append(model_id)
            else:
                models.append(model_id)
        
        return models
    
    def get_model_info(self, model_id: str) -> dict:
        """Get model metadata and statistics."""
        entry = self._entries.get(model_id)
        if not entry:
            return {}
        return entry.to_dict()
    
    def get_by_provider(self, provider: str) -> list[str]:
        """Get models by provider."""
        return [
            mid for mid, entry in self._entries.items()
            if entry.provider == provider and entry.enabled
        ]
    
    def get_cheapest(self, capabilities: list[str] | None = None) -> str | None:
        """Get cheapest model with required capabilities."""
        candidates = self.list_models(capabilities)
        if not candidates:
            return None
        
        return min(
            candidates,
            key=lambda m: self._entries[m].cost_per_1k_input_tokens
        )
    
    def get_fastest(self, capabilities: list[str] | None = None) -> str | None:
        """Get fastest model with required capabilities."""
        candidates = self.list_models(capabilities)
        if not candidates:
            return None
        
        return min(
            candidates,
            key=lambda m: self._entries[m].avg_latency_ms
        )
    
    def get_best_for_domain(self, domain: str) -> str | None:
        """Get best model for a specific domain."""
        candidates = [(mid, entry.get_specialization(domain)) 
                      for mid, entry in self._entries.items() if entry.enabled]
        if not candidates:
            return None
        
        return max(candidates, key=lambda x: x[1])[0]
