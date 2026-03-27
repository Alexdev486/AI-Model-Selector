"""
Plugin system for dynamically loading model adapters.

Features:
- Auto-discovery of adapter plugins
- Dynamic registration
- Validation
- Hot-reload support
"""
import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import Type, Callable

from ..executor.adapters.base_adapter import BaseModelAdapter
from ..core.structured_logging import get_logger

logger = get_logger(__name__)


class PluginRegistry:
    """
    Registry for model adapter plugins.
    
    Usage:
        registry = PluginRegistry()
        
        # Register manually
        registry.register("custom-model", CustomAdapter)
        
        # Or auto-discover from directory
        registry.discover_plugins("./plugins")
        
        # Get adapter
        adapter = registry.create_adapter("custom-model", api_key="...")
    """
    
    def __init__(self):
        self._adapters: dict[str, Type[BaseModelAdapter]] = {}
        self._factories: dict[str, Callable] = {}
    
    def register(
        self,
        model_id: str,
        adapter_class: Type[BaseModelAdapter] | None = None,
        factory: Callable | None = None
    ):
        """
        Register a model adapter.
        
        Args:
            model_id: Unique identifier for the model
            adapter_class: Adapter class (must inherit from BaseModelAdapter)
            factory: Factory function that returns an adapter instance
        """
        if adapter_class is None and factory is None:
            raise ValueError("Must provide either adapter_class or factory")
        
        if adapter_class:
            # Validate adapter class
            if not issubclass(adapter_class, BaseModelAdapter):
                raise TypeError(
                    f"Adapter class must inherit from BaseModelAdapter: {adapter_class}"
                )
            
            self._adapters[model_id] = adapter_class
            
            logger.info(
                f"Registered adapter",
                extra={'model_id': model_id, 'adapter': adapter_class.__name__}
            )
        
        if factory:
            self._factories[model_id] = factory
            
            logger.info(
                f"Registered factory",
                extra={'model_id': model_id, 'factory': factory.__name__}
            )
    
    def create_adapter(
        self,
        model_id: str,
        model_name: str,
        **config
    ) -> BaseModelAdapter:
        """
        Create an adapter instance.
        
        Args:
            model_id: Model identifier
            model_name: Model name (e.g., "gpt-4", "claude-3-opus")
            **config: Configuration for the adapter
        
        Returns:
            Adapter instance
        """
        # Try factory first
        if model_id in self._factories:
            factory = self._factories[model_id]
            return factory(model_id, model_name, **config)
        
        # Try adapter class
        if model_id in self._adapters:
            adapter_class = self._adapters[model_id]
            return adapter_class(model_id, model_name, **config)
        
        raise ValueError(f"No adapter registered for model: {model_id}")
    
    def list_adapters(self) -> list[str]:
        """List all registered adapter IDs."""
        return list(set(self._adapters.keys()) | set(self._factories.keys()))
    
    def discover_plugins(self, directory: str | Path):
        """
        Auto-discover and register plugins from a directory.
        
        Looks for Python files with adapter classes or factory functions.
        
        Convention:
        - Files named *_adapter.py
        - Classes named *Adapter (inherit from BaseModelAdapter)
        - Functions named create_*_adapter
        """
        directory = Path(directory)
        
        if not directory.exists():
            logger.warning(
                f"Plugin directory not found",
                extra={'directory': str(directory)}
            )
            return
        
        logger.info(
            f"Discovering plugins",
            extra={'directory': str(directory)}
        )
        
        # Find all *_adapter.py files
        for py_file in directory.glob("*_adapter.py"):
            self._load_plugin_file(py_file)
    
    def _load_plugin_file(self, file_path: Path):
        """Load a single plugin file."""
        try:
            # Import the module dynamically
            module_name = file_path.stem
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            
            if spec is None or spec.loader is None:
                logger.warning(
                    f"Could not load plugin",
                    extra={'file': str(file_path)}
                )
                return
            
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Find adapter classes
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (issubclass(obj, BaseModelAdapter) and 
                    obj is not BaseModelAdapter and
                    name.endswith('Adapter')):
                    
                    # Derive model_id from class name
                    # e.g., CustomLLMAdapter -> custom-llm
                    model_id = name[:-7].lower().replace('_', '-')  # Remove 'Adapter'
                    
                    self.register(model_id, adapter_class=obj)
            
            # Find factory functions
            for name, obj in inspect.getmembers(module, inspect.isfunction):
                if name.startswith('create_') and name.endswith('_adapter'):
                    # e.g., create_custom_adapter -> custom
                    model_id = name[7:-8].replace('_', '-')  # Remove 'create_' and '_adapter'
                    
                    self.register(model_id, factory=obj)
            
        except Exception as e:
            logger.error(
                f"Error loading plugin",
                exc_info=True,
                extra={'file': str(file_path), 'error': str(e)}
            )
    
    def reload(self, model_id: str):
        """
        Reload a specific plugin (hot-reload).
        
        Useful during development or when plugin code changes.
        """
        # This is a simplified implementation
        # For production, you'd want to track module paths and reload them
        logger.info(
            f"Plugin reload requested",
            extra={'model_id': model_id}
        )
        # Implementation would go here


# Global registry instance
_global_registry = PluginRegistry()


def get_registry() -> PluginRegistry:
    """Get the global plugin registry."""
    return _global_registry


def register_adapter(
    model_id: str,
    adapter_class: Type[BaseModelAdapter] | None = None,
    factory: Callable | None = None
):
    """
    Decorator for registering adapters.
    
    Usage:
        @register_adapter("my-model")
        class MyModelAdapter(BaseModelAdapter):
            ...
    """
    def decorator(cls_or_func):
        if inspect.isclass(cls_or_func):
            _global_registry.register(model_id, adapter_class=cls_or_func)
        elif inspect.isfunction(cls_or_func):
            _global_registry.register(model_id, factory=cls_or_func)
        return cls_or_func
    
    # If used without parentheses
    if adapter_class is not None and inspect.isclass(adapter_class):
        return decorator(adapter_class)
    
    return decorator


# Example plugin file structure:
"""
# plugins/custom_model_adapter.py

from ai_model_selector.executor.adapters.base_adapter import BaseModelAdapter
from ai_model_selector.shared.types import ModelResponse
from ai_model_selector.plugins.registry import register_adapter


@register_adapter("custom-model")
class CustomModelAdapter(BaseModelAdapter):
    def __init__(self, model_id: str, model_name: str, **config):
        super().__init__(model_id, model_name, **config)
        # Custom initialization
    
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        # Custom implementation
        ...


# Or with a factory function:

@register_adapter("another-model")
def create_another_adapter(model_id: str, model_name: str, **config):
    # Custom factory logic
    return AnotherModelAdapter(model_id, model_name, **config)
"""
