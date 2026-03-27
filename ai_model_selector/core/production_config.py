"""
Production-ready configuration management.

Loads configuration from YAML with environment variable interpolation.
"""
import os
import re
from pathlib import Path
from typing import Any
import yaml


class ConfigLoader:
    """Load and manage application configuration."""
    
    ENV_VAR_PATTERN = re.compile(r'\$\{([^}]+)\}')
    
    def __init__(self, config_path: str | Path | None = None):
        """
        Initialize configuration loader.
        
        Args:
            config_path: Path to config file. If None, looks for:
                1. Path in AI_MODEL_SELECTOR_CONFIG env var
                2. ./config.yaml
                3. ./config/production.yaml
                4. ./config/development.yaml
        """
        self.config_path = self._resolve_config_path(config_path)
        self._config: dict[str, Any] = {}
        self._load()
    
    def _resolve_config_path(self, path: str | Path | None) -> Path:
        """Resolve configuration file path."""
        if path:
            return Path(path)
        
        # Check environment variable
        env_path = os.getenv('AI_MODEL_SELECTOR_CONFIG')
        if env_path:
            return Path(env_path)
        
        # Check standard locations
        candidates = [
            Path('config.yaml'),
            Path('config/production.yaml'),
            Path('config/development.yaml'),
            Path(__file__).parent / 'config.yaml',
        ]
        
        for candidate in candidates:
            if candidate.exists():
                return candidate
        
        raise FileNotFoundError(
            "No configuration file found. Checked: " +
            ", ".join(str(c) for c in candidates)
        )
    
    def _load(self) -> None:
        """Load configuration from file."""
        with open(self.config_path, 'r') as f:
            raw_config = yaml.safe_load(f)
        
        # Interpolate environment variables
        self._config = self._interpolate_env_vars(raw_config)
    
    def _interpolate_env_vars(self, obj: Any) -> Any:
        """Recursively interpolate environment variables."""
        if isinstance(obj, dict):
            return {k: self._interpolate_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._interpolate_env_vars(item) for item in obj]
        elif isinstance(obj, str):
            return self._interpolate_string(obj)
        else:
            return obj
    
    def _interpolate_string(self, value: str) -> str:
        """Interpolate environment variables in string."""
        def replacer(match):
            var_name = match.group(1)
            
            # Support default values: ${VAR:default}
            if ':' in var_name:
                var_name, default = var_name.split(':', 1)
                return os.getenv(var_name, default)
            
            # Require variable to be set
            env_value = os.getenv(var_name)
            if env_value is None:
                # Return empty string for optional vars
                return ""
            return env_value
        
        return self.ENV_VAR_PATTERN.sub(replacer, value)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-separated key.
        
        Example:
            config.get('app.name')
            config.get('models[0].id')
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            # Handle array indexing: models[0]
            if '[' in k and ']' in k:
                k, idx = k.split('[')
                idx = int(idx.rstrip(']'))
                value = value.get(k, [])
                if idx < len(value):
                    value = value[idx]
                else:
                    return default
            else:
                if isinstance(value, dict):
                    value = value.get(k)
                else:
                    return default
            
            if value is None:
                return default
        
        return value
    
    def get_section(self, section: str) -> dict[str, Any]:
        """Get entire configuration section."""
        return self.get(section, {})
    
    def reload(self) -> None:
        """Reload configuration from file."""
        self._load()
    
    @property
    def config(self) -> dict[str, Any]:
        """Get full configuration dict."""
        return self._config


class ProductionConfig:
    """
    Production configuration with sensible defaults.
    
    Use environment variables to override sensitive values:
    - OPENAI_API_KEY
    - ANTHROPIC_API_KEY
    - DB_USER, DB_PASSWORD
    - API_KEY_1, API_KEY_2
    """
    
    def __init__(self, config_path: str | Path | None = None):
        self.loader = ConfigLoader(config_path)
        self._validate()
    
    def _validate(self) -> None:
        """Validate critical configuration."""
        # Check required sections
        required = ['app', 'logging', 'models']
        for section in required:
            if not self.loader.get(section):
                raise ValueError(f"Missing required config section: {section}")
        
        # Check at least one model is enabled
        models = self.loader.get('models', [])
        enabled_models = [m for m in models if m.get('enabled', True)]
        if not enabled_models:
            raise ValueError("No enabled models in configuration")
    
    # Convenient property accessors
    
    @property
    def app_name(self) -> str:
        return self.loader.get('app.name', 'AI Model Selector')
    
    @property
    def environment(self) -> str:
        return self.loader.get('app.environment', 'production')
    
    @property
    def debug(self) -> bool:
        return self.loader.get('app.debug', False)
    
    @property
    def log_level(self) -> str:
        return self.loader.get('logging.level', 'INFO')
    
    @property
    def log_format(self) -> str:
        return self.loader.get('logging.format', 'json')
    
    @property
    def enabled_models(self) -> list[dict]:
        """Get list of enabled models."""
        models = self.loader.get('models', [])
        return [m for m in models if m.get('enabled', True)]
    
    @property
    def openai_api_key(self) -> str | None:
        key = self.loader.get('api_keys.openai', '')
        return key if key else os.getenv('OPENAI_API_KEY')
    
    @property
    def anthropic_api_key(self) -> str | None:
        key = self.loader.get('api_keys.anthropic', '')
        return key if key else os.getenv('ANTHROPIC_API_KEY')
    
    @property
    def metrics_enabled(self) -> bool:
        return self.loader.get('metrics.enabled', True)
    
    @property
    def cache_enabled(self) -> bool:
        return self.loader.get('cache.enabled', True)
    
    def get_model_config(self, model_id: str) -> dict | None:
        """Get configuration for a specific model."""
        models = self.loader.get('models', [])
        for model in models:
            if model.get('id') == model_id:
                return model
        return None
    
    def to_dict(self) -> dict[str, Any]:
        """Export configuration as dictionary."""
        return self.loader.config


# Singleton instance
_config: ProductionConfig | None = None


def get_config(config_path: str | Path | None = None) -> ProductionConfig:
    """Get or create configuration singleton."""
    global _config
    if _config is None or config_path is not None:
        _config = ProductionConfig(config_path)
    return _config


def reload_config() -> None:
    """Reload configuration from file."""
    global _config
    if _config:
        _config.loader.reload()
