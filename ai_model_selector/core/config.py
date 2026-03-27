"""Global configuration for the AI Model Selector."""
from dataclasses import dataclass, field
from typing import Any
import os


@dataclass
class ModelConfig:
    """Configuration for a specific model provider."""
    api_key: str = ""
    base_url: str = ""
    timeout_seconds: int = 30
    max_retries: int = 3


@dataclass
class CacheConfig:
    """Cache configuration."""
    enabled: bool = True
    redis_url: str = "redis://localhost:6379"
    default_ttl_seconds: int = 3600


@dataclass
class EvaluationConfig:
    """Evaluation system configuration."""
    initial_elo: float = 1500.0
    k_factor: float = 32.0
    quality_threshold: float = 0.7


@dataclass
class Config:
    """Main application configuration."""
    
    # Model provider configs
    openai: ModelConfig = field(default_factory=lambda: ModelConfig(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url="https://api.openai.com/v1"
    ))
    anthropic: ModelConfig = field(default_factory=lambda: ModelConfig(
        api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        base_url="https://api.anthropic.com"
    ))
    
    # System configs
    cache: CacheConfig = field(default_factory=CacheConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Strategy defaults
    default_strategy: str = "direct"
    cascade_confidence_threshold: float = 0.85
    ensemble_min_models: int = 3
    
    # Cost limits
    max_cost_per_request: float = 1.0
    max_latency_ms: int = 30000
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"
    
    @classmethod
    def from_env(cls) -> "Config":
        """Create config from environment variables."""
        return cls(
            openai=ModelConfig(
                api_key=os.getenv("OPENAI_API_KEY", ""),
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            ),
            anthropic=ModelConfig(
                api_key=os.getenv("ANTHROPIC_API_KEY", ""),
                base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            ),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
    
    def validate(self) -> list[str]:
        """Validate configuration, return list of warnings."""
        warnings = []
        if not self.openai.api_key and not self.anthropic.api_key:
            warnings.append("No API keys configured - only mock models available")
        return warnings
