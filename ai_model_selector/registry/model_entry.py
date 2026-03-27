"""Model entry definition."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelEntry:
    """Registry entry for a model."""
    
    id: str
    name: str
    provider: str  # 'openai', 'anthropic', 'local', 'huggingface'
    
    # Capabilities
    capabilities: list[str] = field(default_factory=list)
    # e.g., ['code', 'reasoning', 'creative', 'multilingual', 'vision']
    
    # Cost structure
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0
    
    # Performance characteristics
    avg_latency_ms: int = 1000
    context_window: int = 4096
    
    # Quality metrics
    elo_rating: float = 1500.0
    success_rate: float = 0.95
    
    # Domain specializations (domain → performance score 0-1)
    specializations: dict[str, float] = field(default_factory=dict)
    
    # Configuration
    config: dict[str, Any] = field(default_factory=dict)
    
    # Status
    enabled: bool = True
    
    def get_specialization(self, domain: str) -> float:
        """Get specialization score for a domain."""
        return self.specializations.get(domain, 0.5)
    
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost for given token counts."""
        input_cost = (input_tokens / 1000) * self.cost_per_1k_input_tokens
        output_cost = (output_tokens / 1000) * self.cost_per_1k_output_tokens
        return input_cost + output_cost
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'name': self.name,
            'provider': self.provider,
            'capabilities': self.capabilities,
            'cost_per_1k_input': self.cost_per_1k_input_tokens,
            'cost_per_1k_output': self.cost_per_1k_output_tokens,
            'avg_latency_ms': self.avg_latency_ms,
            'context_window': self.context_window,
            'elo_rating': self.elo_rating,
            'success_rate': self.success_rate,
            'specializations': self.specializations,
            'enabled': self.enabled,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelEntry":
        """Create from dictionary."""
        return cls(
            id=data['id'],
            name=data['name'],
            provider=data['provider'],
            capabilities=data.get('capabilities', []),
            cost_per_1k_input_tokens=data.get('cost_per_1k_input', 0.0),
            cost_per_1k_output_tokens=data.get('cost_per_1k_output', 0.0),
            avg_latency_ms=data.get('avg_latency_ms', 1000),
            context_window=data.get('context_window', 4096),
            elo_rating=data.get('elo_rating', 1500.0),
            success_rate=data.get('success_rate', 0.95),
            specializations=data.get('specializations', {}),
            enabled=data.get('enabled', True),
        )
