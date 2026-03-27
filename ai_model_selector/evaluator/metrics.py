"""Metrics collection for evaluation."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class RequestMetrics:
    """Metrics for a single request."""
    request_id: str
    timestamp: datetime
    
    # Performance metrics
    total_latency_ms: int
    model_latencies: dict[str, int] = field(default_factory=dict)
    
    # Cost metrics
    total_cost: float = 0.0
    model_costs: dict[str, float] = field(default_factory=dict)
    
    # Token metrics
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    
    # Quality metrics
    quality_score: float = 0.0
    
    # Strategy info
    strategy_used: str = ""
    models_used: list[str] = field(default_factory=list)


class MetricsCollector:
    """
    Collects and aggregates metrics.
    """
    
    def __init__(self):
        self.requests: list[RequestMetrics] = []
        self._model_stats: dict[str, dict[str, Any]] = {}
    
    def record(self, metrics: RequestMetrics) -> None:
        """Record metrics for a request."""
        self.requests.append(metrics)
        self._update_model_stats(metrics)
    
    def _update_model_stats(self, metrics: RequestMetrics) -> None:
        """Update aggregate model statistics."""
        for model_id in metrics.models_used:
            if model_id not in self._model_stats:
                self._model_stats[model_id] = {
                    'total_requests': 0,
                    'total_latency_ms': 0,
                    'total_cost': 0.0,
                    'total_tokens': 0,
                    'quality_scores': [],
                }
            
            stats = self._model_stats[model_id]
            stats['total_requests'] += 1
            stats['total_latency_ms'] += metrics.model_latencies.get(model_id, 0)
            stats['total_cost'] += metrics.model_costs.get(model_id, 0)
            stats['quality_scores'].append(metrics.quality_score)
    
    def get_model_stats(self, model_id: str) -> dict[str, Any]:
        """Get aggregate stats for a model."""
        stats = self._model_stats.get(model_id, {})
        if not stats:
            return {}
        
        total_requests = stats['total_requests']
        quality_scores = stats['quality_scores']
        
        return {
            'total_requests': total_requests,
            'avg_latency_ms': stats['total_latency_ms'] / total_requests if total_requests else 0,
            'total_cost': stats['total_cost'],
            'avg_cost': stats['total_cost'] / total_requests if total_requests else 0,
            'avg_quality': sum(quality_scores) / len(quality_scores) if quality_scores else 0,
        }
    
    def get_strategy_stats(self) -> dict[str, dict[str, Any]]:
        """Get aggregate stats by strategy."""
        strategy_stats: dict[str, dict[str, Any]] = {}
        
        for req in self.requests:
            strategy = req.strategy_used
            if strategy not in strategy_stats:
                strategy_stats[strategy] = {
                    'count': 0,
                    'total_latency_ms': 0,
                    'total_cost': 0.0,
                    'quality_scores': [],
                }
            
            stats = strategy_stats[strategy]
            stats['count'] += 1
            stats['total_latency_ms'] += req.total_latency_ms
            stats['total_cost'] += req.total_cost
            stats['quality_scores'].append(req.quality_score)
        
        # Calculate averages
        for strategy, stats in strategy_stats.items():
            count = stats['count']
            quality_scores = stats['quality_scores']
            stats['avg_latency_ms'] = stats['total_latency_ms'] / count if count else 0
            stats['avg_cost'] = stats['total_cost'] / count if count else 0
            stats['avg_quality'] = sum(quality_scores) / len(quality_scores) if quality_scores else 0
            del stats['quality_scores']  # Remove raw data
        
        return strategy_stats
    
    def get_summary(self) -> dict[str, Any]:
        """Get overall summary statistics."""
        if not self.requests:
            return {'total_requests': 0}
        
        total_latency = sum(r.total_latency_ms for r in self.requests)
        total_cost = sum(r.total_cost for r in self.requests)
        quality_scores = [r.quality_score for r in self.requests]
        
        return {
            'total_requests': len(self.requests),
            'total_latency_ms': total_latency,
            'avg_latency_ms': total_latency / len(self.requests),
            'total_cost': total_cost,
            'avg_cost': total_cost / len(self.requests),
            'avg_quality': sum(quality_scores) / len(quality_scores),
            'min_quality': min(quality_scores),
            'max_quality': max(quality_scores),
        }
