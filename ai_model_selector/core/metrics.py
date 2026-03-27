"""
Prometheus metrics exporter for system monitoring.

Metrics tracked:
- Request count and latency
- Model invocation count and cost
- Strategy selection distribution
- Error rates
- Cache hit rates
"""
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Summary,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from typing import Callable
from functools import wraps
import time

from ..core.structured_logging import get_logger

logger = get_logger(__name__)


# Create registry
metrics_registry = CollectorRegistry()


# Request metrics
request_total = Counter(
    'ai_selector_requests_total',
    'Total number of requests processed',
    ['endpoint', 'status'],
    registry=metrics_registry
)

request_duration = Histogram(
    'ai_selector_request_duration_seconds',
    'Request duration in seconds',
    ['endpoint'],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, float('inf')),
    registry=metrics_registry
)

request_size = Summary(
    'ai_selector_request_size_bytes',
    'Request size in bytes',
    ['endpoint'],
    registry=metrics_registry
)


# Model metrics
model_invocations = Counter(
    'ai_selector_model_invocations_total',
    'Total model invocations',
    ['model_id', 'provider'],
    registry=metrics_registry
)

model_tokens = Counter(
    'ai_selector_model_tokens_total',
    'Total tokens consumed',
    ['model_id', 'token_type'],  # prompt, completion
    registry=metrics_registry
)

model_cost = Counter(
    'ai_selector_model_cost_total',
    'Total cost in USD',
    ['model_id'],
    registry=metrics_registry
)

model_latency = Histogram(
    'ai_selector_model_latency_seconds',
    'Model invocation latency',
    ['model_id'],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, float('inf')),
    registry=metrics_registry
)

model_errors = Counter(
    'ai_selector_model_errors_total',
    'Model invocation errors',
    ['model_id', 'error_type'],
    registry=metrics_registry
)


# Strategy metrics
strategy_selected = Counter(
    'ai_selector_strategy_selected_total',
    'Strategy selection count',
    ['strategy_type'],
    registry=metrics_registry
)

strategy_escalations = Counter(
    'ai_selector_strategy_escalations_total',
    'Strategy escalation count',
    ['from_strategy', 'to_strategy'],
    registry=metrics_registry
)


# Classification metrics
task_classified = Counter(
    'ai_selector_tasks_classified_total',
    'Tasks classified',
    ['domain', 'complexity', 'task_type'],
    registry=metrics_registry
)


# Evaluation metrics
evaluation_quality = Histogram(
    'ai_selector_evaluation_quality',
    'Quality scores from evaluations',
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    registry=metrics_registry
)

feedback_rating = Histogram(
    'ai_selector_feedback_rating',
    'User feedback ratings',
    buckets=(1, 2, 3, 4, 5),
    registry=metrics_registry
)


# System metrics
active_requests = Gauge(
    'ai_selector_active_requests',
    'Number of requests currently being processed',
    registry=metrics_registry
)

cache_hits = Counter(
    'ai_selector_cache_hits_total',
    'Cache hit count',
    ['cache_type'],
    registry=metrics_registry
)

cache_misses = Counter(
    'ai_selector_cache_misses_total',
    'Cache miss count',
    ['cache_type'],
    registry=metrics_registry
)


# Learning metrics
weight_adjustments = Counter(
    'ai_selector_weight_adjustments_total',
    'Number of weight adjustments',
    ['signal_type'],
    registry=metrics_registry
)


class MetricsTracker:
    """
    High-level metrics tracking interface.
    
    Usage:
        tracker = MetricsTracker()
        tracker.track_request(endpoint="/api/select", duration=1.2, status="success")
        tracker.track_model_call(model_id="gpt-4", tokens=1000, cost=0.03)
    """
    
    def track_request(
        self,
        endpoint: str,
        duration: float,
        status: str = "success",
        size_bytes: int | None = None
    ):
        """Track an API request."""
        request_total.labels(endpoint=endpoint, status=status).inc()
        request_duration.labels(endpoint=endpoint).observe(duration)
        
        if size_bytes:
            request_size.labels(endpoint=endpoint).observe(size_bytes)
    
    def track_model_call(
        self,
        model_id: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        latency: float,
        error: str | None = None
    ):
        """Track a model invocation."""
        model_invocations.labels(model_id=model_id, provider=provider).inc()
        
        model_tokens.labels(model_id=model_id, token_type="prompt").inc(prompt_tokens)
        model_tokens.labels(model_id=model_id, token_type="completion").inc(completion_tokens)
        
        model_cost.labels(model_id=model_id).inc(cost)
        model_latency.labels(model_id=model_id).observe(latency)
        
        if error:
            model_errors.labels(model_id=model_id, error_type=error).inc()
    
    def track_strategy(self, strategy_type: str):
        """Track strategy selection."""
        strategy_selected.labels(strategy_type=strategy_type).inc()
    
    def track_escalation(self, from_strategy: str, to_strategy: str):
        """Track strategy escalation."""
        strategy_escalations.labels(
            from_strategy=from_strategy,
            to_strategy=to_strategy
        ).inc()
    
    def track_classification(self, domain: str, complexity: str, task_type: str):
        """Track task classification."""
        task_classified.labels(
            domain=domain,
            complexity=complexity,
            task_type=task_type
        ).inc()
    
    def track_evaluation(self, quality: float):
        """Track evaluation quality score."""
        evaluation_quality.observe(quality)
    
    def track_feedback(self, rating: int):
        """Track user feedback rating."""
        feedback_rating.observe(rating)
    
    def track_cache(self, cache_type: str, hit: bool):
        """Track cache hit/miss."""
        if hit:
            cache_hits.labels(cache_type=cache_type).inc()
        else:
            cache_misses.labels(cache_type=cache_type).inc()
    
    def track_weight_adjustment(self, signal_type: str):
        """Track weight adjustment."""
        weight_adjustments.labels(signal_type=signal_type).inc()
    
    def increment_active_requests(self):
        """Increment active request counter."""
        active_requests.inc()
    
    def decrement_active_requests(self):
        """Decrement active request counter."""
        active_requests.dec()


# Global tracker instance
_global_tracker = MetricsTracker()


def get_tracker() -> MetricsTracker:
    """Get the global metrics tracker."""
    return _global_tracker


def track_request(endpoint: str):
    """
    Decorator to track request metrics.
    
    Usage:
        @track_request("/api/select")
        async def select_model(request):
            ...
    """
    def decorator(func: Callable):
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            tracker = get_tracker()
            tracker.increment_active_requests()
            
            start = time.time()
            status = "success"
            
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                raise
            finally:
                duration = time.time() - start
                tracker.track_request(endpoint, duration, status)
                tracker.decrement_active_requests()
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            tracker = get_tracker()
            tracker.increment_active_requests()
            
            start = time.time()
            status = "success"
            
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                raise
            finally:
                duration = time.time() - start
                tracker.track_request(endpoint, duration, status)
                tracker.decrement_active_requests()
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


def export_metrics() -> tuple[str, str]:
    """
    Export metrics in Prometheus format.
    
    Returns:
        Tuple of (metrics_data, content_type)
    """
    return generate_latest(metrics_registry), CONTENT_TYPE_LATEST


def get_metrics_summary() -> dict:
    """
    Get a summary of key metrics.
    
    Useful for health checks and dashboards.
    """
    # This would aggregate current metric values
    # For simplicity, returning structure here
    return {
        "requests": {
            "total": "See Prometheus",
            "active": "See Prometheus",
        },
        "models": {
            "invocations": "See Prometheus",
            "total_cost": "See Prometheus",
        },
        "strategies": {
            "distribution": "See Prometheus",
        }
    }
