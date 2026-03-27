"""Concept drift detection."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from collections import deque
import statistics


@dataclass
class DriftAlert:
    """Alert for detected drift."""
    metric: str
    current_value: float
    baseline_value: float
    change_percent: float
    severity: str  # 'low', 'medium', 'high'
    timestamp: datetime


class DriftDetector:
    """
    Detects concept drift in model performance.
    
    Monitors quality, cost, and latency trends to detect
    when system performance degrades or changes.
    """
    
    def __init__(
        self,
        window_size: int = 100,
        alert_threshold: float = 0.2,
    ):
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        
        # Sliding windows for metrics
        self._quality_window: deque[float] = deque(maxlen=window_size)
        self._cost_window: deque[float] = deque(maxlen=window_size)
        self._latency_window: deque[float] = deque(maxlen=window_size)
        
        # Baselines (calculated from initial window)
        self._baseline_quality: float | None = None
        self._baseline_cost: float | None = None
        self._baseline_latency: float | None = None
        
        # Alert history
        self._alerts: list[DriftAlert] = []
    
    def record(self, quality: float, cost: float, latency_ms: int) -> list[DriftAlert]:
        """
        Record new observation and check for drift.
        
        Args:
            quality: Quality score
            cost: Cost incurred
            latency_ms: Latency observed
            
        Returns:
            List of new drift alerts
        """
        self._quality_window.append(quality)
        self._cost_window.append(cost)
        self._latency_window.append(latency_ms)
        
        # Establish baselines after initial window fills
        if len(self._quality_window) == self.window_size and self._baseline_quality is None:
            self._establish_baselines()
            return []
        
        # Check for drift if baselines established
        if self._baseline_quality is not None:
            return self._check_drift()
        
        return []
    
    def _establish_baselines(self) -> None:
        """Establish baseline metrics from initial window."""
        self._baseline_quality = statistics.mean(self._quality_window)
        self._baseline_cost = statistics.mean(self._cost_window)
        self._baseline_latency = statistics.mean(self._latency_window)
    
    def _check_drift(self) -> list[DriftAlert]:
        """Check for drift in recent observations."""
        alerts = []
        
        # Check last 20% of window for drift
        recent_size = max(10, self.window_size // 5)
        recent_quality = list(self._quality_window)[-recent_size:]
        recent_cost = list(self._cost_window)[-recent_size:]
        recent_latency = list(self._latency_window)[-recent_size:]
        
        # Quality drift (decreasing is bad)
        quality_mean = statistics.mean(recent_quality)
        quality_change = (self._baseline_quality - quality_mean) / self._baseline_quality
        if quality_change > self.alert_threshold:
            alerts.append(self._create_alert(
                'quality', quality_mean, self._baseline_quality, quality_change
            ))
        
        # Cost drift (increasing is bad)
        cost_mean = statistics.mean(recent_cost)
        if self._baseline_cost > 0:
            cost_change = (cost_mean - self._baseline_cost) / self._baseline_cost
            if cost_change > self.alert_threshold:
                alerts.append(self._create_alert(
                    'cost', cost_mean, self._baseline_cost, cost_change
                ))
        
        # Latency drift (increasing is bad)
        latency_mean = statistics.mean(recent_latency)
        latency_change = (latency_mean - self._baseline_latency) / self._baseline_latency
        if latency_change > self.alert_threshold:
            alerts.append(self._create_alert(
                'latency', latency_mean, self._baseline_latency, latency_change
            ))
        
        self._alerts.extend(alerts)
        return alerts
    
    def _create_alert(
        self,
        metric: str,
        current: float,
        baseline: float,
        change: float,
    ) -> DriftAlert:
        """Create a drift alert."""
        # Determine severity
        if abs(change) > 0.5:
            severity = 'high'
        elif abs(change) > 0.3:
            severity = 'medium'
        else:
            severity = 'low'
        
        return DriftAlert(
            metric=metric,
            current_value=current,
            baseline_value=baseline,
            change_percent=change * 100,
            severity=severity,
            timestamp=datetime.now(),
        )
    
    def get_recent_alerts(self, hours: int = 24) -> list[DriftAlert]:
        """Get alerts from the last N hours."""
        cutoff = datetime.now() - timedelta(hours=hours)
        return [a for a in self._alerts if a.timestamp > cutoff]
    
    def recalibrate(self) -> None:
        """Recalibrate baselines to current window."""
        if len(self._quality_window) >= self.window_size // 2:
            self._establish_baselines()
    
    def get_status(self) -> dict[str, Any]:
        """Get drift detection status."""
        recent_alerts = self.get_recent_alerts(24)
        
        return {
            'observations': len(self._quality_window),
            'baseline_established': self._baseline_quality is not None,
            'baseline_quality': self._baseline_quality,
            'baseline_cost': self._baseline_cost,
            'baseline_latency': self._baseline_latency,
            'recent_alerts': len(recent_alerts),
            'alert_severities': {
                'high': sum(1 for a in recent_alerts if a.severity == 'high'),
                'medium': sum(1 for a in recent_alerts if a.severity == 'medium'),
                'low': sum(1 for a in recent_alerts if a.severity == 'low'),
            }
        }
