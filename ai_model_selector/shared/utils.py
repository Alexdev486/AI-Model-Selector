"""Shared utility functions."""
import hashlib
import json
from datetime import datetime
from typing import Any


def generate_request_id(prompt: str, timestamp: datetime | None = None) -> str:
    """Generate unique request ID from prompt and timestamp."""
    ts = timestamp or datetime.now()
    content = f"{prompt}:{ts.isoformat()}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars ≈ 1 token)."""
    return len(text) // 4


def safe_json_loads(text: str, default: Any = None) -> Any:
    """Safely parse JSON with default fallback."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def merge_dicts(*dicts: dict) -> dict:
    """Deep merge multiple dictionaries."""
    result = {}
    for d in dicts:
        for key, value in d.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = merge_dicts(result[key], value)
            else:
                result[key] = value
    return result


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self):
        self.start_time: datetime | None = None
        self.end_time: datetime | None = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, *args):
        self.end_time = datetime.now()
    
    @property
    def elapsed_ms(self) -> int:
        """Get elapsed time in milliseconds."""
        if self.start_time and self.end_time:
            delta = self.end_time - self.start_time
            return int(delta.total_seconds() * 1000)
        return 0
