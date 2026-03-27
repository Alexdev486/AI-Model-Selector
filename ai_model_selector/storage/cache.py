"""Cache implementation."""
from typing import Any, Optional
import logging
import json
import hashlib
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class Cache:
    """
    Caching layer for responses.
    
    Uses in-memory cache by default, can be extended for Redis.
    """
    
    def __init__(self, default_ttl: int = 3600):
        self.default_ttl = default_ttl
        self._cache: dict[str, dict[str, Any]] = {}
    
    async def get(self, key: str) -> Optional[str]:
        """
        Get cached value.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found/expired
        """
        entry = self._cache.get(key)
        if not entry:
            return None
        
        # Check expiration
        if entry['expires_at'] and datetime.now() > entry['expires_at']:
            del self._cache[key]
            return None
        
        logger.debug(f"Cache hit: {key[:20]}...")
        return entry['value']
    
    async def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """
        Set cached value.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (uses default if None)
        """
        ttl = ttl or self.default_ttl
        expires_at = datetime.now() + timedelta(seconds=ttl) if ttl > 0 else None
        
        self._cache[key] = {
            'value': value,
            'expires_at': expires_at,
            'created_at': datetime.now(),
        }
        logger.debug(f"Cache set: {key[:20]}... (TTL: {ttl}s)")
    
    async def delete(self, key: str) -> None:
        """Delete cached value."""
        if key in self._cache:
            del self._cache[key]
            logger.debug(f"Cache delete: {key[:20]}...")
    
    async def clear(self) -> None:
        """Clear all cached values."""
        self._cache.clear()
        logger.info("Cache cleared")
    
    def generate_key(self, prompt: str, model: str, **params) -> str:
        """
        Generate cache key from request parameters.
        
        Args:
            prompt: The prompt text
            model: Model ID
            **params: Additional parameters
            
        Returns:
            Unique cache key
        """
        # Create deterministic key from parameters
        key_data = {
            'prompt': prompt,
            'model': model,
            **params
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    async def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        now = datetime.now()
        active = sum(
            1 for entry in self._cache.values()
            if not entry['expires_at'] or entry['expires_at'] > now
        )
        
        return {
            'total_entries': len(self._cache),
            'active_entries': active,
            'expired_entries': len(self._cache) - active,
        }
    
    async def cleanup(self) -> int:
        """Remove expired entries. Returns count of removed entries."""
        now = datetime.now()
        expired = [
            key for key, entry in self._cache.items()
            if entry['expires_at'] and entry['expires_at'] < now
        ]
        
        for key in expired:
            del self._cache[key]
        
        if expired:
            logger.info(f"Cache cleanup: removed {len(expired)} expired entries")
        
        return len(expired)
