"""
Structured logging for production environments.

Features:
- JSON structured logging
- Request context tracking
- Performance metrics
- Error tracking
"""
import logging
import sys
import time
import json
from datetime import datetime
from typing import Any
from contextvars import ContextVar
from functools import wraps


# Context variables for request tracking
request_id_var: ContextVar[str | None] = ContextVar('request_id', default=None)
user_id_var: ContextVar[str | None] = ContextVar('user_id', default=None)


class StructuredLogger:
    """
    Structured logger with context support.
    
    Usage:
        logger = StructuredLogger(__name__)
        logger.info("Processing request", extra={"task_type": "code"})
    """
    
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        self.name = name
    
    def _build_context(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build logging context with request tracking."""
        context = {
            'timestamp': datetime.utcnow().isoformat(),
            'logger': self.name,
        }
        
        # Add request context if available
        request_id = request_id_var.get()
        if request_id:
            context['request_id'] = request_id
        
        user_id = user_id_var.get()
        if user_id:
            context['user_id'] = user_id
        
        # Merge with extra data
        if extra:
            context.update(extra)
        
        return context
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        context = self._build_context(kwargs.get('extra'))
        self.logger.debug(message, extra=context)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        context = self._build_context(kwargs.get('extra'))
        self.logger.info(message, extra=context)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        context = self._build_context(kwargs.get('extra'))
        self.logger.warning(message, extra=context)
    
    def error(self, message: str, exc_info=None, **kwargs):
        """Log error message."""
        context = self._build_context(kwargs.get('extra'))
        self.logger.error(message, extra=context, exc_info=exc_info)
    
    def critical(self, message: str, exc_info=None, **kwargs):
        """Log critical message."""
        context = self._build_context(kwargs.get('extra'))
        self.logger.critical(message, extra=context, exc_info=exc_info)


class JSONFormatter(logging.Formatter):
    """Format log records as JSON."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
        }
        
        # Add extra fields
        if hasattr(record, 'request_id'):
            log_data['request_id'] = record.request_id
        if hasattr(record, 'user_id'):
            log_data['user_id'] = record.user_id
        
        # Add all extra attributes
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'created', 'filename', 'funcName',
                          'levelname', 'levelno', 'lineno', 'module', 'msecs',
                          'message', 'pathname', 'process', 'processName',
                          'relativeCreated', 'thread', 'threadName', 'exc_info',
                          'exc_text', 'stack_info']:
                log_data[key] = value
        
        # Add exception info if present
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_data)


class TextFormatter(logging.Formatter):
    """Enhanced text formatter with colors and context."""
    
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
        'RESET': '\033[0m',
    }
    
    def format(self, record: logging.LogRecord) -> str:
        # Color for terminal output
        color = self.COLORS.get(record.levelname, '')
        reset = self.COLORS['RESET']
        
        # Build message
        timestamp = datetime.fromtimestamp(record.created).strftime('%H:%M:%S.%f')[:-3]
        
        parts = [
            f"{color}{timestamp}{reset}",
            f"{record.levelname:<8}",
            f"{record.name}",
            f"{record.getMessage()}",
        ]
        
        # Add request_id if present
        if hasattr(record, 'request_id'):
            parts.append(f"[req={record.request_id}]")
        
        return " | ".join(parts)


def setup_logging(
    level: str = "INFO",
    format_type: str = "json",
    output: str = "stdout",
    file_path: str | None = None
) -> None:
    """
    Setup application-wide logging.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_type: Output format (json, text)
        output: Output destination (stdout, file, both)
        file_path: Path for file output
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    root_logger.handlers = []
    
    # Choose formatter
    if format_type == "json":
        formatter = JSONFormatter()
    else:
        formatter = TextFormatter()
    
    # Add handlers based on output
    if output in ["stdout", "both"]:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    
    if output in ["file", "both"] and file_path:
        from logging.handlers import RotatingFileHandler
        handler = RotatingFileHandler(
            file_path,
            maxBytes=100 * 1024 * 1024,  # 100MB
            backupCount=5
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)


def log_performance(func):
    """
    Decorator to log function performance.
    
    Usage:
        @log_performance
        async def expensive_operation():
            ...
    """
    logger = StructuredLogger(func.__module__)
    
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start = time.time()
        func_name = f"{func.__module__}.{func.__name__}"
        
        try:
            result = await func(*args, **kwargs)
            duration = time.time() - start
            
            logger.info(
                f"Function completed: {func_name}",
                extra={
                    'function': func_name,
                    'duration_ms': round(duration * 1000, 2),
                    'success': True,
                }
            )
            
            return result
        except Exception as e:
            duration = time.time() - start
            
            logger.error(
                f"Function failed: {func_name}",
                exc_info=True,
                extra={
                    'function': func_name,
                    'duration_ms': round(duration * 1000, 2),
                    'success': False,
                    'error': str(e),
                }
            )
            raise
    
    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        start = time.time()
        func_name = f"{func.__module__}.{func.__name__}"
        
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start
            
            logger.info(
                f"Function completed: {func_name}",
                extra={
                    'function': func_name,
                    'duration_ms': round(duration * 1000, 2),
                    'success': True,
                }
            )
            
            return result
        except Exception as e:
            duration = time.time() - start
            
            logger.error(
                f"Function failed: {func_name}",
                exc_info=True,
                extra={
                    'function': func_name,
                    'duration_ms': round(duration * 1000, 2),
                    'success': False,
                    'error': str(e),
                }
            )
            raise
    
    # Check if function is async
    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return sync_wrapper


class RequestContext:
    """
    Context manager for request tracking.
    
    Usage:
        with RequestContext(request_id="abc123", user_id="user1"):
            # All logs within will include request_id and user_id
            logger.info("Processing...")
    """
    
    def __init__(self, request_id: str | None = None, user_id: str | None = None):
        self.request_id = request_id
        self.user_id = user_id
        self.request_id_token = None
        self.user_id_token = None
    
    def __enter__(self):
        if self.request_id:
            self.request_id_token = request_id_var.set(self.request_id)
        if self.user_id:
            self.user_id_token = user_id_var.set(self.user_id)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.request_id_token:
            request_id_var.reset(self.request_id_token)
        if self.user_id_token:
            user_id_var.reset(self.user_id_token)


def get_logger(name: str) -> StructuredLogger:
    """Get a structured logger instance."""
    return StructuredLogger(name)
