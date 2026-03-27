"""
AI Model Selector - Expert System for AI Model Selection

A modular system that automatically selects and orchestrates
AI models based on task classification, strategy optimization,
and continuous learning from feedback.
"""

__version__ = "0.1.0"

from .core import Orchestrator, Config
from .core.selector import AIModelSelector, SelectorConfig, select_model
from .shared.types import TaskRequest, Constraint, ModelRecommendation, SelectionResult

__all__ = [
    "AIModelSelector",
    "SelectorConfig",
    "select_model",
    "Orchestrator",
    "Config",
    "TaskRequest",
    "Constraint",
    "ModelRecommendation",
    "SelectionResult",
]
