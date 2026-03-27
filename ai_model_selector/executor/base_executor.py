"""Base executor class."""
from abc import ABC, abstractmethod
import logging

from ..shared.types import ClassifiedTask, StrategyPlan, ExecutionResult, StrategyType
from ..shared.protocols import IExecutor, IModelRegistry

logger = logging.getLogger(__name__)


class BaseExecutor(ABC, IExecutor):
    """Abstract base class for strategy executors."""
    
    def __init__(self, model_registry: IModelRegistry):
        self.model_registry = model_registry
    
    @property
    @abstractmethod
    def strategy_type(self) -> StrategyType:
        """The strategy type this executor handles."""
        pass
    
    @abstractmethod
    async def execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """Execute the strategy plan."""
        pass
    
    def _get_model(self, model_id: str):
        """Get model adapter from registry."""
        return self.model_registry.get_model(model_id)
    
    def _build_prompt(self, task: ClassifiedTask) -> str:
        """Build the prompt from task request."""
        prompt = task.original_request.prompt
        if task.original_request.context:
            prompt = f"Context:\n{task.original_request.context}\n\nTask:\n{prompt}"
        return prompt
