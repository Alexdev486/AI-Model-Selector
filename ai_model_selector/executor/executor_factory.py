"""Factory for creating executors."""
from ..shared.types import StrategyType
from ..shared.protocols import IModelRegistry, IExecutor
from .direct_executor import DirectExecutor
from .cascade_executor import CascadeExecutor
from .ensemble_executor import EnsembleExecutor
from .chain_executor import ChainExecutor


class ExecutorFactory:
    """Factory for creating strategy executors."""
    
    def __init__(self, model_registry: IModelRegistry):
        self.model_registry = model_registry
        self._executors: dict[StrategyType, IExecutor] = {}
    
    def get_executor(self, strategy_type: StrategyType) -> IExecutor:
        """Get or create executor for a strategy type."""
        if strategy_type not in self._executors:
            self._executors[strategy_type] = self._create_executor(strategy_type)
        return self._executors[strategy_type]
    
    def _create_executor(self, strategy_type: StrategyType) -> IExecutor:
        """Create a new executor instance."""
        executors = {
            StrategyType.DIRECT: DirectExecutor,
            StrategyType.CASCADE: CascadeExecutor,
            StrategyType.ENSEMBLE: EnsembleExecutor,
            StrategyType.CHAIN: ChainExecutor,
        }
        
        executor_class = executors.get(strategy_type)
        if not executor_class:
            raise ValueError(f"Unknown strategy type: {strategy_type}")
        
        return executor_class(self.model_registry)


class CompositeExecutor(IExecutor):
    """Executor that delegates to the appropriate strategy executor."""
    
    def __init__(self, model_registry: IModelRegistry):
        self.factory = ExecutorFactory(model_registry)
    
    async def execute(self, task, plan):
        """Execute using the appropriate executor for the plan's strategy."""
        executor = self.factory.get_executor(plan.strategy_type)
        return await executor.execute(task, plan)
