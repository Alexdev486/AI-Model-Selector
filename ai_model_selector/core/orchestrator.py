"""Main orchestrator - coordinates the complete processing flow."""
import logging
from typing import Optional

from ..shared.types import (
    TaskRequest, ClassifiedTask, StrategyPlan, 
    ExecutionResult, EvaluatedResult, FeedbackRecord
)
from ..shared.protocols import (
    IClassifier, IStrategySelector, IExecutor, IEvaluator, IFeedbackProcessor
)
from .config import Config
from .exceptions import AIModelSelectorError

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Central coordinator for the AI Model Selection system.
    
    Manages the complete flow:
    1. Receive request
    2. Classify task
    3. Select strategy
    4. Execute models
    5. Evaluate results
    6. Process feedback
    """
    
    def __init__(
        self,
        classifier: IClassifier,
        strategy_selector: IStrategySelector,
        executor: IExecutor,
        evaluator: IEvaluator,
        feedback_processor: Optional[IFeedbackProcessor] = None,
        config: Optional[Config] = None,
    ):
        self.classifier = classifier
        self.strategy_selector = strategy_selector
        self.executor = executor
        self.evaluator = evaluator
        self.feedback_processor = feedback_processor
        self.config = config or Config()
        
        logger.info("Orchestrator initialized")
    
    async def process(self, request: TaskRequest) -> EvaluatedResult:
        """
        Process a complete request through the pipeline.
        
        Args:
            request: The user's task request
            
        Returns:
            Evaluated result with quality scores and metrics
        """
        logger.info(f"Processing request: {request.request_id}")
        
        try:
            # Step 1: Classify the task
            classified_task = await self._classify(request)
            logger.debug(f"Classified: domain={classified_task.domain}, complexity={classified_task.complexity}")
            
            # Step 2: Select execution strategy
            strategy_plan = await self._select_strategy(classified_task)
            logger.debug(f"Strategy selected: {strategy_plan.strategy_type}")
            
            # Step 3: Execute models according to strategy
            execution_result = await self._execute(classified_task, strategy_plan)
            logger.debug(f"Executed with {len(execution_result.models_used)} models")
            
            # Step 4: Evaluate the result
            evaluated_result = await self._evaluate(execution_result, classified_task)
            logger.info(f"Request {request.request_id} completed. Quality: {evaluated_result.quality_score:.2f}")
            
            return evaluated_result
            
        except AIModelSelectorError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error processing request: {e}")
            raise AIModelSelectorError(f"Processing failed: {e}") from e
    
    async def _classify(self, request: TaskRequest) -> ClassifiedTask:
        """Classify the incoming request."""
        return await self.classifier.classify(request)
    
    async def _select_strategy(self, task: ClassifiedTask) -> StrategyPlan:
        """Select the optimal execution strategy."""
        return await self.strategy_selector.select(task)
    
    async def _execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """Execute the strategy plan."""
        return await self.executor.execute(task, plan)
    
    async def _evaluate(self, result: ExecutionResult, task: ClassifiedTask) -> EvaluatedResult:
        """Evaluate the execution result."""
        return await self.evaluator.evaluate(result, task)
    
    async def submit_feedback(self, feedback: FeedbackRecord, result: EvaluatedResult) -> None:
        """
        Submit user feedback for learning.
        
        Args:
            feedback: User feedback record
            result: The evaluated result being rated
        """
        if self.feedback_processor:
            await self.feedback_processor.process(feedback, result)
            logger.info(f"Feedback processed for request {feedback.request_id}")
        else:
            logger.warning("Feedback processor not configured")
    
    async def health_check(self) -> dict:
        """Check system health."""
        return {
            "status": "healthy",
            "classifier": type(self.classifier).__name__,
            "strategy_selector": type(self.strategy_selector).__name__,
            "executor": type(self.executor).__name__,
            "evaluator": type(self.evaluator).__name__,
            "feedback_enabled": self.feedback_processor is not None,
        }
