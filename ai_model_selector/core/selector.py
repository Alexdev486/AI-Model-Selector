"""
AI Model Selector - Unified Orchestrator

This is the main entry point for the AI Model Selection system.
It coordinates the complete flow from task analysis to model execution.

The Selector provides:
1. Task classification (domain, complexity, type)
2. Model recommendation (which model is optimal and WHY)
3. Strategy selection (DIRECT, CASCADE, ENSEMBLE, CHAIN)
4. Execution (optional)
5. Evaluation and feedback

Usage:
    selector = AIModelSelector()
    result = await selector.select(TaskRequest(prompt="Your task here"))
    print(result.recommendation)  # Shows the optimal model
"""
import asyncio
import logging
from dataclasses import dataclass
from typing import Optional
from datetime import datetime

from ..shared.types import (
    TaskRequest, ClassifiedTask, StrategyPlan, ExecutionResult,
    ModelRecommendation, SelectionResult, StrategyType, Constraint,
    Complexity, Domain, TaskType
)
from ..shared.protocols import IClassifier, IStrategySelector, IExecutor, IEvaluator, IModelRegistry
from ..shared.utils import Timer

logger = logging.getLogger(__name__)


@dataclass
class SelectorConfig:
    """Configuration for the AI Model Selector."""
    
    # Whether to execute the model or just recommend
    auto_execute: bool = True
    
    # Quality thresholds
    min_quality_threshold: float = 0.5
    
    # Budget constraints
    max_cost_per_request: Optional[float] = None
    max_latency_ms: Optional[int] = None
    
    # Retry behavior
    max_retries: int = 2
    retry_on_low_quality: bool = True
    
    # Logging
    verbose: bool = False


class AIModelSelector:
    """
    The main AI Model Selector system.
    
    This class is the unified entry point that replaces both Controller and Orchestrator.
    It provides a clean interface for:
    
    1. Selecting the optimal model for a task
    2. Explaining WHY that model was chosen
    3. Optionally executing the task
    4. Evaluating the results
    
    Example:
        >>> selector = AIModelSelector()
        >>> result = await selector.select(TaskRequest(prompt="Write Python code"))
        >>> print(result.recommendation)
        🎯 Modelo Óptimo: GPT-4o (openai)
           Razón: Best for code generation tasks with high accuracy
           Confianza: 92%
    """
    
    def __init__(
        self,
        classifier: IClassifier,
        strategy_selector: IStrategySelector,
        model_registry: IModelRegistry,
        executor: Optional[IExecutor] = None,
        evaluator: Optional[IEvaluator] = None,
        config: Optional[SelectorConfig] = None,
    ):
        self.classifier = classifier
        self.strategy_selector = strategy_selector
        self.model_registry = model_registry
        self.executor = executor
        self.evaluator = evaluator
        self.config = config or SelectorConfig()
        
        logger.info("AIModelSelector initialized")
    
    async def select(
        self, 
        request: TaskRequest,
        execute: Optional[bool] = None,
    ) -> SelectionResult:
        """
        Select the optimal model for a task and optionally execute it.
        
        This is the main method that:
        1. Classifies the task
        2. Recommends the best model (with explanation)
        3. Selects the execution strategy
        4. Optionally executes the task
        5. Returns a complete result with all information
        
        Args:
            request: The task to process
            execute: Whether to execute (overrides config.auto_execute)
            
        Returns:
            SelectionResult with recommendation, strategy, and optional execution
        """
        start_time = datetime.now()
        
        with Timer() as timer:
            # Step 1: Classify the task
            logger.info(f"Processing: {request.prompt[:50]}...")
            classified = await self.classifier.classify(request)
            
            # Step 2: Select strategy
            strategy_plan = await self.strategy_selector.select(classified)
            
            # Step 3: Generate model recommendation
            recommendation = self._generate_recommendation(
                classified, strategy_plan, request
            )
            
            # Step 4: Execute if requested
            should_execute = execute if execute is not None else self.config.auto_execute
            execution_result = None
            quality_score = 0.0
            
            if should_execute and self.executor:
                execution_result = await self.executor.execute(classified, strategy_plan)
                
                if self.evaluator:
                    evaluated = await self.evaluator.evaluate(execution_result, classified)
                    quality_score = evaluated.quality_score
        
        # Build result
        result = SelectionResult(
            original_request=request,
            classified_task=classified,
            recommendation=recommendation,
            strategy_plan=strategy_plan,
            execution_result=execution_result,
            quality_score=quality_score,
            processing_time_ms=timer.elapsed_ms,
            metadata={
                'timestamp': start_time.isoformat(),
                'executed': execution_result is not None,
            }
        )
        
        if self.config.verbose:
            print(result.summary())
        
        return result
    
    async def recommend(self, request: TaskRequest) -> ModelRecommendation:
        """
        Get just the model recommendation without execution.
        
        This is a lightweight method for when you only need to know
        which model to use, without actually running it.
        
        Args:
            request: The task to analyze
            
        Returns:
            ModelRecommendation with the optimal model and reasoning
        """
        result = await self.select(request, execute=False)
        return result.recommendation
    
    async def analyze(self, request: TaskRequest) -> ClassifiedTask:
        """
        Analyze and classify a task without model selection.
        
        Useful for understanding how the system perceives your task.
        
        Args:
            request: The task to analyze
            
        Returns:
            ClassifiedTask with domain, complexity, and type
        """
        return await self.classifier.classify(request)
    
    def _generate_recommendation(
        self,
        classified: ClassifiedTask,
        strategy_plan: StrategyPlan,
        request: TaskRequest,
    ) -> ModelRecommendation:
        """
        Generate a detailed model recommendation with reasoning.
        
        This is the key method that explains WHY a model was chosen.
        """
        primary_model = strategy_plan.models[0] if strategy_plan.models else "mock"
        
        # Get model info from registry
        model_info = self.model_registry.get_model_info(primary_model)
        model_name = model_info.get('name', primary_model)
        provider = model_info.get('provider', 'unknown')
        
        # Generate reasoning based on classification and constraints
        reason = self._generate_reasoning(classified, strategy_plan, request)
        
        # Get model strengths
        strengths = self._get_model_strengths(primary_model, classified)
        
        # Generate alternatives
        alternatives = self._get_alternatives(classified, primary_model)
        
        # Calculate confidence based on match quality
        confidence = self._calculate_recommendation_confidence(
            classified, strategy_plan, request
        )
        
        return ModelRecommendation(
            recommended_model=primary_model,
            model_name=model_name,
            provider=provider,
            reason=reason,
            confidence=confidence,
            alternatives=alternatives,
            estimated_cost=strategy_plan.estimated_cost,
            estimated_latency_ms=strategy_plan.estimated_latency_ms,
            strengths=strengths,
        )
    
    def _generate_reasoning(
        self,
        classified: ClassifiedTask,
        strategy_plan: StrategyPlan,
        request: TaskRequest,
    ) -> str:
        """Generate human-readable reasoning for the model selection."""
        reasons = []
        
        # Domain-based reasoning
        domain_reasons = {
            Domain.SOFTWARE: "Optimizado para tareas de desarrollo de software",
            Domain.DATA: "Especializado en análisis de datos",
            Domain.HARDWARE: "Capacidad para tareas de hardware/IoT",
            Domain.GENERAL: "Versátil para tareas generales",
        }
        reasons.append(domain_reasons.get(classified.domain, "Adecuado para la tarea"))
        
        # Complexity-based reasoning
        if classified.complexity == Complexity.TRIVIAL:
            reasons.append("Modelo económico seleccionado para tarea simple")
        elif classified.complexity == Complexity.SIMPLE:
            reasons.append("Balance óptimo costo-calidad para complejidad baja")
        elif classified.complexity in (Complexity.MODERATE, Complexity.COMPLEX):
            reasons.append("Modelo avanzado para manejar complejidad")
        elif classified.complexity == Complexity.EXPERT:
            reasons.append("Modelo premium para máxima precisión")
        
        # Constraint-based reasoning
        if Constraint.COST_SENSITIVE in request.constraints:
            reasons.append("Prioriza bajo costo")
        if Constraint.LATENCY_SENSITIVE in request.constraints:
            reasons.append("Prioriza respuesta rápida")
        if Constraint.ACCURACY_CRITICAL in request.constraints:
            reasons.append("Prioriza máxima precisión")
        
        # Strategy-based reasoning
        strategy_reasons = {
            StrategyType.DIRECT: "Ejecución directa (eficiente)",
            StrategyType.CASCADE: "Escalado progresivo si es necesario",
            StrategyType.ENSEMBLE: "Múltiples modelos para mayor confiabilidad",
            StrategyType.CHAIN: "Pipeline especializado para tarea compleja",
        }
        reasons.append(strategy_reasons.get(strategy_plan.strategy_type, ""))
        
        return " | ".join(filter(None, reasons))
    
    def _get_model_strengths(self, model_id: str, classified: ClassifiedTask) -> list[str]:
        """Get the strengths of a model for the given task."""
        model_info = self.model_registry.get_model_info(model_id)
        capabilities = model_info.get('capabilities', [])
        
        strengths = []
        
        if 'code' in capabilities and classified.domain == Domain.SOFTWARE:
            strengths.append("Excelente en generación de código")
        if 'reasoning' in capabilities and classified.complexity in (Complexity.COMPLEX, Complexity.EXPERT):
            strengths.append("Fuerte en razonamiento complejo")
        if 'creative' in capabilities and classified.task_type == TaskType.GENERATION:
            strengths.append("Capacidad creativa")
        if 'multilingual' in capabilities:
            strengths.append("Soporte multilingüe")
        
        # Add cost/speed strengths
        cost = model_info.get('cost_per_1k_input_tokens', 0)
        latency = model_info.get('avg_latency_ms', 0)
        
        if cost < 0.001:
            strengths.append("Muy económico")
        if latency < 500:
            strengths.append("Respuesta rápida")
        
        return strengths or ["Modelo versátil"]
    
    def _get_alternatives(self, classified: ClassifiedTask, primary: str) -> list[dict]:
        """Get alternative model recommendations."""
        alternatives = []
        
        # Get models suitable for this domain
        all_models = self.model_registry.list_models()
        
        for model_id in all_models:
            if model_id == primary:
                continue
            
            model_info = self.model_registry.get_model_info(model_id)
            if not model_info:
                continue
            
            alternatives.append({
                'model_id': model_id,
                'name': model_info.get('name', model_id),
                'provider': model_info.get('provider', 'unknown'),
                'cost': model_info.get('cost_per_1k_input_tokens', 0),
                'reason': self._alternative_reason(model_info, classified),
            })
        
        # Sort by relevance and return top 3
        return alternatives[:3]
    
    def _alternative_reason(self, model_info: dict, classified: ClassifiedTask) -> str:
        """Generate reason for an alternative model."""
        cost = model_info.get('cost_per_1k_input_tokens', 0)
        
        if cost < 0.001:
            return "Opción más económica"
        elif cost > 0.005:
            return "Mayor calidad disponible"
        else:
            return "Balance alternativo"
    
    def _calculate_recommendation_confidence(
        self,
        classified: ClassifiedTask,
        strategy_plan: StrategyPlan,
        request: TaskRequest,
    ) -> float:
        """Calculate confidence in the recommendation."""
        base_confidence = classified.confidence
        
        # Adjust based on how well constraints are met
        constraint_match = 1.0
        
        if request.max_cost and strategy_plan.estimated_cost > request.max_cost:
            constraint_match *= 0.7
        
        if request.max_latency_ms and strategy_plan.estimated_latency_ms > request.max_latency_ms:
            constraint_match *= 0.8
        
        # Adjust based on task complexity match
        complexity_match = 1.0
        if classified.complexity == Complexity.EXPERT and len(strategy_plan.models) == 1:
            complexity_match = 0.85  # Single model for expert task
        
        return min(1.0, base_confidence * constraint_match * complexity_match)
    
    async def health_check(self) -> dict:
        """Check system health."""
        return {
            'status': 'healthy',
            'components': {
                'classifier': type(self.classifier).__name__,
                'strategy_selector': type(self.strategy_selector).__name__,
                'executor': type(self.executor).__name__ if self.executor else None,
                'evaluator': type(self.evaluator).__name__ if self.evaluator else None,
            },
            'models_available': len(self.model_registry.list_models()),
        }


# Convenience function for quick usage
async def select_model(prompt: str, **kwargs) -> SelectionResult:
    """
    Quick helper to select a model for a prompt.
    
    Usage:
        result = await select_model("Write Python code")
        print(result.recommendation)
    """
    from ..classifier.classifier import Classifier
    from ..strategy.selector import StrategySelector
    from ..registry.model_registry import ModelRegistry
    from ..executor.direct_executor import DirectExecutor
    from ..evaluator.evaluator import Evaluator
    
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
        config=SelectorConfig(verbose=True),
    )
    
    request = TaskRequest(prompt=prompt, **kwargs)
    return await selector.select(request)
