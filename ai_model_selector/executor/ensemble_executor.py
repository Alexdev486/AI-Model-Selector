"""
Ensemble Executor - Parallel Multi-Model Execution with Aggregation.

Executes multiple models in parallel and aggregates results using
various strategies (voting, confidence-weighted, longest, etc.).
"""
import asyncio
import logging
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from ..shared.types import (
    ClassifiedTask, StrategyPlan, ExecutionResult, 
    StrategyType, ModelResponse
)
from ..shared.protocols import IModelRegistry
from ..shared.utils import Timer
from .base_executor import BaseExecutor

logger = logging.getLogger(__name__)


class AggregationMethod(Enum):
    """Supported result aggregation methods."""
    VOTING = "voting"                      # Most common response wins
    CONFIDENCE_WEIGHTED = "confidence"     # Highest confidence wins
    LONGEST = "longest"                    # Longest response wins
    CONSENSUS = "consensus"                # Require agreement threshold
    BEST_OF_N = "best_of_n"               # Sample N, pick best
    MIXTURE = "mixture"                    # Combine multiple responses


@dataclass
class ModelExecutionResult:
    """Result from a single model execution."""
    model_id: str
    response: ModelResponse | None
    latency_ms: int
    cost: float
    success: bool
    error: str | None = None


@dataclass
class EnsembleMetrics:
    """Metrics collected during ensemble execution."""
    models_attempted: int = 0
    models_succeeded: int = 0
    models_failed: int = 0
    total_tokens: int = 0
    total_latency_ms: int = 0  # Wall clock time (parallel)
    cumulative_latency_ms: int = 0  # Sum of all model times
    total_cost: float = 0.0
    agreement_ratio: float = 0.0  # How much models agreed
    confidence_spread: float = 0.0  # Variance in confidence


class EnsembleExecutor(BaseExecutor):
    """
    Ensemble execution strategy with parallel processing.
    
    Executes multiple models in parallel and aggregates results.
    Best for:
    - High-stakes tasks requiring verification
    - Tasks where model agreement indicates correctness
    - Reducing variance in outputs
    
    Configuration parameters:
    - aggregation: Method to combine results (default: 'confidence')
    - min_agreement: Minimum models that must agree for consensus (default: 2)
    - timeout_ms: Maximum wait time for slowest model (default: 60000)
    - fail_threshold: Max failures before error (default: len(models) - 1)
    """
    
    DEFAULT_AGGREGATION = AggregationMethod.CONFIDENCE_WEIGHTED
    DEFAULT_TIMEOUT_MS = 60000
    
    @property
    def strategy_type(self) -> StrategyType:
        return StrategyType.ENSEMBLE
    
    async def execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """
        Execute models in parallel and aggregate results.
        
        Args:
            task: The classified task
            plan: Strategy plan with multiple models
            
        Returns:
            Aggregated execution result
        """
        if not plan.models:
            raise ValueError("No models specified in plan")
        
        # Configuration
        aggregation_str = plan.parameters.get('aggregation', 'confidence')
        aggregation = self._parse_aggregation(aggregation_str)
        min_agreement = plan.parameters.get('min_agreement', 2)
        timeout_ms = plan.parameters.get('timeout_ms', self.DEFAULT_TIMEOUT_MS)
        
        prompt = self._build_prompt(task)
        
        logger.info(
            f"Ensemble execution: {len(plan.models)} models, "
            f"aggregation={aggregation.value}"
        )
        
        # Execute all models in parallel
        metrics = EnsembleMetrics(models_attempted=len(plan.models))
        
        with Timer() as timer:
            model_results = await self._execute_parallel(
                plan.models, prompt, timeout_ms
            )
        
        metrics.total_latency_ms = timer.elapsed_ms
        
        # Separate successful and failed results
        successful_results = []
        failed_results = []
        
        for result in model_results:
            if result.success and result.response:
                successful_results.append(result)
                metrics.models_succeeded += 1
                metrics.total_tokens += result.response.tokens_used
                metrics.cumulative_latency_ms += result.latency_ms
                metrics.total_cost += result.cost
            else:
                failed_results.append(result)
                metrics.models_failed += 1
                logger.warning(f"Model {result.model_id} failed: {result.error}")
        
        if not successful_results:
            raise RuntimeError("All models in ensemble failed")
        
        # Calculate agreement metrics
        metrics.agreement_ratio = self._calculate_agreement(successful_results)
        metrics.confidence_spread = self._calculate_confidence_spread(successful_results)
        
        # Aggregate results
        final_response, aggregation_metadata = self._aggregate_results(
            successful_results, aggregation, min_agreement
        )
        
        # Estimate quality based on ensemble characteristics
        quality_estimate = self._estimate_quality(
            successful_results, metrics, aggregation
        )
        
        return ExecutionResult(
            response=final_response,
            models_used=[r.model_id for r in successful_results],
            strategy_used=StrategyType.ENSEMBLE,
            total_tokens=metrics.total_tokens,
            total_latency_ms=metrics.total_latency_ms,
            total_cost=metrics.total_cost,
            intermediate_results=[r.response for r in successful_results if r.response],
            metadata={
                'aggregation_method': aggregation.value,
                'models_succeeded': metrics.models_succeeded,
                'models_failed': metrics.models_failed,
                'agreement_ratio': metrics.agreement_ratio,
                'confidence_spread': metrics.confidence_spread,
                'cumulative_latency_ms': metrics.cumulative_latency_ms,
                'parallelism_speedup': (
                    metrics.cumulative_latency_ms / max(1, metrics.total_latency_ms)
                ),
                'quality_estimate': quality_estimate,
                **aggregation_metadata,
            }
        )
    
    async def _execute_parallel(
        self,
        models: list[str],
        prompt: str,
        timeout_ms: int
    ) -> list[ModelExecutionResult]:
        """Execute multiple models in parallel with timeout."""
        tasks = [
            self._execute_single_model(model_id, prompt)
            for model_id in models
        ]
        
        # Execute with timeout
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout_ms / 1000
            )
        except asyncio.TimeoutError:
            logger.warning(f"Ensemble timeout after {timeout_ms}ms")
            # Return whatever completed
            results = []
            for task in tasks:
                if task.done():
                    results.append(task.result())
                else:
                    task.cancel()
                    results.append(
                        ModelExecutionResult(
                            model_id="unknown",
                            response=None,
                            latency_ms=timeout_ms,
                            cost=0,
                            success=False,
                            error="Timeout"
                        )
                    )
        
        # Convert exceptions to failed results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(
                    ModelExecutionResult(
                        model_id=models[i],
                        response=None,
                        latency_ms=0,
                        cost=0,
                        success=False,
                        error=str(result)
                    )
                )
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def _execute_single_model(
        self, 
        model_id: str, 
        prompt: str
    ) -> ModelExecutionResult:
        """Execute a single model and wrap result."""
        try:
            model = self._get_model(model_id)
            
            with Timer() as timer:
                response = await model.invoke(prompt)
            
            cost = model.get_cost(response.tokens_used, response.tokens_used // 2)
            
            return ModelExecutionResult(
                model_id=model_id,
                response=response,
                latency_ms=timer.elapsed_ms,
                cost=cost,
                success=True
            )
        except Exception as e:
            return ModelExecutionResult(
                model_id=model_id,
                response=None,
                latency_ms=0,
                cost=0,
                success=False,
                error=str(e)
            )
    
    def _parse_aggregation(self, method: str) -> AggregationMethod:
        """Parse aggregation method string to enum."""
        method_map = {
            'voting': AggregationMethod.VOTING,
            'confidence': AggregationMethod.CONFIDENCE_WEIGHTED,
            'longest': AggregationMethod.LONGEST,
            'consensus': AggregationMethod.CONSENSUS,
            'best_of_n': AggregationMethod.BEST_OF_N,
            'mixture': AggregationMethod.MIXTURE,
        }
        return method_map.get(method.lower(), self.DEFAULT_AGGREGATION)
    
    def _aggregate_results(
        self,
        results: list[ModelExecutionResult],
        method: AggregationMethod,
        min_agreement: int
    ) -> tuple[str, dict[str, Any]]:
        """
        Aggregate results using specified method.
        
        Returns:
            Tuple of (final_response, metadata_dict)
        """
        responses = [(r.model_id, r.response) for r in results if r.response]
        
        if method == AggregationMethod.VOTING:
            return self._voting_aggregate(responses)
        elif method == AggregationMethod.CONFIDENCE_WEIGHTED:
            return self._confidence_aggregate(responses)
        elif method == AggregationMethod.LONGEST:
            return self._longest_aggregate(responses)
        elif method == AggregationMethod.CONSENSUS:
            return self._consensus_aggregate(responses, min_agreement)
        elif method == AggregationMethod.MIXTURE:
            return self._mixture_aggregate(responses)
        else:
            return self._confidence_aggregate(responses)
    
    def _voting_aggregate(
        self, 
        responses: list[tuple[str, ModelResponse]]
    ) -> tuple[str, dict]:
        """
        Voting aggregation - most common response wins.
        
        For text, uses first N characters for comparison (semantic
        similarity would be better in production).
        """
        if not responses:
            return "", {'winner': None}
        
        # Simplified: compare first 100 chars normalized
        def normalize(text: str) -> str:
            return ' '.join(text.lower().split())[:100]
        
        normalized = [(m, normalize(r.content), r) for m, r in responses]
        counter = Counter([n for _, n, _ in normalized])
        
        most_common = counter.most_common(1)[0]
        winning_normalized = most_common[0]
        vote_count = most_common[1]
        
        # Find original response with this normalized form
        for model_id, norm, response in normalized:
            if norm == winning_normalized:
                return response.content, {
                    'winner_model': model_id,
                    'vote_count': vote_count,
                    'total_votes': len(responses),
                }
        
        return responses[0][1].content, {'winner': responses[0][0]}
    
    def _confidence_aggregate(
        self, 
        responses: list[tuple[str, ModelResponse]]
    ) -> tuple[str, dict]:
        """Select response with highest confidence."""
        if not responses:
            return "", {'winner': None}
        
        best_model, best_response = max(
            responses, 
            key=lambda x: x[1].confidence
        )
        
        return best_response.content, {
            'winner_model': best_model,
            'winner_confidence': best_response.confidence,
            'all_confidences': {m: r.confidence for m, r in responses},
        }
    
    def _longest_aggregate(
        self, 
        responses: list[tuple[str, ModelResponse]]
    ) -> tuple[str, dict]:
        """Select longest response (often most complete)."""
        if not responses:
            return "", {'winner': None}
        
        best_model, best_response = max(
            responses, 
            key=lambda x: len(x[1].content)
        )
        
        return best_response.content, {
            'winner_model': best_model,
            'response_length': len(best_response.content),
            'all_lengths': {m: len(r.content) for m, r in responses},
        }
    
    def _consensus_aggregate(
        self, 
        responses: list[tuple[str, ModelResponse]],
        min_agreement: int
    ) -> tuple[str, dict]:
        """
        Require minimum agreement between models.
        Falls back to confidence if no consensus.
        """
        if len(responses) < min_agreement:
            # Not enough responses, fall back
            return self._confidence_aggregate(responses)
        
        # Check for agreement (simplified)
        def normalize(text: str) -> str:
            return ' '.join(text.lower().split())[:100]
        
        normalized = {m: normalize(r.content) for m, r in responses}
        counter = Counter(normalized.values())
        most_common = counter.most_common(1)[0]
        
        if most_common[1] >= min_agreement:
            # Found consensus
            winning_norm = most_common[0]
            for model_id, response in responses:
                if normalize(response.content) == winning_norm:
                    return response.content, {
                        'consensus_reached': True,
                        'agreeing_models': most_common[1],
                        'min_required': min_agreement,
                    }
        
        # No consensus, fall back
        result, meta = self._confidence_aggregate(responses)
        meta['consensus_reached'] = False
        meta['max_agreement'] = most_common[1]
        meta['min_required'] = min_agreement
        return result, meta
    
    def _mixture_aggregate(
        self, 
        responses: list[tuple[str, ModelResponse]]
    ) -> tuple[str, dict]:
        """
        Combine responses into a structured mixture.
        Useful for showing multiple perspectives.
        """
        if not responses:
            return "", {'winner': None}
        
        if len(responses) == 1:
            return responses[0][1].content, {'mixture': False}
        
        # Build combined response
        combined_parts = []
        for model_id, response in responses:
            combined_parts.append(
                f"**{model_id}** (confidence: {response.confidence:.2f}):\n"
                f"{response.content}"
            )
        
        combined = "\n\n---\n\n".join(combined_parts)
        
        return combined, {
            'mixture': True,
            'models_combined': len(responses),
        }
    
    def _calculate_agreement(self, results: list[ModelExecutionResult]) -> float:
        """Calculate agreement ratio between model responses."""
        if len(results) < 2:
            return 1.0
        
        def normalize(text: str) -> str:
            return ' '.join(text.lower().split())[:100]
        
        normalized = [normalize(r.response.content) for r in results if r.response]
        counter = Counter(normalized)
        most_common_count = counter.most_common(1)[0][1]
        
        return most_common_count / len(results)
    
    def _calculate_confidence_spread(self, results: list[ModelExecutionResult]) -> float:
        """Calculate variance in confidence scores."""
        if len(results) < 2:
            return 0.0
        
        confidences = [r.response.confidence for r in results if r.response]
        mean_conf = sum(confidences) / len(confidences)
        variance = sum((c - mean_conf) ** 2 for c in confidences) / len(confidences)
        
        return variance ** 0.5  # Standard deviation
    
    def _estimate_quality(
        self,
        results: list[ModelExecutionResult],
        metrics: EnsembleMetrics,
        aggregation: AggregationMethod
    ) -> float:
        """
        Estimate quality based on ensemble characteristics.
        
        Higher quality when:
        - More models agree
        - High confidence across models
        - Low confidence spread
        """
        base_quality = 0.80  # Ensemble base is high
        
        # Agreement bonus
        agreement_bonus = metrics.agreement_ratio * 0.15
        
        # Average confidence factor
        avg_confidence = sum(
            r.response.confidence for r in results if r.response
        ) / max(1, len(results))
        confidence_bonus = avg_confidence * 0.10
        
        # Low spread is good (models agree on confidence)
        spread_penalty = min(0.10, metrics.confidence_spread * 0.2)
        
        return min(1.0, base_quality + agreement_bonus + confidence_bonus - spread_penalty)
