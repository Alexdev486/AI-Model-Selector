"""
Main Evaluator - Combines quality scoring, comparison, and ranking.

Provides comprehensive evaluation with multi-objective scoring:
- Quality assessment (coherence, relevance, completeness)
- Cost efficiency evaluation
- Latency performance
- Model ranking via ELO system
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from ..shared.types import ExecutionResult, EvaluatedResult, ClassifiedTask, StrategyType
from ..shared.protocols import IEvaluator
from .quality_scorer import QualityScorer, QualityMetrics
from .elo_system import EloSystem
from .metrics import MetricsCollector, RequestMetrics

logger = logging.getLogger(__name__)


class EvaluationMode(Enum):
    """Evaluation modes."""
    QUICK = "quick"          # Fast heuristic evaluation
    STANDARD = "standard"    # Full evaluation without LLM
    COMPREHENSIVE = "comprehensive"  # Uses LLM-as-judge


@dataclass
class MultiObjectiveScore:
    """Multi-objective evaluation score."""
    quality: float           # Response quality [0-1]
    cost_efficiency: float   # Cost efficiency [0-1], higher = better
    latency_score: float     # Latency score [0-1], higher = better
    overall: float           # Weighted combination
    
    # Detailed breakdown
    quality_breakdown: dict[str, float] = field(default_factory=dict)
    
    # Pareto information
    is_pareto_optimal: bool = False
    dominated_by: list[str] = field(default_factory=list)


@dataclass
class ComparisonResult:
    """Result of comparing multiple responses."""
    winner: str              # Model ID of winner
    rankings: list[tuple[str, float]]  # (model_id, score) sorted by score
    scores: dict[str, MultiObjectiveScore]
    comparison_method: str
    confidence: float


class Evaluator(IEvaluator):
    """
    Comprehensive evaluator for AI model responses.
    
    Features:
    - Multi-objective scoring (quality, cost, latency)
    - Response comparison and ranking
    - ELO-based model leaderboard
    - Metrics collection and analysis
    """
    
    # Default weights for multi-objective scoring
    DEFAULT_WEIGHTS = {
        'quality': 0.50,
        'cost_efficiency': 0.25,
        'latency': 0.25,
    }
    
    # Cost and latency benchmarks for normalization
    COST_BENCHMARK = 0.01      # $0.01 per request
    LATENCY_BENCHMARK = 1000   # 1000ms per request
    
    def __init__(
        self,
        quality_scorer: QualityScorer | None = None,
        elo_system: EloSystem | None = None,
        metrics_collector: MetricsCollector | None = None,
        weights: dict[str, float] | None = None,
    ):
        self.quality_scorer = quality_scorer or QualityScorer()
        self.elo_system = elo_system or EloSystem()
        self.metrics_collector = metrics_collector or MetricsCollector()
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        
        # Track evaluations for analysis
        self._evaluation_history: list[dict] = []
    
    async def evaluate(
        self, 
        result: ExecutionResult, 
        task: ClassifiedTask,
        mode: EvaluationMode = EvaluationMode.STANDARD
    ) -> EvaluatedResult:
        """
        Evaluate an execution result with multi-objective scoring.
        
        Args:
            result: Execution result to evaluate
            task: Original classified task
            mode: Evaluation mode (quick/standard/comprehensive)
            
        Returns:
            EvaluatedResult with detailed scores and metrics
        """
        request_id = task.original_request.request_id
        logger.debug(f"Evaluating result for request: {request_id}")
        
        # Score quality
        quality_metrics = await self.quality_scorer.score(result, task)
        
        # Calculate multi-objective score
        mo_score = self._calculate_multi_objective_score(
            quality_metrics, result, task
        )
        
        # Update ELO ratings
        elo_deltas = self._update_model_ratings(result, mo_score)
        
        # Collect metrics
        self._collect_metrics(result, task, quality_metrics, mo_score)
        
        # Record for history
        self._evaluation_history.append({
            'request_id': request_id,
            'timestamp': datetime.now().isoformat(),
            'quality': mo_score.quality,
            'cost_efficiency': mo_score.cost_efficiency,
            'latency_score': mo_score.latency_score,
            'overall': mo_score.overall,
            'strategy': result.strategy_used.value,
            'models': result.models_used,
        })
        
        # Build evaluated result
        evaluated = EvaluatedResult(
            execution_result=result,
            quality_score=mo_score.overall,
            elo_deltas=elo_deltas,
            metrics={
                # Quality breakdown
                'coherence': quality_metrics.coherence,
                'relevance': quality_metrics.relevance,
                'completeness': quality_metrics.completeness,
                'accuracy': quality_metrics.accuracy,
                'quality_overall': quality_metrics.overall,
                
                # Multi-objective scores
                'cost_efficiency': mo_score.cost_efficiency,
                'latency_score': mo_score.latency_score,
                'multi_objective_score': mo_score.overall,
                
                # Raw metrics
                'latency_ms': result.total_latency_ms,
                'cost': result.total_cost,
                'tokens': result.total_tokens,
                
                # Weights used
                'evaluation_weights': self.weights.copy(),
            },
        )
        
        logger.info(
            f"Evaluation complete: quality={mo_score.quality:.2f}, "
            f"latency={result.total_latency_ms}ms, cost=${result.total_cost:.4f}"
        )
        
        return evaluated
    
    async def compare_responses(
        self,
        results: list[tuple[str, ExecutionResult]],
        task: ClassifiedTask,
    ) -> ComparisonResult:
        """
        Compare multiple responses and determine the best one.
        
        Args:
            results: List of (model_id, result) tuples
            task: Original task for context
            
        Returns:
            ComparisonResult with rankings and scores
        """
        if not results:
            raise ValueError("No results to compare")
        
        if len(results) == 1:
            model_id, result = results[0]
            quality = await self.quality_scorer.score(result, task)
            score = self._calculate_multi_objective_score(quality, result, task)
            return ComparisonResult(
                winner=model_id,
                rankings=[(model_id, score.overall)],
                scores={model_id: score},
                comparison_method="single",
                confidence=1.0,
            )
        
        # Evaluate each response
        scores: dict[str, MultiObjectiveScore] = {}
        for model_id, result in results:
            quality = await self.quality_scorer.score(result, task)
            scores[model_id] = self._calculate_multi_objective_score(
                quality, result, task
            )
        
        # Rank by overall score
        rankings = sorted(
            [(mid, s.overall) for mid, s in scores.items()],
            key=lambda x: x[1],
            reverse=True
        )
        
        # Determine winner confidence
        if len(rankings) >= 2:
            score_diff = rankings[0][1] - rankings[1][1]
            confidence = min(1.0, 0.5 + score_diff * 2)
        else:
            confidence = 1.0
        
        # Update ELO based on comparison
        self._update_elo_from_comparison(rankings)
        
        return ComparisonResult(
            winner=rankings[0][0],
            rankings=rankings,
            scores=scores,
            comparison_method="multi_objective",
            confidence=confidence,
        )
    
    def select_best_response(
        self,
        responses: list[tuple[str, str, float, float, float]],
        weights: dict[str, float] | None = None
    ) -> tuple[str, str, dict[str, float]]:
        """
        Select best response from candidates based on weighted scoring.
        
        Args:
            responses: List of (model_id, response, quality, cost, latency_ms)
            weights: Custom weights (uses defaults if None)
            
        Returns:
            (best_model_id, best_response, scores_dict)
        """
        w = weights or self.weights
        
        best_score = -1
        best_model = None
        best_response = None
        all_scores = {}
        
        for model_id, response, quality, cost, latency_ms in responses:
            # Normalize cost and latency to [0-1] where higher is better
            cost_score = max(0, 1 - (cost / self.COST_BENCHMARK))
            latency_score = max(0, 1 - (latency_ms / self.LATENCY_BENCHMARK))
            
            # Calculate weighted score
            score = (
                w.get('quality', 0.5) * quality +
                w.get('cost_efficiency', 0.25) * cost_score +
                w.get('latency', 0.25) * latency_score
            )
            
            all_scores[model_id] = {
                'quality': quality,
                'cost_score': cost_score,
                'latency_score': latency_score,
                'overall': score,
            }
            
            if score > best_score:
                best_score = score
                best_model = model_id
                best_response = response
        
        return best_model, best_response, all_scores
    
    def _calculate_multi_objective_score(
        self,
        quality_metrics: QualityMetrics,
        result: ExecutionResult,
        task: ClassifiedTask
    ) -> MultiObjectiveScore:
        """Calculate multi-objective score combining quality, cost, latency."""
        # Quality score is from QualityScorer
        quality = quality_metrics.overall
        
        # Cost efficiency: lower cost = higher score
        # Normalized to [0-1] where benchmark cost gives 0.5
        cost_ratio = result.total_cost / self.COST_BENCHMARK
        cost_efficiency = max(0, min(1, 1 - (cost_ratio - 1) * 0.5))
        
        # Latency score: lower latency = higher score
        latency_ratio = result.total_latency_ms / self.LATENCY_BENCHMARK
        latency_score = max(0, min(1, 1 - (latency_ratio - 1) * 0.5))
        
        # Weighted overall score
        overall = (
            self.weights['quality'] * quality +
            self.weights['cost_efficiency'] * cost_efficiency +
            self.weights['latency'] * latency_score
        )
        
        return MultiObjectiveScore(
            quality=quality,
            cost_efficiency=cost_efficiency,
            latency_score=latency_score,
            overall=overall,
            quality_breakdown={
                'coherence': quality_metrics.coherence,
                'relevance': quality_metrics.relevance,
                'completeness': quality_metrics.completeness,
                'accuracy': quality_metrics.accuracy,
            }
        )
    
    def _update_model_ratings(
        self, 
        result: ExecutionResult,
        score: MultiObjectiveScore
    ) -> dict[str, float]:
        """Update ELO ratings based on evaluation."""
        elo_deltas = {}
        
        # For ensemble/cascade with multiple models, compare them
        if len(result.intermediate_results) > 1:
            model_scores = []
            for r in result.intermediate_results:
                # Use confidence as proxy for quality in intermediate results
                model_scores.append((r.model_id, r.confidence))
            
            if model_scores:
                elo_deltas = self.elo_system.update_from_quality_scores(model_scores)
        
        return elo_deltas
    
    def _update_elo_from_comparison(self, rankings: list[tuple[str, float]]) -> None:
        """Update ELO from pairwise comparisons in rankings."""
        for i in range(len(rankings)):
            for j in range(i + 1, len(rankings)):
                winner_id, winner_score = rankings[i]
                loser_id, loser_score = rankings[j]
                
                score_diff = winner_score - loser_score
                if score_diff < 0.05:
                    # Draw
                    self.elo_system.update_ratings(winner_id, loser_id, is_draw=True)
                else:
                    self.elo_system.update_ratings(winner_id, loser_id)
    
    def _collect_metrics(
        self,
        result: ExecutionResult,
        task: ClassifiedTask,
        quality_metrics: QualityMetrics,
        mo_score: MultiObjectiveScore
    ) -> None:
        """Collect metrics for tracking."""
        request_metrics = RequestMetrics(
            request_id=task.original_request.request_id,
            timestamp=datetime.now(),
            total_latency_ms=result.total_latency_ms,
            model_latencies={
                r.model_id: getattr(r, 'latency_ms', 0)
                for r in result.intermediate_results
            },
            total_cost=result.total_cost,
            total_tokens=result.total_tokens,
            quality_score=mo_score.overall,
            strategy_used=result.strategy_used.value,
            models_used=result.models_used,
        )
        self.metrics_collector.record(request_metrics)
    
    def update_weights(self, new_weights: dict[str, float]) -> None:
        """Update evaluation weights (for learning)."""
        self.weights.update(new_weights)
        # Normalize
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}
    
    def get_leaderboard(self) -> list[dict]:
        """Get model leaderboard sorted by ELO."""
        ratings = self.elo_system.get_leaderboard()
        return [
            {
                'rank': i + 1,
                'model_id': r.model_id,
                'rating': round(r.rating, 1),
                'games': r.games_played,
                'win_rate': f"{r.win_rate:.1%}",
            }
            for i, r in enumerate(ratings)
        ]
    
    def get_statistics(self) -> dict:
        """Get comprehensive evaluation statistics."""
        return {
            'summary': self.metrics_collector.get_summary(),
            'by_strategy': self.metrics_collector.get_strategy_stats(),
            'leaderboard': self.get_leaderboard(),
            'evaluation_count': len(self._evaluation_history),
            'current_weights': self.weights.copy(),
        }
    
    def get_evaluation_trends(self, window: int = 10) -> dict[str, list[float]]:
        """Get recent evaluation trends."""
        recent = self._evaluation_history[-window:]
        return {
            'quality': [e['quality'] for e in recent],
            'cost_efficiency': [e['cost_efficiency'] for e in recent],
            'latency_score': [e['latency_score'] for e in recent],
            'overall': [e['overall'] for e in recent],
        }
