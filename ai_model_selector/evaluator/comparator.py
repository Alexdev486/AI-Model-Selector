"""Pairwise comparison for Arena evaluation."""
from dataclasses import dataclass
from typing import Optional

from ..shared.types import ModelResponse


@dataclass
class ComparisonResult:
    """Result of pairwise comparison."""
    model_a: str
    model_b: str
    winner: Optional[str]  # None for draw
    confidence: float
    reason: str


class PairwiseComparator:
    """
    Compares responses from two models.
    
    Uses multiple criteria to determine winner.
    """
    
    def __init__(self, quality_weight: float = 0.6, length_weight: float = 0.2, confidence_weight: float = 0.2):
        self.quality_weight = quality_weight
        self.length_weight = length_weight
        self.confidence_weight = confidence_weight
    
    def compare(
        self,
        response_a: ModelResponse,
        response_b: ModelResponse,
        quality_a: float,
        quality_b: float,
    ) -> ComparisonResult:
        """
        Compare two model responses.
        
        Args:
            response_a: First model response
            response_b: Second model response
            quality_a: Quality score for response A
            quality_b: Quality score for response B
            
        Returns:
            Comparison result indicating winner
        """
        scores = {
            response_a.model_id: 0.0,
            response_b.model_id: 0.0,
        }
        
        # Quality comparison
        if quality_a > quality_b:
            scores[response_a.model_id] += self.quality_weight
        elif quality_b > quality_a:
            scores[response_b.model_id] += self.quality_weight
        else:
            scores[response_a.model_id] += self.quality_weight / 2
            scores[response_b.model_id] += self.quality_weight / 2
        
        # Length comparison (prefer more complete responses, but not too long)
        len_a = len(response_a.content)
        len_b = len(response_b.content)
        
        # Sweet spot: 500-2000 characters
        def length_score(length: int) -> float:
            if length < 100:
                return 0.2
            elif length < 500:
                return 0.5 + (length / 1000)
            elif length < 2000:
                return 1.0
            else:
                return max(0.5, 1.0 - (length - 2000) / 5000)
        
        len_score_a = length_score(len_a)
        len_score_b = length_score(len_b)
        
        if len_score_a > len_score_b:
            scores[response_a.model_id] += self.length_weight
        elif len_score_b > len_score_a:
            scores[response_b.model_id] += self.length_weight
        else:
            scores[response_a.model_id] += self.length_weight / 2
            scores[response_b.model_id] += self.length_weight / 2
        
        # Confidence comparison
        if response_a.confidence > response_b.confidence:
            scores[response_a.model_id] += self.confidence_weight
        elif response_b.confidence > response_a.confidence:
            scores[response_b.model_id] += self.confidence_weight
        else:
            scores[response_a.model_id] += self.confidence_weight / 2
            scores[response_b.model_id] += self.confidence_weight / 2
        
        # Determine winner
        score_a = scores[response_a.model_id]
        score_b = scores[response_b.model_id]
        
        if abs(score_a - score_b) < 0.1:
            # Draw
            return ComparisonResult(
                model_a=response_a.model_id,
                model_b=response_b.model_id,
                winner=None,
                confidence=1.0 - abs(score_a - score_b),
                reason="Responses are comparable in quality"
            )
        
        winner = response_a.model_id if score_a > score_b else response_b.model_id
        confidence = abs(score_a - score_b) / (score_a + score_b)
        
        return ComparisonResult(
            model_a=response_a.model_id,
            model_b=response_b.model_id,
            winner=winner,
            confidence=confidence,
            reason=f"Winner scored {max(score_a, score_b):.2f} vs {min(score_a, score_b):.2f}"
        )
    
    async def llm_compare(
        self,
        response_a: ModelResponse,
        response_b: ModelResponse,
        prompt: str,
        judge_model: Optional[str] = None,
    ) -> ComparisonResult:
        """
        Use LLM as judge for comparison (placeholder).
        
        TODO: Implement actual LLM-as-judge
        """
        # Placeholder - would use an LLM to compare
        # For now, fall back to heuristic comparison
        return self.compare(response_a, response_b, 0.5, 0.5)
