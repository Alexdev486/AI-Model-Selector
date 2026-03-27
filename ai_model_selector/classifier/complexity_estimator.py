"""Complexity estimation for tasks."""
from dataclasses import dataclass

from ..shared.types import Complexity, TaskRequest
from .task_analyzer import TaskFeatures


@dataclass
class ComplexityFactors:
    """Factors contributing to complexity score."""
    length_score: float
    code_score: float
    keyword_score: float
    context_score: float
    total: float


class ComplexityEstimator:
    """Estimates task complexity based on features."""
    
    # Thresholds for complexity levels
    THRESHOLDS = {
        Complexity.TRIVIAL: 0.2,
        Complexity.SIMPLE: 0.4,
        Complexity.MODERATE: 0.6,
        Complexity.COMPLEX: 0.8,
        Complexity.EXPERT: 1.0,
    }
    
    # Weights for different factors
    WEIGHTS = {
        'length': 0.2,
        'code': 0.3,
        'keywords': 0.25,
        'context': 0.25,
    }
    
    def estimate(self, request: TaskRequest, features: TaskFeatures) -> tuple[Complexity, ComplexityFactors]:
        """
        Estimate task complexity.
        
        Args:
            request: Original task request
            features: Extracted task features
            
        Returns:
            Tuple of (complexity level, contributing factors)
        """
        factors = self._calculate_factors(request, features)
        complexity = self._score_to_complexity(factors.total)
        return complexity, factors
    
    def _calculate_factors(self, request: TaskRequest, features: TaskFeatures) -> ComplexityFactors:
        """Calculate individual complexity factors."""
        length_score = self._length_complexity(features.word_count)
        code_score = self._code_complexity(features)
        keyword_score = self._keyword_complexity(features.keywords)
        context_score = self._context_complexity(request)
        
        total = (
            length_score * self.WEIGHTS['length'] +
            code_score * self.WEIGHTS['code'] +
            keyword_score * self.WEIGHTS['keywords'] +
            context_score * self.WEIGHTS['context']
        )
        
        return ComplexityFactors(
            length_score=length_score,
            code_score=code_score,
            keyword_score=keyword_score,
            context_score=context_score,
            total=min(total, 1.0),
        )
    
    def _length_complexity(self, word_count: int) -> float:
        """Score based on prompt length."""
        if word_count < 20:
            return 0.1
        elif word_count < 50:
            return 0.3
        elif word_count < 100:
            return 0.5
        elif word_count < 200:
            return 0.7
        return 0.9
    
    def _code_complexity(self, features: TaskFeatures) -> float:
        """Score based on code presence."""
        if not features.has_code:
            return 0.2
        return 0.8
    
    def _keyword_complexity(self, keywords: list[str]) -> float:
        """Score based on technical keywords."""
        high_complexity_keywords = {'algorithm', 'deploy', 'kubernetes', 'architecture'}
        
        if not keywords:
            return 0.2
        
        high_count = sum(1 for k in keywords if k in high_complexity_keywords)
        if high_count > 0:
            return 0.8 + (0.1 * min(high_count, 2))
        return min(0.3 + (len(keywords) * 0.1), 0.7)
    
    def _context_complexity(self, request: TaskRequest) -> float:
        """Score based on context presence."""
        if not request.context:
            return 0.2
        context_length = len(request.context.split())
        if context_length > 500:
            return 0.9
        elif context_length > 200:
            return 0.7
        elif context_length > 50:
            return 0.5
        return 0.3
    
    def _score_to_complexity(self, score: float) -> Complexity:
        """Convert numeric score to complexity enum."""
        for level, threshold in self.THRESHOLDS.items():
            if score <= threshold:
                return level
        return Complexity.EXPERT
