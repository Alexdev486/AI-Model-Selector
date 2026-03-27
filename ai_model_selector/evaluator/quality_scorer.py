"""Quality scoring for model responses."""
import re
from dataclasses import dataclass
from typing import Any

from ..shared.types import ExecutionResult, ClassifiedTask


@dataclass
class QualityMetrics:
    """Quality metrics for a response."""
    coherence: float  # 0-1: How well-structured and logical
    relevance: float  # 0-1: How relevant to the prompt
    completeness: float  # 0-1: How complete the response is
    accuracy: float  # 0-1: Factual accuracy (estimated)
    overall: float  # Weighted average


class QualityScorer:
    """
    Scores the quality of model responses.
    
    Uses multiple heuristics and optionally LLM-as-judge.
    """
    
    def __init__(self, use_llm_judge: bool = False):
        self.use_llm_judge = use_llm_judge
        # Weights for different quality aspects
        self.weights = {
            'coherence': 0.25,
            'relevance': 0.35,
            'completeness': 0.25,
            'accuracy': 0.15,
        }
    
    async def score(self, result: ExecutionResult, task: ClassifiedTask) -> QualityMetrics:
        """
        Score the quality of an execution result.
        
        Args:
            result: Execution result to score
            task: Original classified task
            
        Returns:
            Quality metrics
        """
        response = result.response
        prompt = task.original_request.prompt
        
        # Calculate individual metrics
        coherence = self._score_coherence(response)
        relevance = self._score_relevance(response, prompt)
        completeness = self._score_completeness(response, task)
        accuracy = self._estimate_accuracy(response, task)
        
        # Calculate weighted overall score
        overall = (
            coherence * self.weights['coherence'] +
            relevance * self.weights['relevance'] +
            completeness * self.weights['completeness'] +
            accuracy * self.weights['accuracy']
        )
        
        return QualityMetrics(
            coherence=coherence,
            relevance=relevance,
            completeness=completeness,
            accuracy=accuracy,
            overall=overall,
        )
    
    def _score_coherence(self, response: str) -> float:
        """Score structural coherence of response."""
        if not response:
            return 0.0
        
        score = 0.5  # Base score
        
        # Check for structure (paragraphs, lists, etc.)
        paragraphs = response.split('\n\n')
        if len(paragraphs) > 1:
            score += 0.1
        
        # Check for code blocks (indicates structure)
        if '```' in response:
            score += 0.1
        
        # Check for bullet points or numbered lists
        if re.search(r'^\s*[-*•]\s', response, re.MULTILINE):
            score += 0.1
        if re.search(r'^\s*\d+\.\s', response, re.MULTILINE):
            score += 0.1
        
        # Penalize very short responses
        word_count = len(response.split())
        if word_count < 10:
            score -= 0.2
        elif word_count > 50:
            score += 0.1
        
        return min(1.0, max(0.0, score))
    
    def _score_relevance(self, response: str, prompt: str) -> float:
        """Score relevance of response to prompt."""
        if not response or not prompt:
            return 0.0
        
        # Extract keywords from prompt
        prompt_words = set(prompt.lower().split())
        response_words = set(response.lower().split())
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                      'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
                      'as', 'into', 'through', 'during', 'before', 'after', 'above',
                      'below', 'between', 'under', 'again', 'further', 'then', 'once',
                      'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either', 'neither',
                      'not', 'only', 'own', 'same', 'than', 'too', 'very', 'just'}
        
        prompt_keywords = prompt_words - stop_words
        
        # Calculate keyword overlap
        if not prompt_keywords:
            return 0.5
        
        overlap = prompt_keywords.intersection(response_words)
        overlap_ratio = len(overlap) / len(prompt_keywords)
        
        return min(1.0, overlap_ratio + 0.3)  # Base relevance + overlap
    
    def _score_completeness(self, response: str, task: ClassifiedTask) -> float:
        """Score completeness of response."""
        if not response:
            return 0.0
        
        score = 0.5
        word_count = len(response.split())
        
        # Expect longer responses for complex tasks
        expected_length = {
            'trivial': 20,
            'simple': 50,
            'moderate': 100,
            'complex': 200,
            'expert': 300,
        }
        
        expected = expected_length.get(task.complexity.value, 100)
        length_ratio = min(word_count / expected, 1.5)
        
        score += length_ratio * 0.3
        
        # Check if response addresses questions
        if task.features.get('has_questions'):
            # Look for answer indicators
            answer_indicators = ['because', 'therefore', 'this means', 'the answer', 'result']
            if any(ind in response.lower() for ind in answer_indicators):
                score += 0.1
        
        return min(1.0, max(0.0, score))
    
    def _estimate_accuracy(self, response: str, task: ClassifiedTask) -> float:
        """
        Estimate accuracy (placeholder - would use LLM-as-judge in production).
        """
        # Without actual verification, we use proxy signals
        score = 0.7  # Assume baseline accuracy
        
        # Penalize responses that seem uncertain
        uncertainty_phrases = ['i think', "i'm not sure", 'maybe', 'perhaps', 'possibly']
        uncertainty_count = sum(1 for p in uncertainty_phrases if p in response.lower())
        score -= uncertainty_count * 0.05
        
        # Boost if response contains structured data (code, lists)
        if '```' in response:
            score += 0.1
        
        return min(1.0, max(0.0, score))
