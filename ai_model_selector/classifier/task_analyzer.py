"""Task feature extraction and analysis."""
import re
from dataclasses import dataclass
from typing import Any

from ..shared.types import TaskRequest


@dataclass
class TaskFeatures:
    """Extracted features from a task."""
    word_count: int
    has_code: bool
    has_questions: bool
    language_detected: str
    keywords: list[str]
    entities: list[str]
    sentiment: str  # positive, negative, neutral
    formality: str  # formal, informal


class TaskAnalyzer:
    """Analyzes task requests to extract features."""
    
    # Code detection patterns
    CODE_PATTERNS = [
        r'```[\s\S]*?```',  # Markdown code blocks
        r'def\s+\w+\s*\(',  # Python functions
        r'function\s+\w+\s*\(',  # JS functions
        r'class\s+\w+',  # Class definitions
        r'\w+\s*=\s*\{',  # Object assignments
        r'import\s+\w+',  # Import statements
    ]
    
    # Technical keywords
    TECH_KEYWORDS = [
        'api', 'database', 'server', 'function', 'class', 'algorithm',
        'deploy', 'docker', 'kubernetes', 'aws', 'cloud', 'git',
        'test', 'debug', 'error', 'exception', 'bug', 'fix'
    ]
    
    def analyze(self, request: TaskRequest) -> TaskFeatures:
        """
        Extract features from a task request.
        
        Args:
            request: The task request to analyze
            
        Returns:
            Extracted task features
        """
        text = request.prompt
        if request.context:
            text += " " + request.context
        
        text_lower = text.lower()
        
        return TaskFeatures(
            word_count=self._count_words(text),
            has_code=self._detect_code(text),
            has_questions=self._detect_questions(text),
            language_detected=self._detect_language(text),
            keywords=self._extract_keywords(text_lower),
            entities=self._extract_entities(text),
            sentiment=self._analyze_sentiment(text_lower),
            formality=self._analyze_formality(text),
        )
    
    def _count_words(self, text: str) -> int:
        """Count words in text."""
        return len(text.split())
    
    def _detect_code(self, text: str) -> bool:
        """Detect if text contains code."""
        for pattern in self.CODE_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _detect_questions(self, text: str) -> bool:
        """Detect if text contains questions."""
        question_indicators = ['?', 'what', 'how', 'why', 'when', 'where', 'who', 'which']
        text_lower = text.lower()
        return any(ind in text_lower for ind in question_indicators)
    
    def _detect_language(self, text: str) -> str:
        """Simple language detection (placeholder for more sophisticated detection)."""
        # TODO: Use langdetect or similar library
        spanish_words = ['el', 'la', 'los', 'las', 'de', 'en', 'que', 'y', 'es']
        text_lower = text.lower()
        spanish_count = sum(1 for w in spanish_words if f' {w} ' in f' {text_lower} ')
        return 'es' if spanish_count > 2 else 'en'
    
    def _extract_keywords(self, text: str) -> list[str]:
        """Extract technical keywords from text."""
        found = []
        for keyword in self.TECH_KEYWORDS:
            if keyword in text:
                found.append(keyword)
        return found
    
    def _extract_entities(self, text: str) -> list[str]:
        """Extract named entities (placeholder)."""
        # TODO: Use spaCy or similar for NER
        entities = []
        # Simple pattern: capitalized words not at start of sentence
        words = text.split()
        for i, word in enumerate(words):
            if i > 0 and word[0].isupper() and word.isalpha():
                entities.append(word)
        return list(set(entities))[:10]
    
    def _analyze_sentiment(self, text: str) -> str:
        """Simple sentiment analysis."""
        positive = ['good', 'great', 'excellent', 'love', 'best', 'amazing']
        negative = ['bad', 'error', 'fail', 'wrong', 'issue', 'problem', 'bug']
        
        pos_count = sum(1 for w in positive if w in text)
        neg_count = sum(1 for w in negative if w in text)
        
        if pos_count > neg_count:
            return 'positive'
        elif neg_count > pos_count:
            return 'negative'
        return 'neutral'
    
    def _analyze_formality(self, text: str) -> str:
        """Analyze text formality."""
        informal_indicators = ['hey', 'gonna', 'wanna', 'lol', 'btw', '!', 'plz', 'thx']
        informal_count = sum(1 for ind in informal_indicators if ind in text.lower())
        return 'informal' if informal_count > 1 else 'formal'
