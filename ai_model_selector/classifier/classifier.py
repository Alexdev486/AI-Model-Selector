"""
Main classifier that combines all classification components.

This module implements a multi-dimensional task classifier that analyzes
user inputs to determine domain, complexity, and task type for optimal
model selection.
"""
import logging
import re
from typing import Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from ..shared.types import TaskRequest, ClassifiedTask, Domain, Complexity, TaskType, Constraint
from ..shared.protocols import IClassifier
from .task_analyzer import TaskAnalyzer, TaskFeatures
from .complexity_estimator import ComplexityEstimator, ComplexityFactors
from .domain_detector import DomainDetector

logger = logging.getLogger(__name__)


# =============================================================================
# Classification Configuration
# =============================================================================

@dataclass
class ClassificationConfig:
    """Configuration for the classifier."""
    
    # Minimum confidence to trust classification
    min_confidence_threshold: float = 0.4
    
    # Weights for multi-signal fusion
    domain_weight: float = 0.35
    complexity_weight: float = 0.35
    task_type_weight: float = 0.30
    
    # LLM-based classification (future)
    use_llm_classifier: bool = False
    llm_model_id: Optional[str] = None


@dataclass
class ClassificationResult:
    """Detailed classification result with confidence scores."""
    
    domain: Domain
    domain_confidence: float
    domain_scores: dict[Domain, float]
    
    complexity: Complexity
    complexity_confidence: float
    complexity_factors: ComplexityFactors
    
    task_type: TaskType
    task_type_confidence: float
    task_type_scores: dict[TaskType, float]
    
    features: TaskFeatures
    
    # Derived signals
    requires_reasoning: bool = False
    requires_creativity: bool = False
    requires_precision: bool = False
    is_multi_step: bool = False
    estimated_output_length: str = "medium"  # short, medium, long


# =============================================================================
# Enhanced Classifier
# =============================================================================

class Classifier(IClassifier):
    """
    Production-ready task classifier.
    
    Classifies incoming requests on three dimensions:
    1. Domain: What area does this task belong to? (software, data, hardware, general)
    2. Complexity: How difficult is this task? (trivial → expert)
    3. Task Type: What kind of output is expected? (generation, analysis, QA, etc.)
    
    The classifier uses a combination of:
    - Keyword matching and pattern recognition
    - Statistical features (length, structure)
    - Heuristic rules tuned from production data
    - Optional LLM-based classification for ambiguous cases
    """
    
    # Patterns indicating multi-step reasoning
    MULTI_STEP_PATTERNS = [
        r'\b(first|then|after|finally|step\s*\d+)\b',
        r'\b(and\s+also|additionally|furthermore|moreover)\b',
        r'\b(compare|contrast|analyze\s+and)\b',
        r'\d+\.\s+\w+.*\n\s*\d+\.',  # Numbered lists
    ]
    
    # Patterns indicating creativity needed
    CREATIVITY_PATTERNS = [
        r'\b(creative|innovative|unique|original|novel)\b',
        r'\b(brainstorm|ideas?|suggest|propose)\b',
        r'\b(story|poem|narrative|fiction)\b',
        r'\b(design|architect|invent)\b',
    ]
    
    # Patterns indicating precision needed
    PRECISION_PATTERNS = [
        r'\b(exact|precise|accurate|correct)\b',
        r'\b(calculate|compute|measure)\b',
        r'\b(verify|validate|check|test)\b',
        r'\b(bug|error|fix|debug)\b',
    ]
    
    # Patterns indicating reasoning needed
    REASONING_PATTERNS = [
        r'\b(why|how\s+does|explain|reason)\b',
        r'\b(because|therefore|thus|hence)\b',
        r'\b(if.*then|cause|effect|implication)\b',
        r'\b(logic|deduce|infer|conclude)\b',
    ]
    
    def __init__(
        self,
        config: ClassificationConfig | None = None,
        task_analyzer: TaskAnalyzer | None = None,
        complexity_estimator: ComplexityEstimator | None = None,
        domain_detector: DomainDetector | None = None,
    ):
        self.config = config or ClassificationConfig()
        self.task_analyzer = task_analyzer or TaskAnalyzer()
        self.complexity_estimator = complexity_estimator or ComplexityEstimator()
        self.domain_detector = domain_detector or DomainDetector()
        
        # Compile patterns for efficiency
        self._multi_step_re = [re.compile(p, re.IGNORECASE) for p in self.MULTI_STEP_PATTERNS]
        self._creativity_re = [re.compile(p, re.IGNORECASE) for p in self.CREATIVITY_PATTERNS]
        self._precision_re = [re.compile(p, re.IGNORECASE) for p in self.PRECISION_PATTERNS]
        self._reasoning_re = [re.compile(p, re.IGNORECASE) for p in self.REASONING_PATTERNS]
    
    async def classify(self, request: TaskRequest) -> ClassifiedTask:
        """
        Classify a task request into domain, complexity, and task type.
        
        This is the main entry point for classification. It orchestrates
        all sub-classifiers and fuses their results.
        
        Args:
            request: The user's task request
            
        Returns:
            ClassifiedTask with all classification dimensions
        """
        logger.debug(f"Classifying request: {request.request_id}")
        
        # Step 1: Extract features from the input
        features = self.task_analyzer.analyze(request)
        
        # Step 2: Run all classifiers
        classification = self._classify_all_dimensions(request, features)
        
        # Step 3: Apply constraint-based adjustments
        classification = self._apply_constraint_adjustments(classification, request.constraints)
        
        # Step 4: Calculate overall confidence
        overall_confidence = self._calculate_overall_confidence(classification)
        
        # Step 5: Build feature dictionary for downstream components
        feature_dict = self._build_feature_dict(classification)
        
        # Step 6: Create the classified task
        classified = ClassifiedTask(
            original_request=request,
            domain=classification.domain,
            complexity=classification.complexity,
            task_type=classification.task_type,
            features=feature_dict,
            confidence=overall_confidence,
        )
        
        logger.info(
            f"Classified: domain={classification.domain.value}, "
            f"complexity={classification.complexity.value}, "
            f"type={classification.task_type.value}, "
            f"confidence={overall_confidence:.2f}, "
            f"multi_step={classification.is_multi_step}, "
            f"requires_reasoning={classification.requires_reasoning}"
        )
        
        return classified
    
    def _classify_all_dimensions(
        self, 
        request: TaskRequest, 
        features: TaskFeatures
    ) -> ClassificationResult:
        """Run all classification dimensions."""
        
        text = request.prompt
        if request.context:
            text += " " + request.context
        
        # Domain classification
        domain, domain_conf = self.domain_detector.detect_domain(features, request.prompt)
        domain_scores = self._get_domain_scores(features, request.prompt)
        
        # Complexity estimation
        complexity, complexity_factors = self.complexity_estimator.estimate(request, features)
        complexity_conf = self._calculate_complexity_confidence(complexity_factors)
        
        # Task type classification
        task_type, type_conf = self.domain_detector.detect_task_type(request.prompt, features)
        task_type_scores = self._get_task_type_scores(request.prompt, features)
        
        # Derived signals
        requires_reasoning = self._detect_reasoning_needed(text)
        requires_creativity = self._detect_creativity_needed(text)
        requires_precision = self._detect_precision_needed(text)
        is_multi_step = self._detect_multi_step(text)
        estimated_length = self._estimate_output_length(features, complexity)
        
        return ClassificationResult(
            domain=domain,
            domain_confidence=domain_conf,
            domain_scores=domain_scores,
            complexity=complexity,
            complexity_confidence=complexity_conf,
            complexity_factors=complexity_factors,
            task_type=task_type,
            task_type_confidence=type_conf,
            task_type_scores=task_type_scores,
            features=features,
            requires_reasoning=requires_reasoning,
            requires_creativity=requires_creativity,
            requires_precision=requires_precision,
            is_multi_step=is_multi_step,
            estimated_output_length=estimated_length,
        )
    
    def _get_domain_scores(self, features: TaskFeatures, prompt: str) -> dict[Domain, float]:
        """Get confidence scores for each domain."""
        prompt_lower = prompt.lower()
        scores = {d: 0.0 for d in Domain}
        
        # Use domain detector's keyword lists
        for domain, keywords in self.domain_detector.DOMAIN_KEYWORDS.items():
            for kw in keywords:
                if kw in prompt_lower:
                    scores[domain] += 1.0
        
        # Normalize
        total = sum(scores.values()) + 1e-6
        return {d: s / total for d, s in scores.items()}
    
    def _get_task_type_scores(self, prompt: str, features: TaskFeatures) -> dict[TaskType, float]:
        """Get confidence scores for each task type."""
        prompt_lower = prompt.lower()
        scores = {t: 0.0 for t in TaskType}
        
        for task_type, indicators in self.domain_detector.TASK_TYPE_INDICATORS.items():
            for ind in indicators:
                if ind in prompt_lower:
                    scores[task_type] += 1.0
        
        # Boost based on features
        if features.has_code:
            scores[TaskType.CODE] += 2.0
        if features.has_questions:
            scores[TaskType.QA] += 1.0
        
        # Normalize
        total = sum(scores.values()) + 1e-6
        return {t: s / total for t, s in scores.items()}
    
    def _calculate_complexity_confidence(self, factors: ComplexityFactors) -> float:
        """Calculate confidence in complexity estimation."""
        # Higher total score = more signals = more confidence
        signal_strength = factors.total
        # But also check for agreement between factors
        factor_values = [factors.length_score, factors.code_score, 
                        factors.keyword_score, factors.context_score]
        variance = sum((v - factors.total) ** 2 for v in factor_values) / len(factor_values)
        agreement = 1.0 - min(variance, 1.0)
        
        return (signal_strength + agreement) / 2
    
    def _detect_reasoning_needed(self, text: str) -> bool:
        """Detect if task requires reasoning capabilities."""
        return any(pattern.search(text) for pattern in self._reasoning_re)
    
    def _detect_creativity_needed(self, text: str) -> bool:
        """Detect if task requires creative output."""
        return any(pattern.search(text) for pattern in self._creativity_re)
    
    def _detect_precision_needed(self, text: str) -> bool:
        """Detect if task requires high precision."""
        return any(pattern.search(text) for pattern in self._precision_re)
    
    def _detect_multi_step(self, text: str) -> bool:
        """Detect if task involves multiple steps."""
        return any(pattern.search(text) for pattern in self._multi_step_re)
    
    def _estimate_output_length(self, features: TaskFeatures, complexity: Complexity) -> str:
        """Estimate expected output length."""
        if complexity in (Complexity.TRIVIAL, Complexity.SIMPLE):
            return "short"
        elif complexity == Complexity.MODERATE:
            return "medium"
        else:
            return "long"
    
    def _apply_constraint_adjustments(
        self, 
        classification: ClassificationResult,
        constraints: list[Constraint]
    ) -> ClassificationResult:
        """
        Adjust classification based on user constraints.
        
        Constraints can override or influence classification decisions.
        """
        # If accuracy critical, bump complexity up if borderline
        if Constraint.ACCURACY_CRITICAL in constraints:
            if classification.complexity == Complexity.SIMPLE:
                classification.complexity = Complexity.MODERATE
            classification.requires_precision = True
        
        return classification
    
    def _calculate_overall_confidence(self, classification: ClassificationResult) -> float:
        """Calculate weighted overall confidence score."""
        return (
            classification.domain_confidence * self.config.domain_weight +
            classification.complexity_confidence * self.config.complexity_weight +
            classification.task_type_confidence * self.config.task_type_weight
        )
    
    def _build_feature_dict(self, classification: ClassificationResult) -> dict[str, Any]:
        """Build feature dictionary for downstream use."""
        return {
            # Basic features
            'word_count': classification.features.word_count,
            'has_code': classification.features.has_code,
            'has_questions': classification.features.has_questions,
            'language': classification.features.language_detected,
            'keywords': classification.features.keywords,
            'sentiment': classification.features.sentiment,
            
            # Complexity breakdown
            'complexity_factors': {
                'length': classification.complexity_factors.length_score,
                'code': classification.complexity_factors.code_score,
                'keywords': classification.complexity_factors.keyword_score,
                'context': classification.complexity_factors.context_score,
                'total': classification.complexity_factors.total,
            },
            
            # Confidence scores
            'domain_confidence': classification.domain_confidence,
            'domain_scores': {d.value: s for d, s in classification.domain_scores.items()},
            'type_confidence': classification.task_type_confidence,
            'type_scores': {t.value: s for t, s in classification.task_type_scores.items()},
            
            # Derived signals (important for strategy selection)
            'requires_reasoning': classification.requires_reasoning,
            'requires_creativity': classification.requires_creativity,
            'requires_precision': classification.requires_precision,
            'is_multi_step': classification.is_multi_step,
            'estimated_output_length': classification.estimated_output_length,
        }
    
    # =========================================================================
    # LLM-based Classification (for future use)
    # =========================================================================
    
    async def classify_with_llm(self, request: TaskRequest) -> ClassifiedTask:
        """
        Use an LLM to classify ambiguous or complex inputs.
        
        This is a fallback for when heuristic classification has low confidence.
        """
        # TODO: Implement LLM-based classification
        # Would call a small, fast model with a structured prompt:
        # "Classify this task: {prompt}
        #  Domain: [software|hardware|data|general]
        #  Complexity: [trivial|simple|moderate|complex|expert]
        #  TaskType: [generation|analysis|transformation|qa|reasoning|code]"
        
        # For now, fall back to heuristic classification
        return await self.classify(request)
