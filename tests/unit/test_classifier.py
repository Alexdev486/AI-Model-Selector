"""Unit tests for the classifier module."""
import pytest
from ai_model_selector.shared.types import TaskRequest, Domain, Complexity, TaskType
from ai_model_selector.classifier import Classifier, TaskAnalyzer, ComplexityEstimator, DomainDetector


class TestTaskAnalyzer:
    """Tests for TaskAnalyzer."""
    
    def test_analyze_simple_prompt(self):
        analyzer = TaskAnalyzer()
        request = TaskRequest(prompt="Hello, how are you?")
        features = analyzer.analyze(request)
        
        assert features.word_count == 4
        assert features.has_questions is True
        assert features.has_code is False
    
    def test_detect_code_in_prompt(self):
        analyzer = TaskAnalyzer()
        request = TaskRequest(prompt="Fix this: ```python\ndef foo(): pass\n```")
        features = analyzer.analyze(request)
        
        assert features.has_code is True
    
    def test_extract_keywords(self):
        analyzer = TaskAnalyzer()
        request = TaskRequest(prompt="Deploy the API to the server using Docker")
        features = analyzer.analyze(request)
        
        assert 'api' in features.keywords
        assert 'server' in features.keywords
        assert 'deploy' in features.keywords


class TestComplexityEstimator:
    """Tests for ComplexityEstimator."""
    
    def test_trivial_task(self):
        estimator = ComplexityEstimator()
        analyzer = TaskAnalyzer()
        request = TaskRequest(prompt="Hi")
        features = analyzer.analyze(request)
        
        complexity, _ = estimator.estimate(request, features)
        assert complexity in (Complexity.TRIVIAL, Complexity.SIMPLE)
    
    def test_complex_task_with_code(self):
        estimator = ComplexityEstimator()
        analyzer = TaskAnalyzer()
        request = TaskRequest(
            prompt="Refactor this code to use async/await",
            context="```python\nimport requests\ndef fetch(): return requests.get(url)\n```" * 10
        )
        features = analyzer.analyze(request)
        
        complexity, factors = estimator.estimate(request, features)
        assert complexity in (Complexity.MODERATE, Complexity.COMPLEX, Complexity.EXPERT)
        assert factors.code_score > 0.5


class TestDomainDetector:
    """Tests for DomainDetector."""
    
    def test_detect_software_domain(self):
        detector = DomainDetector()
        analyzer = TaskAnalyzer()
        request = TaskRequest(prompt="Write a Python function to sort a list")
        features = analyzer.analyze(request)
        
        domain, confidence = detector.detect_domain(features, request.prompt)
        assert domain == Domain.SOFTWARE
    
    def test_detect_task_type(self):
        detector = DomainDetector()
        analyzer = TaskAnalyzer()
        request = TaskRequest(prompt="Why does this code fail?")
        features = analyzer.analyze(request)
        
        task_type, _ = detector.detect_task_type(request.prompt, features)
        assert task_type == TaskType.QA


@pytest.mark.asyncio
class TestClassifier:
    """Tests for main Classifier."""
    
    async def test_classify_complete_flow(self):
        classifier = Classifier()
        request = TaskRequest(prompt="Explain how neural networks work")
        
        classified = await classifier.classify(request)
        
        assert classified.original_request == request
        assert classified.domain is not None
        assert classified.complexity is not None
        assert classified.task_type is not None
        assert 0 <= classified.confidence <= 1
