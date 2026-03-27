"""
Tests con diferentes tipos de tareas para demostrar la clasificación.
"""
import pytest
from ai_model_selector.shared.types import TaskRequest, Constraint, Domain, Complexity, TaskType
from ai_model_selector.classifier import Classifier, TaskAnalyzer, ComplexityEstimator, DomainDetector


class TestDifferentTaskTypes:
    """Prueba el sistema con diferentes tipos de tareas."""
    
    @pytest.mark.asyncio
    async def test_simple_qa_task(self):
        """Prueba 1: Pregunta simple de QA."""
        print("\n" + "="*60)
        print("PRUEBA 1: Pregunta Simple (QA)")
        print("="*60)
        
        classifier = Classifier()
        task = TaskRequest(prompt="¿Cuál es la capital de España?")
        
        print(f"📝 Prompt: {task.prompt}")
        result = await classifier.classify(task)
        
        print(f"✅ Domain: {result.domain.value}")
        print(f"✅ Complexity: {result.complexity.value}")
        print(f"✅ Task Type: {result.task_type.value}")
        print(f"✅ Confidence: {result.confidence:.2f}")
        
        assert result.task_type == TaskType.QA
        assert result.complexity in (Complexity.TRIVIAL, Complexity.SIMPLE)
    
    @pytest.mark.asyncio
    async def test_simple_code_task(self):
        """Prueba 2: Código simple con restricción de costo."""
        print("\n" + "="*60)
        print("PRUEBA 2: Código Simple (COST_SENSITIVE)")
        print("="*60)
        
        classifier = Classifier()
        task = TaskRequest(
            prompt="Escribe una función Python que sume dos números",
            constraints=[Constraint.COST_SENSITIVE]
        )
        
        print(f"📝 Prompt: {task.prompt}")
        print(f"🔧 Restricciones: {[c.value for c in task.constraints]}")
        
        result = await classifier.classify(task)
        
        print(f"✅ Domain: {result.domain.value}")
        print(f"✅ Complexity: {result.complexity.value}")
        print(f"✅ Task Type: {result.task_type.value}")
        
        assert result.domain == Domain.SOFTWARE
        assert result.task_type == TaskType.GENERATION
    
    @pytest.mark.asyncio
    async def test_complex_code_refactoring(self):
        """Prueba 3: Refactorización compleja de código."""
        print("\n" + "="*60)
        print("PRUEBA 3: Refactorización Compleja")
        print("="*60)
        
        analyzer = TaskAnalyzer()
        estimator = ComplexityEstimator()
        
        task = TaskRequest(
            prompt="""Refactoriza este código para usar async/await:
            
```python
import requests

def fetch_data(urls):
    results = []
    for url in urls:
        response = requests.get(url)
        results.append(response.json())
    return results
```""",
            constraints=[Constraint.ACCURACY_CRITICAL]
        )
        
        print(f"📝 Prompt: Refactorización de código con async/await")
        print(f"🔧 Restricciones: {[c.value for c in task.constraints]}")
        
        features = analyzer.analyze(task)
        complexity, factors = estimator.estimate(task, features)
        
        print(f"\n📊 Características detectadas:")
        print(f"   • Palabras: {features.word_count}")
        print(f"   • Tiene código: {features.has_code}")
        print(f"   • Keywords: {', '.join(list(features.keywords)[:5])}")
        
        print(f"\n🎯 Complejidad: {complexity.value}")
        print(f"   • Score de código: {factors.code_score:.2f}")
        print(f"   • Score técnico: {factors.technical_score:.2f}")
        
        assert features.has_code is True
        assert complexity in (Complexity.MODERATE, Complexity.COMPLEX)
    
    @pytest.mark.asyncio
    async def test_technical_analysis(self):
        """Prueba 4: Análisis técnico complejo."""
        print("\n" + "="*60)
        print("PRUEBA 4: Análisis Técnico Complejo")
        print("="*60)
        
        classifier = Classifier()
        task = TaskRequest(
            prompt="Explica las ventajas y desventajas de usar microservicios vs monolitos, considerando escalabilidad, mantenimiento y costos",
            constraints=[Constraint.ACCURACY_CRITICAL]
        )
        
        print(f"📝 Prompt: {task.prompt[:60]}...")
        
        result = await classifier.classify(task)
        
        print(f"✅ Domain: {result.domain.value}")
        print(f"✅ Complexity: {result.complexity.value}")
        print(f"✅ Task Type: {result.task_type.value}")
        
        assert result.complexity in (Complexity.MODERATE, Complexity.COMPLEX)
        assert result.task_type in (TaskType.QA, TaskType.GENERATION)
    
    @pytest.mark.asyncio
    async def test_fast_response(self):
        """Prueba 5: Respuesta rápida con baja latencia."""
        print("\n" + "="*60)
        print("PRUEBA 5: Respuesta Rápida (LATENCY_SENSITIVE)")
        print("="*60)
        
        classifier = Classifier()
        task = TaskRequest(
            prompt="Hola",
            constraints=[Constraint.LATENCY_SENSITIVE],
            max_latency_ms=500
        )
        
        print(f"📝 Prompt: {task.prompt}")
        print(f"⏱️  Latencia máxima: {task.max_latency_ms}ms")
        
        result = await classifier.classify(task)
        
        print(f"✅ Complexity: {result.complexity.value}")
        print(f"✅ Task Type: {result.task_type.value}")
        
        assert result.complexity == Complexity.TRIVIAL
    
    @pytest.mark.asyncio
    async def test_debugging_task(self):
        """Prueba 6: Tarea de debugging."""
        print("\n" + "="*60)
        print("PRUEBA 6: Debugging/Troubleshooting")
        print("="*60)
        
        analyzer = TaskAnalyzer()
        detector = DomainDetector()
        
        task = TaskRequest(
            prompt="¿Por qué este código da un KeyError? data = {'name': 'John'}; print(data['age'])"
        )
        
        print(f"📝 Prompt: {task.prompt}")
        
        features = analyzer.analyze(task)
        task_type, confidence = detector.detect_task_type(task.prompt, features)
        
        print(f"✅ Tiene pregunta: {features.has_questions}")
        print(f"✅ Tiene código: {features.has_code}")
        print(f"✅ Task Type: {task_type.value}")
        
        assert features.has_questions is True
        assert features.has_code is True
        assert task_type == TaskType.QA
    
    @pytest.mark.asyncio
    async def test_math_reasoning(self):
        """Prueba 7: Razonamiento matemático."""
        print("\n" + "="*60)
        print("PRUEBA 7: Razonamiento Matemático")
        print("="*60)
        
        classifier = Classifier()
        task = TaskRequest(
            prompt="Resuelve este sistema de ecuaciones: 2x + 3y = 13, 4x - y = 5"
        )
        
        print(f"📝 Prompt: {task.prompt}")
        
        result = await classifier.classify(task)
        
        print(f"✅ Domain: {result.domain.value}")
        print(f"✅ Task Type: {result.task_type.value}")
        print(f"✅ Complexity: {result.complexity.value}")
        
        assert result.task_type in (TaskType.QA, TaskType.TRANSFORMATION)
    
    @pytest.mark.asyncio
    async def test_creative_generation(self):
        """Prueba 8: Generación creativa."""
        print("\n" + "="*60)
        print("PRUEBA 8: Generación Creativa")
        print("="*60)
        
        classifier = Classifier()
        task = TaskRequest(
            prompt="Escribe un poema corto sobre la inteligencia artificial"
        )
        
        print(f"📝 Prompt: {task.prompt}")
        
        result = await classifier.classify(task)
        
        print(f"✅ Task Type: {result.task_type.value}")
        print(f"✅ Complexity: {result.complexity.value}")
        print(f"✅ Domain: {result.domain.value}")
        
        assert result.task_type == TaskType.GENERATION
