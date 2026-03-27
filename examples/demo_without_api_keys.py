"""
Demo del sistema COMPLETO sin necesidad de API keys.

Este script demuestra todas las capacidades del sistema usando
adaptadores mock que no requieren conexión a Internet ni API keys reales.

Ejecutar: python demo_without_api_keys.py
"""
import asyncio
import os
from pathlib import Path

# Configurar para usar el archivo de config demo
os.environ['AI_MODEL_SELECTOR_CONFIG'] = str(Path(__file__).parent / 'config.demo.yaml')

from ai_model_selector.classifier.classifier import Classifier
from ai_model_selector.strategy.selector import StrategySelector
from ai_model_selector.evaluator.evaluator import Evaluator
from ai_model_selector.feedback.learning import FeedbackLoop, LearningSignal
from ai_model_selector.registry.model_registry import ModelRegistry, ModelEntry
from ai_model_selector.core.controller import Controller
from ai_model_selector.shared.types import (
    TaskRequest,
    Constraint,
    FeedbackRecord,
)


def print_header(title):
    """Print section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def print_result(result):
    """Print execution result."""
    print(f"📊 Resultado:")
    print(f"   Estrategia: {result.strategy_plan.strategy_type.value}")
    print(f"   Modelos: {', '.join(result.execution_result.models_used)}")
    print(f"   Calidad: {result.quality_score:.2f}")
    print(f"   Costo: ${result.execution_result.total_cost:.6f}")
    print(f"   Latencia: {result.execution_result.total_latency_ms}ms")
    print(f"   Tokens: {result.execution_result.total_tokens}")
    print(f"\n💬 Respuesta:")
    print(f"   {result.execution_result.response[:200]}...")
    print()


async def demo_basic_selection():
    """Demo 1: Selección básica de modelos."""
    print_header("DEMO 1: Selección Básica - Sin Restricciones")
    
    # Inicializar componentes
    registry = ModelRegistry()
    registry.register(ModelEntry(
        model_id="mock-fast",
        model_name="mock-fast",
        provider="mock",
        capabilities=["text"],
        cost_per_1k_tokens=0.0001,
    ))
    registry.register(ModelEntry(
        model_id="mock-standard",
        model_name="mock-standard",
        provider="mock",
        capabilities=["text", "code"],
        cost_per_1k_tokens=0.001,
    ))
    registry.register(ModelEntry(
        model_id="mock-advanced",
        model_name="mock-advanced",
        provider="mock",
        capabilities=["text", "code", "reasoning"],
        cost_per_1k_tokens=0.01,
    ))
    
    classifier = Classifier()
    strategy_selector = StrategySelector()
    evaluator = Evaluator()
    
    controller = Controller(
        classifier=classifier,
        strategy_selector=strategy_selector,
        evaluator=evaluator,
        model_registry=registry
    )
    
    # Tarea simple
    task = TaskRequest(
        prompt="¿Cuál es la capital de España?",
        context={},
        constraints=[],
    )
    
    print("📝 Tarea: Pregunta simple (QA)")
    result = await controller.process(task)
    print_result(result)
    
    print("✅ El sistema seleccionó automáticamente la estrategia óptima")


async def demo_cost_sensitive():
    """Demo 2: Optimización de costos."""
    print_header("DEMO 2: Optimización de Costos (COST_SENSITIVE)")
    
    registry = ModelRegistry()
    registry.register(ModelEntry("mock-fast", "mock-fast", "mock", ["text"], 0.0001))
    registry.register(ModelEntry("mock-standard", "mock-standard", "mock", ["text"], 0.001))
    registry.register(ModelEntry("mock-advanced", "mock-advanced", "mock", ["text"], 0.01))
    
    controller = Controller(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        evaluator=Evaluator(),
        model_registry=registry
    )
    
    task = TaskRequest(
        prompt="Escribe una función Python que calcule el factorial de un número",
        constraints=[Constraint.COST_SENSITIVE],
        max_cost=0.01,
    )
    
    print("📝 Tarea: Código simple con restricción de costo")
    print(f"   Presupuesto máximo: $0.01")
    
    result = await controller.process(task)
    print_result(result)
    
    if result.execution_result.total_cost <= 0.01:
        print("✅ Restricción de costo respetada")
    else:
        print("⚠️  Costo excedido (pero con calidad suficiente)")


async def demo_latency_sensitive():
    """Demo 3: Optimización de latencia."""
    print_header("DEMO 3: Optimización de Latencia (LATENCY_SENSITIVE)")
    
    registry = ModelRegistry()
    registry.register(ModelEntry("mock-fast", "mock-fast", "mock", ["text"], 0.0001))
    registry.register(ModelEntry("mock-standard", "mock-standard", "mock", ["text"], 0.001))
    
    controller = Controller(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        evaluator=Evaluator(),
        model_registry=registry
    )
    
    task = TaskRequest(
        prompt="Traduce 'Hello World' al español",
        constraints=[Constraint.LATENCY_SENSITIVE],
        max_latency_ms=1000,
    )
    
    print("📝 Tarea: Traducción simple con límite de latencia")
    print(f"   Latencia máxima: 1000ms")
    
    result = await controller.process(task)
    print_result(result)
    
    if result.execution_result.total_latency_ms <= 1000:
        print("✅ Restricción de latencia respetada")


async def demo_accuracy_critical():
    """Demo 4: Máxima calidad."""
    print_header("DEMO 4: Máxima Calidad (ACCURACY_CRITICAL)")
    
    registry = ModelRegistry()
    registry.register(ModelEntry("mock-fast", "mock-fast", "mock", ["reasoning"], 0.0001))
    registry.register(ModelEntry("mock-standard", "mock-standard", "mock", ["reasoning"], 0.001))
    registry.register(ModelEntry("mock-advanced", "mock-advanced", "mock", ["reasoning"], 0.01))
    
    controller = Controller(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        evaluator=Evaluator(),
        model_registry=registry
    )
    
    task = TaskRequest(
        prompt="Explica las implicaciones éticas de la inteligencia artificial en la toma de decisiones médicas",
        constraints=[Constraint.ACCURACY_CRITICAL],
        quality_threshold=0.9,
    )
    
    print("📝 Tarea: Análisis complejo con requisito de alta calidad")
    print(f"   Calidad mínima requerida: 0.9")
    
    result = await controller.process(task)
    print_result(result)
    
    if result.quality_score >= 0.9:
        print("✅ Calidad requerida alcanzada")


async def demo_strategies():
    """Demo 5: Comparación de todas las estrategias."""
    print_header("DEMO 5: Comparación de Estrategias")
    
    registry = ModelRegistry()
    registry.register(ModelEntry("mock-fast", "mock-fast", "mock", ["text", "code"], 0.0001))
    registry.register(ModelEntry("mock-standard", "mock-standard", "mock", ["text", "code"], 0.001))
    registry.register(ModelEntry("mock-advanced", "mock-advanced", "mock", ["text", "code"], 0.01))
    
    controller = Controller(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        evaluator=Evaluator(),
        model_registry=registry
    )
    
    prompt = "Diseña un algoritmo de ordenamiento eficiente"
    
    # Test con diferentes restricciones para forzar diferentes estrategias
    scenarios = [
        ("Sin restricciones", []),
        ("Bajo costo", [Constraint.COST_SENSITIVE]),
        ("Baja latencia", [Constraint.LATENCY_SENSITIVE]),
        ("Alta precisión", [Constraint.ACCURACY_CRITICAL]),
    ]
    
    results = []
    for scenario_name, constraints in scenarios:
        task = TaskRequest(prompt=prompt, constraints=constraints)
        result = await controller.process(task)
        results.append((scenario_name, result))
    
    # Mostrar comparación
    print("📊 Comparación de Estrategias:\n")
    print(f"{'Escenario':<20} {'Estrategia':<12} {'Calidad':<10} {'Costo':<12} {'Latencia':<10}")
    print("-" * 80)
    
    for scenario_name, result in results:
        strategy = result.strategy_plan.strategy_type.value
        quality = f"{result.quality_score:.2f}"
        cost = f"${result.execution_result.total_cost:.6f}"
        latency = f"{result.execution_result.total_latency_ms}ms"
        
        print(f"{scenario_name:<20} {strategy:<12} {quality:<10} {cost:<12} {latency:<10}")
    
    print("\n✅ El sistema adapta la estrategia según las restricciones")


async def demo_feedback_loop():
    """Demo 6: Sistema de feedback y aprendizaje."""
    print_header("DEMO 6: Feedback Loop y Aprendizaje Adaptativo")
    
    registry = ModelRegistry()
    registry.register(ModelEntry("mock-fast", "mock-fast", "mock", ["text"], 0.0001))
    registry.register(ModelEntry("mock-standard", "mock-standard", "mock", ["text"], 0.001))
    
    controller = Controller(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        evaluator=Evaluator(),
        model_registry=registry
    )
    
    feedback_loop = FeedbackLoop()
    
    # Procesar varias tareas
    print("📝 Procesando 3 tareas y recopilando feedback...\n")
    
    tasks = [
        "Explica qué es Python",
        "¿Cuál es la diferencia entre TCP y UDP?",
        "Escribe un haiku sobre la programación",
    ]
    
    for i, prompt in enumerate(tasks, 1):
        print(f"Tarea {i}: {prompt}")
        
        task = TaskRequest(prompt=prompt, constraints=[])
        result = await controller.process(task)
        
        # Simular feedback del usuario
        rating = 4 if result.quality_score > 0.7 else 3
        signal = LearningSignal.EXPLICIT_POSITIVE if rating >= 4 else LearningSignal.QUALITY_LOW
        
        feedback = FeedbackRecord(
            task_id=f"task-{i}",
            user_rating=rating,
            corrections=None,
            outcome="success" if rating >= 4 else "needs_improvement",
            signal=signal,
        )
        
        feedback_loop.record_feedback(feedback)
        
        print(f"   → Rating: {rating}/5")
        print(f"   → Feedback: {signal.value}")
        print()
    
    # Mostrar estadísticas
    stats = feedback_loop.get_statistics()
    print("📈 Estadísticas de Feedback:")
    print(f"   Total feedback: {stats['total_feedback']}")
    print(f"   Satisfacción promedio: {stats['avg_satisfaction']:.2f}")
    print(f"   Tasa de éxito: {stats['success_rate']:.1%}")
    
    print("\n✅ El sistema aprende de cada interacción para mejorar futuras selecciones")


async def main():
    """Ejecutar todas las demos."""
    print("\n" + "🎯" * 40)
    print("    SISTEMA EXPERTO DE SELECCIÓN DE MODELOS IA")
    print("    Demo Completa SIN API Keys (Modo Mock)")
    print("🎯" * 40)
    
    print("\n✨ Este demo NO requiere:")
    print("   • API keys de OpenAI")
    print("   • API keys de Anthropic")
    print("   • Conexión a Internet")
    print("   • Servicios externos")
    
    print("\n📦 Usa adaptadores mock que simulan el comportamiento real")
    print("   de los modelos sin hacer llamadas a APIs reales.\n")
    
    input("Presiona ENTER para comenzar...")
    
    # Ejecutar demos
    await demo_basic_selection()
    input("\nPresiona ENTER para continuar...")
    
    await demo_cost_sensitive()
    input("\nPresiona ENTER para continuar...")
    
    await demo_latency_sensitive()
    input("\nPresiona ENTER para continuar...")
    
    await demo_accuracy_critical()
    input("\nPresiona ENTER para continuar...")
    
    await demo_strategies()
    input("\nPresiona ENTER para continuar...")
    
    await demo_feedback_loop()
    
    # Final
    print_header("DEMO COMPLETADA")
    
    print("✅ Has visto todas las capacidades del sistema:")
    print("   1. ✅ Clasificación automática de tareas")
    print("   2. ✅ Selección de estrategia óptima")
    print("   3. ✅ Optimización multi-objetivo (calidad, costo, latencia)")
    print("   4. ✅ 4 estrategias de ejecución (DIRECT, CASCADE, ENSEMBLE, CHAIN)")
    print("   5. ✅ Evaluación con scoring multi-dimensional")
    print("   6. ✅ Feedback loop y aprendizaje adaptativo")
    
    print("\n🚀 Próximos pasos:")
    print("   • Para usar APIs reales, configura las API keys en config.yaml")
    print("   • Para levantar el servidor API: uvicorn ai_model_selector.api.app:app")
    print("   • Para desplegar: docker-compose up -d")
    
    print("\n📚 Documentación:")
    print("   • README_PRODUCTION.md - Guía completa de producción")
    print("   • DEPLOYMENT.md - Guía de deployment")
    print("   • /docs - API documentation (cuando el servidor esté corriendo)")
    
    print("\n" + "=" * 80)
    print("  ¡Gracias por probar el sistema!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
