"""
AI Model Selector - Ejemplo Principal

Este script demuestra cómo usar el sistema para:
1. Analizar diferentes tipos de tareas
2. Obtener la recomendación del modelo óptimo
3. Ver POR QUÉ se eligió ese modelo
4. Ejecutar y evaluar la respuesta

Ejecutar: python -m examples.main_example
  (desde la raíz del proyecto)
"""
import asyncio
from ai_model_selector import AIModelSelector, TaskRequest, Constraint
from ai_model_selector.classifier.classifier import Classifier
from ai_model_selector.strategy.selector import StrategySelector
from ai_model_selector.evaluator.evaluator import Evaluator
from ai_model_selector.registry.model_registry import ModelRegistry
from ai_model_selector.executor.direct_executor import DirectExecutor
from ai_model_selector.core.selector import SelectorConfig


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


async def example_basic_selection():
    """Ejemplo 1: Selección básica de modelo."""
    print_header("EJEMPLO 1: Selección Básica")
    
    # Crear el selector
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
        config=SelectorConfig(verbose=False),
    )
    
    # Tarea simple
    result = await selector.select(TaskRequest(
        prompt="¿Cuál es la capital de Francia?",
    ))
    
    # Mostrar resultado con recomendación
    print(result.summary())
    
    return result


async def example_code_task():
    """Ejemplo 2: Tarea de código con optimización de costo."""
    print_header("EJEMPLO 2: Código con Optimización de Costo")
    
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
    )
    
    result = await selector.select(TaskRequest(
        prompt="Escribe una función Python que calcule el factorial de un número usando recursión",
        constraints=[Constraint.COST_SENSITIVE],
        max_cost=0.01,
    ))
    
    print(result.summary())
    
    # Mostrar alternativas
    print("\n📋 Modelos Alternativos:")
    for alt in result.recommendation.alternatives:
        print(f"   • {alt['name']} ({alt['provider']}) - {alt['reason']}")
    
    return result


async def example_complex_analysis():
    """Ejemplo 3: Análisis complejo con máxima precisión."""
    print_header("EJEMPLO 3: Análisis Complejo (Precisión Crítica)")
    
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
    )
    
    result = await selector.select(TaskRequest(
        prompt="""Analiza las ventajas y desventajas de usar microservicios vs 
        arquitectura monolítica, considerando escalabilidad, mantenimiento, 
        costos operacionales y complejidad del equipo de desarrollo.""",
        constraints=[Constraint.ACCURACY_CRITICAL],
    ))
    
    print(result.summary())
    
    # Mostrar fortalezas del modelo elegido
    print("\n💪 Fortalezas del modelo seleccionado:")
    for strength in result.recommendation.strengths:
        print(f"   ✓ {strength}")
    
    return result


async def example_fast_response():
    """Ejemplo 4: Respuesta rápida con baja latencia."""
    print_header("EJEMPLO 4: Respuesta Rápida (Latencia Mínima)")
    
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
    )
    
    result = await selector.select(TaskRequest(
        prompt="Traduce 'Hello, how are you?' al español",
        constraints=[Constraint.LATENCY_SENSITIVE],
        max_latency_ms=500,
    ))
    
    print(result.summary())
    
    return result


async def example_only_recommendation():
    """Ejemplo 5: Solo obtener recomendación sin ejecutar."""
    print_header("EJEMPLO 5: Solo Recomendación (Sin Ejecutar)")
    
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
    )
    
    # Solo obtener la recomendación
    recommendation = await selector.recommend(TaskRequest(
        prompt="Diseña un sistema de caché distribuido para una aplicación web de alta concurrencia",
    ))
    
    print("🎯 RECOMENDACIÓN DE MODELO")
    print("-" * 50)
    print(recommendation)
    print()
    print("📋 Alternativas disponibles:")
    for alt in recommendation.alternatives:
        print(f"   • {alt['name']}: {alt['reason']}")
    
    return recommendation


async def example_debugging():
    """Ejemplo 6: Tarea de debugging."""
    print_header("EJEMPLO 6: Debugging de Código")
    
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
    )
    
    result = await selector.select(TaskRequest(
        prompt="""¿Por qué este código da un error?
        
```python
def divide(a, b):
    return a / b

result = divide(10, 0)
print(result)
```""",
    ))
    
    print(result.summary())
    
    return result


async def main():
    """Ejecutar todos los ejemplos."""
    print("\n" + "🎯" * 35)
    print("    AI MODEL SELECTOR - EJEMPLOS")
    print("    Sistema de Selección Inteligente de Modelos")
    print("🎯" * 35)
    
    print("\n✨ Este sistema analiza tu tarea y recomienda el MEJOR modelo,")
    print("   explicando POR QUÉ es la mejor opción.\n")
    
    input("Presiona ENTER para comenzar...")
    
    # Ejecutar ejemplos
    await example_basic_selection()
    input("\nPresiona ENTER para continuar...")
    
    await example_code_task()
    input("\nPresiona ENTER para continuar...")
    
    await example_complex_analysis()
    input("\nPresiona ENTER para continuar...")
    
    await example_fast_response()
    input("\nPresiona ENTER para continuar...")
    
    await example_only_recommendation()
    input("\nPresiona ENTER para continuar...")
    
    await example_debugging()
    
    # Resumen final
    print_header("RESUMEN")
    
    print("✅ Ejemplos completados:")
    print("   1. ✓ Selección básica (QA simple)")
    print("   2. ✓ Código con optimización de costo")
    print("   3. ✓ Análisis complejo con máxima precisión")
    print("   4. ✓ Respuesta rápida con baja latencia")
    print("   5. ✓ Solo recomendación (sin ejecutar)")
    print("   6. ✓ Debugging de código")
    
    print("\n🎯 El sistema demostró:")
    print("   • Clasificación automática de tareas")
    print("   • Recomendación de modelo con EXPLICACIÓN")
    print("   • Selección de estrategia óptima")
    print("   • Respeto de restricciones (costo, latencia, precisión)")
    print("   • Evaluación de calidad")
    
    print("\n📚 Para más información:")
    print("   • README.md - Guía de uso")
    print("   • docs/ARCHITECTURE.md - Documentación técnica")
    
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Ejemplos interrumpidos\n")
    except Exception as e:
        print(f"\n\n❌ Error: {e}\n")
        import traceback
        traceback.print_exc()
