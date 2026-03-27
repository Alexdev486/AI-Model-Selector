"""
Demo ultra-simple del sistema SIN API keys.

Este script ejecuta el flujo básico del sistema usando solo componentes mock.
NO requiere configuración, APIs ni servicios externos.

Ejecutar: python demo_simple.py
"""
import asyncio
import sys
sys.path.insert(0, '.')

print("\n" + "="*80)
print("  🎯 SISTEMA EXPERTO DE SELECCIÓN DE MODELOS IA")
print("  ✨ Demo SIN API Keys (Modo Mock)")
print("="*80)

print("\n✅ Este demo funciona SIN:")
print("   • OpenAI API key")
print("   • Anthropic API key")
print("   • Conexión a Internet")
print("   • Servicios externos")

print("\n📦 Usa adaptadores mock que simulan respuestas reales\n")

input("Presiona ENTER para iniciar...")

# Importar después del mensaje para que cargue más rápido visualmente
from ai_model_selector.classifier.classifier import Classifier
from ai_model_selector.strategy.selector import StrategySelector
from ai_model_selector.executor.direct_executor import DirectExecutor
from ai_model_selector.evaluator.evaluator import Evaluator
from ai_model_selector.registry.model_registry import ModelRegistry
from ai_model_selector.shared.types import TaskRequest, Constraint


async def run_demo():
    """Execute demo."""
    
    print("\n🔧 Inicializando componentes del sistema...")
    
    # Inicializar
    registry = ModelRegistry()
    classifier = Classifier()
    strategy_selector = StrategySelector()
    evaluator = Evaluator()
    
    print("   ✓ Registry con modelos mock")
    print("   ✓ Clasificador")
    print("   ✓ Selector de estrategias")
    print("   ✓ Evaluador")
    
    # Modelos disponibles
    model_ids = registry.list_models()
    print(f"\n📋 Modelos cargados: {len(model_ids)}")
    for model_id in model_ids[:3]:
        print(f"   • {model_id}")
    
    # Tareas de prueba
    tasks = [
        ("¿Cuál es la capital de España?", [], "QA simple"),
        ("Escribe código Python para ordenar una lista", [Constraint.COST_SENSITIVE], "Código con optimización de costo"),
        ("Explica la teoría de la relatividad", [Constraint.ACCURACY_CRITICAL], "Análisis complejo"),
        ("Hola", [Constraint.LATENCY_SENSITIVE], "Respuesta rápida"),
    ]
    
    print("\n" + "="*80)
    print("  EJECUTANDO TAREAS")
    print("="*80)
    
    results = []
    
    for i, (prompt, constraints, desc) in enumerate(tasks, 1):
        print(f"\n\n⏳ Tarea {i}/{len(tasks)}: {desc}")
        print(f"   Prompt: \"{prompt[:60]}...\"" if len(prompt) > 60 else f"   Prompt: \"{prompt}\"")
        print(f"   Restricciones: {[c.value for c in constraints] or 'Ninguna'}")
        
        # Crear request
        task = TaskRequest(
            prompt=prompt,
            constraints=constraints,
        )
        
        # Clasificar
        classified = await classifier.classify(task)
        print(f"\n   📊 Clasificación:")
        print(f"      Domain: {classified.domain.value}")
        print(f"      Complexity: {classified.complexity.value}")
        print(f"      Task Type: {classified.task_type.value}")
        
        # Seleccionar estrategia
        plan = await strategy_selector.select(classified)
        print(f"\n   🎯 Estrategia seleccionada: {plan.strategy_type.value.upper()}")
        print(f"      Modelos: {', '.join(plan.models)}")
        print(f"      Costo estimado: ${plan.estimated_cost:.6f}")
        
        # Simular ejecución (usar DirectExecutor con mock)
        executor = DirectExecutor(registry)
        execution_result = await executor.execute(classified, plan)
        
        print(f"\n   ✅ Ejecución completada:")
        print(f"      Tokens: {execution_result.total_tokens}")
        print(f"      Latencia: {execution_result.total_latency_ms}ms")
        print(f"      Costo: ${execution_result.total_cost:.6f}")
        
        # Evaluar
        evaluated = await evaluator.evaluate(classified, plan, execution_result)
        
        print(f"\n   ⭐ Evaluación:")
        print(f"      Calidad: {evaluated.quality_score:.2f}/1.0")
        print(f"      Explicación: {evaluated.explanation[:80]}...")
        
        results.append((desc, evaluated))
        
        if i < len(tasks):
            input("\n   Presiona ENTER para continuar...")
    
    # Resumen
    print("\n\n" + "="*80)
    print("  📊 RESUMEN FINAL")
    print("="*80)
    
    total_tasks = len(results)
    avg_quality = sum(r[1].quality_score for r in results) / total_tasks
    total_cost = sum(r[1].execution_result.total_cost for r in results)
    avg_latency = sum(r[1].execution_result.total_latency_ms for r in results) / total_tasks
    
    print(f"\n✅ Tareas completadas: {total_tasks}")
    print(f"⭐ Calidad promedio: {avg_quality:.2f}/1.0")
    print(f"💰 Costo total: ${total_cost:.6f}")
    print(f"⏱️  Latencia promedio: {avg_latency:.0f}ms")
    
    print(f"\n🎯 Resultados por tarea:")
    for desc, result in results:
        print(f"   • {desc:<40} Calidad: {result.quality_score:.2f}")
    
    print("\n" + "="*80)
    print("  🎉 ¡DEMO COMPLETADA CON ÉXITO!")
    print("="*80)
    
    print("\n✨ El sistema demostró:")
    print("   ✓ Clasificación inteligente de tareas")
    print("   ✓ Selección óptima de estrategias")
    print("   ✓ Adaptación a restricciones")
    print("   ✓ Evaluación multi-objetivo")
    print("   ✓ Funciona completamente OFFLINE")
    
    print("\n🚀 Para usar con APIs reales:")
    print("   1. Configura las API keys:")
    print("      export OPENAI_API_KEY='sk-...'")
    print("      export ANTHROPIC_API_KEY='sk-ant-...'")
    print()
    print("   2. Modifica config.yaml para usar providers reales")
    print()
    print("   3. Ejecuta el servidor FastAPI:")
    print("      uvicorn ai_model_selector.api.app:app")
    print()
    print("   4. Accede a la API:")
    print("      http://localhost:8000/docs")
    
    print("\n📚 Documentación:")
    print("   • README_PRODUCTION.md - Guía de producción")
    print("   • DEPLOYMENT.md - Guía de deployment")
    print("   • PRODUCTION_SUMMARY.md - Resumen completo")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    try:
        asyncio.run(run_demo())
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrumpida por el usuario\n")
    except Exception as e:
        print(f"\n\n❌ Error: {e}\n")
        import traceback
        traceback.print_exc()
