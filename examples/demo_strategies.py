#!/usr/bin/env python3
"""
Demonstration of all 4 execution strategies.

Shows how each strategy works with detailed metrics and comparison.
"""
import asyncio
import logging
import sys
from dataclasses import dataclass

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


async def demo_strategies():
    """Demonstrate each execution strategy."""
    from ai_model_selector.shared.types import (
        TaskRequest, ClassifiedTask, StrategyPlan, StrategyType,
        Domain, Complexity, TaskType, Constraint
    )
    from ai_model_selector.registry.model_registry import ModelRegistry
    from ai_model_selector.executor import (
        DirectExecutor, CascadeExecutor, EnsembleExecutor, ChainExecutor,
        ChainPresets
    )
    
    print("=" * 70)
    print("  EXECUTION STRATEGIES DEMO")
    print("=" * 70)
    
    # Initialize registry
    registry = ModelRegistry()
    
    # Create a test task
    request = TaskRequest(
        prompt="Explain the difference between TCP and UDP protocols",
        context="This is for a networking fundamentals course",
        constraints=[Constraint.ACCURACY_CRITICAL]
    )
    
    classified_task = ClassifiedTask(
        original_request=request,
        domain=Domain.SOFTWARE,
        complexity=Complexity.MODERATE,
        task_type=TaskType.ANALYSIS,
        confidence=0.85,
        features={
            'requires_reasoning': True,
            'requires_creativity': False,
            'requires_precision': True,
            'is_multi_step': False,
        }
    )
    
    # =========================================================================
    # 1. DIRECT STRATEGY
    # =========================================================================
    print("\n" + "─" * 70)
    print("  1. DIRECT STRATEGY")
    print("─" * 70)
    print("  → Executes single model, returns result directly")
    print("  → Best for: Simple tasks, low latency, cost-sensitive")
    print()
    
    direct_executor = DirectExecutor(registry)
    direct_plan = StrategyPlan(
        strategy_type=StrategyType.DIRECT,
        models=['mock'],
        parameters={'timeout_ms': 30000}
    )
    
    result = await direct_executor.execute(classified_task, direct_plan)
    _print_result("DIRECT", result)
    
    # =========================================================================
    # 2. CASCADE STRATEGY  
    # =========================================================================
    print("\n" + "─" * 70)
    print("  2. CASCADE STRATEGY")
    print("─" * 70)
    print("  → Starts with cheap model, escalates if confidence low")
    print("  → Best for: Cost optimization with quality fallback")
    print()
    
    cascade_executor = CascadeExecutor(registry)
    cascade_plan = StrategyPlan(
        strategy_type=StrategyType.CASCADE,
        models=['mock', 'gpt-4o-mini', 'gpt-4o'],
        parameters={
            'confidence_threshold': 0.90,  # High threshold to show escalation
            'min_stages': 1,
        }
    )
    
    result = await cascade_executor.execute(classified_task, cascade_plan)
    _print_result("CASCADE", result)
    
    # Show cascade-specific metrics
    print(f"     Stages executed: {result.metadata.get('stages_executed')}/{result.metadata.get('total_stages')}")
    print(f"     Early exit: {result.metadata.get('early_exit')}")
    print(f"     Exit reason: {result.metadata.get('exit_reason')}")
    print(f"     Confidence history: {result.metadata.get('confidence_history')}")
    
    # =========================================================================
    # 3. ENSEMBLE STRATEGY
    # =========================================================================
    print("\n" + "─" * 70)
    print("  3. ENSEMBLE STRATEGY")
    print("─" * 70)
    print("  → Runs multiple models in parallel, aggregates results")
    print("  → Best for: High-stakes tasks, verification, consistency")
    print()
    
    ensemble_executor = EnsembleExecutor(registry)
    ensemble_plan = StrategyPlan(
        strategy_type=StrategyType.ENSEMBLE,
        models=['mock', 'gpt-4o-mini', 'gpt-4o'],
        parameters={
            'aggregation': 'confidence',
            'min_agreement': 2,
        }
    )
    
    result = await ensemble_executor.execute(classified_task, ensemble_plan)
    _print_result("ENSEMBLE", result)
    
    # Show ensemble-specific metrics
    print(f"     Aggregation method: {result.metadata.get('aggregation_method')}")
    print(f"     Models succeeded: {result.metadata.get('models_succeeded')}")
    print(f"     Agreement ratio: {result.metadata.get('agreement_ratio', 0):.2%}")
    print(f"     Parallelism speedup: {result.metadata.get('parallelism_speedup', 1):.2f}x")
    
    # =========================================================================
    # 4. CHAIN STRATEGY
    # =========================================================================
    print("\n" + "─" * 70)
    print("  4. CHAIN STRATEGY")
    print("─" * 70)
    print("  → Multi-stage pipeline: reason → verify → refine")
    print("  → Best for: Complex reasoning, multi-step tasks")
    print()
    
    chain_executor = ChainExecutor(registry)
    
    # Use reasoning chain preset
    chain_params = ChainPresets.reasoning_chain()
    chain_plan = StrategyPlan(
        strategy_type=StrategyType.CHAIN,
        models=['mock'],
        parameters=chain_params
    )
    
    result = await chain_executor.execute(classified_task, chain_plan)
    _print_result("CHAIN", result)
    
    # Show chain-specific metrics
    print(f"     Stages: {result.metadata.get('stages')}")
    print(f"     Reasoning quality: {result.metadata.get('reasoning_quality', 0):.2f}")
    print(f"     Refinement delta: {result.metadata.get('refinement_delta', 0):.2%}")
    
    # Show stage details
    print("\n     Stage Details:")
    for stage in result.metadata.get('stage_details', []):
        print(f"       • {stage['stage']}: {stage['model']} | "
              f"{stage['tokens']} tokens | {stage['latency_ms']}ms | ${stage['cost']:.6f}")
    
    # =========================================================================
    # COMPARISON SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("  STRATEGY COMPARISON SUMMARY")
    print("=" * 70)
    print()
    print("  | Strategy  | Use Case                    | Trade-off           |")
    print("  |-----------|-----------------------------|--------------------|")
    print("  | DIRECT    | Simple, fast, cheap         | Lower quality       |")
    print("  | CASCADE   | Cost-efficient with fallback| Sequential latency  |")
    print("  | ENSEMBLE  | High-stakes, verification   | Higher cost         |")
    print("  | CHAIN     | Complex reasoning           | Highest latency     |")
    print()
    print("=" * 70)
    print("  Demo complete!")
    print("=" * 70)


def _print_result(strategy: str, result):
    """Print execution result summary."""
    print(f"  ✅ {strategy} Result:")
    print(f"     Models used: {', '.join(result.models_used)}")
    print(f"     Total tokens: {result.total_tokens}")
    print(f"     Latency: {result.total_latency_ms}ms")
    print(f"     Cost: ${result.total_cost:.6f}")
    print(f"     Quality estimate: {result.metadata.get('quality_estimate', 'N/A')}")
    print(f"     Response preview: {result.response[:80]}...")


if __name__ == "__main__":
    asyncio.run(demo_strategies())
