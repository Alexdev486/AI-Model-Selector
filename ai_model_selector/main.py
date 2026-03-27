#!/usr/bin/env python3
"""
AI Model Selector - Expert System Demo

A fully integrated expert system for intelligent AI model selection featuring:
- Multi-dimensional task classification
- Cost function optimization (J = α·error + β·cost + γ·latency)
- 4 execution strategies (DIRECT, CASCADE, ENSEMBLE, CHAIN)
- Quality evaluation with multi-objective scoring
- Adaptive feedback loop with weight learning

Flow:
  Input → Classification → Strategy Selection → Execution → Evaluation → Output → Feedback Loop
"""

import asyncio
import logging
import sys
from datetime import datetime
from typing import Any

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

class ExplainableFormatter(logging.Formatter):
    """Custom formatter for expert system explanations."""
    
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'RESET': '\033[0m',
    }
    
    ICONS = {
        'classifier': '🏷️ ',
        'strategy': '🎯 ',
        'executor': '⚡ ',
        'evaluator': '📊 ',
        'feedback': '📝 ',
        'controller': '🎛️ ',
        'learning': '🧠 ',
    }
    
    def format(self, record: logging.LogRecord) -> str:
        # Add icons based on logger name
        icon = ''
        for key, emoji in self.ICONS.items():
            if key in record.name.lower():
                icon = emoji
                break
        
        # Color based on level
        color = self.COLORS.get(record.levelname, '')
        reset = self.COLORS['RESET']
        
        # Format timestamp
        timestamp = datetime.now().strftime('%H:%M:%S')
        
        return (
            f"{color}{timestamp} | {record.levelname:<8}{reset} | "
            f"{icon}{record.getMessage()}"
        )


def setup_logging(verbose: bool = False):
    """Setup logging with expert system formatter."""
    handler = logging.StreamHandler()
    handler.setFormatter(ExplainableFormatter())
    
    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    # Suppress noisy loggers
    logging.getLogger('asyncio').setLevel(logging.WARNING)


# ============================================================================
# DISPLAY UTILITIES
# ============================================================================

def print_banner():
    """Print startup banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║   🤖  AI MODEL SELECTOR - Expert System                          ║
    ║                                                                   ║
    ║   Intelligent model selection with multi-objective optimization   ║
    ║   J = α·error + β·cost + γ·latency                               ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_header(title: str, char: str = "═", width: int = 70):
    """Print a formatted header."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}\n")


def print_section(title: str, char: str = "─", width: int = 70):
    """Print a section divider."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_explanation(text: str, indent: int = 2):
    """Print an explanation with consistent formatting."""
    prefix = " " * indent + "→ "
    print(f"{prefix}{text}")


def print_metric(name: str, value: Any, unit: str = "", indent: int = 4):
    """Print a metric with formatting."""
    prefix = " " * indent + "• "
    if isinstance(value, float):
        if unit == "%":
            print(f"{prefix}{name}: {value:.1%}")
        elif unit == "$":
            print(f"{prefix}{name}: ${value:.6f}")
        else:
            print(f"{prefix}{name}: {value:.2f}{unit}")
    else:
        print(f"{prefix}{name}: {value}{unit}")


# ============================================================================
# MAIN EXPERT SYSTEM
# ============================================================================

async def run_expert_system():
    """
    Run the complete expert system pipeline.
    
    This demonstrates the full flow:
    1. Initialize all components
    2. Process sample tasks
    3. Evaluate results
    4. Apply feedback loop
    5. Show learning progress
    """
    
    setup_logging(verbose=False)
    logger = logging.getLogger(__name__)
    
    print_banner()
    
    # =========================================================================
    # PHASE 1: INITIALIZATION
    # =========================================================================
    print_header("PHASE 1: SYSTEM INITIALIZATION")
    
    logger.info("Loading system configuration...")
    
    # Core imports
    from ai_model_selector.core.config import Config
    from ai_model_selector.core.controller import Controller, ControllerConfig, ExecutionMode
    from ai_model_selector.registry.model_registry import ModelRegistry
    from ai_model_selector.classifier.classifier import Classifier, ClassificationConfig
    from ai_model_selector.strategy.selector import StrategySelector, CostFunctionWeights
    from ai_model_selector.executor.executor_factory import CompositeExecutor
    from ai_model_selector.evaluator.evaluator import Evaluator
    from ai_model_selector.feedback.feedback_processor import FeedbackProcessor
    from ai_model_selector.feedback.learning import AdaptiveLearner, FeedbackLoop
    from ai_model_selector.shared.types import TaskRequest, Constraint, FeedbackRecord
    
    # Initialize components
    config = Config.from_env()
    registry = ModelRegistry()
    
    classifier = Classifier(config=ClassificationConfig(
        min_confidence_threshold=0.4,
        use_llm_classifier=False,
    ))
    
    # Initialize adaptive learner for weight optimization
    learner = AdaptiveLearner()
    initial_weights = learner.global_weights
    
    strategy_selector = StrategySelector(
        model_registry=registry,
        default_weights=CostFunctionWeights(
            alpha=initial_weights.alpha,
            beta=initial_weights.beta,
            gamma=initial_weights.gamma,
        ),
    )
    
    executor = CompositeExecutor(registry)
    evaluator = Evaluator()
    feedback_processor = FeedbackProcessor()
    
    controller = Controller(
        classifier=classifier,
        strategy_selector=strategy_selector,
        executor=executor,
        evaluator=evaluator,
        feedback_processor=feedback_processor,
        config=ControllerConfig(
            max_retries=2,
            min_acceptable_quality=0.3,
            quality_retry_threshold=0.5,
            enable_fallback=True,
        ),
    )
    
    # Initialize feedback loop
    feedback_loop = FeedbackLoop(learner=learner, strategy_selector=strategy_selector)
    
    print_explanation("All components initialized successfully")
    print()
    print("  📦 Components:")
    print_metric("Classifier", "Multi-dimensional (domain, complexity, task_type)")
    print_metric("Strategy Selector", "Cost function with 4 strategies")
    print_metric("Executor", "DIRECT, CASCADE, ENSEMBLE, CHAIN")
    print_metric("Evaluator", "Multi-objective (quality, cost, latency)")
    print_metric("Feedback Loop", "Adaptive weight learning")
    
    print()
    print("  ⚖️ Initial Cost Function Weights:")
    print_metric("α (quality)", initial_weights.alpha)
    print_metric("β (cost)", initial_weights.beta)
    print_metric("γ (latency)", initial_weights.gamma)
    
    # =========================================================================
    # PHASE 2: TASK PROCESSING
    # =========================================================================
    print_header("PHASE 2: PROCESSING TASKS")
    
    # Define diverse sample tasks
    tasks = [
        TaskRequest(
            prompt="What is the capital of France?",
            constraints=[Constraint.COST_SENSITIVE],
        ),
        TaskRequest(
            prompt="Write a Python function to implement binary search. "
                   "Handle edge cases and include type hints.",
            context="For a production codebase following best practices",
            constraints=[Constraint.ACCURACY_CRITICAL],
        ),
        TaskRequest(
            prompt="Explain the CAP theorem and how it applies to distributed databases. "
                   "Give examples of systems that prioritize each property.",
            constraints=[],
        ),
        TaskRequest(
            prompt="Translate 'Good morning, how can I help you today?' to Japanese",
            constraints=[Constraint.LATENCY_SENSITIVE],
        ),
        TaskRequest(
            prompt="Design a URL shortener service. "
                   "Step 1: Define the data model. "
                   "Step 2: Design the API endpoints. "
                   "Step 3: Discuss scaling strategies.",
            constraints=[Constraint.ACCURACY_CRITICAL],
        ),
    ]
    
    results = []
    task_classifications = []
    
    for i, task in enumerate(tasks, 1):
        print_section(f"TASK {i}: {task.prompt[:55]}...")
        
        # Display task info
        constraints_str = ", ".join(c.value for c in task.constraints) or "none"
        print_explanation(f"Constraints: {constraints_str}")
        
        try:
            # Step 1: Classify the task
            classified = await classifier.classify(task)
            task_classifications.append(classified)
            
            print()
            print("  📋 CLASSIFICATION:")
            print_metric("Domain", classified.domain.value)
            print_metric("Complexity", classified.complexity.value)
            print_metric("Task Type", classified.task_type.value)
            print_metric("Confidence", classified.confidence)
            
            features = classified.features
            if features.get('is_multi_step'):
                print_metric("Multi-step", "Yes")
            if features.get('requires_reasoning'):
                print_metric("Reasoning", "Required")
            
            # Step 2: Select strategy
            strategy_plan = await strategy_selector.select(classified)
            
            print()
            print("  🎯 STRATEGY SELECTION:")
            print_metric("Selected", strategy_plan.strategy_type.value.upper())
            print_metric("Models", ", ".join(strategy_plan.models))
            print_metric("Estimated cost", strategy_plan.estimated_cost, "$")
            print_metric("Est. latency", f"{strategy_plan.estimated_latency_ms}ms")
            
            # Step 3: Execute via controller (handles retries, fallback)
            result = await controller.process(task, mode=ExecutionMode.STANDARD)
            results.append((task, classified, result))
            
            print()
            print("  ⚡ EXECUTION:")
            print_metric("Final strategy", result.execution_result.strategy_used.value.upper())
            print_metric("Models used", ", ".join(result.execution_result.models_used))
            print_metric("Tokens", result.execution_result.total_tokens)
            print_metric("Latency", f"{result.execution_result.total_latency_ms}ms")
            print_metric("Cost", result.execution_result.total_cost, "$")
            
            # Step 4: Show evaluation
            print()
            print("  📊 EVALUATION:")
            print_metric("Quality score", result.quality_score)
            print_metric("Cost efficiency", result.metrics.get('cost_efficiency', 0))
            print_metric("Latency score", result.metrics.get('latency_score', 0))
            print_metric("Multi-obj score", result.metrics.get('multi_objective_score', 0))
            
            # Response preview
            response_preview = result.execution_result.response[:120].replace('\n', ' ')
            print()
            print("  💬 RESPONSE PREVIEW:")
            print(f"     \"{response_preview}...\"")
            
        except Exception as e:
            logger.error(f"Task {i} failed: {e}")
            print(f"\n  ❌ ERROR: {e}")
    
    # =========================================================================
    # PHASE 3: COST FUNCTION ANALYSIS
    # =========================================================================
    print_header("PHASE 3: COST FUNCTION ANALYSIS")
    
    print("  The expert system optimizes: J = α·error + β·cost + γ·latency")
    print()
    print("  Weight profiles by constraint:")
    print()
    print("  ┌─────────────────────┬───────────┬──────────┬─────────────┐")
    print("  │ Constraint          │ α (error) │ β (cost) │ γ (latency) │")
    print("  ├─────────────────────┼───────────┼──────────┼─────────────┤")
    print("  │ Default             │    0.50   │   0.30   │    0.20     │")
    print("  │ COST_SENSITIVE      │    0.35   │   0.45   │    0.20     │")
    print("  │ LATENCY_SENSITIVE   │    0.35   │   0.20   │    0.45     │")
    print("  │ ACCURACY_CRITICAL   │    0.65   │   0.20   │    0.15     │")
    print("  └─────────────────────┴───────────┴──────────┴─────────────┘")
    
    # Show strategy comparison for a task
    if task_classifications:
        classified = task_classifications[1]  # Code task
        analysis = strategy_selector.analyze_cost_function(classified)
        
        print()
        print("  Strategy comparison for Task 2 (Code + ACCURACY_CRITICAL):")
        print()
        
        for result_item in analysis.get('analysis', [])[:2]:
            weights = result_item['weights']
            scores = result_item['scores']
            winner = result_item['winner']
            
            print(f"    Weights: α={weights['α']:.2f}, β={weights['β']:.2f}, γ={weights['γ']:.2f}")
            print(f"    └─ Winner: {winner.upper()}")
            
            sorted_scores = sorted(scores.items(), key=lambda x: x[1])
            for strategy, score in sorted_scores:
                marker = "✓" if strategy == winner else " "
                print(f"       {marker} {strategy}: J={score:.3f}")
            print()
    
    # =========================================================================
    # PHASE 4: FEEDBACK LOOP & LEARNING
    # =========================================================================
    print_header("PHASE 4: FEEDBACK LOOP & LEARNING")
    
    print("  Simulating user feedback to demonstrate adaptive learning...")
    print()
    
    # Simulate realistic feedback
    feedback_data = [
        (5, "Fast and accurate!"),
        (4, "Good code, could use more comments"),
        (5, "Excellent explanation"),
        (5, "Very fast response"),
        (3, "Design was okay, missing some details"),
    ]
    
    print("  ┌────────┬────────┬─────────────────────────────────────────┐")
    print("  │ Task   │ Rating │ Comment                                 │")
    print("  ├────────┼────────┼─────────────────────────────────────────┤")
    
    for i, ((task, classified, result), (rating, comment)) in enumerate(
        zip(results, feedback_data), 1
    ):
        print(f"  │ Task {i} │   {rating}/5  │ {comment:<39} │")
        
        # Create feedback record
        feedback = FeedbackRecord(
            request_id=task.request_id,
            user_rating=rating,
            corrections=comment,  # Using corrections field for comments
            outcome="success" if rating >= 4 else "partial",
        )
        
        # Process through feedback loop (updates weights)
        update_result = feedback_loop.process_feedback(
            feedback=feedback,
            result=result,
            domain=classified.domain,
            complexity=classified.complexity,
        )
        
        # Also process through controller
        await controller.submit_feedback(feedback, result)
    
    print("  └────────┴────────┴─────────────────────────────────────────┘")
    
    # Show learning progress
    print()
    print("  🧠 LEARNING PROGRESS:")
    summary = learner.get_learning_summary()
    
    print_metric("Iterations", summary['iterations'])
    print_metric("Recent satisfaction", summary.get('recent_satisfaction', 0))
    
    print()
    print("  Updated weights after learning:")
    gw = summary['global_weights']
    print_metric("α (quality)", gw['alpha'])
    print_metric("β (cost)", gw['beta'])
    print_metric("γ (latency)", gw['gamma'])
    
    convergence = summary.get('convergence', {})
    if convergence.get('converged'):
        print()
        print(f"  ✅ Learning converged: {convergence.get('reason')}")
    
    # =========================================================================
    # PHASE 5: SYSTEM STATISTICS
    # =========================================================================
    print_header("PHASE 5: SYSTEM STATISTICS")
    
    # Controller stats
    state = controller.get_state()
    
    print("  📈 PROCESSING METRICS:")
    print_metric("Requests processed", state['requests_processed'])
    print_metric("Success rate", state['success_rate'], "%")
    print_metric("Average quality", state['avg_quality'])
    print_metric("Average latency", f"{state['avg_latency_ms']:.0f}ms")
    print_metric("Total cost", state['total_cost'], "$")
    
    print()
    print("  🎯 STRATEGY DISTRIBUTION:")
    for strategy, count in state['strategy_distribution'].items():
        if state['requests_processed'] > 0:
            pct = count / state['requests_processed'] * 100
            print_metric(strategy.upper(), f"{count} ({pct:.0f}%)")
    
    # Model leaderboard
    eval_stats = evaluator.get_statistics()
    leaderboard = eval_stats.get('leaderboard', [])
    
    if leaderboard:
        print()
        print("  🏆 MODEL LEADERBOARD (ELO):")
        for entry in leaderboard[:5]:
            print(f"      {entry['rank']}. {entry['model_id']}: {entry['rating']:.0f} ELO "
                  f"({entry['games']} games, {entry['win_rate']} win rate)")
    
    # Feedback system status
    fb_status = feedback_loop.get_status()
    
    print()
    print("  📣 FEEDBACK SYSTEM:")
    print_metric("Feedback count", fb_status['feedback_count'])
    print_metric("Avg satisfaction", fb_status['avg_satisfaction'])
    
    # =========================================================================
    # PHASE 6: HEALTH CHECK
    # =========================================================================
    print_header("PHASE 6: HEALTH CHECK")
    
    health = await controller.health_check()
    
    status_emoji = "✅" if health['status'] == 'healthy' else "⚠️"
    print(f"  Status: {health['status'].upper()} {status_emoji}")
    print()
    print("  Components:")
    for component, name in health['components'].items():
        print(f"    • {component}: {name}")
    
    # =========================================================================
    # COMPLETION
    # =========================================================================
    print_header("DEMO COMPLETE 🎉")
    
    print("  The expert system demonstrated:")
    print("    ✓ Multi-dimensional task classification")
    print("    ✓ Cost function optimization (J = α·error + β·cost + γ·latency)")
    print("    ✓ Adaptive strategy selection (DIRECT, CASCADE, ENSEMBLE, CHAIN)")
    print("    ✓ Multi-objective evaluation (quality, cost, latency)")
    print("    ✓ Feedback loop with adaptive weight learning")
    print()
    print("  For production use:")
    print("    • Add real LLM API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY)")
    print("    • Enable LLM-based classification for ambiguous tasks")
    print("    • Configure persistence for learned weights")
    print("    • Set up monitoring and alerting for drift detection")
    print()


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        asyncio.run(run_expert_system())
    except KeyboardInterrupt:
        print("\n\n  Interrupted by user. Goodbye! 👋")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n  ❌ Fatal error: {e}")
        sys.exit(1)
