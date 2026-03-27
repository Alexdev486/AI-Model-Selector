"""
Chain Executor - Sequential Pipeline with Task Decomposition.

Executes a multi-stage pipeline where each stage builds on the previous:
1. Reasoning/Analysis - Understand and break down the task
2. Verification - Check the analysis and identify issues  
3. Refinement - Produce polished final output
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..shared.types import (
    ClassifiedTask, StrategyPlan, ExecutionResult, 
    StrategyType, ModelResponse
)
from ..shared.protocols import IModelRegistry
from ..shared.utils import Timer
from .base_executor import BaseExecutor

logger = logging.getLogger(__name__)


class ChainStage(Enum):
    """Standard chain stages."""
    REASON = "reason"           # Initial reasoning/analysis
    VERIFY = "verify"           # Verification of reasoning
    REFINE = "refine"           # Final refinement
    
    # Alternative stages
    DECOMPOSE = "decompose"     # Break into subtasks
    SOLVE = "solve"             # Solve each subtask  
    SYNTHESIZE = "synthesize"   # Combine solutions
    
    # Code-specific stages
    PLAN = "plan"               # Plan the approach
    IMPLEMENT = "implement"     # Write the code
    REVIEW = "review"           # Code review
    TEST = "test"               # Generate tests


@dataclass
class ChainStageResult:
    """Result from a single chain stage."""
    stage: ChainStage | str
    model_id: str
    input_text: str
    output_text: str
    response: ModelResponse
    latency_ms: int
    cost: float
    tokens: int


@dataclass
class ChainMetrics:
    """Metrics collected during chain execution."""
    stages_completed: int = 0
    total_tokens: int = 0
    total_latency_ms: int = 0
    total_cost: float = 0.0
    chain_depth: int = 0
    reasoning_quality: float = 0.0
    refinement_delta: float = 0.0  # How much the output changed


class ChainExecutor(BaseExecutor):
    """
    Chain execution strategy - multi-stage reasoning pipeline.
    
    Executes a sequence of specialized stages where each builds on
    the previous output. This enables complex reasoning and iterative
    refinement.
    
    Default pipeline:
        1. REASON: Analyze task, identify approach
        2. VERIFY: Check reasoning, find issues
        3. REFINE: Produce polished final output
    
    Configuration parameters:
    - stages: List of stage names (default: ['reason', 'verify', 'refine'])
    - stage_models: Dict mapping stage -> model_id
    - pass_context: Whether to include original prompt in each stage (default: True)
    - max_iterations: Max refinement iterations (default: 1)
    """
    
    DEFAULT_STAGES = [ChainStage.REASON, ChainStage.VERIFY, ChainStage.REFINE]
    
    # Stage-specific system prompts
    STAGE_PROMPTS = {
        ChainStage.REASON: (
            "You are analyzing a task. Think step-by-step:\n"
            "1. What is being asked?\n"
            "2. What approach should be taken?\n"
            "3. What are the key considerations?\n\n"
            "Provide clear reasoning for your approach.\n\n"
            "TASK:\n{input}"
        ),
        ChainStage.VERIFY: (
            "Review the following analysis for correctness and completeness.\n"
            "Identify any errors, gaps, or improvements needed.\n"
            "Be specific about what needs to change.\n\n"
            "ANALYSIS TO VERIFY:\n{input}\n\n"
            "ORIGINAL TASK:\n{original}"
        ),
        ChainStage.REFINE: (
            "Based on the analysis and verification below, produce the final response.\n"
            "Incorporate all feedback and ensure high quality.\n\n"
            "VERIFICATION FEEDBACK:\n{input}\n\n"
            "ORIGINAL TASK:\n{original}"
        ),
        ChainStage.DECOMPOSE: (
            "Break down this complex task into smaller, manageable subtasks.\n"
            "List each subtask clearly with its requirements.\n\n"
            "TASK TO DECOMPOSE:\n{input}"
        ),
        ChainStage.SOLVE: (
            "Solve each of the following subtasks:\n\n{input}\n\n"
            "Provide a solution for each one."
        ),
        ChainStage.SYNTHESIZE: (
            "Combine the following solutions into a coherent final answer:\n\n"
            "{input}\n\n"
            "ORIGINAL TASK:\n{original}"
        ),
        ChainStage.PLAN: (
            "Create a detailed plan for implementing this task:\n\n{input}\n\n"
            "Include: approach, steps, edge cases, and testing strategy."
        ),
        ChainStage.IMPLEMENT: (
            "Implement the solution based on this plan:\n\n{input}\n\n"
            "ORIGINAL TASK:\n{original}"
        ),
        ChainStage.REVIEW: (
            "Review the following implementation for bugs, improvements, and best practices:\n\n"
            "{input}\n\n"
            "ORIGINAL TASK:\n{original}"
        ),
        ChainStage.TEST: (
            "Generate comprehensive tests for this implementation:\n\n{input}\n\n"
            "Include: unit tests, edge cases, and integration tests."
        ),
    }
    
    @property
    def strategy_type(self) -> StrategyType:
        return StrategyType.CHAIN
    
    async def execute(self, task: ClassifiedTask, plan: StrategyPlan) -> ExecutionResult:
        """
        Execute a chain of reasoning stages.
        
        Args:
            task: The classified task
            plan: Strategy plan with stages and model configuration
            
        Returns:
            ExecutionResult from final stage
        """
        if not plan.models:
            raise ValueError("No models specified in plan")
        
        # Configuration
        stage_names = plan.parameters.get('stages', ['reason', 'verify', 'refine'])
        stages = [self._parse_stage(s) for s in stage_names]
        stage_models = plan.parameters.get('stage_models', {})
        pass_context = plan.parameters.get('pass_context', True)
        
        original_prompt = self._build_prompt(task)
        
        logger.info(f"Chain execution: {len(stages)} stages - {[s.value if isinstance(s, ChainStage) else s for s in stages]}")
        
        # Execute pipeline
        metrics = ChainMetrics(chain_depth=len(stages))
        stage_results: list[ChainStageResult] = []
        current_input = original_prompt
        
        for stage_idx, stage in enumerate(stages):
            # Select model for this stage
            stage_key = stage.value if isinstance(stage, ChainStage) else stage
            model_id = stage_models.get(stage_key)
            if not model_id:
                # Cycle through available models
                model_id = plan.models[stage_idx % len(plan.models)]
            
            # Build stage prompt
            stage_prompt = self._build_stage_prompt(
                stage, 
                current_input, 
                original_prompt if pass_context else None
            )
            
            # Execute stage
            stage_result = await self._execute_stage(
                stage, model_id, stage_prompt, current_input, stage_idx, len(stages)
            )
            stage_results.append(stage_result)
            
            # Update metrics
            metrics.stages_completed += 1
            metrics.total_tokens += stage_result.tokens
            metrics.total_latency_ms += stage_result.latency_ms
            metrics.total_cost += stage_result.cost
            
            # Pass output to next stage
            current_input = stage_result.output_text
        
        # Calculate quality metrics
        metrics.reasoning_quality = self._estimate_reasoning_quality(stage_results)
        metrics.refinement_delta = self._calculate_refinement_delta(stage_results)
        
        return ExecutionResult(
            response=current_input,  # Final stage output
            models_used=[sr.model_id for sr in stage_results],
            strategy_used=StrategyType.CHAIN,
            total_tokens=metrics.total_tokens,
            total_latency_ms=metrics.total_latency_ms,
            total_cost=metrics.total_cost,
            intermediate_results=[sr.response for sr in stage_results],
            metadata={
                'stages': [s.value if isinstance(s, ChainStage) else s for s in stages],
                'stages_completed': metrics.stages_completed,
                'reasoning_quality': metrics.reasoning_quality,
                'refinement_delta': metrics.refinement_delta,
                'stage_details': [
                    {
                        'stage': sr.stage.value if isinstance(sr.stage, ChainStage) else sr.stage,
                        'model': sr.model_id,
                        'tokens': sr.tokens,
                        'latency_ms': sr.latency_ms,
                        'cost': sr.cost,
                    }
                    for sr in stage_results
                ],
                'quality_estimate': self._estimate_quality(metrics, stage_results),
            }
        )
    
    async def _execute_stage(
        self,
        stage: ChainStage | str,
        model_id: str,
        prompt: str,
        input_text: str,
        stage_idx: int,
        total_stages: int
    ) -> ChainStageResult:
        """Execute a single chain stage."""
        stage_name = stage.value if isinstance(stage, ChainStage) else stage
        logger.info(f"Chain stage {stage_idx + 1}/{total_stages}: {stage_name} with {model_id}")
        
        model = self._get_model(model_id)
        
        with Timer() as timer:
            response = await model.invoke(prompt)
        
        cost = model.get_cost(response.tokens_used, response.tokens_used // 2)
        
        return ChainStageResult(
            stage=stage,
            model_id=model_id,
            input_text=input_text,
            output_text=response.content,
            response=response,
            latency_ms=timer.elapsed_ms,
            cost=cost,
            tokens=response.tokens_used
        )
    
    def _parse_stage(self, stage_name: str) -> ChainStage | str:
        """Parse stage name to enum or keep as string."""
        try:
            return ChainStage(stage_name.lower())
        except ValueError:
            return stage_name
    
    def _build_stage_prompt(
        self, 
        stage: ChainStage | str, 
        current_input: str,
        original_prompt: str | None
    ) -> str:
        """Build prompt for a specific stage."""
        if isinstance(stage, ChainStage) and stage in self.STAGE_PROMPTS:
            template = self.STAGE_PROMPTS[stage]
            return template.format(
                input=current_input,
                original=original_prompt or ""
            )
        
        # Generic prompt for custom stages
        stage_name = stage.value if isinstance(stage, ChainStage) else stage
        prompt = f"Stage: {stage_name}\n\nInput:\n{current_input}"
        if original_prompt:
            prompt += f"\n\nOriginal task:\n{original_prompt}"
        return prompt
    
    def _estimate_reasoning_quality(self, results: list[ChainStageResult]) -> float:
        """
        Estimate reasoning quality based on chain characteristics.
        
        Good reasoning typically:
        - Has substantial output at each stage
        - Shows increasing refinement
        - Has high model confidence
        """
        if not results:
            return 0.0
        
        # Average confidence across stages
        avg_confidence = sum(r.response.confidence for r in results) / len(results)
        
        # Output length growth (reasoning should expand then refine)
        lengths = [len(r.output_text) for r in results]
        growth_pattern = 0.0
        if len(lengths) >= 2:
            # Check if middle stages expanded (analysis)
            mid = len(lengths) // 2
            if lengths[mid] >= lengths[0]:
                growth_pattern = 0.2
        
        return min(1.0, avg_confidence * 0.7 + growth_pattern + 0.1)
    
    def _calculate_refinement_delta(self, results: list[ChainStageResult]) -> float:
        """Calculate how much the output changed through refinement."""
        if len(results) < 2:
            return 0.0
        
        first_output = results[0].output_text
        last_output = results[-1].output_text
        
        # Simple character-level difference ratio
        # In production, would use semantic similarity
        max_len = max(len(first_output), len(last_output))
        if max_len == 0:
            return 0.0
        
        # Count differing characters (simplified)
        common_prefix = 0
        for c1, c2 in zip(first_output, last_output):
            if c1 == c2:
                common_prefix += 1
            else:
                break
        
        similarity = common_prefix / max_len
        return 1.0 - similarity  # Delta = 1 - similarity
    
    def _estimate_quality(
        self, 
        metrics: ChainMetrics,
        results: list[ChainStageResult]
    ) -> float:
        """
        Estimate quality based on chain execution.
        
        Chain quality is typically high due to multi-stage refinement.
        """
        base_quality = 0.85  # Chain has high base quality
        
        # More stages generally means more refinement
        stage_bonus = min(0.10, metrics.stages_completed * 0.025)
        
        # Good reasoning adds quality
        reasoning_bonus = metrics.reasoning_quality * 0.05
        
        # High refinement delta suggests improvement
        refinement_bonus = min(0.05, metrics.refinement_delta * 0.1)
        
        return min(1.0, base_quality + stage_bonus + reasoning_bonus + refinement_bonus)


class ChainPresets:
    """Pre-defined chain configurations for common use cases."""
    
    @staticmethod
    def reasoning_chain() -> dict[str, Any]:
        """Standard reasoning chain: reason → verify → refine."""
        return {
            'stages': ['reason', 'verify', 'refine'],
            'pass_context': True,
        }
    
    @staticmethod
    def decomposition_chain() -> dict[str, Any]:
        """Task decomposition chain: decompose → solve → synthesize."""
        return {
            'stages': ['decompose', 'solve', 'synthesize'],
            'pass_context': True,
        }
    
    @staticmethod
    def code_chain() -> dict[str, Any]:
        """Code generation chain: plan → implement → review."""
        return {
            'stages': ['plan', 'implement', 'review'],
            'pass_context': True,
        }
    
    @staticmethod
    def full_code_chain() -> dict[str, Any]:
        """Full code chain with testing: plan → implement → review → test."""
        return {
            'stages': ['plan', 'implement', 'review', 'test'],
            'pass_context': True,
        }
    
    @staticmethod
    def analysis_chain() -> dict[str, Any]:
        """Analysis chain: decompose → reason → synthesize."""
        return {
            'stages': ['decompose', 'reason', 'synthesize'],
            'pass_context': True,
        }
