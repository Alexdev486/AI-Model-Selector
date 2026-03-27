"""
FastAPI application for AI model selector.

Provides REST API endpoints for:
- Task processing
- Feedback submission
- Model registry queries
- Health checks
- Metrics export
"""
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import time
import uuid

from ..core.controller import Controller
from ..core.production_config import get_config
from ..core.structured_logging import get_logger, RequestContext, setup_logging
from ..core.metrics import get_tracker, export_metrics
from ..classifier.classifier import Classifier
from ..strategy.selector import StrategySelector
from ..evaluator.evaluator import Evaluator
from ..feedback.learning import FeedbackLoop
from ..registry.model_registry import ModelRegistry
from ..shared.types import (
    TaskRequest,
    Constraint,
    FeedbackRecord,
    LearningSignal,
)

logger = get_logger(__name__)


# Pydantic models for API
class SelectModelRequest(BaseModel):
    """Request to select and execute model."""
    prompt: str = Field(..., description="User prompt/query")
    context: Optional[dict] = Field(default=None, description="Additional context")
    constraints: Optional[list[str]] = Field(
        default=None,
        description="Constraints (latency_sensitive, cost_sensitive, accuracy_critical)"
    )
    max_cost: Optional[float] = Field(default=None, description="Maximum cost in USD")
    max_latency: Optional[int] = Field(default=None, description="Maximum latency in ms")
    quality_threshold: Optional[float] = Field(default=0.7, description="Minimum quality")


class SelectModelResponse(BaseModel):
    """Response from model selection."""
    request_id: str
    response: str
    model_used: str
    strategy: str
    quality_score: float
    cost: float
    latency_ms: float
    metadata: dict


class SubmitFeedbackRequest(BaseModel):
    """Request to submit feedback."""
    request_id: str
    rating: int = Field(..., ge=1, le=5, description="Rating 1-5")
    corrections: Optional[str] = Field(default=None, description="User corrections")
    outcome: Optional[str] = Field(default=None, description="Task outcome")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: str
    components: dict


# Create FastAPI app
def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    
    # Load configuration
    config = get_config()
    
    # Setup logging
    log_config = config.get('logging', {})
    setup_logging(
        level=log_config.get('level', 'INFO'),
        format_type=log_config.get('format', 'json'),
        output=log_config.get('output', 'stdout'),
        file_path=log_config.get('file_path')
    )
    
    # Create app
    app = FastAPI(
        title="AI Model Selector",
        description="Intelligent model selection system with multi-objective optimization",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # Add middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.get('server', {}).get('cors_origins', ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    
    # Initialize components on startup
    @app.on_event("startup")
    async def startup():
        """Initialize system components."""
        logger.info("Starting AI Model Selector API")
        
        # Initialize registry
        registry = ModelRegistry()
        
        # Load models from config
        models_config = config.get('models', {})
        for model_id, model_conf in models_config.items():
            registry.register_model(
                model_id=model_id,
                model_name=model_conf['name'],
                provider=model_conf['provider'],
                capabilities=model_conf.get('capabilities', []),
                cost_per_1k_tokens=model_conf.get('pricing', {}).get('input', 0.01),
            )
        
        logger.info(f"Loaded {len(registry.list_models())} models")
        
        # Store in app state
        app.state.registry = registry
        app.state.classifier = Classifier()
        app.state.strategy_selector = StrategySelector()
        app.state.evaluator = Evaluator()
        app.state.feedback_loop = FeedbackLoop()
        app.state.controller = Controller(
            classifier=app.state.classifier,
            strategy_selector=app.state.strategy_selector,
            evaluator=app.state.evaluator,
            model_registry=registry
        )
    
    @app.on_event("shutdown")
    async def shutdown():
        """Cleanup on shutdown."""
        logger.info("Shutting down AI Model Selector API")
    
    # Middleware for request logging
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Log all requests with context."""
        request_id = str(uuid.uuid4())
        
        with RequestContext(request_id=request_id):
            start_time = time.time()
            
            logger.info(
                f"Request started",
                extra={
                    'method': request.method,
                    'path': request.url.path,
                }
            )
            
            response = await call_next(request)
            
            duration = time.time() - start_time
            
            logger.info(
                f"Request completed",
                extra={
                    'method': request.method,
                    'path': request.url.path,
                    'status_code': response.status_code,
                    'duration_ms': round(duration * 1000, 2),
                }
            )
            
            # Add request ID to response headers
            response.headers["X-Request-ID"] = request_id
            
            return response
    
    # Routes
    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": "AI Model Selector",
            "version": "1.0.0",
            "docs": "/docs"
        }
    
    @app.post("/api/v1/select", response_model=SelectModelResponse)
    async def select_model(request: SelectModelRequest):
        """
        Select and execute optimal model for a task.
        
        This is the main endpoint that:
        1. Classifies the task
        2. Selects optimal strategy
        3. Executes models
        4. Evaluates results
        5. Returns best response
        """
        try:
            # Track metrics
            tracker = get_tracker()
            tracker.increment_active_requests()
            
            # Create task request
            task_request = TaskRequest(
                prompt=request.prompt,
                context=request.context or {},
                constraints=[Constraint[c.upper()] for c in (request.constraints or [])],
                max_cost=request.max_cost,
                max_latency_ms=request.max_latency,
                quality_threshold=request.quality_threshold or 0.7,
            )
            
            # Process through controller
            result = await app.state.controller.process(task_request)
            
            # Track metrics
            tracker.track_classification(
                domain=result.classified_task.domain.value,
                complexity=result.classified_task.complexity.value,
                task_type=result.classified_task.task_type.value,
            )
            
            tracker.track_strategy(result.strategy_plan.strategy_type.value)
            tracker.track_evaluation(result.quality_score)
            
            # Generate response
            request_id = str(uuid.uuid4())
            
            return SelectModelResponse(
                request_id=request_id,
                response=result.execution_result.response,
                model_used=", ".join(result.execution_result.models_used),
                strategy=result.strategy_plan.strategy_type.value,
                quality_score=result.quality_score,
                cost=result.execution_result.total_cost,
                latency_ms=result.execution_result.total_latency_ms,
                metadata={
                    "domain": result.classified_task.domain.value,
                    "complexity": result.classified_task.complexity.value,
                    "task_type": result.classified_task.task_type.value,
                    "tokens": result.execution_result.total_tokens,
                }
            )
            
        except Exception as e:
            logger.error("Error processing request", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(e)
            )
        finally:
            tracker.decrement_active_requests()
    
    @app.post("/api/v1/feedback")
    async def submit_feedback(request: SubmitFeedbackRequest):
        """
        Submit feedback for a previous request.
        
        Feedback is used to:
        - Adjust strategy selection weights
        - Update model ELO ratings
        - Improve future selections
        """
        try:
            # Create feedback record
            signal = (
                LearningSignal.EXPLICIT_POSITIVE if request.rating >= 4
                else LearningSignal.EXPLICIT_NEGATIVE
            )
            
            feedback = FeedbackRecord(
                task_id=request.request_id,
                user_rating=request.rating,
                corrections=request.corrections,
                outcome=request.outcome or ("success" if request.rating >= 4 else "failure"),
                signal=signal,
            )
            
            # Process feedback
            app.state.feedback_loop.record_feedback(feedback)
            
            # Track metrics
            tracker = get_tracker()
            tracker.track_feedback(request.rating)
            tracker.track_weight_adjustment(signal.value)
            
            logger.info(
                "Feedback recorded",
                extra={
                    'request_id': request.request_id,
                    'rating': request.rating,
                    'signal': signal.value,
                }
            )
            
            return {"status": "success", "message": "Feedback recorded"}
            
        except Exception as e:
            logger.error("Error processing feedback", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(e)
            )
    
    @app.get("/api/v1/models")
    async def list_models():
        """List all available models."""
        models = app.state.registry.list_models()
        return {
            "models": [
                {
                    "id": m.model_id,
                    "name": m.model_name,
                    "provider": m.provider,
                    "capabilities": m.capabilities,
                    "cost_per_1k": m.cost_per_1k_tokens,
                }
                for m in models
            ]
        }
    
    @app.get("/api/v1/strategies")
    async def list_strategies():
        """List available execution strategies."""
        return {
            "strategies": [
                {
                    "type": "DIRECT",
                    "description": "Single model execution",
                    "use_case": "Simple tasks, cost-sensitive"
                },
                {
                    "type": "CASCADE",
                    "description": "Sequential execution with early-exit",
                    "use_case": "Variable complexity, optimize cost"
                },
                {
                    "type": "ENSEMBLE",
                    "description": "Parallel execution with aggregation",
                    "use_case": "High-stakes tasks, maximum quality"
                },
                {
                    "type": "CHAIN",
                    "description": "Multi-stage pipeline",
                    "use_case": "Complex reasoning, decomposable tasks"
                }
            ]
        }
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            components={
                "classifier": "ok",
                "strategy_selector": "ok",
                "executor": "ok",
                "evaluator": "ok",
                "feedback_loop": "ok",
            }
        )
    
    @app.get("/metrics")
    async def metrics():
        """Prometheus metrics endpoint."""
        metrics_data, content_type = export_metrics()
        return Response(content=metrics_data, media_type=content_type)
    
    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    config = get_config()
    server_config = config.get('server', {})
    
    uvicorn.run(
        "ai_model_selector.api.app:app",
        host=server_config.get('host', '0.0.0.0'),
        port=server_config.get('port', 8000),
        reload=server_config.get('reload', False),
        workers=server_config.get('workers', 1),
    )
