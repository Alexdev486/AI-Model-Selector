# 🏗️ Arquitectura y Funcionamiento

Este documento explica en detalle cómo funciona cada componente del AI Model Selector.

---

## 📊 Visión General

```
┌────────────────────────────────────────────────────────────────────────┐
│                         AI Model Selector                              │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐       │
│   │ CLASSIFY │ → │ SELECT   │ → │ EXECUTE  │ → │ EVALUATE │       │
│   │          │    │ STRATEGY │    │          │    │          │       │
│   └──────────┘    └──────────┘    └──────────┘    └──────────┘       │
│        ↓                                                ↓              │
│   ┌──────────┐                                    ┌──────────┐        │
│   │ Domain   │                                    │ Feedback │        │
│   │ Complex. │                                    │ Loop     │        │
│   │ Type     │                                    └──────────┘        │
│   └──────────┘                                                        │
│                                                                        │
│   Output: 🎯 Modelo Óptimo + Razón + Ejecución + Calidad              │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 1. 📋 Clasificador (`classifier/`)

El clasificador analiza la tarea del usuario y extrae características.

### Componentes

#### 1.1 TaskAnalyzer (`task_analyzer.py`)

Extrae características del texto:

```python
class TaskFeatures:
    word_count: int           # Número de palabras
    has_code: bool            # ¿Contiene código?
    has_questions: bool       # ¿Es una pregunta?
    language: str             # Idioma detectado
    keywords: set[str]        # Palabras clave técnicas
    sentiment: str            # Sentimiento (neutral, positive, etc.)
```

**Ejemplo:**
```python
# Input: "¿Por qué falla este código? def foo(): return x"
# Output:
TaskFeatures(
    word_count=9,
    has_code=True,
    has_questions=True,
    language="es",
    keywords={"código", "def", "return"},
    sentiment="neutral"
)
```

#### 1.2 ComplexityEstimator (`complexity_estimator.py`)

Estima la complejidad de la tarea:

```python
class Complexity(Enum):
    TRIVIAL = "trivial"    # "Hola" → Modelo barato
    SIMPLE = "simple"      # "¿Capital de España?" → Modelo estándar
    MODERATE = "moderate"  # "Explica recursión" → Modelo medio
    COMPLEX = "complex"    # "Diseña arquitectura" → Modelo premium
    EXPERT = "expert"      # "Optimiza este sistema distribuido" → Mejor modelo
```

**Factores de Complejidad:**
- `length_score`: Longitud del prompt
- `code_score`: Presencia y complejidad del código
- `keyword_score`: Términos técnicos
- `reasoning_score`: Requiere razonamiento

#### 1.3 DomainDetector (`domain_detector.py`)

Detecta el dominio y tipo de tarea:

```python
class Domain(Enum):
    SOFTWARE = "software"  # Código, APIs, desarrollo
    HARDWARE = "hardware"  # IoT, electrónica
    DATA = "data"          # ML, análisis, estadística
    GENERAL = "general"    # Conversación, creatividad

class TaskType(Enum):
    GENERATION = "generation"      # Crear contenido
    ANALYSIS = "analysis"          # Evaluar/explicar
    TRANSFORMATION = "transformation"  # Modificar/refactorizar
    QA = "qa"                      # Preguntas y respuestas
    REASONING = "reasoning"        # Lógica, matemáticas
    CODE = "code"                  # Específicamente código
```

#### 1.4 Classifier (`classifier.py`)

Orquesta los componentes anteriores:

```python
class Classifier:
    async def classify(self, request: TaskRequest) -> ClassifiedTask:
        # 1. Analizar características
        features = self.analyzer.analyze(request)
        
        # 2. Estimar complejidad
        complexity, factors = self.estimator.estimate(request, features)
        
        # 3. Detectar dominio y tipo
        domain, _ = self.detector.detect_domain(features, request.prompt)
        task_type, _ = self.detector.detect_task_type(request.prompt, features)
        
        return ClassifiedTask(
            original_request=request,
            domain=domain,
            complexity=complexity,
            task_type=task_type,
            features=features.to_dict(),
            confidence=self._calculate_confidence(...)
        )
```

---

## 2. 🎯 Selector de Estrategia (`strategy/`)

Decide cómo ejecutar la tarea basándose en la clasificación.

### Función de Costo Multi-Objetivo

```
J = α·error + β·cost + γ·latency

Donde:
- α (alpha) = 0.50 → Peso de calidad/error
- β (beta)  = 0.30 → Peso de costo monetario
- γ (gamma) = 0.20 → Peso de latencia
```

### Estrategias Disponibles

#### 2.1 DIRECT
```
┌─────────┐     ┌─────────┐
│  Task   │ → │ Model 1 │ → Result
└─────────┘     └─────────┘

• Un solo modelo
• Más rápido y barato
• Para: tareas simples, bajo costo
```

#### 2.2 CASCADE
```
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│  Task   │ → │ Model 1 │ → │ Check   │ → │ Model 2 │ → Result
└─────────┘     └─────────┘     │ Quality │     └─────────┘
                                └─────────┘
                                    ↓ (si OK)
                                  Result

• Empieza con modelo barato
• Escala si la calidad es baja
• Para: complejidad variable
```

#### 2.3 ENSEMBLE
```
                    ┌─────────┐
┌─────────┐     ┌→ │ Model 1 │ ─┐
│  Task   │ → │   └─────────┘   │     ┌───────────┐
└─────────┘     │   ┌─────────┐   │ → │ Aggregate │ → Result
                └→ │ Model 2 │ ─┘     └───────────┘
                    └─────────┘

• Múltiples modelos en paralelo
• Agrega/vota resultados
• Para: máxima precisión
```

#### 2.4 CHAIN
```
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│  Task   │ → │ Step 1  │ → │ Step 2  │ → │ Step 3  │ → Result
└─────────┘     │ Analyze │     │ Generate│     │ Review  │
                └─────────┘     └─────────┘     └─────────┘

• Pipeline de modelos especializados
• Cada paso tiene un propósito
• Para: tareas complejas multi-paso
```

### Selección de Estrategia

```python
class StrategySelector:
    async def select(self, task: ClassifiedTask) -> StrategyPlan:
        # Evaluar cada estrategia
        evaluations = []
        for strategy in StrategyType:
            cost = self._calculate_cost(strategy, task)
            evaluations.append((strategy, cost))
        
        # Seleccionar la de menor costo
        best_strategy = min(evaluations, key=lambda x: x[1])
        
        # Seleccionar modelos para la estrategia
        models = self._select_models(best_strategy, task)
        
        return StrategyPlan(
            strategy_type=best_strategy,
            models=models,
            estimated_cost=...,
            estimated_latency_ms=...,
        )
```

---

## 3. 🚀 Ejecutor (`executor/`)

Ejecuta la estrategia seleccionada.

### Adaptadores de Modelo (`adapters/`)

Cada proveedor tiene su adaptador:

```python
# OpenAI
class OpenAIAdapter(BaseModelAdapter):
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        return ModelResponse(
            content=response.choices[0].message.content,
            tokens_used=response.usage.total_tokens,
            ...
        )

# Anthropic
class AnthropicAdapter(BaseModelAdapter):
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        response = await self.client.messages.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        ...

# Mock (para testing)
class MockModelAdapter(BaseModelAdapter):
    async def invoke(self, prompt: str, **kwargs) -> ModelResponse:
        return ModelResponse(
            content=f"Simulated response for: {prompt[:50]}...",
            tokens_used=len(prompt.split()) + 50,
            ...
        )
```

### Ejecutores por Estrategia

```python
# DirectExecutor - Un modelo
class DirectExecutor(BaseExecutor):
    async def execute(self, task, plan) -> ExecutionResult:
        model = self.registry.get_model(plan.models[0])
        response = await model.invoke(task.original_request.prompt)
        return ExecutionResult(
            response=response.content,
            models_used=[plan.models[0]],
            ...
        )

# CascadeExecutor - Escala si necesario
class CascadeExecutor(BaseExecutor):
    async def execute(self, task, plan) -> ExecutionResult:
        for model_id in plan.models:
            response = await self._try_model(model_id, task)
            if self._quality_sufficient(response):
                return response
        return response  # Último intento

# EnsembleExecutor - Paralelo
class EnsembleExecutor(BaseExecutor):
    async def execute(self, task, plan) -> ExecutionResult:
        responses = await asyncio.gather(*[
            self._execute_model(m, task) for m in plan.models
        ])
        return self._aggregate(responses)
```

---

## 4. 📊 Evaluador (`evaluator/`)

Evalúa la calidad de las respuestas.

### Quality Scorer (`quality_scorer.py`)

```python
class QualityScorer:
    def score(self, response: str, task: ClassifiedTask) -> float:
        scores = {
            'coherence': self._score_coherence(response),
            'relevance': self._score_relevance(response, task),
            'completeness': self._score_completeness(response, task),
            'technical_accuracy': self._score_technical(response, task),
        }
        
        # Peso según tipo de tarea
        weights = self._get_weights(task.task_type)
        
        return sum(s * w for s, w in zip(scores.values(), weights))
```

### Sistema ELO (`elo_system.py`)

Ranking de modelos basado en comparaciones:

```python
class ELOSystem:
    def update_ratings(self, winner: str, loser: str):
        """Actualiza ratings ELO cuando un modelo 'gana' vs otro."""
        expected_win = 1 / (1 + 10 ** ((self.ratings[loser] - self.ratings[winner]) / 400))
        
        self.ratings[winner] += K * (1 - expected_win)
        self.ratings[loser] += K * (0 - (1 - expected_win))
```

---

## 5. 🔄 Feedback Loop (`feedback/`)

Sistema de aprendizaje continuo.

### Señales de Feedback

```python
class LearningSignal(Enum):
    EXPLICIT_POSITIVE = "explicit_positive"  # Usuario da 4-5 estrellas
    EXPLICIT_NEGATIVE = "explicit_negative"  # Usuario da 1-2 estrellas
    IMPLICIT_ACCEPT = "implicit_accept"      # Usuario usa la respuesta
    IMPLICIT_REJECT = "implicit_reject"      # Usuario regenera
    QUALITY_HIGH = "quality_high"            # Score > 0.8
    QUALITY_LOW = "quality_low"              # Score < 0.5
```

### Ajuste de Pesos

```python
class WeightAdjuster:
    def adjust(self, feedback: FeedbackRecord, task: ClassifiedTask):
        """Ajusta los pesos α, β, γ basándose en feedback."""
        
        if feedback.signal == LearningSignal.EXPLICIT_POSITIVE:
            # Reforzar la configuración actual
            self._reinforce_current_weights(task)
        elif feedback.signal == LearningSignal.QUALITY_LOW:
            # Aumentar peso de calidad (α)
            self.weights.alpha += LEARNING_RATE
            self._normalize()
```

---

## 6. 📦 Registry de Modelos (`registry/`)

Gestiona los modelos disponibles.

### ModelEntry

```python
@dataclass
class ModelEntry:
    id: str                          # "gpt-4o-mini"
    name: str                        # "GPT-4o Mini"
    provider: str                    # "openai"
    capabilities: list[str]          # ["code", "reasoning"]
    cost_per_1k_input_tokens: float  # 0.00015
    cost_per_1k_output_tokens: float # 0.0006
    avg_latency_ms: int              # 400
    context_window: int              # 128000
    specializations: dict[str, float] # {"software": 0.8}
    enabled: bool                    # True
```

### ModelRegistry

```python
class ModelRegistry:
    def get_model(self, model_id: str) -> IModelAdapter:
        """Obtiene o crea el adaptador para un modelo."""
        if model_id not in self._adapters:
            self._adapters[model_id] = self._create_adapter(model_id)
        return self._adapters[model_id]
    
    def get_cheapest(self, capabilities: list[str]) -> str:
        """Encuentra el modelo más barato con las capacidades requeridas."""
        ...
    
    def get_fastest(self, capabilities: list[str]) -> str:
        """Encuentra el modelo más rápido."""
        ...
    
    def get_best_for_domain(self, domain: str) -> str:
        """Encuentra el mejor modelo para un dominio específico."""
        ...
```

---

## 7. 🎯 AIModelSelector (`core/selector.py`)

El orquestador principal que une todo.

```python
class AIModelSelector:
    """
    Flujo principal:
    
    1. select(TaskRequest) → SelectionResult
       ├── classify() → ClassifiedTask
       ├── select_strategy() → StrategyPlan
       ├── generate_recommendation() → ModelRecommendation
       ├── execute() → ExecutionResult (opcional)
       └── evaluate() → quality_score
    
    2. recommend(TaskRequest) → ModelRecommendation
       └── Solo clasificación y recomendación, sin ejecución
    
    3. analyze(TaskRequest) → ClassifiedTask
       └── Solo clasificación
    """
    
    async def select(self, request: TaskRequest) -> SelectionResult:
        # Clasificar
        classified = await self.classifier.classify(request)
        
        # Seleccionar estrategia
        plan = await self.strategy_selector.select(classified)
        
        # Generar recomendación con explicación
        recommendation = self._generate_recommendation(classified, plan, request)
        
        # Ejecutar si está configurado
        execution = await self.executor.execute(classified, plan)
        
        # Evaluar
        quality = await self.evaluator.evaluate(execution, classified)
        
        return SelectionResult(
            recommendation=recommendation,  # 🎯 El modelo óptimo
            classified_task=classified,
            strategy_plan=plan,
            execution_result=execution,
            quality_score=quality,
        )
```

---

## 8. 🌐 API REST (`api/`)

FastAPI endpoints para acceso HTTP.

```python
@app.post("/api/v1/select")
async def select_model(request: SelectRequest) -> SelectResponse:
    """Selecciona y ejecuta el modelo óptimo."""
    result = await selector.select(TaskRequest(
        prompt=request.prompt,
        constraints=[Constraint(c) for c in request.constraints],
    ))
    return SelectResponse(
        request_id=result.original_request.request_id,
        recommended_model=result.recommendation.recommended_model,
        reason=result.recommendation.reason,
        response=result.execution_result.response,
        quality_score=result.quality_score,
        ...
    )

@app.post("/api/v1/recommend")
async def recommend_model(request: RecommendRequest) -> RecommendResponse:
    """Solo obtiene la recomendación sin ejecutar."""
    recommendation = await selector.recommend(TaskRequest(
        prompt=request.prompt,
    ))
    return RecommendResponse(
        model=recommendation.recommended_model,
        reason=recommendation.reason,
        confidence=recommendation.confidence,
        alternatives=recommendation.alternatives,
    )
```

---

## 9. 💾 Storage (`storage/`)

Persistencia y caché.

### Cache

```python
class ResponseCache:
    """Caché de respuestas para evitar llamadas repetidas."""
    
    async def get(self, key: str) -> Optional[ExecutionResult]:
        # Buscar en Redis/memoria
        ...
    
    async def set(self, key: str, result: ExecutionResult, ttl: int = 3600):
        # Guardar con TTL
        ...
```

### Database

```python
class MetricsDatabase:
    """Almacena métricas históricas para análisis."""
    
    async def save_execution(self, result: SelectionResult):
        # Guardar en PostgreSQL
        ...
    
    async def get_model_stats(self, model_id: str) -> ModelStats:
        # Estadísticas de uso, calidad, costo
        ...
```

---

## 10. 📊 Métricas (`core/metrics.py`)

Prometheus metrics para monitoreo.

```python
# Contadores
requests_total = Counter('ai_selector_requests_total', 'Total requests')
model_invocations = Counter('ai_selector_model_invocations', 'Model calls', ['model'])

# Histogramas
request_duration = Histogram('ai_selector_request_duration_seconds', 'Latency')
quality_scores = Histogram('ai_selector_quality_score', 'Quality distribution')

# Gauges
active_requests = Gauge('ai_selector_active_requests', 'Current load')
model_cost_total = Gauge('ai_selector_cost_total', 'Accumulated cost')
```

---

## 📁 Estructura de Archivos Completa

```
ai_model_selector/
├── api/
│   ├── __init__.py
│   ├── app.py              # FastAPI application
│   ├── router.py           # Route definitions
│   └── schemas.py          # Pydantic models
│
├── classifier/
│   ├── __init__.py
│   ├── classifier.py       # Main classifier
│   ├── task_analyzer.py    # Feature extraction
│   ├── complexity_estimator.py  # Complexity scoring
│   └── domain_detector.py  # Domain & type detection
│
├── strategy/
│   ├── __init__.py
│   ├── selector.py         # Strategy selection
│   ├── strategy_rules.py   # Rule-based selection
│   ├── strategy_optimizer.py  # Cost function optimization
│   └── cost_model.py       # Cost estimation
│
├── executor/
│   ├── __init__.py
│   ├── base_executor.py    # Base class
│   ├── direct_executor.py  # DIRECT strategy
│   ├── cascade_executor.py # CASCADE strategy
│   ├── ensemble_executor.py # ENSEMBLE strategy
│   ├── chain_executor.py   # CHAIN strategy
│   └── adapters/
│       ├── __init__.py
│       ├── base_adapter.py
│       ├── openai_adapter.py
│       ├── anthropic_adapter.py
│       └── mock_adapter.py
│
├── evaluator/
│   ├── __init__.py
│   ├── evaluator.py        # Main evaluator
│   ├── quality_scorer.py   # Quality metrics
│   ├── elo_system.py       # ELO ranking
│   └── comparator.py       # A/B comparison
│
├── feedback/
│   ├── __init__.py
│   ├── learning.py         # Feedback processing
│   ├── weight_adjuster.py  # Weight tuning
│   └── drift_detector.py   # Performance monitoring
│
├── registry/
│   ├── __init__.py
│   ├── model_registry.py   # Model management
│   └── model_entry.py      # Model definition
│
├── storage/
│   ├── __init__.py
│   ├── cache.py            # Response caching
│   └── database.py         # Metrics storage
│
├── core/
│   ├── __init__.py
│   ├── selector.py         # 🎯 AIModelSelector (principal)
│   ├── orchestrator.py     # Legacy orchestrator
│   ├── controller.py       # Legacy controller
│   ├── config.py           # Configuration
│   ├── metrics.py          # Prometheus metrics
│   └── exceptions.py       # Custom exceptions
│
├── shared/
│   ├── __init__.py
│   ├── types.py            # Data types & enums
│   ├── protocols.py        # Interfaces
│   └── utils.py            # Utilities
│
├── examples/               # Example scripts
├── tests/                  # Test suites
├── docs/                   # Documentation
└── config/                 # Configuration files
```

---

## 🔗 Flujo de Datos Completo

```
User Request
     │
     ▼
┌─────────────────────────────────────────────────────────────────┐
│                      AIModelSelector.select()                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. TaskRequest                                                  │
│     ├── prompt: "Escribe código Python"                         │
│     ├── constraints: [COST_SENSITIVE]                           │
│     └── max_cost: 0.01                                          │
│                              │                                   │
│                              ▼                                   │
│  2. Classifier.classify()                                        │
│     ├── TaskAnalyzer → features                                 │
│     ├── ComplexityEstimator → SIMPLE                            │
│     └── DomainDetector → SOFTWARE, CODE                         │
│                              │                                   │
│                              ▼                                   │
│  3. StrategySelector.select()                                    │
│     ├── Evaluate DIRECT → J = 0.35                              │
│     ├── Evaluate CASCADE → J = 0.45                             │
│     ├── Evaluate ENSEMBLE → J = 0.60                            │
│     └── Winner: DIRECT with gpt-4o-mini                         │
│                              │                                   │
│                              ▼                                   │
│  4. ModelRecommendation                                          │
│     ├── model: gpt-4o-mini                                      │
│     ├── reason: "Optimizado para código, bajo costo"            │
│     └── confidence: 85%                                          │
│                              │                                   │
│                              ▼                                   │
│  5. DirectExecutor.execute()                                     │
│     ├── OpenAIAdapter.invoke()                                  │
│     └── response: "def sort_list(lst):..."                      │
│                              │                                   │
│                              ▼                                   │
│  6. Evaluator.evaluate()                                         │
│     └── quality_score: 0.85                                     │
│                              │                                   │
│                              ▼                                   │
│  7. SelectionResult                                              │
│     ├── recommendation: ModelRecommendation                     │
│     ├── classified_task: ClassifiedTask                         │
│     ├── strategy_plan: StrategyPlan                             │
│     ├── execution_result: ExecutionResult                       │
│     └── quality_score: 0.85                                     │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
     │
     ▼
User gets:
  🎯 Modelo: gpt-4o-mini
  📝 Razón: Optimizado para código, balance costo-calidad
  ✅ Respuesta: def sort_list(lst): ...
  ⭐ Calidad: 0.85
```

---

Este documento cubre la arquitectura completa del sistema. Para uso práctico, consulta el [README principal](../README.md).
