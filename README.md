# 🎯 AI Model Selector

Sistema experto para selección automática e inteligente de modelos de IA con optimización multiobjetivo.

**¿Por qué usar AI Model Selector?** 

En lugar de elegir manualmente qué modelo usar para cada tarea, este sistema:
1. **Analiza tu tarea** (dominio, complejidad, tipo)
2. **Recomienda el modelo óptimo** con explicación de por qué
3. **Ejecuta automáticamente** con la mejor estrategia
4. **Optimiza** costo, latencia y calidad según tus restricciones

---

## 🚀 Quick Start

### Instalación

```bash
# Clonar e instalar
git clone https://github.com/your-repo/ai_model_selector.git
cd ai_model_selector
pip install -e ".[full]"
```

### Uso Básico (Sin API Keys)

El sistema funciona completamente offline con modelos mock para pruebas:

```python
import asyncio
from ai_model_selector import AIModelSelector, TaskRequest, Constraint
from ai_model_selector.classifier import Classifier
from ai_model_selector.strategy import StrategySelector
from ai_model_selector.registry import ModelRegistry
from ai_model_selector.executor import DirectExecutor
from ai_model_selector.evaluator import Evaluator

async def main():
    # Crear el selector
    registry = ModelRegistry()
    selector = AIModelSelector(
        classifier=Classifier(),
        strategy_selector=StrategySelector(),
        model_registry=registry,
        executor=DirectExecutor(registry),
        evaluator=Evaluator(),
    )
    
    # Seleccionar modelo para una tarea
    result = await selector.select(TaskRequest(
        prompt="Escribe una función Python para ordenar una lista",
        constraints=[Constraint.COST_SENSITIVE],
    ))
    
    # Ver la recomendación
    print(result.summary())

asyncio.run(main())
```

**Output:**
```
======================================================================
📊 RESULTADO DE SELECCIÓN DE MODELO
======================================================================

📝 Tarea: Escribe una función Python para ordenar una lista

📋 Clasificación:
   • Dominio: SOFTWARE
   • Complejidad: SIMPLE
   • Tipo: GENERATION
   • Confianza: 85%

🎯 Modelo Óptimo: GPT-4o Mini (openai)
   Razón: Optimizado para tareas de desarrollo de software | Balance óptimo costo-calidad | Prioriza bajo costo
   Confianza: 82%
   Costo estimado: $0.000150
   Latencia estimada: 400ms

🎲 Estrategia: DIRECT
   Modelos en plan: gpt-4o-mini

✅ Ejecución:
   • Tokens usados: 150
   • Latencia real: 45ms
   • Costo real: $0.000012
   • Calidad: 0.85/1.0

======================================================================
```

### Con API Keys (Producción)

```bash
# Configurar API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# El sistema detecta automáticamente y usa APIs reales
python your_script.py
```

---

## 📋 Tipos de Tareas Soportadas

| Tipo | Ejemplo | Estrategia Típica |
|------|---------|-------------------|
| **QA** | "¿Qué es Python?" | DIRECT (modelo rápido) |
| **Código** | "Escribe una función de sort" | DIRECT/CASCADE |
| **Análisis** | "Explica microservicios vs monolitos" | ENSEMBLE |
| **Transformación** | "Refactoriza este código" | CHAIN |
| **Razonamiento** | "Resuelve esta ecuación" | CASCADE |
| **Creativo** | "Escribe un poema sobre IA" | DIRECT |

---

## 🔧 Restricciones Disponibles

```python
from ai_model_selector import Constraint

# Optimizar para bajo costo
TaskRequest(prompt="...", constraints=[Constraint.COST_SENSITIVE])

# Optimizar para respuesta rápida
TaskRequest(prompt="...", constraints=[Constraint.LATENCY_SENSITIVE])

# Optimizar para máxima calidad
TaskRequest(prompt="...", constraints=[Constraint.ACCURACY_CRITICAL])

# Límites explícitos
TaskRequest(
    prompt="...",
    max_cost=0.01,        # Máximo $0.01
    max_latency_ms=1000,  # Máximo 1 segundo
)
```

---

## 🏗️ Estrategias de Ejecución

| Estrategia | Descripción | Cuándo Usar |
|------------|-------------|-------------|
| **DIRECT** | Un modelo, ejecución directa | Tareas simples, bajo costo |
| **CASCADE** | Secuencial con early-exit | Complejidad variable |
| **ENSEMBLE** | Paralelo con agregación | Alta precisión requerida |
| **CHAIN** | Pipeline especializado | Tareas multi-paso |

---

## 📊 API REST

### Iniciar Servidor

```bash
uvicorn ai_model_selector.api.app:app --host 0.0.0.0 --port 8000
```

### Endpoints

```bash
# Seleccionar modelo y ejecutar
curl -X POST http://localhost:8000/api/v1/select \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Escribe código Python",
    "constraints": ["cost_sensitive"]
  }'

# Solo obtener recomendación (sin ejecutar)
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Mi tarea aquí"}'

# Listar modelos disponibles
curl http://localhost:8000/api/v1/models

# Health check
curl http://localhost:8000/health

# Métricas (Prometheus)
curl http://localhost:8000/metrics
```

### Documentación Interactiva

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## 🐳 Docker

### Docker Compose (Desarrollo)

```bash
docker-compose up -d
```

Servicios incluidos:
- API (puerto 8000)
- Redis (caché)
- PostgreSQL (métricas)
- Prometheus (monitoreo)
- Grafana (dashboards)

### Docker Solo

```bash
docker build -t ai-selector .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  ai-selector
```

---

## 📁 Estructura del Proyecto

```
ai_model_selector/
├── api/              # REST API (FastAPI)
├── classifier/       # Clasificación de tareas
├── strategy/         # Selección de estrategia
├── executor/         # Ejecución de modelos
│   └── adapters/     # Adaptadores (OpenAI, Anthropic, Mock)
├── evaluator/        # Evaluación y métricas
├── feedback/         # Sistema de aprendizaje
├── registry/         # Registro de modelos
├── storage/          # Persistencia y caché
├── core/             # Orquestación (AIModelSelector)
├── shared/           # Tipos y utilidades
├── examples/         # Scripts de ejemplo
├── tests/            # Tests unitarios e integración
├── docs/             # Documentación técnica
└── config/           # Archivos de configuración
```

---

## 🧪 Tests

```bash
# Todos los tests
pytest tests/ -v

# Solo unitarios
pytest tests/unit -v

# Con cobertura
pytest tests/ --cov=ai_model_selector --cov-report=html
```

---

## 📈 Modelos Disponibles

| Modelo | Provider | Costo/1K tokens | Latencia | Mejor Para |
|--------|----------|-----------------|----------|------------|
| gpt-4o-mini | OpenAI | $0.00015 | 400ms | General, código |
| gpt-4o | OpenAI | $0.005 | 800ms | Tareas complejas |
| claude-3-haiku | Anthropic | $0.00025 | 300ms | Rápido, económico |
| claude-3.5-sonnet | Anthropic | $0.003 | 600ms | Alta calidad |
| mock | Local | $0 | 50ms | Testing |

---

## ⚙️ Configuración

### config.yaml

```yaml
app:
  name: "AI Model Selector"
  environment: "production"

models:
  default_provider: "openai"
  fallback_to_mock: true

strategy:
  default_weights:
    alpha: 0.50  # Calidad
    beta: 0.30   # Costo
    gamma: 0.20  # Latencia

budget:
  max_cost_per_request: 1.00
  daily_limit: 100.00
```

### Variables de Entorno

```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
AI_MODEL_SELECTOR_CONFIG=./config.yaml
LOG_LEVEL=INFO
```

---

## 📚 Documentación Adicional

- **[Arquitectura y Funcionamiento](docs/ARCHITECTURE.md)** - Detalles técnicos de cada componente
- **[API Interactiva](http://localhost:8000/docs)** - Swagger UI (cuando el servidor está corriendo)

---

## 🤝 Contribuir

1. Fork el repositorio
2. Crea una rama (`git checkout -b feature/nueva-funcionalidad`)
3. Commit (`git commit -m 'Añade nueva funcionalidad'`)
4. Push (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

---

## 📄 Licencia

MIT License - ver [LICENSE](LICENSE) para detalles.

---

## 🎯 Resumen

```
┌─────────────────────────────────────────────────────────────────┐
│                     AI Model Selector                           │
├─────────────────────────────────────────────────────────────────┤
│  Tu Tarea  →  Clasificar  →  Recomendar  →  Ejecutar  →  Evaluar │
│                                                                  │
│  "Escribe código"                                               │
│       ↓                                                         │
│  Domain: SOFTWARE, Complexity: SIMPLE, Type: GENERATION         │
│       ↓                                                         │
│  🎯 Modelo Óptimo: gpt-4o-mini                                  │
│     Razón: Optimizado para código, balance costo-calidad        │
│       ↓                                                         │
│  Estrategia: DIRECT → Ejecutar → Calidad: 0.85                 │
└─────────────────────────────────────────────────────────────────┘
```

**¡El sistema te dice QUÉ modelo usar y POR QUÉ!** 🚀
