# AquilaX Compound Graph Engine (ACGE) - Sistema Cognitivo

## 📦 Estructura del Proyecto

```
acge/
├── __init__.py              # Package principal
├── core/                    # Núcleo cognitivo
│   ├── __init__.py
│   ├── context_router.py    # Router inteligente CAG/GraphRAG/Hybrid
│   ├── cag_cache.py         # Cache-Augmented Generation
│   ├── graph_rag_retriever.py  # Recuperación desde grafo
│   └── synthesis_engine.py  # Fusión de señales
├── interfaces/              # Contratos abstractos
│   └── __init__.py          # Interfaces + modelos comunes
├── models/                  # Modelos de datos
│   └── compound_kg.py       # Schema del Knowledge Graph
├── adapters/                # Adapters para sistemas externos
├── services/                # Servicios auxiliares
├── patterns/                # Patrones de diseño
├── utils/                   # Utilidades
└── tests/
    ├── unit/
    │   └── test_cognitive_core.py
    └── integration/
```

## 🚀 Quick Start

```python
from acge.core import ContextRouter, CAGCache, GraphRAGRetriever, SynthesisEngine
from acge.interfaces import MarketState, SimulationHypothesis, ContextResult
from datetime import datetime

# 1. Inicializar componentes
router = ContextRouter()
cache = CAGCache()
retriever = GraphRAGRetriever()
synthesis = SynthesisEngine()

# 2. Crear contexto de mercado
market = MarketState(
    regime_name='trending_bull',
    volatility_index=25.0,
    liquidity_condition='normal',
    timestamp=datetime.now().isoformat(),
    active_assets=['BTC', 'ETH']
)

# 3. Procesar query
query = "¿Debería comprar Bitcoin ahora?"

# Clasificar query
classification = router.classify_query(query, market)
print(f"Clasificación: {classification.value}")

# Obtener estrategia y ejecutar
strategy = router.route(query, market)
context_result = strategy.execute(query, market)

# 4. Sintetizar decisión (con hipótesis de simulación)
hypotheses = [
    SimulationHypothesis(
        hypothesis="BTC subirá 5% en 48h",
        confidence=0.72,
        source="mirofish",
        predicted_direction="up"
    )
]

decision = synthesis.synthesize(
    query=query,
    context_result=context_result,
    hypotheses=hypotheses,
    market_regime=market.regime_name
)

print(f"Recomendación: {decision.recommendation}")
print(f"Confianza: {decision.confidence}")
print(f"Riesgos: {decision.risk_factors}")
```

## 🧠 Componentes del Sistema Cognitivo

### 1. ContextRouter Inteligente

Clasifica queries entrantes y decide la estrategia óptima:

| Clasificación | Estrategia | Latencia Esperada | Caso de Uso |
|--------------|-----------|------------------|-------------|
| `knowledge_stable` | CAG | <200ms | Ontología, principios, patrones históricos |
| `realtime_critical` | GraphRAG | <500ms | Precios, eventos recientes, datos de mercado |
| `complex_ambiguous` | Hybrid | <600ms | Consultas multifactoriales, escenarios |
| `strategic_longterm` | Hybrid | <600ms | Análisis macro, tendencias de largo plazo |

**Features:**
- Clasificación heurística basada en keywords y features de la query
- Detección de urgencia y régimen específico
- Explicabilidad completa del routing decision

### 2. CAG Cache (Cache-Augmented Generation)

Proporciona acceso ultrarrápido a conocimiento estable:

**Conocimiento Pre-cargado:**
- **Ontología**: Clases de activos, regímenes, tipos de relaciones
- **Principios**: Gestión de riesgo, criterios de entrada/salida
- **Patrones Históricos**: Flash crash recovery, mean reversion, event-driven
- **Estrategias**: Momentum, mean reversion, tail risk hedging

**Features:**
- LRU cache con límite configurable
- Filtrado por régimen de mercado
- Checksums para integridad de datos
- TTL (Time-To-Live) configurable

### 3. GraphRAG Retriever

Recuperación dinámica desde el grafo de conocimiento:

**Capacidades:**
- Búsqueda semántica con embeddings (RuVector)
- Traversal multi-hop en Neo4j/Memgraph
- Filtrado temporal por frescura de datos
- Extracción automática de patrones predictivos

**Tipos de Nodos:**
- `Asset`: Activos financieros con métricas on-chain
- `Regime`: Regímenes de mercado con volatilidad y liquidez
- `Event`: Eventos catalíticos con impacto y sentimiento
- `Strategy`: Estrategias con perfil de riesgo y regime_affinity
- `Agent`: Agentes multi-agente con credibilidad y specialty
- `Document`: Fuentes con tier de confianza

### 4. Synthesis Engine

Fusiona múltiples fuentes de señal en decisiones coherentes:

**Entradas:**
- Contexto del ContextRouter (CAG/GraphRAG/Hybrid)
- Hipótesis de motores de simulación (MiroFish, etc.)
- Señales cuantitativas (TimesFM, XGBoost, technical analysis)

**Proceso:**
1. Ponderación adaptativa según régimen
2. Extracción de evidencias por fuente
3. Cálculo de confianza combinada
4. Detección de conflictos
5. Determinación de recomendación (BUY/SELL/HOLD/WAIT)
6. Cálculo de parámetros de riesgo (position size, stop-loss, take-profit)

**Salida:**
```python
SynthesizedDecision(
    recommendation="BUY",
    confidence=0.752,
    reasoning="Consenso alcista (75% de señales)...",
    supporting_evidence=["[Contexto]...", "[Hipótesis]...", "[Quant]..."],
    conflicting_evidence=[],
    risk_factors=[],
    suggested_position_size_pct=0.03,
    stop_loss_pct=0.03,
    take_profit_pct=0.06
)
```

## 📊 Modelos de Datos

### Compound Knowledge Graph Schema

```python
# Nodos
AssetNode(symbol, asset_class, liquidity_score, market_cap_usd, on_chain_metrics)
RegimeNode(regime_type, volatility_index, liquidity_condition, start_timestamp)
EventNode(event_type, impact_score, affected_assets, sentiment_polarity)
StrategyNode(name, risk_profile, regime_affinity, performance_metrics)
AgentNode(role, credibility_score, specialty, total_predictions)
DocumentNode(document_type, confidence_tier, source_url)

# Relaciones
CORRELATED_WITH(strength, window, regime_condition)
PRECEDED_BY(causal_strength, lag_days, evidence_count)
LED_TO(confidence, counter_evidence)
HEDGES(risk_reduction, cost_basis)
ANALOG_OF(similarity_score, temporal_distance)
VALIDATED_BY(epistemology_source, confidence_decay)
```

## 🧪 Testing

```bash
# Ejecutar tests unitarios
cd /workspace
python -m pytest acge/tests/unit/test_cognitive_core.py -v

# Test individual
python -c "
from acge.core import ContextRouter
from acge.interfaces import MarketState

router = ContextRouter()
market = MarketState(
    regime_name='trending_bull',
    volatility_index=25.0,
    liquidity_condition='normal',
    timestamp='2024-01-01T00:00:00',
    active_assets=['BTC']
)

result = router.classify_query('¿precio actual de BTC?', market)
print(f'Clasificación: {result.value}')
"
```

## 🔧 Configuración

### Variables de Entorno (Phase 4+)

```bash
# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=<secure>

# Redis (para caché distribuida)
REDIS_URL=redis://localhost:6379/0

# MiroFish (simulación multi-agente)
MIROFISH_API_KEY=<key>
MIROFISH_BASE_URL=http://localhost:5001

# Ollama (LLM local)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

# Monitoreo
PROMETHEUS_PORT=9090
GRAFANA_PORT=3000
```

## 📈 Métricas de Rendimiento

| Componente | Target | Medición |
|-----------|--------|----------|
| ContextRouter clasificación | >90% accuracy | Test set etiquetado |
| CAG latencia | <200ms p95 | Query → response |
| GraphRAG frescura | <300s max age | Timestamp más reciente |
| Synthesis confianza calibrada | Brier <0.25 | Hold-out validation |
| End-to-end critical path | <500ms p95 | Query → signal |

## 🚧 Roadmap

### Fase 1 (Completada ✅)
- [x] Schema Compound KG con Pydantic
- [x] ContextRouter básico
- [x] CAG Cache con conocimiento pre-cargado
- [x] GraphRAG Retriever (mock para dev)
- [x] Synthesis Engine
- [x] Tests unitarios

### Fase 2 (En Progreso)
- [ ] Integración real con Neo4j/Memgraph
- [ ] MiroFish Adapter completo
- [ ] Confidence Calibrator con Brier Score histórico
- [ ] RuVector embeddings para búsqueda semántica

### Fase 3 (Planeada)
- [ ] RLM Controller para queries complejas
- [ ] autoresearch pattern para evolución de ontología
- [ ] Alpha Gate validator
- [ ] Risk Governance con circuit breakers

### Fase 4 (Producción)
- [ ] Kubernetes deployment
- [ ] HashiCorp Vault integration
- [ ] Paper trading live (30 días)
- [ ] Monitoreo Prometheus + Grafana

## ⚠️ Consideraciones Importantes

1. **License Compliance**: MiroFish es AGPL-3.0 → ejecutar como microservicio externo
2. **Risk First**: Todo trade requiere aprobación de Risk Governance
3. **Explainability**: Cada decisión debe tener trazabilidad completa
4. **Fallback Strategy**: Siempre tener fallback a modo conservador
5. **Human-in-the-Loop**: Trades grandes o en crisis requieren aprobación humana

## 📚 Documentación Relacionada

- [Documentación Maestra ACGE v2.3](../README.md)
- [Especificación de Interfaces](./interfaces/README.md)
- [Schema del Knowledge Graph](./models/README.md)
- [Guía de Testing](./tests/README.md)

---

**Estado**: Arquitectura Validada — Listo para Implementación  
**Versión**: 2.3.0  
**Última Actualización**: 2024
