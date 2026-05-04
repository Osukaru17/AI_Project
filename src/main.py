"""
AquilaX Compound Graph Engine - Main Application
Versión: 2.3.0

Sistema cognitivo de trading algorítmico con:
- CAG (Cache-Augmented Generation) para conocimiento estable
- GraphRAG para recuperación dinámica de relaciones complejas
- MiroFish para simulación multi-agente
- Confidence Calibration con Brier Score histórico
- Risk Governance con circuit breakers y approval gates
"""

import asyncio
import logging
import sys
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
import asyncpg

# Importar componentes del sistema cognitivo
from src.core.context_router import ContextRouter, QueryClassification
from src.core.cag_cache import CAGCache, AdaptiveCompressor
from src.core.graph_rag_retriever import GraphRAGRetriever
from src.core.synthesis_engine import SynthesisEngine, SynthesisRequest
from src.adapters.timesfm_adapter import TimesFMAdapter
from src.adapters.mirofish_adapter import MiroFishAdapter
from src.services.arbiter import Arbiter, ArbiterDecision
from src.services.confidence_calibration import ConfidenceCalibrator
from src.services.risk_governance import RiskGovernanceEngine, RiskGate

# Configurar logging estructurado
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('logs/aquilax.log', encoding='utf-8')
    ]
)
logger = logging.getLogger("aquilax.main")


# ============================================================================
# LIFESPAN MANAGEMENT - Inicialización y Shutdown ordenado
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Gestiona el ciclo de vida de la aplicación:
    - Startup: inicializar servicios en orden de dependencia correcto
    - Shutdown: limpieza ordenada de recursos
    """
    
    logger.info("=" * 80)
    logger.info("🚀 INICIANDO AQUILAX COMPOUND GRAPH ENGINE v2.3.0")
    logger.info("=" * 80)
    
    try:
        # ─────────────────────────────────────────────────────────────
        # FASE 1: Conexiones a Bases de Datos
        # ─────────────────────────────────────────────────────────────
        logger.info("📦 Fase 1: Inicializando conexiones a bases de datos...")
        
        # Neo4j Connector (Compound Knowledge Graph)
        from neo4j import AsyncGraphDatabase
        app.state.neo4j_driver = AsyncGraphDatabase.driver(
            uri=os.getenv("NEO4J_URL", "bolt://neo4j:7687"),
            auth=(
                os.getenv("NEO4J_USER", "neo4j"),
                os.getenv("NEO4J_PASSWORD", "aquilax-dev-password")
            ),
            max_connection_pool_size=50,
            connection_acquisition_timeout=30.0
        )
        # Verificar conexión
        await app.state.neo4j_driver.verify_connectivity()
        logger.info("   ✅ Neo4j conectado (Compound KG)")
        
        # PostgreSQL Pool (Métricas y Gobernanza)
        app.state.postgres_pool = await asyncpg.create_pool(
            dsn=os.getenv("DATABASE_URL", "postgresql://aquilax:dev-password@postgres:5432/aquilax"),
            min_size=5,
            max_size=20,
            command_timeout=60
        )
        logger.info("   ✅ PostgreSQL conectado (Persistencia)")
        
        # Redis (Caché y Pub/Sub)
        import redis.asyncio as redis
        app.state.redis_client = redis.from_url(
            url=os.getenv("REDIS_URL", "redis://redis:6379"),
            encoding="utf-8",
            decode_responses=True
        )
        await app.state.redis_client.ping()
        logger.info("   ✅ Redis conectado (Caché)")
        
        # ─────────────────────────────────────────────────────────────
        # FASE 2: Componentes Core del Sistema Cognitivo
        # ─────────────────────────────────────────────────────────────
        logger.info("🧠 Fase 2: Inicializando sistema cognitivo...")
        
        # CAG Cache (Conocimiento estable <200ms)
        app.state.cag_cache = CAGCache(
            redis_client=app.state.redis_client,
            llm_base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
            llm_model=os.getenv("OLLAMA_MODEL_FAST", "llama3:8b"),
            acc_compressor=AdaptiveCompressor(max_tokens=32000),
            ttl_seconds=3600  # 1 hora para conocimiento estable
        )
        logger.info("   ✅ CAG Cache inicializado")
        
        # GraphRAG Retriever (Recuperación dinámica del grafo)
        app.state.graph_rag = GraphRAGRetriever(
            neo4j_driver=app.state.neo4j_driver,
            embedding_model="nomic-embed-text",
            top_k=10,
            max_hops=3
        )
        logger.info("   ✅ GraphRAG Retriever inicializado")
        
        # ContextRouter (Clasificación inteligente de queries)
        app.state.context_router = ContextRouter(
            cag_cache=app.state.cag_cache,
            rag_retriever=app.state.graph_rag,
            classifier_model=None  # Usar clasificador por defecto basado en reglas
        )
        logger.info("   ✅ ContextRouter inicializado")
        
        # ─────────────────────────────────────────────────────────────
        # FASE 3: Adaptadores de Proveedores Externos
        # ─────────────────────────────────────────────────────────────
        logger.info("🔌 Fase 3: Inicializando adaptadores externos...")
        
        # TimesFM Adapter (Forecasting cuantitativo)
        try:
            app.state.timesfm = TimesFMAdapter(
                model_id=os.getenv("TIMESFM_MODEL_ID", "google/timesfm-1.0-200m"),
                device=os.getenv("TIMESFM_DEVICE", "cpu"),
                quantiles=[0.1, 0.5, 0.9]
            )
            logger.info("   ✅ TimesFM Adapter inicializado")
        except Exception as e:
            logger.warning(f"   ⚠️  TimesFM no disponible: {e}")
            app.state.timesfm = None
        
        # MiroFish Adapter (Simulación multi-agente)
        if os.getenv("ENABLE_MIROFISH", "true").lower() == "true":
            try:
                app.state.mirofish = MiroFishAdapter(
                    api_key=os.getenv("MIROFISH_API_KEY", "dev-key-12345"),
                    base_url=os.getenv("MIROFISH_URL", "http://mirofish:5001"),
                    default_model="qwen-plus",
                    max_agents=200,
                    timeout_seconds=300
                )
                logger.info("   ✅ MiroFish Adapter inicializado")
            except Exception as e:
                logger.warning(f"   ⚠️  MiroFish no disponible: {e}")
                app.state.mirofish = None
        else:
            logger.info("   ℹ️  MiroFish deshabilitado por configuración")
            app.state.mirofish = None
        
        # ─────────────────────────────────────────────────────────────
        # FASE 4: Servicios de Inteligencia y Calibración
        # ─────────────────────────────────────────────────────────────
        logger.info("⚙️  Fase 4: Inicializando servicios de inteligencia...")
        
        # Confidence Calibrator (Brier Score histórico)
        app.state.calibrator = ConfidenceCalibrator(
            brier_target=0.25,
            window_days=30,
            postgres_pool=app.state.postgres_pool
        )
        logger.info("   ✅ Confidence Calibrator inicializado")
        
        # Synthesis Engine (Fusión de señales)
        app.state.synthesis_engine = SynthesisEngine(
            calibrator=app.state.calibrator,
            fusion_weights={
                "timesfm": 0.35,
                "mirofish": 0.35,
                "graphrag": 0.20,
                "cag": 0.10
            }
        )
        logger.info("   ✅ Synthesis Engine inicializado")
        
        # Arbiter (Decisión final con Kelly Criterion)
        app.state.arbiter = Arbiter(
            forecast_providers={
                "timesfm": app.state.timesfm,
                "mirofish": app.state.mirofish,
            },
            synthesis_engine=app.state.synthesis_engine,
            kelly_criterion_cap=0.25  # Máximo 25% según Kelly
        )
        logger.info("   ✅ Arbiter inicializado")
        
        # ─────────────────────────────────────────────────────────────
        # FASE 5: Risk Governance
        # ─────────────────────────────────────────────────────────────
        logger.info("🛡️  Fase 5: Inicializando Risk Governance...")
        
        # Cargar configuración de risk gates desde PostgreSQL
        risk_gates = await load_risk_gates_from_db(app.state.postgres_pool)
        
        app.state.risk_governance = RiskGovernanceEngine(
            gates=risk_gates,
            postgres_pool=app.state.postgres_pool
        )
        logger.info("   ✅ Risk Governance Engine inicializado")
        
        # ─────────────────────────────────────────────────────────────
        # FASE 6: Scheduler para Ciclos Autónomos
        # ─────────────────────────────────────────────────────────────
        logger.info("⏰ Fase 6: Inicializando scheduler autónomo...")
        
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        
        scheduler = AsyncIOScheduler()
        
        # Ciclo autónomo cada 4 horas (re-evaluación de posiciones, actualización de régimen)
        scheduler.add_job(
            run_autonomous_cycle,
            trigger="interval",
            hours=4,
            args=[app.state],
            id="autonomous_cycle",
            replace_existing=True
        )
        
        # Limpieza diaria de relaciones expiradas en el grafo
        scheduler.add_job(
            cleanup_expired_relationships,
            trigger="cron",
            hour=3,  # 3 AM
            args=[app.state.neo4j_driver],
            id="graph_cleanup",
            replace_existing=True
        )
        
        scheduler.start()
        app.state.scheduler = scheduler
        logger.info("   ✅ APScheduler inicializado (ciclos autónomos)")
        
        # ─────────────────────────────────────────────────────────────
        # FASE 7: WebSocket Manager para Streaming en Tiempo Real
        # ─────────────────────────────────────────────────────────────
        logger.info("📡 Fase 7: Inicializando WebSocket Manager...")
        
        from src.api.websocket import ConnectionManager
        app.state.websocket_manager = ConnectionManager()
        logger.info("   ✅ WebSocket Manager inicializado")
        
        # ─────────────────────────────────────────────────────────────
        # RESUMEN DE INICIALIZACIÓN
        # ─────────────────────────────────────────────────────────────
        logger.info("=" * 80)
        logger.info("✅ AQUILAX LISTO PARA SERVIR")
        logger.info(f"   • Neo4j: {os.getenv('NEO4J_URL', 'bolt://neo4j:7687')}")
        logger.info(f"   • PostgreSQL: {os.getenv('DATABASE_URL', 'postgresql://...')}")
        logger.info(f"   • Redis: {os.getenv('REDIS_URL', 'redis://redis:6379')}")
        logger.info(f"   • Ollama: {os.getenv('OLLAMA_BASE_URL', 'http://ollama:11434')}")
        logger.info(f"   • MiroFish: {os.getenv('MIROFISH_URL', 'N/A')}")
        logger.info(f"   • Endpoints disponibles: /docs")
        logger.info("=" * 80)
        
        yield  # ← Aplicación corriendo
        
        # ─────────────────────────────────────────────────────────────
        # SHUTDOWN - Limpieza ordenada
        # ─────────────────────────────────────────────────────────────
        logger.info("🛑 INICIANDO SHUTDOWN...")
        
        # 1. Detener scheduler
        if hasattr(app.state, 'scheduler'):
            app.state.scheduler.shutdown(wait=False)
            logger.info("   ✅ Scheduler detenido")
        
        # 2. Cerrar conexiones a bases de datos
        if hasattr(app.state, 'neo4j_driver'):
            await app.state.neo4j_driver.close()
            logger.info("   ✅ Neo4j desconectado")
        
        if hasattr(app.state, 'postgres_pool'):
            await app.state.postgres_pool.close()
            logger.info("   ✅ PostgreSQL desconectado")
        
        if hasattr(app.state, 'redis_client'):
            await app.state.redis_client.close()
            logger.info("   ✅ Redis desconectado")
        
        logger.info("👋 AQUILAX SHUTDOWN COMPLETADO")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"❌ ERROR CRÍTICO DURANTE STARTUP: {e}", exc_info=True)
        raise


# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="AquilaX Compound Graph Engine",
    description="""
## Sistema Cognitivo de Trading Algorítmico
    
ACGE integra múltiples paradigmas de IA para decisiones de trading:
    
- **CAG** (Cache-Augmented Generation): Respuestas <200ms para conocimiento estable
- **GraphRAG**: Recuperación dinámica de relaciones complejas desde Compound KG
- **MiroFish**: Simulación multi-agente para hipótesis predictivas
- **TimesFM**: Forecasting cuantitativo de series temporales
- **Risk Governance**: Circuit breakers y approval gates
    
### Endpoints Principales
    
- `/query`: Enviar query cognitiva y obtener decisión
- `/simulate`: Ejecutar simulación multi-agente
- `/decisions`: Historial de decisiones
- `/metrics`: Métricas de rendimiento
- `/ws/reasoning`: WebSocket para streaming de razonamiento en tiempo real
    """,
    version="2.3.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configurar según entorno
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ENDPOINTS PRINCIPALES
# ============================================================================

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "AquilaX Compound Graph Engine",
        "version": "2.3.0",
        "status": "running",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/health")
async def health_check():
    """
    Health check detallado con estado de todos los componentes.
    """
    health_status = {
        "overall": "healthy",
        "components": {},
        "timestamp": datetime.utcnow().isoformat()
    }
    
    # Verificar Neo4j
    try:
        async with app.state.neo4j_driver.session() as session:
            await session.run("MATCH (n) RETURN count(n) LIMIT 1")
        health_status["components"]["neo4j"] = "healthy"
    except Exception as e:
        health_status["components"]["neo4j"] = f"unhealthy: {str(e)}"
        health_status["overall"] = "degraded"
    
    # Verificar PostgreSQL
    try:
        async with app.state.postgres_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        health_status["components"]["postgres"] = "healthy"
    except Exception as e:
        health_status["components"]["postgres"] = f"unhealthy: {str(e)}"
        health_status["overall"] = "degraded"
    
    # Verificar Redis
    try:
        await app.state.redis_client.ping()
        health_status["components"]["redis"] = "healthy"
    except Exception as e:
        health_status["components"]["redis"] = f"unhealthy: {str(e)}"
        health_status["overall"] = "degraded"
    
    # Verificar Ollama
    try:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.get("http://ollama:11434/api/tags") as resp:
                if resp.status == 200:
                    health_status["components"]["ollama"] = "healthy"
                else:
                    health_status["components"]["ollama"] = f"unhealthy: {resp.status}"
    except Exception as e:
        health_status["components"]["ollama"] = f"unhealthy: {str(e)}"
        health_status["overall"] = "degraded"
    
    status_code = 200 if health_status["overall"] == "healthy" else 503
    return health_status


@app.post("/query", response_model=dict)
async def process_query(query_request: dict):
    """
    Procesar query cognitiva y retornar decisión de trading.
    
    ## Flujo:
    1. ContextRouter clasifica la query (CAG vs GraphRAG vs Hybrid)
    2. Recuperar contexto según estrategia
    3. Synthesis Engine fusiona señales (TimesFM + MiroFish + GraphRAG)
    4. Arbiter genera decisión con Kelly Criterion
    5. Risk Governance evalúa y aprueba/rechaza
    6. Persistir decisión en PostgreSQL
    
    ### Request
    ```json
    {
        "query": "¿Debería comprar BTC ahora?",
        "asset_symbol": "BTC",
        "context": {"regime": "HIGH_VOLATILITY"}
    }
    ```
    """
    from pydantic import BaseModel
    
    class QueryRequest(BaseModel):
        query: str
        asset_symbol: str
        context: dict = {}
    
    try:
        request = QueryRequest(**query_request)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=f"Invalid request: {e.errors()}")
    
    start_time = datetime.utcnow()
    correlation_id = f"qry_{start_time.strftime('%Y%m%d%H%M%S')}_{id(asyncio.current_task())}"
    
    logger.info(f"[{correlation_id}] Procesando query: {request.query[:100]}...")
    
    try:
        # 1. ContextRouter: Clasificar y recuperar contexto
        classification = app.state.context_router.classify_query(
            query=request.query,
            market_context=request.context
        )
        
        context_result = await app.state.context_router.route(
            query=request.query,
            classification=classification,
            market_context=request.context
        )
        
        logger.info(f"[{correlation_id}] Clasificación: {classification.value}, "
                   f"Fuentes: {context_result.sources_used}")
        
        # 2. Synthesis Engine: Fusionar señales
        synthesis_request = SynthesisRequest(
            query=request.query,
            asset_symbol=request.asset_symbol,
            context=context_result,
            market_regime=request.context.get("regime", "UNKNOWN")
        )
        
        synthesis_result = await app.state.synthesis_engine.synthesize(synthesis_request)
        
        # 3. Arbiter: Generar decisión
        arbiter_decision: ArbiterDecision = await app.state.arbiter.decide(
            query=request.query,
            synthesis=synthesis_result,
            market_context=request.context
        )
        
        # 4. Risk Governance: Evaluar decisión
        approval = await app.state.risk_governance.evaluate(
            decision=arbiter_decision,
            correlation_id=correlation_id
        )
        
        # 5. Persistir decisión
        decision_id = await persist_decision_to_db(
            decision=arbiter_decision,
            approval=approval,
            context_result=context_result,
            correlation_id=correlation_id,
            postgres_pool=app.state.postgres_pool
        )
        
        # Calcular latencia
        latency_ms = int((datetime.utcnow() - start_time).total_seconds() * 1000)
        
        logger.info(f"[{correlation_id}] Decisión: {arbiter_decision.action.value} "
                   f"(confianza: {arbiter_decision.confidence:.3f}, "
                   f"latencia: {latency_ms}ms)")
        
        # Retornar respuesta
        return {
            "decision_id": str(decision_id),
            "correlation_id": correlation_id,
            "action": arbiter_decision.action.value,
            "confidence": arbiter_decision.confidence,
            "position_size_pct": arbiter_decision.position_size_pct,
            "entry_price": arbiter_decision.entry_price,
            "stop_loss": arbiter_decision.stop_loss,
            "take_profit": arbiter_decision.take_profit,
            "approval_status": approval.status.value,
            "reasoning": arbiter_decision.reasoning,
            "sources_used": context_result.sources_used,
            "latency_ms": latency_ms,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"[{correlation_id}] Error procesando query: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/decisions", response_model=list)
async def get_decisions(
    limit: int = 50,
    asset_symbol: str = None,
    outcome_status: str = None
):
    """
    Obtener historial de decisiones de trading.
    
    ### Parámetros:
    - `limit`: Número máximo de decisiones (default: 50)
    - `asset_symbol`: Filtrar por activo (opcional)
    - `outcome_status`: Filtrar por resultado (pending/win/loss)
    """
    query = """
        SELECT 
            id, timestamp, asset_symbol, decision_type, confidence_score,
            position_size_pct, entry_price, stop_loss, take_profit,
            regime_context, strategy_name, approval_status, outcome_status,
            pnl_pct, closed_at
        FROM trading_decisions
        WHERE ($1::VARCHAR IS NULL OR asset_symbol = $1)
          AND ($2::VARCHAR IS NULL OR outcome_status = $2)
        ORDER BY timestamp DESC
        LIMIT $3
    """
    
    async with app.state.postgres_pool.acquire() as conn:
        rows = await conn.fetch(query, asset_symbol, outcome_status, limit)
        
        return [dict(row) for row in rows]


@app.get("/metrics")
async def get_metrics():
    """
    Obtener métricas de rendimiento del sistema.
    """
    query = """
        SELECT 
            date, sharpe_ratio_rolling_30d, max_drawdown_pct, win_rate,
            total_trades, capital_end_usd, brier_score_rolling
        FROM performance_metrics
        ORDER BY date DESC
        LIMIT 30
    """
    
    async with app.state.postgres_pool.acquire() as conn:
        rows = await conn.fetch(query)
        
        return {
            "metrics": [dict(row) for row in rows],
            "timestamp": datetime.utcnow().isoformat()
        }


# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

async def load_risk_gates_from_db(pool) -> dict:
    """Cargar configuración de risk gates desde PostgreSQL."""
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM risk_gates_config WHERE is_active = TRUE")
        
        gates = {}
        for row in rows:
            gates[row["regime_name"]] = RiskGate(
                min_confidence=float(row["min_confidence"]),
                max_position_size_pct=float(row["max_position_size_pct"]),
                required_evidence_count=3,  # Default
                regime_blacklist=row["blacklist_assets"] or [],
                circuit_breaker={
                    "max_drawdown": float(row["max_drawdown_trigger"]),
                    "cooldown_minutes": row["cooldown_minutes"],
                    "reset_conditions": ["human_approval", "regime_change"]
                }
            )
        
        # Gate por defecto si no existe para un régimen
        if "default" not in gates:
            gates["default"] = RiskGate()
        
        return gates


async def persist_decision_to_db(
    decision: ArbiterDecision,
    approval,
    context_result,
    correlation_id: str,
    postgres_pool
) -> str:
    """Persistir decisión en PostgreSQL."""
    query = """
        INSERT INTO trading_decisions (
            asset_symbol, decision_type, confidence_score, position_size_pct,
            entry_price, stop_loss, take_profit, regime_context, strategy_name,
            context_router_classification, sources_used, reasoning_trace,
            latency_ms, agent_id, correlation_id, approval_status, approval_reason,
            approved_by, approved_at
        ) VALUES (
            $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19
        ) RETURNING id
    """
    
    async with postgres_pool.acquire() as conn:
        result = await conn.fetchrow(
            query,
            decision.asset_symbol,
            decision.action.value,
            decision.confidence,
            decision.position_size_pct,
            decision.entry_price,
            decision.stop_loss,
            decision.take_profit,
            decision.regime_context,
            decision.strategy_name,
            context_result.classification.value if hasattr(context_result, 'classification') else None,
            context_result.sources_used,
            decision.reasoning,  # JSONB
            decision.latency_ms if hasattr(decision, 'latency_ms') else None,
            decision.agent_id if hasattr(decision, 'agent_id') else None,
            correlation_id,
            approval.status.value,
            approval.reason,
            "system",
            datetime.utcnow()
        )
        
        return result["id"]


async def run_autonomous_cycle(state):
    """
    Ciclo autónomo que se ejecuta cada 4 horas:
    - Actualizar régimen de mercado
    - Re-evaluar posiciones abiertas
    - Limpiar caché expirada
    - Generar reporte de rendimiento
    """
    logger.info("🔄 Iniciando ciclo autónomo...")
    
    try:
        # 1. Detectar régimen actual
        async with state.neo4j_driver.session() as session:
            result = await session.run("""
                MATCH (r:Regime) WHERE r.end_timestamp IS NULL
                RETURN r.name as regime, r.volatility_index, r.liquidity_condition
                ORDER BY r.start_timestamp DESC LIMIT 1
            """)
            record = await result.single()
            
            if record:
                current_regime = record["regime"]
                logger.info(f"   Régimen actual: {current_regime}")
                
                # Actualizar estado en Risk Governance
                state.risk_governance.state.current_regime = current_regime
        
        # 2. Re-evaluar posiciones abiertas
        async with state.postgres_pool.acquire() as conn:
            open_positions = await conn.fetch("""
                SELECT id, asset_symbol, decision_type, entry_price
                FROM trading_decisions
                WHERE outcome_status = 'pending'
            """)
            
            logger.info(f"   Posiciones abiertas: {len(open_positions)}")
            
            # Aquí iría lógica de re-evaluación (trailing stop, etc.)
        
        # 3. Limpiar caché expirada
        await state.cag_cache.cleanup_expired()
        logger.info("   Caché limpiada")
        
        logger.info("✅ Ciclo autónomo completado")
        
    except Exception as e:
        logger.error(f"Error en ciclo autónomo: {e}", exc_info=True)


async def cleanup_expired_relationships(neo4j_driver):
    """Limpiar relaciones expiradas en el grafo."""
    logger.info("🧹 Limpiando relaciones expiradas...")
    
    try:
        async with neo4j_driver.session() as session:
            result = await session.run("""
                MATCH ()-[rel:CORRELATED_WITH|PRECEDED_BY|LED_TO]->()
                WHERE rel.validity_end < datetime()
                DELETE rel
                RETURN count(rel) as deleted_count
            """)
            record = await result.single()
            
            if record:
                logger.info(f"   Relaciones eliminadas: {record['deleted_count']}")
        
    except Exception as e:
        logger.error(f"Error limpiando relaciones: {e}", exc_info=True)
