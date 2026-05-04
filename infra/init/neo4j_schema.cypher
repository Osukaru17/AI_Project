// ─────────────────────────────────────────────────────────────
// COMPOUND KNOWLEDGE GRAPH SCHEMA - Neo4j/Cypher
// AquilaX Compound Graph Engine v2.3.0
// ─────────────────────────────────────────────────────────────

// ============================================================================
// 1. CONSTRAINTS & INDEXES - Performance y Validación de Integridad
// ============================================================================

// Constraints para nodos únicos por tipo y propiedad clave
CREATE CONSTRAINT asset_symbol_unique IF NOT EXISTS
FOR (a:Asset) REQUIRE a.symbol IS UNIQUE;

CREATE CONSTRAINT regime_name_unique IF NOT EXISTS
FOR (r:Regime) REQUIRE r.name IS UNIQUE;

CREATE CONSTRAINT event_id_unique IF NOT EXISTS
FOR (e:Event) REQUIRE e.event_id IS UNIQUE;

CREATE CONSTRAINT strategy_name_unique IF NOT EXISTS
FOR (s:Strategy) REQUIRE s.name IS UNIQUE;

CREATE CONSTRAINT agent_id_unique IF NOT EXISTS
FOR (a:Agent) REQUIRE a.agent_id IS UNIQUE;

CREATE CONSTRAINT document_hash_unique IF NOT EXISTS
FOR (d:Document) REQUIRE d.content_hash IS UNIQUE;

// Índices temporales para queries eficientes por ventana de tiempo
CREATE INDEX event_timestamp_idx IF NOT EXISTS FOR (e:Event) ON (e.timestamp);
CREATE INDEX regime_start_idx IF NOT EXISTS FOR (r:Regime) ON (r.start_timestamp);
CREATE INDEX relationship_temporal_idx IF NOT EXISTS FOR ()-[rel:CORRELATED_WITH|PRECEDED_BY|LED_TO]-() ON (rel.timestamp, rel.validity_end);

// Índices semánticos para búsqueda por embeddings (RuVector integration)
CREATE INDEX asset_embedding_idx IF NOT EXISTS FOR (a:Asset) ON (a.embedding);
CREATE INDEX document_embedding_idx IF NOT EXISTS FOR (d:Document) ON (d.embedding);

// Índices compuestos para filtros comunes
CREATE INDEX asset_class_liquidity_idx IF NOT EXISTS FOR (a:Asset) ON (a.asset_class, a.liquidity_score);
CREATE INDEX event_type_impact_idx IF NOT EXISTS FOR (e:Event) ON (e.event_type, e.impact_score);

// ============================================================================
// 2. NODE LABELS Y PROPIEDADES - Schema Documentado
// ============================================================================

// Asset Node: Representa activos financieros
// (:Asset {symbol: "BTC", asset_class: "crypto", liquidity_score: 0.95})
CREATE INDEX asset_node_idx IF NOT EXISTS FOR (a:Asset) ON (a.symbol);

// Regime Node: Estados del mercado con propiedades macroeconómicas
// (:Regime {name: "HIGH_VOLATILITY", volatility_index: 85.5, liquidity_condition: "tight"})
CREATE INDEX regime_node_idx IF NOT EXISTS FOR (r:Regime) ON (r.name);

// Event Node: Eventos catalizadores con impacto medido
// (:Event {event_id: "evt_fomc_2024_03", event_type: "FOMC", impact_score: 0.8})
CREATE INDEX event_node_idx IF NOT EXISTS FOR (e:Event) ON (e.event_id);

// Strategy Node: Estrategias de trading con afinidad a regímenes
// (:Strategy {name: "momentum_crypto", risk_profile: "aggressive"})
CREATE INDEX strategy_node_idx IF NOT EXISTS FOR (s:Strategy) ON (s.name);

// Agent Node: Agentes cognitivos con especialidad y credibilidad
// (:Agent {agent_id: "macro_analyst_01", specialty: "macro_indicators", credibility_score: 0.87})
CREATE INDEX agent_node_idx IF NOT EXISTS FOR (a:Agent) ON (a.agent_id);

// Document Node: Documentos fuente con tier de confianza epistemológica
// (:Document {content_hash: "sha256:abc123...", confidence_tier: "EXTRACTED", source: "bloomberg"})
CREATE INDEX document_node_idx IF NOT EXISTS FOR (d:Document) ON (d.content_hash);

// ============================================================================
// 3. RELATIONSHIPS TIPADAS - Relaciones Temporales y Causales
// ============================================================================

// CORRELATED_WITH: Correlación estadística entre activos o eventos
// - strength: [-1.0, 1.0]
// - window: ventana de cálculo en días
// - regime_condition: régimen donde aplica la correlación
// - validity_end: cuándo expira la relación
MATCH (a1:Asset), (a2:Asset)
WHERE a1 <> a2
MERGE (a1)-[rel:CORRELATED_WITH]->(a2)
ON CREATE SET 
    rel.strength = 0.0,
    rel.window = 30,
    rel.regime_condition = "NORMAL",
    rel.timestamp = datetime(),
    rel.validity_end = datetime() + duration({days: 90}),
    rel.evidence_count = 1;

// PRECEDED_BY: Relación causal temporal (evento A precede a B)
// - causal_strength: [0.0, 1.0]
// - lag_days: retraso promedio en días
// - evidence_count: número de observaciones
MATCH (e1:Event), (e2:Event)
WHERE e1 <> e2 AND e1.timestamp < e2.timestamp
MERGE (e2)-[rel:PRECEDED_BY]->(e1)
ON CREATE SET
    rel.causal_strength = 0.5,
    rel.lag_days = abs(duration.between(e1.timestamp, e2.timestamp).days),
    rel.evidence_count = 1,
    rel.timestamp = datetime();

// LED_TO: Relación causal directa (evento llevó a resultado)
// - confidence: nivel de certeza causal
// - counter_evidence: evidencia contradictoria
// - regime_filter: regímenes donde aplica
MATCH (e:Event), (a:Asset)
MERGE (e)-[rel:LED_TO]->(a)
ON CREATE SET
    rel.confidence = 0.5,
    rel.counter_evidence = 0,
    rel.regime_filter = ["ALL"],
    rel.timestamp = datetime();

// VALIDATED_BY: Validación epistemológica de conocimiento
// - epistemology_source: fuente de validación (backtest, academic_paper, etc.)
// - confidence_decay: tasa de degradación de confianza por tiempo
MATCH (d:Document)
MERGE (d)-[rel:VALIDATED_BY]->(:ValidationSource {name: "historical_backtest"})
ON CREATE SET
    rel.epistemology_source = "backtest",
    rel.confidence_decay = 0.01,  // 1% por día
    rel.timestamp = datetime();

// ANALOG_OF: Patrones históricos análogos (re-framing temporal)
// - similarity_score: similitud estructural
// - temporal_distance: distancia en tiempo entre patrones
MATCH (e1:Event), (e2:Event)
WHERE e1 <> e2 AND e1.event_type = e2.event_type
MERGE (e1)-[rel:ANALOG_OF]->(e2)
ON CREATE SET
    rel.similarity_score = 0.0,
    rel.temporal_distance = abs(duration.between(e1.timestamp, e2.timestamp).days),
    rel.timestamp = datetime();

// HEDGES: Relaciones de cobertura de riesgo
// - risk_reduction: reducción de riesgo estimada
// - cost_basis: costo de implementar el hedge
MATCH (a1:Asset), (a2:Asset)
MERGE (a1)-[rel:HEDGES]->(a2)
ON CREATE SET
    rel.risk_reduction = 0.0,
    rel.cost_basis = 0.0,
    rel.timestamp = datetime();

// OPERATES_IN: Estrategias que operan en regímenes específicos
MATCH (s:Strategy), (r:Regime)
MERGE (s)-[rel:OPERATES_IN]->(r)
ON CREATE SET
    rel.performance_score = 0.0,
    rel.trade_count = 0,
    rel.timestamp = datetime();

// SPECIALIZES_IN: Agentes especializados en tipos de análisis
MATCH (a:Agent), (s:Strategy)
MERGE (a)-[rel:SPECIALIZES_IN]->(s)
ON CREATE SET
    rel.proficiency = 0.5,
    rel.timestamp = datetime();

// EXTRACTED_FROM: Documentos extraídos de fuentes
MATCH (d:Document), (e:Event)
MERGE (d)-[rel:EXTRACTED_FROM]->(e)
ON CREATE SET
    rel.extraction_confidence = 0.0,
    rel.timestamp = datetime();

// ============================================================================
// 4. PROCEDIMIENTOS ALMACENADOS - Utilidades APOC
// ============================================================================

// Procedimiento para limpiar relaciones expiradas
// CALL apoc.periodic.commit("
//   MATCH ()-[rel:CORRELATED_WITH|PRECEDED_BY|LED_TO]->()
//   WHERE rel.validity_end < datetime()
//   DELETE rel
//   RETURN count(rel)
// ", {}) Y batch, committed, failed, retries, error_message, operations;

// Procedimiento para actualizar confianza basada en evidencia
// CALL apoc.periodic.commit("
//   MATCH (n)-[rel:CORRELATED_WITH|PRECEDED_BY|LED_TO]->(m)
//   WHERE rel.evidence_count > 0
//   SET rel.confidence = CASE 
//     WHEN rel.evidence_count < 3 THEN LEAST(0.7, rel.confidence)
//     WHEN rel.evidence_count < 10 THEN LEAST(0.85, rel.confidence)
//     ELSE LEAST(0.95, rel.confidence)
//   END
//   RETURN count(rel)
// ", {}) Y batch, committed, failed, retries, error_message, operations;

// ============================================================================
// 5. VISTAS PRE-COMPUTADAS - Optimización de Queries
// ============================================================================

// Vista de God Nodes (alta centralidad para detección de puntos críticos)
// Esto se actualiza periódicamente vía scheduler
// MATCH (n)
// WITH n, size((n)--()) as degree
// ORDER BY degree DESC
// LIMIT 100
// SET n.is_god_node = true, n.degree_centrality = degree;

// Vista de patrones predictivos por régimen
// MATCH (e1:Event)-[r:PRECEDED_BY]->(e2:Event)
// WHERE r.causal_strength > 0.6 AND r.evidence_count >= 5
// WITH e1.event_type as pattern_from, e2.event_type as pattern_to, 
//      avg(r.lag_days) as avg_lag, avg(r.causal_strength) as strength
// MERGE (p:PredictivePattern {from: pattern_from, to: pattern_to})
// ON CREATE SET p.avg_lag = avg_lag, p.strength = strength, p.created = datetime();

// ============================================================================
// 6. DATA SEEDING - Datos Iniciales de Ejemplo
// ============================================================================

// Crear regímenes base
MERGE (r1:Regime {name: "TRENDING_BULL"})
SET r1.volatility_index = 25.0,
    r1.liquidity_condition = "abundant",
    r1.start_timestamp = datetime("2023-01-01");

MERGE (r2:Regime {name: "TRENDING_BEAR"})
SET r2.volatility_index = 35.0,
    r2.liquidity_condition = "normal",
    r2.start_timestamp = datetime("2022-06-01");

MERGE (r3:Regime {name: "HIGH_VOLATILITY"})
SET r3.volatility_index = 75.0,
    r3.liquidity_condition = "tight",
    r3.start_timestamp = datetime("2020-03-01");

MERGE (r4:Regime {name: "CRISIS_LIQUIDITY"})
SET r4.volatility_index = 95.0,
    r4.liquidity_condition = "crisis",
    r4.start_timestamp = datetime("2020-03-15");

MERGE (r5:Regime {name: "RANGING"})
SET r5.volatility_index = 20.0,
    r5.liquidity_condition = "normal",
    r5.start_timestamp = datetime("2023-06-01");

// Crear activos base (crypto)
MERGE (btc:Asset {symbol: "BTC", asset_class: "crypto"})
SET btc.liquidity_score = 0.98,
    btc.market_cap_usd = 850000000000,
    btc.name = "Bitcoin";

MERGE (eth:Asset {symbol: "ETH", asset_class: "crypto"})
SET eth.liquidity_score = 0.95,
    eth.market_cap_usd = 380000000000,
    eth.name = "Ethereum";

MERGE (sol:Asset {symbol: "SOL", asset_class: "crypto"})
SET sol.liquidity_score = 0.85,
    sol.market_cap_usd = 65000000000,
    sol.name = "Solana";

// Crear estrategias base
MERGE (s1:Strategy {name: "momentum_breakout"})
SET s1.risk_profile = "aggressive",
    s1.min_liquidity_score = 0.80,
    s1.regime_affinity = ["TRENDING_BULL", "HIGH_VOLATILITY"];

MERGE (s2:Strategy {name: "mean_reversion"})
SET s2.risk_profile = "moderate",
    s2.min_liquidity_score = 0.70,
    s2.regime_affinity = ["RANGING"];

MERGE (s3:Strategy {name: "tail_hedge"})
SET s3.risk_profile = "conservative",
    s3.min_liquidity_score = 0.90,
    s3.regime_affinity = ["CRISIS_LIQUIDITY", "HIGH_VOLATILITY"];

// Crear agentes cognitivos base
MERGE (a1:Agent {agent_id: "macro_analyst_01"})
SET a1.specialty = "macro_indicators",
    a1.credibility_score = 0.85,
    a1.role = "analyst",
    a1.traits = ["cautious", "data-driven"];

MERGE (a2:Agent {agent_id: "quant_trader_01"})
SET a2.specialty = "technical_signals",
    a2.credibility_score = 0.80,
    a2.role = "trader",
    a2.traits = ["aggressive", "pattern-seeking"];

MERGE (a3:Agent {agent_id: "risk_manager_01"})
SET a3.specialty = "downside_scenarios",
    a3.credibility_score = 0.90,
    a3.role = "risk_manager",
    a3.traits = ["conservative", "tail-risk-aware"];

MERGE (a4:Agent {agent_id: "sentiment_analyst_01"})
SET a4.specialty = "social_signals",
    a4.credibility_score = 0.75,
    a4.role = "analyst",
    a4.traits = ["empathetic", "news-sensitive"];

// Relacionar estrategias con regímenes
MATCH (s:Strategy {name: "momentum_breakout"}), (r:Regime)
WHERE r.name IN ["TRENDING_BULL", "HIGH_VOLATILITY"]
MERGE (s)-[:OPERATES_IN {performance_score: 0.75, trade_count: 0}]->(r);

MATCH (s:Strategy {name: "mean_reversion"}), (r:Regime {name: "RANGING"})
MERGE (s)-[:OPERATES_IN {performance_score: 0.70, trade_count: 0}]->(r);

MATCH (s:Strategy {name: "tail_hedge"}), (r:Regime)
WHERE r.name IN ["CRISIS_LIQUIDITY", "HIGH_VOLATILITY"]
MERGE (s)-[:OPERATES_IN {performance_score: 0.85, trade_count: 0}]->(r);

// Relacionar agentes con estrategias
MATCH (a:Agent {agent_id: "macro_analyst_01"}), (s:Strategy)
MERGE (a)-[:SPECIALIZES_IN {proficiency: 0.80}]->(s);

MATCH (a:Agent {agent_id: "quant_trader_01"}), (s:Strategy)
WHERE s.name IN ["momentum_breakout", "mean_reversion"]
MERGE (a)-[:SPECIALIZES_IN {proficiency: 0.85}]->(s);

MATCH (a:Agent {agent_id: "risk_manager_01"}), (s:Strategy {name: "tail_hedge"})
MERGE (a)-[:SPECIALIZES_IN {proficiency: 0.95}]->(s);

// ============================================================================
// 7. CONSULTAS DE EJEMPLO - Para Testing y Debugging
// ============================================================================

// Query 1: Obtener régimen actual
// MATCH (r:Regime) WHERE r.end_timestamp IS NULL RETURN r ORDER BY r.start_timestamp DESC LIMIT 1;

// Query 2: Encontrar patrones predictivos para un activo en régimen específico
// MATCH (a:Asset {symbol: "BTC"})<-[:LED_TO]-(e:Event)
// MATCH (e)-[:PRECEDED_BY {regime_condition: "HIGH_VOLATILITY"}]->(e2:Event)
// RETURN e.event_type, e2.event_type, avg(duration.between(e2.timestamp, e.timestamp).days) as avg_lag
// ORDER BY avg_lag;

// Query 3: Calcular correlaciones activas en ventana reciente
// MATCH (a1:Asset)-[rel:CORRELATED_WITH]->(a2:Asset)
// WHERE rel.validity_end > datetime() AND rel.evidence_count >= 5
// RETURN a1.symbol, a2.symbol, rel.strength, rel.evidence_count
// ORDER BY abs(rel.strength) DESC;

// Query 4: Encontrar agentes especializados para una estrategia
// MATCH (a:Agent)-[rel:SPECIALIZES_IN]->(s:Strategy {name: "momentum_breakout"})
// WHERE rel.proficiency > 0.7
// RETURN a.agent_id, a.specialty, rel.proficiency
// ORDER BY rel.proficiency DESC;

// ============================================================================
// FIN DEL SCHEMA
// ============================================================================
