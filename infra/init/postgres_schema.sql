-- ============================================================================
-- POSTGRESQL SCHEMA - AquilaX Compound Graph Engine v2.3.0
-- Persistencia de Métricas, Gobernanza y Auditoría
-- ============================================================================

-- ============================================================================
-- 1. EXTENSIONES Y CONFIGURACIÓN
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_stat_statements";
CREATE EXTENSION IF NOT EXISTS "timescaledb" CASCADE;  -- Para series temporales

-- ============================================================================
-- 2. TABLAS PRINCIPALES
-- ============================================================================

-- Decisiones de Trading (audit trail inmutable)
CREATE TABLE IF NOT EXISTS trading_decisions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    asset_symbol VARCHAR(20) NOT NULL,
    decision_type VARCHAR(10) NOT NULL CHECK (decision_type IN ('BUY', 'SELL', 'HOLD')),
    confidence_score DECIMAL(5,4) NOT NULL CHECK (confidence_score BETWEEN 0 AND 1),
    position_size_pct DECIMAL(6,4) NOT NULL,
    entry_price DECIMAL(18,8),
    stop_loss DECIMAL(18,8),
    take_profit DECIMAL(18,8),
    regime_context VARCHAR(50) NOT NULL,
    strategy_name VARCHAR(100),
    
    -- Trazabilidad cognitiva
    context_router_classification VARCHAR(50),
    sources_used TEXT[],  -- Array de fuentes: ["cag", "graphrag", "mirofish"]
    reasoning_trace JSONB,  -- Traza completa del razonamiento
    
    -- Metadatos de ejecución
    latency_ms INTEGER,
    agent_id VARCHAR(100),
    correlation_id VARCHAR(100),  -- Para tracing distribuido
    
    -- Estado de aprobación
    approval_status VARCHAR(30) DEFAULT 'pending' CHECK (approval_status IN ('pending', 'approved_auto', 'approved_human', 'rejected')),
    approval_reason TEXT,
    approved_by VARCHAR(100),  -- 'system' o user_id
    approved_at TIMESTAMPTZ,
    
    -- Resultado (se actualiza post-ejecución)
    outcome_status VARCHAR(20),  -- 'win', 'loss', 'breakeven', 'pending'
    exit_price DECIMAL(18,8),
    pnl_usd DECIMAL(18,2),
    pnl_pct DECIMAL(8,4),
    closed_at TIMESTAMPTZ,
    
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Índices para queries frecuentes
CREATE INDEX idx_decisions_timestamp ON trading_decisions(timestamp DESC);
CREATE INDEX idx_decisions_asset ON trading_decisions(asset_symbol);
CREATE INDEX idx_decisions_outcome ON trading_decisions(outcome_status) WHERE outcome_status IS NOT NULL;
CREATE INDEX idx_decisions_regime ON trading_decisions(regime_context);
CREATE INDEX idx_decisions_strategy ON trading_decisions(strategy_name);

-- Hipótesis de Simulación (MiroFish output)
CREATE TABLE IF NOT EXISTS simulation_hypotheses (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    simulation_id VARCHAR(100) NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    hypothesis_text TEXT NOT NULL,
    predicted_direction VARCHAR(10) CHECK (predicted_direction IN ('bullish', 'bearish', 'neutral')),
    predicted_confidence DECIMAL(5,4) NOT NULL,
    calibrated_confidence DECIMAL(5,4),
    time_horizon_hours INTEGER,
    
    -- Calibración
    brier_score_contribution DECIMAL(8,6),
    calibration_metadata JSONB,
    
    -- Contexto
    regime_context VARCHAR(50),
    agent_mix TEXT[],
    source VARCHAR(50) DEFAULT 'mirofish',
    
    -- Resultado (se actualiza cuando se resuelve)
    actual_outcome BOOLEAN,  -- True si la hipótesis fue correcta
    resolved_at TIMESTAMPTZ,
    
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_hypotheses_simulation ON simulation_hypotheses(simulation_id);
CREATE INDEX idx_hypotheses_timestamp ON simulation_hypotheses(timestamp DESC);
CREATE INDEX idx_hypotheses_source ON simulation_hypotheses(source);
CREATE INDEX idx_hypotheses_outcome ON simulation_hypotheses(actual_outcome) WHERE actual_outcome IS NOT NULL;

-- Métricas de Rendimiento (rollings diarios)
CREATE TABLE IF NOT EXISTS performance_metrics (
    date DATE PRIMARY KEY,
    
    -- Métricas de rentabilidad
    daily_return_pct DECIMAL(8,4),
    cumulative_return_pct DECIMAL(8,4),
    sharpe_ratio_daily DECIMAL(8,4),
    sharpe_ratio_rolling_30d DECIMAL(8,4),
    
    -- Métricas de riesgo
    max_drawdown_pct DECIMAL(8,4),
    drawdown_current_pct DECIMAL(8,4),
    var_95_pct DECIMAL(8,4),  -- Value at Risk 95%
    
    -- Métricas de calibración
    brier_score_rolling DECIMAL(8,6),
    calibration_error DECIMAL(8,6),
    
    -- Métricas operativas
    total_trades INTEGER DEFAULT 0,
    win_rate DECIMAL(5,4),
    avg_trade_duration_hours DECIMAL(8,2),
    latency_p50_ms INTEGER,
    latency_p95_ms INTEGER,
    
    -- Capital
    capital_start_usd DECIMAL(18,2),
    capital_end_usd DECIMAL(18,2),
    capital_peak_usd DECIMAL(18,2),
    
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Eventos de Riesgo (circuit breakers, alertas)
CREATE TABLE IF NOT EXISTS risk_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    event_type VARCHAR(50) NOT NULL,  -- 'circuit_breaker_triggered', 'drawdown_warning', 'latency_spike', etc.
    severity VARCHAR(20) NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    description TEXT NOT NULL,
    metadata JSONB,
    
    -- Acciones tomadas
    actions_taken TEXT[],
    resolved BOOLEAN DEFAULT FALSE,
    resolved_at TIMESTAMPTZ,
    resolved_by VARCHAR(100),
    
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_risk_events_timestamp ON risk_events(timestamp DESC);
CREATE INDEX idx_risk_events_type ON risk_events(event_type);
CREATE INDEX idx_risk_events_severity ON risk_events(severity);
CREATE INDEX idx_risk_events_resolved ON risk_events(resolved) WHERE resolved = FALSE;

-- Configuración de Riesgo (gobernanza)
CREATE TABLE IF NOT EXISTS risk_gates_config (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    regime_name VARCHAR(50) NOT NULL UNIQUE,
    
    -- Umbrales de confianza
    min_confidence DECIMAL(5,4) NOT NULL DEFAULT 0.70,
    
    -- Límites de posición
    max_position_size_pct DECIMAL(6,4) NOT NULL DEFAULT 0.05,
    max_total_exposure_pct DECIMAL(6,4) NOT NULL DEFAULT 0.50,
    
    -- Circuit breakers
    max_drawdown_trigger DECIMAL(6,4) NOT NULL DEFAULT 0.15,
    cooldown_minutes INTEGER NOT NULL DEFAULT 30,
    
    -- Reglas específicas
    require_human_approval BOOLEAN DEFAULT FALSE,
    human_approval_threshold_usd DECIMAL(18,2),
    blacklist_assets TEXT[],  -- Activos no operables en este régimen
    
    -- Validación
    is_active BOOLEAN DEFAULT TRUE,
    validated_at TIMESTAMPTZ,
    validated_by VARCHAR(100),
    
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Agent Budget Tracking (Paperclip pattern)
CREATE TABLE IF NOT EXISTS agent_budgets (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    agent_id VARCHAR(100) NOT NULL,
    cycle_start TIMESTAMPTZ NOT NULL,
    cycle_end TIMESTAMPTZ NOT NULL,
    
    -- Presupuesto asignado
    budget_allocated DECIMAL(18,2) NOT NULL,
    budget_spent DECIMAL(18,2) DEFAULT 0.00,
    budget_remaining GENERATED ALWAYS AS (budget_allocated - budget_spent) STORED,
    
    -- Uso de recursos
    api_calls_count INTEGER DEFAULT 0,
    compute_time_seconds DECIMAL(10,2) DEFAULT 0,
    
    -- Estado
    status VARCHAR(20) DEFAULT 'active' CHECK (status IN ('active', 'exceeded', 'completed')),
    exceeded_at TIMESTAMPTZ,
    
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    UNIQUE(agent_id, cycle_start)
);

CREATE INDEX idx_agent_budgets_agent ON agent_budgets(agent_id);
CREATE INDEX idx_agent_budgets_cycle ON agent_budgets(cycle_start, cycle_end);
CREATE INDEX idx_agent_budgets_status ON agent_budgets(status);

-- Ontología Evolutiva (autoresearch pattern)
CREATE TABLE IF NOT EXISTS ontology_mutations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    mutation_type VARCHAR(50) NOT NULL,  -- 'node_type_added', 'relationship_added', 'property_modified', etc.
    description TEXT NOT NULL,
    
    -- Detalles de la mutación
    old_schema JSONB,
    new_schema JSONB,
    
    -- Justificación y validación
    rationale TEXT,
    predictive_sharpe_impact DECIMAL(8,4),  -- Impacto estimado en Sharpe
    validation_result VARCHAR(20),  -- 'pending', 'approved', 'rejected'
    validation_notes TEXT,
    
    -- Autoría
    proposed_by VARCHAR(100) DEFAULT 'autoresearch_system',
    approved_by VARCHAR(100),
    approved_at TIMESTAMPTZ,
    
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_ontology_mutations_timestamp ON ontology_mutations(timestamp DESC);
CREATE INDEX idx_ontology_mutations_type ON ontology_mutations(mutation_type);
CREATE INDEX idx_ontology_mutations_validation ON ontology_mutations(validation_result);

-- Data Drift Detection (monitoreo de modelos)
CREATE TABLE IF NOT EXISTS data_drift_metrics (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metric_name VARCHAR(100) NOT NULL,  -- 'feature_psi', 'prediction_drift', etc.
    
    -- Valores de drift
    psi_score DECIMAL(8,6),  -- Population Stability Index
    ks_statistic DECIMAL(8,6),  -- Kolmogorov-Smirnov statistic
    
    -- Umbrales
    warning_threshold DECIMAL(8,6) DEFAULT 0.1,
    critical_threshold DECIMAL(8,6) DEFAULT 0.2,
    
    -- Estado
    status VARCHAR(20) DEFAULT 'normal' CHECK (status IN ('normal', 'warning', 'critical')),
    retraining_triggered BOOLEAN DEFAULT FALSE,
    
    metadata JSONB,
    
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_drift_metrics_timestamp ON data_drift_metrics(timestamp DESC);
CREATE INDEX idx_drift_metrics_name ON data_drift_metrics(metric_name);
CREATE INDEX idx_drift_metrics_status ON data_drift_metrics(status);

-- ============================================================================
-- 3. VISTAS MATERIALIZADAS (TimescaleDB Hypertables)
-- ============================================================================

-- Convertir trading_decisions a hypertable para queries temporales eficientes
SELECT create_hypertable('trading_decisions', 'timestamp', if_not_exists => TRUE);

-- Vista de rendimiento rolling 30 días
CREATE OR REPLACE VIEW performance_rolling_30d AS
SELECT 
    date,
    sharpe_ratio_rolling_30d,
    max_drawdown_pct,
    win_rate,
    total_trades,
    capital_end_usd
FROM performance_metrics
WHERE date >= CURRENT_DATE - INTERVAL '30 days'
ORDER BY date DESC;

-- Vista de decisiones pendientes de resolución
CREATE OR REPLACE VIEW decisions_pending_resolution AS
SELECT 
    id,
    asset_symbol,
    decision_type,
    entry_price,
    timestamp as opened_at,
    EXTRACT(EPOCH FROM (NOW() - timestamp))/3600 as hours_open
FROM trading_decisions
WHERE outcome_status = 'pending'
ORDER BY timestamp ASC;

-- Vista de agentes con presupuesto excedido
CREATE OR REPLACE VIEW agents_budget_exceeded AS
SELECT 
    agent_id,
    cycle_start,
    cycle_end,
    budget_allocated,
    budget_spent,
    budget_remaining,
    status,
    exceeded_at
FROM agent_budgets
WHERE status = 'exceeded' OR budget_remaining < 0
ORDER BY exceeded_at DESC NULLS LAST;

-- ============================================================================
-- 4. FUNCIONES Y TRIGGERS
-- ============================================================================

-- Trigger para actualizar updated_at
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Aplicar trigger a tablas con updated_at
CREATE TRIGGER update_trading_decisions_updated_at
    BEFORE UPDATE ON trading_decisions
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_performance_metrics_updated_at
    BEFORE UPDATE ON performance_metrics
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_risk_gates_config_updated_at
    BEFORE UPDATE ON risk_gates_config
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Función para registrar resultado de decisión
CREATE OR REPLACE FUNCTION close_trading_decision(
    p_decision_id UUID,
    p_exit_price DECIMAL,
    p_outcome_status VARCHAR
) RETURNS VOID AS $$
DECLARE
    v_entry_price DECIMAL;
    v_decision_type VARCHAR;
    v_pnl_pct DECIMAL;
BEGIN
    -- Obtener datos de la decisión
    SELECT entry_price, decision_type INTO v_entry_price, v_decision_type
    FROM trading_decisions WHERE id = p_decision_id;
    
    -- Calcular P&L
    IF v_decision_type = 'BUY' THEN
        v_pnl_pct := ((p_exit_price - v_entry_price) / v_entry_price) * 100;
    ELSE  -- SELL
        v_pnl_pct := ((v_entry_price - p_exit_price) / v_entry_price) * 100;
    END IF;
    
    -- Actualizar decisión
    UPDATE trading_decisions
    SET 
        outcome_status = p_outcome_status,
        exit_price = p_exit_price,
        pnl_pct = v_pnl_pct,
        closed_at = NOW(),
        updated_at = NOW()
    WHERE id = p_decision_id;
END;
$$ LANGUAGE plpgsql;

-- Función para verificar circuit breaker
CREATE OR REPLACE FUNCTION check_circuit_breaker()
RETURNS TABLE(
    is_triggered BOOLEAN,
    current_drawdown DECIMAL,
    trigger_threshold DECIMAL,
    triggered_at TIMESTAMPTZ
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        pm.max_drawdown_pct >= rg.max_drawdown_trigger as is_triggered,
        pm.max_drawdown_pct,
        rg.max_drawdown_trigger,
        re.timestamp
    FROM performance_metrics pm
    CROSS JOIN risk_gates_config rg
    LEFT JOIN risk_events re ON re.event_type = 'circuit_breaker_triggered' 
        AND re.resolved = FALSE
    WHERE pm.date = CURRENT_DATE
        AND rg.regime_name = (
            SELECT regime_context FROM trading_decisions 
            WHERE outcome_status IS NULL LIMIT 1
        );
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- 5. DATOS INICIALES (Seed Data)
-- ============================================================================

-- Insertar configuración de riesgo por defecto
INSERT INTO risk_gates_config (regime_name, min_confidence, max_position_size_pct, max_drawdown_trigger) VALUES
    ('TRENDING_BULL', 0.70, 0.05, 0.15),
    ('TRENDING_BEAR', 0.75, 0.03, 0.12),
    ('HIGH_VOLATILITY', 0.80, 0.02, 0.10),
    ('CRISIS_LIQUIDITY', 0.85, 0.01, 0.08),
    ('RANGING', 0.70, 0.04, 0.15)
ON CONFLICT (regime_name) DO NOTHING;

-- ============================================================================
-- 6. PERMISOS Y SEGURIDAD
-- ============================================================================

-- Crear rol para la aplicación
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'aquilax_app') THEN
        CREATE ROLE aquilax_app WITH LOGIN PASSWORD 'aquilax-app-password';
    END IF;
END
$$;

-- Grant de permisos
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO aquilax_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO aquilax_app;
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO aquilax_app;

-- ============================================================================
-- FIN DEL SCHEMA
-- ============================================================================
