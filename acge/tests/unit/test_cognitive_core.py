"""
Tests unitarios para el sistema cognitivo ACGE.

Incluye tests para:
- ContextRouter: clasificación de queries
- CAGCache: recuperación de conocimiento
- GraphRAGRetriever: búsqueda en grafo
- SynthesisEngine: fusión de señales
"""

import pytest
from datetime import datetime
from ..interfaces import MarketState, SimulationHypothesis
from ..core.context_router import ContextRouter, QueryClassification
from ..core.cag_cache import CAGCache
from ..core.graph_rag_retriever import GraphRAGRetriever
from ..core.synthesis_engine import SynthesisEngine, QuantitativeSignal


class TestContextRouter:
    """Tests para ContextRouter."""
    
    def setup_method(self):
        """Configura fixtures para cada test."""
        self.router = ContextRouter()
        self.market_state = MarketState(
            regime_name="trending_bull",
            volatility_index=25.0,
            liquidity_condition="normal",
            timestamp=datetime.utcnow().isoformat(),
            active_assets=["BTC", "ETH"],
        )
    
    def test_classify_realtime_query(self):
        """Test clasificación de query en tiempo real."""
        query = "¿Cuál es el precio actual de Bitcoin ahora?"
        classification = self.router.classify_query(query, self.market_state)
        
        assert classification == QueryClassification.REALTIME_CRITICAL
    
    def test_classify_historical_pattern_query(self):
        """Test clasificación de query sobre patrones históricos."""
        query = "¿Qué patrones históricos hay similares a 2020?"
        classification = self.router.classify_query(query, self.market_state)
        
        assert classification == QueryClassification.KNOWLEDGE_STABLE
    
    def test_classify_complex_query(self):
        """Test clasificación de query compleja/multifactorial."""
        query = "¿Cómo comparar múltiples escenarios si hay un evento FOMC y la volatilidad aumenta?"
        classification = self.router.classify_query(query, self.market_state)
        
        assert classification == QueryClassification.COMPLEX_AMBIGUOUS
    
    def test_extract_features(self):
        """Test extracción de features de query."""
        query = "¿Qué está pasando ahora con BTC? ¿Es urgente?"
        features = self.router._extract_features(query, self.market_state)
        
        assert features["mentions_realtime"] is True
        assert features["urgency_hint"] is True
        assert features["query_length"] > 0
    
    def test_routing_explanation(self):
        """Test explicación de routing."""
        query = "¿Cuál es el régimen actual de mercado?"
        explanation = self.router.get_routing_explanation(query, self.market_state)
        
        assert "query" in explanation
        assert "classification" in explanation
        assert "selected_strategy" in explanation
        assert "features" in explanation


class TestCAGCache:
    """Tests para CAGCache."""
    
    def setup_method(self):
        """Configura fixtures para cada test."""
        self.cache = CAGCache(max_entries=100, ttl_hours=24)
    
    def test_retrieve_ontology_knowledge(self):
        """Test recuperación de conocimiento ontológico."""
        query = "¿Qué clases de activos soporta el sistema?"
        content = self.cache.retrieve(query)
        
        assert len(content) > 0
        assert "CLASES DE ACTIVOS" in content or "Crypto" in content
    
    def test_retrieve_trading_principles(self):
        """Test recuperación de principios de trading."""
        query = "¿Cuáles son los principios de gestión de riesgo?"
        content = self.cache.retrieve(query)
        
        assert len(content) > 0
        assert "RIESGO" in content or "Kelly" in content or "Stop-loss" in content
    
    def test_retrieve_with_regime_filter(self):
        """Test recuperación con filtro por régimen."""
        query = "¿Qué estrategias funcionan en rango lateral?"
        content = self.cache.retrieve(query, regime="ranging")
        
        assert len(content) > 0
        # Debería incluir estrategias compatibles con ranging
    
    def test_store_and_retrieve(self):
        """Test almacenamiento y recuperación de contenido."""
        key = "test_pattern"
        content = "Patrón de prueba para testing"
        
        self.cache.store(key, content, category="patterns")
        retrieved = self.cache.retrieve("patrón de prueba")
        
        # El contenido debería ser recuperable (directa o indirectamente)
        assert len(retrieved) > 0
    
    def test_checksum_computation(self):
        """Test cálculo de checksum."""
        content = "Contenido de prueba"
        checksum1 = self.cache._compute_checksum(content)
        checksum2 = self.cache._compute_checksum(content)
        checksum3 = self.cache._compute_checksum("contenido diferente")
        
        assert checksum1 == checksum2  # Mismo contenido → mismo checksum
        assert checksum1 != checksum3  # Diferente contenido → diferente checksum


class TestGraphRAGRetriever:
    """Tests para GraphRAGRetriever."""
    
    def setup_method(self):
        """Configura fixtures para cada test."""
        self.retriever = GraphRAGRetriever(
            neo4j_uri="bolt://localhost:7687",
            use_ruvector=False  # Usar keyword search para tests
        )
    
    def test_retrieve_asset_nodes(self):
        """Test recuperación de nodos Asset."""
        query = "Bitcoin precio"
        result = self.retriever.retrieve(query, max_age_seconds=300)
        
        assert "nodes" in result
        assert "relationships" in result
        assert "predictive_patterns" in result
        
        # Debería haber nodos de tipo Asset
        asset_nodes = [n for n in result["nodes"] if n.get("type") == "Asset"]
        assert len(asset_nodes) > 0
    
    def test_retrieve_with_regime_filter(self):
        """Test recuperación con filtro por régimen."""
        query = "volatilidad mercado"
        result = self.retriever.retrieve(query, regime="high_volatility")
        
        assert "nodes" in result
        # Debería incluir nodos relevantes al régimen
    
    def test_extract_predictive_patterns(self):
        """Test extracción de patrones predictivos."""
        query = "BTC ETH correlación"
        result = self.retriever.retrieve(query)
        
        patterns = result.get("predictive_patterns", [])
        
        # Con múltiples assets, debería extraer patrones de correlación
        assert isinstance(patterns, list)
    
    def test_calculate_data_age(self):
        """Test cálculo de edad de datos."""
        subgraph = {
            "nodes": [
                {"timestamp": datetime.utcnow().isoformat()},
                {"timestamp": (datetime.utcnow() - timedelta(hours=2)).isoformat()},
            ]
        }
        
        age = self.retriever._calculate_max_data_age(subgraph)
        
        # La edad debería ser al menos 2 horas (en segundos: 7200)
        assert age >= 7200


class TestSynthesisEngine:
    """Tests para SynthesisEngine."""
    
    def setup_method(self):
        """Configura fixtures para cada test."""
        self.engine = SynthesisEngine()
        
        # Crear contexto mock
        from ..interfaces import ContextResult
        self.context_result = ContextResult(
            content="Contexto de prueba con información relevante",
            confidence=0.75,
            sources_used=["cag_cache", "neo4j_graph"],
        )
        
        # Crear hipótesis mock
        self.hypotheses = [
            SimulationHypothesis(
                hypothesis="BTC podría subir 5% en las próximas 48h",
                confidence=0.72,
                source="mirofish",
                predicted_direction="up",
            ),
            SimulationHypothesis(
                hypothesis="Volatilidad aumentará tras evento FOMC",
                confidence=0.68,
                source="mirofish",
            ),
        ]
        
        # Crear señales quant mock
        self.quant_signals = [
            QuantitativeSignal(
                source="timesfm",
                signal_type="directional",
                direction="up",
                confidence=0.70,
                target_return_pct=4.5,
                time_horizon_hours=48,
            ),
            QuantitativeSignal(
                source="xgboost",
                signal_type="directional",
                direction="up",
                confidence=0.65,
            ),
        ]
    
    def test_synthesize_bullish_consensus(self):
        """Test síntesis con consenso alcista."""
        decision = self.engine.synthesize(
            query="¿Debería comprar BTC ahora?",
            context_result=self.context_result,
            hypotheses=self.hypotheses,
            quant_signals=self.quant_signals,
            market_regime="trending_bull",
        )
        
        assert decision.query == "¿Debería comprar BTC ahora?"
        assert decision.recommendation in ["BUY", "HOLD"]  # Depende de umbrales
        assert decision.confidence > 0.5
        assert len(decision.supporting_evidence) > 0
        assert decision.regime_context == "trending_bull"
    
    def test_synthesize_conflicting_signals(self):
        """Test síntesis con señales conflictivas."""
        conflicting_quant = [
            QuantitativeSignal(
                source="timesfm",
                signal_type="directional",
                direction="up",
                confidence=0.70,
            ),
            QuantitativeSignal(
                source="xgboost",
                signal_type="directional",
                direction="down",
                confidence=0.72,
            ),
        ]
        
        decision = self.engine.synthesize(
            query="¿Qué hacer con ETH?",
            context_result=self.context_result,
            hypotheses=self.hypotheses,
            quant_signals=conflicting_quant,
        )
        
        # Debería identificar conflictos
        assert len(decision.conflicting_evidence) > 0
        assert decision.recommendation in ["HOLD", "WAIT_MORE_DATA"]
    
    def test_synthesize_low_confidence(self):
        """Test síntesis con baja confianza."""
        low_conf_hypotheses = [
            SimulationHypothesis(
                hypothesis="Incertidumbre alta en el mercado",
                confidence=0.45,
                source="mirofish",
            ),
        ]
        
        decision = self.engine.synthesize(
            query="¿Entrar ahora?",
            context_result=self.context_result,
            hypotheses=low_conf_hypotheses,
            quant_signals=[],
        )
        
        # Con baja confianza, debería esperar más datos
        assert decision.recommendation == "WAIT_MORE_DATA"
    
    def test_risk_params_calculation(self):
        """Test cálculo de parámetros de riesgo."""
        position_size, stop_loss, take_profit = self.engine._calculate_risk_params(
            confidence=0.75,
            regime="trending_bull",
            recommendation="BUY",
        )
        
        assert position_size > 0.02  # Mayor que base por alta confianza
        assert stop_loss is not None
        assert take_profit is not None
        assert take_profit > stop_loss  # R:R positivo
    
    def test_risk_params_high_volatility(self):
        """Test parámetros de riesgo en alta volatilidad."""
        position_size_normal, _, _ = self.engine._calculate_risk_params(
            confidence=0.75,
            regime="trending_bull",
            recommendation="BUY",
        )
        
        position_size_hv, _, _ = self.engine._calculate_risk_params(
            confidence=0.75,
            regime="high_volatility",
            recommendation="BUY",
        )
        
        # Position size debería ser menor en alta volatilidad
        assert position_size_hv < position_size_normal


# Utility para tests que requieren timedelta
from datetime import timedelta
