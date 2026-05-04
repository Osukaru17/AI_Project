"""
ContextRouter Inteligente - Componente crítico del sistema cognitivo ACGE.

Clasifica queries entrantes y decide la estrategia de recuperación de contexto:
- CAG (Cache-Augmented Generation): Para conocimiento estable, latencia <200ms
- GraphRAG: Para datos dinámicos y relaciones complejas
- Hybrid: Para consultas ambiguas o multifactoriales
"""

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import re
from datetime import datetime

from acge.interfaces import MarketState, ContextResult
from acge.models.compound_kg import RegimeType


class QueryClassification(str, Enum):
    """Clasificación de tipos de query."""
    KNOWLEDGE_STABLE = "knowledge_stable"      # Ontología, principios, patrones históricos
    REALTIME_CRITICAL = "realtime_critical"    # Datos de mercado, eventos recientes
    COMPLEX_AMBIGUOUS = "complex_ambiguous"    # Consultas multifactoriales, alta incertidumbre
    STRATEGIC_LONGTERM = "strategic_longterm"  # Análisis macro, escenarios overnight


class ContextStrategy:
    """Estrategia base para recuperación de contexto."""
    
    def __init__(self, metadata: dict = None):
        self.metadata = metadata or {}
    
    def execute(self, query: str, market_context: MarketState) -> ContextResult:
        raise NotImplementedError
    
    def get_metadata(self) -> dict:
        return self.metadata


class CAGStrategy(ContextStrategy):
    """Estrategia CAG para conocimiento estable con compresión adaptativa."""
    
    def __init__(self, cache, compression: str = "adaptive"):
        super().__init__({
            "strategy": "CAG",
            "compression": compression,
            "expected_latency_ms": 150,
            "sources": ["preloaded_cache", "ontological_knowledge"]
        })
        self.cache = cache
        self.compression = compression
    
    def execute(self, query: str, market_context: MarketState) -> ContextResult:
        # Recuperar de caché CAG
        cached_content = self.cache.retrieve(query, regime=market_context.regime_name)
        
        # Aplicar compresión adaptativa si es necesario
        if self.compression == "adaptive" and len(cached_content) > 2000:
            cached_content = self._compress_context(cached_content, max_tokens=1500)
        
        return ContextResult(
            content=cached_content,
            confidence=0.85,  # Alta confianza por ser conocimiento estable
            sources_used=self.metadata["sources"],
            data_age_seconds=None,
            knowledge_staleness=self.cache.get_staleness(query),
            reasoning_trace=[{"step": "CAG retrieval", "source": "cache"}]
        )
    
    def _compress_context(self, content: str, max_tokens: int) -> str:
        """Compresión adaptativa de contexto (implementación simplificada)."""
        # En producción: usar LLM para summarization inteligente
        lines = content.split('\n')
        if len(lines) <= 20:
            return content
        
        # Mantener primeras y últimas líneas + puntos clave
        compressed = '\n'.join(lines[:10] + ["... [context compressed] ..."] + lines[-10:])
        return compressed


class RAGStrategy(ContextStrategy):
    """Estrategia GraphRAG para datos dinámicos con umbral de frescura."""
    
    def __init__(self, retriever, freshness_threshold_seconds: int = 300):
        super().__init__({
            "strategy": "GraphRAG",
            "freshness_threshold_seconds": freshness_threshold_seconds,
            "expected_latency_ms": 400,
            "sources": ["neo4j_graph", "ruvector_embeddings", "realtime_feeds"]
        })
        self.retriever = retriever
        self.freshness_threshold = freshness_threshold_seconds
    
    def execute(self, query: str, market_context: MarketState) -> ContextResult:
        # Recuperar del grafo con filtros temporales
        subgraph = self.retriever.retrieve(
            query=query,
            regime=market_context.regime_name,
            max_age_seconds=self.freshness_threshold
        )
        
        # Calcular edad de los datos más recientes
        data_age = subgraph.get('max_data_age_seconds', 0)
        
        return ContextResult(
            content=self._format_subgraph(subgraph),
            confidence=0.75 if data_age < 60 else 0.65,  # Más confianza si datos muy recientes
            sources_used=self.metadata["sources"],
            data_age_seconds=data_age,
            knowledge_staleness=None,
            reasoning_trace=[{"step": "GraphRAG traversal", "hops": subgraph.get('max_hops', 0)}]
        )
    
    def _format_subgraph(self, subgraph: dict) -> str:
        """Formatea subgrafo para consumo del LLM."""
        # Implementación simplificada
        nodes_count = len(subgraph.get('nodes', []))
        relationships_count = len(subgraph.get('relationships', []))
        patterns_count = len(subgraph.get('predictive_patterns', []))
        
        return f"""
        CONTEXTO DE GRAFO RECUPERADO:
        - Nodos relevantes: {nodes_count}
        - Relaciones: {relationships_count}
        - Patrones predictivos: {patterns_count}
        
        [Datos detallados del subgrafo disponibles en estructura estructurada]
        """


class HybridStrategy(ContextStrategy):
    """Estrategia híbrida que fusiona CAG + GraphRAG."""
    
    def __init__(self, cag, rag, fusion_weights: dict = None):
        super().__init__({
            "strategy": "Hybrid",
            "expected_latency_ms": 450,
            "sources": ["cag_cache", "neo4j_graph", "fusion_engine"]
        })
        self.cag = cag
        self.rag = rag
        self.fusion_weights = fusion_weights or {"cag": 0.4, "rag": 0.6}
    
    def execute(self, query: str, market_context: MarketState) -> ContextResult:
        # Ejecutar ambas estrategias en paralelo (en producción: async)
        cag_result = self.cag.execute(query, market_context)
        rag_result = self.rag.execute(query, market_context)
        
        # Fusionar resultados con pesos adaptativos
        fused_content = self._fuse_results(cag_result, rag_result)
        
        # Calcular confianza combinada
        combined_confidence = (
            cag_result.confidence * self.fusion_weights["cag"] +
            rag_result.confidence * self.fusion_weights["rag"]
        )
        
        return ContextResult(
            content=fused_content,
            confidence=combined_confidence,
            sources_used=list(set(cag_result.sources_used + rag_result.sources_used)),
            data_age_seconds=rag_result.data_age_seconds,
            knowledge_staleness=cag_result.knowledge_staleness,
            reasoning_trace=[
                {"step": "CAG retrieval", "weight": self.fusion_weights["cag"]},
                {"step": "GraphRAG retrieval", "weight": self.fusion_weights["rag"]},
                {"step": "Fusion", "method": "weighted_average"}
            ]
        )
    
    def _fuse_results(self, cag: ContextResult, rag: ContextResult) -> str:
        """Fusiona resultados de CAG y GraphRAG."""
        return f"""
        === CONOCIMIENTO ESTABLE (CAG) ===
        {cag.content}
        
        === DATOS DINÁMICOS (GraphRAG) ===
        {rag.content}
        
        === SÍNTESIS ===
        [El motor de síntesis integrará estas fuentes para generar respuesta coherente]
        """


class ContextRouter:
    """
    Router inteligente que decide CAG vs GraphRAG vs Híbrido por query.
    
    Usa features de la query + contexto de mercado para clasificación.
    """
    
    def __init__(
        self,
        cag_cache=None,
        rag_retriever=None,
        classifier_model=None
    ):
        self.cag = cag_cache
        self.rag = rag_retriever
        self.classifier = classifier_model or self._load_default_classifier()
        
        # Inicializar estrategias (se crearán cuando haya instancias reales)
        self._cag_strategy = None
        self._rag_strategy = None
        self._hybrid_strategy = None
    
    def _load_default_classifier(self) -> dict:
        """Carga clasificador por defecto basado en reglas heurísticas."""
        return {
            "type": "heuristic",
            "version": "1.0",
            "rules": [
                ("now|current|breaking|último|ahora", QueryClassification.REALTIME_CRITICAL),
                ("pattern|histórico|2008|2020|principio|ontología", QueryClassification.KNOWLEDGE_STABLE),
                ("comparar|múltiples|escenario|¿qué pasaría si", QueryClassification.COMPLEX_AMBIGUOUS),
                ("macro|largo plazo|tendencia anual", QueryClassification.STRATEGIC_LONGTERM),
            ]
        }
    
    def route(self, query: str, market_context: MarketState) -> ContextStrategy:
        """
        Clasifica la query y retorna la estrategia de contexto apropiada.
        
        Args:
            query: Consulta del usuario
            market_context: Estado actual del mercado
            
        Returns:
            Estrategia de contexto lista para ejecutar
        """
        # Extraer features de la query
        features = self._extract_features(query, market_context)
        
        # Clasificar usando el clasificador
        classification = self._classify(features, query)
        
        # Retornar estrategia apropiada
        if classification == QueryClassification.KNOWLEDGE_STABLE:
            return self._get_cag_strategy()
        elif classification == QueryClassification.REALTIME_CRITICAL:
            return self._get_rag_strategy()
        else:  # COMPLEX_AMBIGUOUS or STRATEGIC_LONGTERM
            return self._get_hybrid_strategy()
    
    def _extract_features(self, query: str, market: MarketState) -> dict:
        """Extrae features relevantes para clasificación."""
        query_lower = query.lower()
        
        return {
            "mentions_realtime": any(kw in query_lower for kw in ["now", "current", "breaking", "último", "ahora"]),
            "historical_pattern_query": any(kw in query_lower for kw in ["pattern", "2008", "2020", "histórico", "principio"]),
            "multi_factor": query.count("?") > 1 or len(query.split()) > 25,
            "regime_specific": market.regime_name.lower() in query_lower,
            "urgency_hint": any(kw in query_lower for kw in ["urgente", "rápido", "ahora", "ya"]),
            "query_length": len(query),
            "question_marks": query.count("?"),
        }
    
    def _classify(self, features: dict, query: str) -> QueryClassification:
        """Clasifica query basada en features y reglas heurísticas."""
        # Puntuación por cada categoría
        scores = {
            QueryClassification.REALTIME_CRITICAL: 0.0,
            QueryClassification.KNOWLEDGE_STABLE: 0.0,
            QueryClassification.COMPLEX_AMBIGUOUS: 0.0,
            QueryClassification.STRATEGIC_LONGTERM: 0.0,
        }
        
        # Aplicar reglas heurísticas
        if features["mentions_realtime"]:
            scores[QueryClassification.REALTIME_CRITICAL] += 0.6
        if features["urgency_hint"]:
            scores[QueryClassification.REALTIME_CRITICAL] += 0.3
            
        if features["historical_pattern_query"]:
            scores[QueryClassification.KNOWLEDGE_STABLE] += 0.7
        if features["regime_specific"] and not features["mentions_realtime"]:
            scores[QueryClassification.KNOWLEDGE_STABLE] += 0.3
            
        if features["multi_factor"]:
            scores[QueryClassification.COMPLEX_AMBIGUOUS] += 0.5
        if features["question_marks"] > 1:
            scores[QueryClassification.COMPLEX_AMBIGUOUS] += 0.3
            
        if "macro" in query.lower() or "largo plazo" in query.lower():
            scores[QueryClassification.STRATEGIC_LONGTERM] += 0.6
        
        # Retornar categoría con mayor puntuación
        return max(scores, key=scores.get)
    
    def _get_cag_strategy(self) -> CAGStrategy:
        """Obtiene o crea estrategia CAG."""
        if self._cag_strategy is None and self.cag:
            self._cag_strategy = CAGStrategy(cache=self.cag, compression="adaptive")
        return self._cag_strategy or CAGStrategy(cache=None)
    
    def _get_rag_strategy(self) -> RAGStrategy:
        """Obtiene o crea estrategia GraphRAG."""
        if self._rag_strategy is None and self.rag:
            self._rag_strategy = RAGStrategy(retriever=self.rag, freshness_threshold_seconds=300)
        return self._rag_strategy or RAGStrategy(retriever=None)
    
    def _get_hybrid_strategy(self) -> HybridStrategy:
        """Obtiene o crea estrategia híbrida."""
        if self._hybrid_strategy is None and self.cag and self.rag:
            self._hybrid_strategy = HybridStrategy(
                cag=self._get_cag_strategy(),
                rag=self._get_rag_strategy(),
                fusion_weights={"cag": 0.4, "rag": 0.6}
            )
        return self._hybrid_strategy or HybridStrategy(
            cag=self._get_cag_strategy(),
            rag=self._get_rag_strategy()
        )
    
    def classify_query(self, query: str, market_context: MarketState) -> QueryClassification:
        """Método público para obtener clasificación sin ejecutar estrategia."""
        features = self._extract_features(query, market_context)
        return self._classify(features, query)
    
    def get_routing_explanation(self, query: str, market_context: MarketState) -> dict:
        """Retorna explicación detallada del routing decision."""
        features = self._extract_features(query, market_context)
        classification = self._classify(features, query)
        
        strategy = self.route(query, market_context)
        
        return {
            "query": query,
            "classification": classification.value,
            "selected_strategy": strategy.metadata["strategy"],
            "features": features,
            "expected_latency_ms": strategy.metadata["expected_latency_ms"],
            "sources": strategy.metadata["sources"],
            "reasoning": f"Query clasificada como '{classification.value}' basada en features detectados"
        }
