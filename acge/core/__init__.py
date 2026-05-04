"""
Core del sistema cognitivo ACGE.

Contiene los componentes principales:
- ContextRouter: Clasificación y routing de queries
- CAGCache: Cache-Augmented Generation para conocimiento estable
- GraphRAGRetriever: Recuperación dinámica desde grafo
- SynthesisEngine: Fusión de señales cuantitativas y cualitativas
"""

from .context_router import ContextRouter, QueryClassification, ContextStrategy, CAGStrategy, RAGStrategy, HybridStrategy
from .cag_cache import CAGCache, CacheEntry
from .graph_rag_retriever import GraphRAGRetriever
from .synthesis_engine import SynthesisEngine, SynthesizedDecision, QuantitativeSignal

__all__ = [
    "ContextRouter",
    "QueryClassification",
    "ContextStrategy",
    "CAGStrategy",
    "RAGStrategy",
    "HybridStrategy",
    "CAGCache",
    "CacheEntry",
    "GraphRAGRetriever",
    "SynthesisEngine",
    "SynthesizedDecision",
    "QuantitativeSignal",
]
