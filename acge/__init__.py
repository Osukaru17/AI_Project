"""
AquilaX Compound Graph Engine (ACGE) - Core Package
Versión: 2.3.0

Sistema cognitivo de trading algorítmico para criptomonedas y Polymarket
con capacidad de re-encuadre contextual predictivo basado en grafos vivos.
"""

__version__ = "2.3.0"
__author__ = "AquilaX Team"

from .core.context_router import ContextRouter, QueryClassification
from .core.cag_cache import CAGCache
from .core.graph_rag_retriever import GraphRAGRetriever
from .core.synthesis_engine import SynthesisEngine

__all__ = [
    "ContextRouter",
    "QueryClassification", 
    "CAGCache",
    "GraphRAGRetriever",
    "SynthesisEngine",
]
