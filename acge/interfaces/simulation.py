"""
Módulo de simulación - Re-exporta interfaces para compatibilidad

Este módulo existe para permitir imports como:
    from interfaces.simulation import ForecastProvider, ForecastResult

Cuando las interfaces están definidas en interfaces/__init__.py
"""

# Re-exportar todo desde el paquete interfaces
from interfaces import (
    ContextResult,
    SimulationHypothesis,
    MarketState,
    KGSubgraph,
    SimulationEngine,
    ForecastProvider,
    ForecastResult,
)

__all__ = [
    "ContextResult",
    "SimulationHypothesis",
    "MarketState",
    "KGSubgraph",
    "SimulationEngine",
    "ForecastProvider",
    "ForecastResult",
]
