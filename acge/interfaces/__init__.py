"""
Interfaces abstractas para el sistema ACGE.

Define los contratos que deben cumplir todos los componentes del sistema
para garantizar interoperabilidad y capacidad de testing.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# Alias para compatibilidad con imports existentes
class ContextResult(BaseModel):
    """Resultado de recuperación de contexto."""
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    sources_used: List[str]
    data_age_seconds: Optional[float] = None
    knowledge_staleness: Optional[float] = None
    reasoning_trace: Optional[List[dict]] = None
    
    class Config:
        extra = "allow"


class SimulationHypothesis(BaseModel):
    """Hipótesis estructurada generada por un motor de simulación."""
    hypothesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    source: str  # "mirofish", "timesfm", "xgboost", etc.
    reasoning_trace: Optional[List[dict]] = None
    calibration_metadata: Optional[dict] = None
    regime_context: Optional[str] = None
    predicted_direction: Optional[str] = None  # "up", "down", "neutral"
    time_horizon_hours: Optional[int] = None
    
    class Config:
        extra = "allow"


class MarketState(BaseModel):
    """Estado actual del mercado para contexto de decisiones."""
    regime_name: str
    volatility_index: float
    liquidity_condition: str  # "abundant", "normal", "tight", "crisis"
    timestamp: str
    active_assets: List[str]
    recent_events: List[dict] = []
    
    class Config:
        extra = "allow"


class KGSubgraph(BaseModel):
    """Subgrafo extraído del Knowledge Graph para contexto."""
    nodes: List[dict]
    relationships: List[dict]
    predictive_patterns: List[dict] = []
    assets: List[dict] = []
    events: List[dict] = []
    
    def extract_predictive_patterns(self, max_hops: int = 3, min_confidence: float = 0.6, regime_filter: Optional[str] = None) -> List[dict]:
        """Extrae patrones predictivos del subgrafo."""
        # Implementación básica - será extendida
        return self.predictive_patterns


class SimulationEngine(ABC):
    """Interfaz abstracta para motores de simulación multi-agente."""
    
    @abstractmethod
    async def run_simulation(
        self,
        query: str,
        graph_context: KGSubgraph,
        market_regime: MarketState,
        simulation_config: dict
    ) -> List[SimulationHypothesis]:
        """
        Ejecuta una simulación multi-agente y retorna hipótesis estructuradas.
        
        Args:
            query: Consulta o escenario a simular
            graph_context: Subgrafo relevante del Compound KG
            market_regime: Estado actual del mercado
            simulation_config: Configuración de la simulación
            
        Returns:
            Lista de hipótesis calibradas con confianza
        """
        pass
    
    @abstractmethod
    def get_simulation_capabilities(self) -> dict:
        """Retorna capacidades del motor de simulación."""
        pass


class ForecastProvider(ABC):
    """Interfaz abstracta para proveedores de pronóstico."""
    
    @abstractmethod
    def predict(self, context: dict) -> "ForecastResult":
        """Genera un pronóstico basado en el contexto proporcionado."""
        pass
    
    @abstractmethod
    def get_capabilities(self) -> dict:
        """Retorna capacidades del proveedor."""
        pass


class ForecastResult(BaseModel):
    """Resultado de un pronóstico."""
    provider: str
    asset_symbol: str
    direction: str  # "bullish", "bearish", "neutral", "error"
    confidence: float = Field(ge=0.0, le=1.0)
    expected_return: float
    predicted_price: float
    current_price: float
    volatility_forecast: float
    forecast_points: List[dict] = []  # Serie temporal de predicciones
    latency_ms: float
    metadata: dict = {}
    
    class Config:
        extra = "allow"
