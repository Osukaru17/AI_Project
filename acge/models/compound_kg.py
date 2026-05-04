"""
Modelos de datos para el Compound Knowledge Graph.

Define la estructura de nodos y relaciones del grafo de conocimiento
con tipado fuerte usando Pydantic v2.
"""

from pydantic import BaseModel, Field, validator
from datetime import datetime, timedelta
from enum import Enum
from typing import List, Optional, Union, Literal


class AssetClass(str, Enum):
    """Clases de activos soportadas."""
    CRYPTO = "crypto"
    EQUITY = "equity"
    FX = "fx"
    RATES = "rates"
    COMMODITY = "commodity"
    PREDICTION_MARKET = "prediction_market"


class RegimeType(str, Enum):
    """Tipos de regímenes de mercado."""
    TRENDING_BULL = "trending_bull"
    TRENDING_BEAR = "trending_bear"
    RANGING = "ranging"
    HIGH_VOL = "high_volatility"
    CRISIS = "crisis_liquidity"
    STAGFLATION = "stagflation"
    FLIGHT_TO_QUALITY = "flight_to_quality"


class ConfidenceTier(str, Enum):
    """Niveles de confianza para información extraída."""
    EXTRACTED = "extracted"    # Visto explícitamente en fuente
    INFERRED = "inferred"      # Deducido por reglas/LLM
    AMBIGUOUS = "ambiguous"    # Múltiples interpretaciones posibles


class KGNode(BaseModel):
    """Nodo base del Knowledge Graph."""
    id: str = Field(..., description="UUID único del nodo")
    type: str = Field(..., description="Tipo de nodo: Asset, Regime, Event, etc.")
    properties: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    validity_window: Optional[tuple[datetime, datetime]] = None  # Para relaciones temporales
    
    class Config:
        extra = "allow"  # Permitir propiedades dinámicas por tipo de nodo


class KGRelationship(BaseModel):
    """Relación entre nodos del Knowledge Graph."""
    source_id: str
    target_id: str
    type: str = Field(..., description="Tipo de relación: CORRELATED_WITH, PRECEDED_BY, etc.")
    properties: dict = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    validity_end: Optional[datetime] = None  # Relaciones que expiran
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    evidence_count: int = Field(ge=0, default=1)
    
    # Campos específicos por tipo de relación
    correlation_strength: Optional[float] = Field(None, ge=-1.0, le=1.0)
    temporal_lag_days: Optional[int] = Field(None, ge=0)
    regime_condition: Optional[RegimeType] = None
    
    @validator('confidence')
    def validate_confidence(cls, v, values):
        # Si hay poca evidencia, limitar confianza máxima
        if values.get('evidence_count', 1) < 3:
            return min(v, 0.7)
        return v


class AssetNode(KGNode):
    """Nodo que representa un activo financiero."""
    type: Literal["Asset"] = "Asset"
    symbol: str
    asset_class: AssetClass
    liquidity_score: float = Field(ge=0.0, le=1.0)
    market_cap_usd: Optional[float] = None
    on_chain_metrics: Optional[dict] = None  # Para crypto: exchange_flow, whale_alerts, etc.


class RegimeNode(KGNode):
    """Nodo que representa un régimen de mercado."""
    type: Literal["Regime"] = "Regime"
    regime_type: RegimeType
    volatility_index: float  # Ej: VIX para equities, realized vol para crypto
    liquidity_condition: Literal["abundant", "normal", "tight", "crisis"]
    start_timestamp: datetime
    end_timestamp: Optional[datetime] = None  # None = régimen actual


class EventNode(KGNode):
    """Nodo que representa un evento de mercado."""
    type: Literal["Event"] = "Event"
    event_type: str  # "FOMC", "CPI", "Earnings", "Geopolitical", etc.
    impact_score: float = Field(ge=0.0, le=1.0)
    affected_assets: List[str]  # IDs de nodos Asset
    source_url: Optional[str] = None
    sentiment_polarity: Optional[float] = Field(None, ge=-1.0, le=1.0)


class StrategyNode(KGNode):
    """Nodo que representa una estrategia de trading."""
    type: Literal["Strategy"] = "Strategy"
    name: str
    risk_profile: Literal["conservative", "moderate", "aggressive"]
    regime_affinity: List[RegimeType] = []
    performance_metrics: Optional[dict] = None  # sharpe, max_drawdown, win_rate


class AgentNode(KGNode):
    """Nodo que representa un agente en el sistema multi-agente."""
    type: Literal["Agent"] = "Agent"
    role: str  # "macro_analyst", "quant_trader", "risk_manager", etc.
    credibility_score: float = Field(ge=0.0, le=1.0)
    specialty: str
    active_since: datetime
    total_predictions: int = 0
    successful_predictions: int = 0


class DocumentNode(KGNode):
    """Nodo que representa un documento o fuente de información."""
    type: Literal["Document"] = "Document"
    document_type: str  # "research_report", "news_article", "on_chain_data", etc.
    confidence_tier: ConfidenceTier
    source_url: Optional[str] = None
    extracted_at: datetime = Field(default_factory=datetime.utcnow)
    content_hash: Optional[str] = None


# Relaciones especializadas
class CorrelationRelationship(KGRelationship):
    """Relación de correlación entre activos."""
    type: Literal["CORRELATED_WITH"] = "CORRELATED_WITH"
    correlation_strength: float = Field(ge=-1.0, le=1.0)
    window_days: int = Field(ge=1)
    regime_condition: Optional[RegimeType] = None


class CausalRelationship(KGRelationship):
    """Relación causal entre eventos o patrones."""
    type: Literal["PRECEDED_BY"] = "PRECEDED_BY"
    causal_strength: float = Field(ge=0.0, le=1.0)
    lag_days: int = Field(ge=0)
    evidence_count: int = Field(ge=1)


class HedgingRelationship(KGRelationship):
    """Relación de cobertura entre activos."""
    type: Literal["HEDGES"] = "HEDGES"
    risk_reduction: float = Field(ge=0.0, le=1.0)
    cost_basis: float = Field(ge=0.0)


# Modelos compuestos
class MarketRegime(BaseModel):
    """Estado completo del régimen de mercado."""
    name: RegimeType
    volatility_index: float
    liquidity_condition: Literal["abundant", "normal", "tight", "crisis"]
    start_timestamp: datetime
    confidence: float = Field(ge=0.0, le=1.0)
    dominant_factors: List[str] = []
    
    class Config:
        extra = "allow"


class PredictivePattern(BaseModel):
    """Patrón predictivo extraído del grafo."""
    pattern_id: str
    description: str
    assets_involved: List[str]
    historical_accuracy: float = Field(ge=0.0, le=1.0)
    sample_size: int
    regime_applicability: List[RegimeType]
    avg_return_pct: Optional[float] = None
    avg_duration_hours: Optional[int] = None
    confidence: float = Field(ge=0.0, le=1.0)
    
    class Config:
        extra = "allow"
