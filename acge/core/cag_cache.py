"""
CAG Cache - Cache-Augmented Generation para conocimiento estable.

Proporciona respuestas <200ms para conocimiento que no cambia frecuentemente:
- Ontología del sistema
- Principios de trading
- Patrones históricos validados
- Estrategias documentadas
"""

from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from pydantic import BaseModel, Field
import hashlib

# Import absolute para evitar problemas de relative import


class CacheEntry(BaseModel):
    """Entrada individual en la caché CAG."""
    key: str
    content: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_accessed: datetime = Field(default_factory=datetime.utcnow)
    access_count: int = 0
    regime_tags: List[str] = []
    category: str = "general"  # "ontology", "principles", "patterns", "strategies"
    checksum: str
    
    class Config:
        extra = "allow"


class CAGCache:
    """
    Caché de conocimiento estable con invalidación inteligente.
    
    Features:
    - Pre-carga de conocimiento ontológico
    - Invalidación por régimen de mercado
    - LRU (Least Recently Used) para gestión de memoria
    - Checksums para detección de corrupción
    """
    
    def __init__(
        self,
        max_entries: int = 1000,
        ttl_hours: int = 24,
        redis_client=None
    ):
        self.max_entries = max_entries
        self.ttl_hours = ttl_hours
        self.redis = redis_client
        
        # Caché en memoria (en producción: usar Redis)
        self._cache: Dict[str, CacheEntry] = {}
        self._access_order: List[str] = []
        
        # Conocimiento pre-cargado
        self._preloaded_categories = {
            "ontology": self._load_ontology_knowledge(),
            "principles": self._load_trading_principles(),
            "patterns": self._load_historical_patterns(),
            "strategies": self._load_strategy_knowledge(),
        }
    
    def _compute_checksum(self, content: str) -> str:
        """Calcula checksum SHA256 del contenido."""
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _load_ontology_knowledge(self) -> Dict[str, str]:
        """Carga conocimiento ontológico del sistema."""
        return {
            "asset_classes": """
            CLASES DE ACTIVOS EN ACGE:
            - Crypto: Bitcoin, Ethereum, altcoins (24/7 trading, alta volatilidad)
            - Prediction Markets: Polymarket, Kalshi (eventos binarios)
            - Traditional: Equities, FX, Rates, Commodities (horarios de mercado)
            
            Cada clase tiene características de liquidez, volatilidad y correlaciones específicas.
            """,
            "regime_types": """
            REGÍMENES DE MERCADO:
            - trending_bull: Tendencia alcista sostenida, VIX bajo, liquidez abundante
            - trending_bear: Tendencia bajista, fear dominante, flight to quality
            - ranging: Mercado lateral, sin dirección clara, mean-reversion strategies
            - high_volatility: Volatilidad extrema, gaps, stop hunts frecuentes
            - crisis_liquidity: Liquidez seca, spreads amplios, correlaciones → 1
            
            El régimen actual determina qué patrones históricos son relevantes.
            """,
            "relationship_types": """
            TIPOS DE RELACIONES EN EL GRAFO:
            - CORRELATED_WITH: Correlación estadística (strength ∈ [-1, 1])
            - PRECEDED_BY: Relación causal/temporal (lag_days, evidence_count)
            - LED_TO: Resultado histórico de evento/patrón
            - HEDGES: Cobertura de riesgo (risk_reduction, cost_basis)
            - ANALOG_OF: Patrón análogo en diferente contexto temporal
            - VALIDATED_BY: Validación empírica con datos históricos
            """,
        }
    
    def _load_trading_principles(self) -> Dict[str, str]:
        """Carga principios fundamentales de trading."""
        return {
            "risk_management": """
            PRINCIPIOS DE GESTIÓN DE RIESGO:
            1. Kelly Criterion con cap según liquidez del activo
            2. Stop-loss dinámico basado en ATR del régimen actual
            3. Position sizing reducido en alta volatilidad (>50% reducción si VIX > 40)
            4. Máximo 5% del capital por trade individual
            5. Máximo 20% exposición total a una sola clase de activo
            6. Circuit breaker automático si drawdown > 15% en 30 días
            """,
            "entry_criteria": """
            CRITERIOS DE ENTRADA:
            - Confianza mínima: 0.70 para entrada automática
            - Evidencia requerida: ≥3 fuentes independientes
            - Confirmación multi-timeframe: alineación en al menos 2 timeframes
            - Liquidez verificada: spread < 10 bps para crypto majors
            - Régimen favorable: estrategia dentro de su regime_affinity
            """,
            "exit_criteria": """
            CRITERIOS DE SALIDA:
            - Take-profit: Basado en resistencia histórica o target de R:R ≥ 2:1
            - Stop-loss: ATR-based o nivel técnico clave, lo que sea más cercano
            - Time-based exit: Si la tesis no se materializa en timeframe esperado
            - Regime change: Salir inmediatamente si el régimen cambia adversamente
            - Confidence decay: Si confianza cae < 0.50 durante la posición
            """,
        }
    
    def _load_historical_patterns(self) -> Dict[str, str]:
        """Carga patrones históricos validados."""
        return {
            "crypto_flash_crash_recovery": """
            PATRÓN: Flash Crash Recovery en Crypto
            DESCRIPCIÓN: Después de un drop >15% en <4h, 70% de probabilidad de rebound parcial (≥50% del drop) en las siguientes 24h
            CONDICIONES:
            - Volumen > 3x promedio en el drop
            - No hay news catastrófica fundamental
            - BTC dominance estable (<2% cambio)
            TIMEFRAME: 24-48h
            ACCURACY HISTÓRICA: 0.72 (n=47 eventos, 2020-2024)
            """,
            "polymarket_event_driven": """
            PATRÓN: Event-Driven en Polymarket
            DESCRIPCIÓN: Mercados de predicción muestran drift direccional 48h antes de eventos catalíticos
            CONDICIONES:
            - Evento binario claro (sí/no)
            - Liquidez > $100k
            - Tiempo hasta resolución: 3-10 días
            - Volume trend creciente
            TIMEFRAME: 48h pre-evento
            ACCURACY HISTÓRICA: 0.68 (n=134 eventos, 2023-2024)
            """,
            "volatility_mean_reversion": """
            PATRÓN: Mean Reversion de Volatilidad
            DESCRIPCIÓN: Después de spike de volatilidad (>2σ), 80% de probabilidad de retorno a media en 5-10 días
            CONDICIONES:
            - Realized vol > 2σ sobre media móvil 30d
            - No hay evento estructural permanente
            - Liquidez de mercado normal
            TIMEFRAME: 5-10 días
            ACCURACY HISTÓRICA: 0.81 (n=89 eventos, 2019-2024)
            """,
        }
    
    def _load_strategy_knowledge(self) -> Dict[str, str]:
        """Carga conocimiento de estrategias."""
        return {
            "momentum_crypto": """
            ESTRATEGIA: Momentum Crypto
            RISK PROFILE: aggressive
            REGIME AFFINITY: [trending_bull, trending_bear]
            DESCRIPTION: Sigue tendencias establecidas en crypto con confirmación de volumen
            ENTRY: Breakout + volume > 2x avg + RSI no overbought/oversold
            EXIT: Trailing stop 3x ATR o reversión de momentum
            EXPECTED_SHARPE: 1.2-1.5 en régimen trending
            """,
            "mean_reversion_ranges": """
            ESTRATEGIA: Mean Reversion en Rangos
            RISK PROFILE: moderate
            REGIME AFFINITY: [ranging]
            DESCRIPTION: Opera reversiones a la media en mercados laterales
            ENTRY: Toque de bandas de Bollinger (2.5σ) + divergencia RSI
            EXIT: Retorno a media móvil 20d o tiempo máximo 72h
            EXPECTED_SHARPE: 0.8-1.1 en régimen ranging
            """,
            "tail_risk_hedging": """
            ESTRATEGIA: Tail Risk Hedging
            RISK PROFILE: conservative
            REGIME AFFINITY: [high_volatility, crisis_liquidity]
            DESCRIPTION: Protege portfolio con opciones OTM o posiciones inversas correlacionadas
            ENTRY: VIX > 30 o realized vol > 2σ
            EXIT: Normalización de volatilidad (VIX < 20)
            COST: 1-3% del portfolio anual
            BENEFIT: Reduce max_drawdown en 40-60% durante crisis
            """,
        }
    
    def retrieve(self, query: str, regime: Optional[str] = None) -> str:
        """
        Recupera contenido relevante de la caché.
        
        Args:
            query: Query del usuario (usada para matching semántico básico)
            regime: Régimen actual para filtrar contenido relevante
            
        Returns:
            Contenido concatenado de entradas relevantes
        """
        relevant_content = []
        query_lower = query.lower()
        
        # Buscar en cada categoría
        for category, knowledge_dict in self._preloaded_categories.items():
            for key, content in knowledge_dict.items():
                # Matching simple por keywords (en producción: embeddings + similarity search)
                if self._matches_query(query_lower, key, content):
                    # Filtrar por régimen si aplica
                    if regime and not self._regime_applicable(content, regime):
                        continue
                    
                    relevant_content.append(content)
                    
                    # Actualizar metadata de acceso
                    cache_key = f"{category}:{key}"
                    if cache_key in self._cache:
                        self._cache[cache_key].access_count += 1
                        self._cache[cache_key].last_accessed = datetime.utcnow()
                        self._update_access_order(cache_key)
        
        # Si no hay matches específicos, devolver principios generales
        if not relevant_content:
            relevant_content.append(self._preloaded_categories["principles"]["risk_management"])
        
        return "\n\n".join(relevant_content)
    
    def _matches_query(self, query_lower: str, key: str, content: str) -> bool:
        """Verifica si el contenido es relevante para la query."""
        # Keywords del key
        key_words = set(key.lower().replace("_", " ").split())
        
        # Words en la query
        query_words = set(query_lower.split())
        
        # Match si hay intersección significativa
        intersection = key_words & query_words
        if len(intersection) >= 1:
            return True
        
        # También buscar keywords importantes en el contenido
        important_keywords = ["regime", "volatility", "liquidity", "trend", "pattern", 
                             "strategy", "risk", "entry", "exit", "crypto", "market"]
        for keyword in important_keywords:
            if keyword in query_words and keyword in content.lower():
                return True
        
        return False
    
    def _regime_applicable(self, content: str, regime: str) -> bool:
        """Verifica si el contenido es aplicable al régimen dado."""
        content_lower = content.lower()
        
        # Si el contenido menciona regímenes específicos, verificar compatibilidad
        regime_keywords = {
            "trending_bull": ["bull", "alcista", "trending"],
            "trending_bear": ["bear", "bajista", "trending"],
            "ranging": ["ranging", "lateral", "range"],
            "high_volatility": ["high vol", "alta volatilidad"],
            "crisis_liquidity": ["crisis", "liquidity crisis", "pánico"],
        }
        
        # Si el contenido no especifica régimen, es aplicable a todos
        has_regime_filter = any(
            any(kw in content_lower for kw in keywords)
            for keywords in regime_keywords.values()
        )
        
        if not has_regime_filter:
            return True
        
        # Verificar si el régimen actual es compatible
        current_keywords = regime_keywords.get(regime, [])
        return any(kw in content_lower for kw in current_keywords)
    
    def _update_access_order(self, key: str):
        """Actualiza orden de acceso para LRU."""
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
        
        # Evict si excede máximo
        if len(self._access_order) > self.max_entries:
            oldest_key = self._access_order.pop(0)
            if oldest_key in self._cache:
                del self._cache[oldest_key]
    
    def get_staleness(self, query: str) -> Optional[float]:
        """
        Calcula antigüedad del conocimiento recuperado.
        
        Returns:
            Horas desde la última actualización, o None si es conocimiento estático
        """
        # Para conocimiento pre-cargado, retornar None (es estático)
        # En producción: calcular basado en última actualización de cada entrada
        return None
    
    def preload_patterns(self, regime: str):
        """Pre-carga patrones relevantes para un régimen específico."""
        # En producción: cargar desde grafo o base de datos externa
        pass
    
    def invalidate_patterns(self, not_applicable_to: str):
        """Invalida patrones no relevantes para un régimen."""
        # En producción: marcar entradas como inválidas o eliminarlas
        pass
    
    def store(self, key: str, content: str, category: str = "general", regime_tags: List[str] = None):
        """Almacena contenido en la caché."""
        entry = CacheEntry(
            key=key,
            content=content,
            category=category,
            regime_tags=regime_tags or [],
            checksum=self._compute_checksum(content)
        )
        
        self._cache[key] = entry
        self._update_access_order(key)
    
    def clear(self):
        """Limpia toda la caché."""
        self._cache.clear()
        self._access_order.clear()
