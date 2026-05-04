"""
Arbiter - Sistema de fusión y decisión multi-señal

El Arbiter es el componente central que fusiona señales de múltiples fuentes
(TimesFM, MiroFish, XGBoost, etc.) y toma decisiones de trading balanceando
confianza, latencia y consistencia entre fuentes.
"""
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from enum import Enum
import numpy as np
from pydantic import BaseModel, Field

from interfaces.simulation import ForecastProvider, ForecastResult, SimulationHypothesis
from adapters.timesfm_adapter import TimesFMAdapter
from adapters.mirofish_adapter import MiroFishAdapter
from services.confidence_calibration import ConfidenceCalibrator


class DecisionType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    WAIT = "WAIT"  # Esperar más confirmación


class SignalSource(str, Enum):
    TIMESFM = "timesfm"
    MIROFISH = "mirofish"
    XGBOOST = "xgboost"
    TECHNICAL = "technical"
    SENTIMENT = "sentiment"


class TradingSignal(BaseModel):
    """Señal de trading estructurada."""
    decision: DecisionType
    confidence: float = Field(ge=0.0, le=1.0)
    asset_symbol: str
    expected_return: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    position_size_pct: Optional[float] = None
    sources: List[dict] = []  # Señales individuales que contribuyeron
    reasoning: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict = {}
    
    class Config:
        extra = "allow"


class ArbiterConfig(BaseModel):
    """Configuración del Arbiter."""
    min_confidence_threshold: float = 0.65
    agreement_threshold: float = 0.6  # Mínimo acuerdo entre fuentes
    max_latency_ms: float = 500
    enable_fallback: bool = True
    calibration_enabled: bool = True
    source_weights: Dict[str, float] = {
        "timesfm": 0.35,
        "mirofish": 0.35,
        "xgboost": 0.20,
        "technical": 0.10,
    }
    

class Arbiter:
    """
    Sistema de fusión y decisión multi-señal.
    
    Implementa el patrón Arbiter para:
    1. Recoger señales de múltiples proveedores
    2. Calibrar confianzas históricas
    3. Detectar consenso/disensión
    4. Generar decisión final con explicabilidad
    """
    
    def __init__(
        self,
        config: Optional[ArbiterConfig] = None,
        forecast_providers: Optional[Dict[str, ForecastProvider]] = None,
        calibrator: Optional[ConfidenceCalibrator] = None,
    ):
        self.config = config or ArbiterConfig()
        self.providers = forecast_providers or {}
        self.calibrator = calibrator
        
        # Contadores para monitoreo
        self._decisions_count = 0
        self._fallback_count = 0
        self._last_decision_time: Optional[datetime] = None
    
    def add_provider(self, name: str, provider: ForecastProvider):
        """Agrega un proveedor de señales."""
        self.providers[name] = provider
    
    def decide(
        self,
        asset_symbol: str,
        market_context: Dict,
        timeout_ms: Optional[float] = None
    ) -> TradingSignal:
        """
        Toma una decisión de trading fusionando múltiples señales.
        
        Args:
            asset_symbol: Símbolo del activo (ej: "BTC/USDT")
            market_context: Contexto de mercado (regime, volatility, etc.)
            timeout_ms: Timeout máximo para recolección de señales
        
        Returns:
            TradingSignal con decisión estructurada y trazabilidad
        """
        start_time = datetime.utcnow()
        timeout = (timeout_ms or self.config.max_latency_ms) / 1000.0
        
        # 1. Recolectar señales de todas las fuentes disponibles
        signals = self._collect_signals(asset_symbol, market_context, timeout)
        
        if not signals:
            return self._conservative_hold(asset_symbol, "No signals collected")
        
        # 2. Calibrar confianzas si hay calibrador
        if self.config.calibration_enabled and self.calibrator:
            for signal in signals:
                signal["confidence"] = self._calibrate_signal_confidence(
                    signal, market_context
                )
        
        # 3. Verificar latencia
        elapsed_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        if elapsed_ms > self.config.max_latency_ms:
            # Timeout alcanzado, usar fallback
            return self._fallback_decision(asset_symbol, signals, elapsed_ms)
        
        # 4. Analizar consenso entre fuentes
        consensus_analysis = self._analyze_consensus(signals)
        
        # 5. Fusionar señales ponderadas
        fused_signal = self._fuse_signals(signals, consensus_analysis, market_context)
        
        # 6. Aplicar umbrales de decisión
        decision = self._apply_decision_thresholds(fused_signal, consensus_analysis)
        
        # 7. Construir señal final con trazabilidad
        trading_signal = TradingSignal(
            decision=decision["type"],
            confidence=decision["confidence"],
            asset_symbol=asset_symbol,
            expected_return=fused_signal.get("expected_return", 0.0),
            stop_loss=self._calculate_stop_loss(asset_symbol, market_context, decision),
            take_profit=self._calculate_take_profit(asset_symbol, market_context, decision),
            position_size_pct=self._calculate_position_size(decision, market_context),
            sources=signals,
            reasoning=self._build_reasoning(decision, consensus_analysis, signals),
            metadata={
                "latency_ms": elapsed_ms,
                "sources_count": len(signals),
                "consensus_score": consensus_analysis["score"],
                "regime": market_context.get("regime", "UNKNOWN"),
            },
        )
        
        self._decisions_count += 1
        self._last_decision_time = datetime.utcnow()
        
        return trading_signal
    
    def _collect_signals(
        self,
        asset_symbol: str,
        market_context: Dict,
        timeout: float
    ) -> List[Dict]:
        """Recolecta señales de todos los proveedores disponibles."""
        signals = []
        
        for provider_name, provider in self.providers.items():
            try:
                # Preparar contexto específico por tipo de proveedor
                provider_context = self._prepare_provider_context(
                    provider_name, asset_symbol, market_context
                )
                
                # Ejecutar predicción
                if hasattr(provider, 'predict'):
                    result = provider.predict(provider_context)
                    signal = self._parse_forecast_result(provider_name, result)
                elif hasattr(provider, 'run_simulation'):
                    # Para proveedores de simulación (MiroFish)
                    # Esto sería async en implementación real
                    continue  # Skip por ahora
                else:
                    continue
                
                if signal:
                    signals.append(signal)
                    
            except Exception as e:
                # Registrar error pero continuar con otros proveedores
                signals.append({
                    "source": provider_name,
                    "direction": "error",
                    "confidence": 0.0,
                    "expected_return": 0.0,
                    "error": str(e),
                })
        
        return signals
    
    def _prepare_provider_context(
        self,
        provider_name: str,
        asset_symbol: str,
        market_context: Dict
    ) -> Dict:
        """Prepara contexto específico para cada tipo de proveedor."""
        base_context = {
            "asset_symbol": asset_symbol,
            "regime": market_context.get("regime", "UNKNOWN"),
        }
        
        if provider_name == "timesfm":
            # TimesFM necesita serie histórica de precios
            base_context["historical_prices"] = market_context.get("historical_prices", [])
            base_context["include_volatility"] = True
            
        elif provider_name == "xgboost":
            # XGBoost necesita features engineered
            base_context["features"] = market_context.get("technical_features", {})
            
        elif provider_name == "technical":
            # Indicadores técnicos directos
            base_context["indicators"] = market_context.get("technical_indicators", {})
        
        return base_context
    
    def _parse_forecast_result(
        self,
        provider_name: str,
        result: ForecastResult
    ) -> Optional[Dict]:
        """Convierte ForecastResult a formato de señal interna."""
        if result.direction == "error":
            return {
                "source": provider_name,
                "direction": "error",
                "confidence": 0.0,
                "expected_return": 0.0,
                "error": result.metadata.get("error", "Unknown error"),
            }
        
        direction_map = {
            "bullish": "BUY",
            "bearish": "SELL",
            "neutral": "HOLD",
        }
        
        return {
            "source": provider_name,
            "direction": direction_map.get(result.direction, "HOLD"),
            "confidence": result.confidence,
            "expected_return": result.expected_return,
            "predicted_price": result.predicted_price,
            "current_price": result.current_price,
            "volatility": result.volatility_forecast,
            "latency_ms": result.latency_ms,
        }
    
    def _calibrate_signal_confidence(
        self,
        signal: Dict,
        market_context: Dict
    ) -> float:
        """Calibra confianza de señal usando historial."""
        source = signal.get("source", "unknown")
        raw_confidence = signal.get("confidence", 0.5)
        
        # Crear hipótesis temporal para calibración
        from interfaces.simulation import SimulationHypothesis
        
        hypothesis = SimulationHypothesis(
            hypothesis=f"{signal.get('direction', 'HOLD')} signal from {source}",
            confidence=raw_confidence,
            source=source,
        )
        
        # Calibrar
        calibrated = self.calibrator.calibrate(
            hypothesis,
            context_features={
                "regime": market_context.get("regime", "UNKNOWN"),
            }
        )
        
        return calibrated.confidence
    
    def _analyze_consensus(self, signals: List[Dict]) -> Dict:
        """Analiza nivel de consenso entre señales."""
        if not signals:
            return {"score": 0.0, "agreement": "none", "majority_direction": "HOLD"}
        
        # Filtrar señales válidas (sin error)
        valid_signals = [s for s in signals if s.get("direction") != "error"]
        
        if not valid_signals:
            return {"score": 0.0, "agreement": "all_errors", "majority_direction": "HOLD"}
        
        # Contar direcciones
        direction_counts = {}
        for signal in valid_signals:
            direction = signal.get("direction", "HOLD")
            direction_counts[direction] = direction_counts.get(direction, 0) + 1
        
        # Dirección mayoritaria
        majority_direction = max(direction_counts, key=direction_counts.get)
        majority_count = direction_counts[majority_direction]
        
        # Calcular score de consenso (proporción de acuerdo)
        consensus_score = majority_count / len(valid_signals)
        
        # Determinar nivel de acuerdo
        if consensus_score >= 0.8:
            agreement = "strong"
        elif consensus_score >= 0.6:
            agreement = "moderate"
        elif consensus_score >= 0.4:
            agreement = "weak"
        else:
            agreement = "divided"
        
        return {
            "score": consensus_score,
            "agreement": agreement,
            "majority_direction": majority_direction,
            "direction_counts": direction_counts,
            "total_valid": len(valid_signals),
        }
    
    def _fuse_signals(
        self,
        signals: List[Dict],
        consensus_analysis: Dict,
        market_context: Dict
    ) -> Dict:
        """Fusiona múltiples señales en una señal compuesta."""
        valid_signals = [s for s in signals if s.get("direction") != "error"]
        
        if not valid_signals:
            return {
                "expected_return": 0.0,
                "confidence": 0.0,
                "weighted_direction": "HOLD",
            }
        
        # Calcular retorno esperado ponderado
        weighted_return = 0.0
        weighted_confidence = 0.0
        total_weight = 0.0
        
        for signal in valid_signals:
            source = signal.get("source", "unknown")
            weight = self.config.source_weights.get(source, 0.2)
            
            # Ajustar peso por régimen de mercado
            regime = market_context.get("regime", "UNKNOWN")
            if regime in ["CRISIS", "HIGH_VOL"]:
                # En alta volatilidad, reducir peso de señales agresivas
                if source == "mirofish":
                    weight *= 0.8
            
            weighted_return += signal.get("expected_return", 0.0) * weight
            weighted_confidence += signal.get("confidence", 0.5) * weight
            total_weight += weight
        
        # Normalizar
        if total_weight > 0:
            weighted_return /= total_weight
            weighted_confidence /= total_weight
        else:
            weighted_confidence = 0.0
        
        # Determinar dirección basada en retorno ponderado
        if weighted_return > 0.02:
            weighted_direction = "BUY"
        elif weighted_return < -0.02:
            weighted_direction = "SELL"
        else:
            weighted_direction = "HOLD"
        
        return {
            "expected_return": weighted_return,
            "confidence": weighted_confidence,
            "weighted_direction": weighted_direction,
            "signals_contributed": len(valid_signals),
        }
    
    def _apply_decision_thresholds(
        self,
        fused_signal: Dict,
        consensus_analysis: Dict
    ) -> Dict:
        """Aplica umbrales de confianza y consenso para decisión final."""
        confidence = fused_signal.get("confidence", 0.0)
        consensus_score = consensus_analysis.get("score", 0.0)
        direction = fused_signal.get("weighted_direction", "HOLD")
        
        # Verificar umbral mínimo de confianza
        if confidence < self.config.min_confidence_threshold:
            return {
                "type": DecisionType.WAIT,
                "confidence": confidence,
                "reason": f"Confidence {confidence:.2f} below threshold {self.config.min_confidence_threshold}",
            }
        
        # Verificar umbral de consenso
        if consensus_score < self.config.agreement_threshold:
            return {
                "type": DecisionType.WAIT,
                "confidence": confidence,
                "reason": f"Consensus {consensus_score:.2f} below threshold {self.config.agreement_threshold}",
            }
        
        # Mapear dirección a decisión
        direction_map = {
            "BUY": DecisionType.BUY,
            "SELL": DecisionType.SELL,
            "HOLD": DecisionType.HOLD,
        }
        
        return {
            "type": direction_map.get(direction, DecisionType.HOLD),
            "confidence": confidence,
            "reason": f"Decision based on {fused_signal.get('signals_contributed', 0)} signals with {consensus_score:.1%} agreement",
        }
    
    def _calculate_stop_loss(
        self,
        asset_symbol: str,
        market_context: Dict,
        decision: Dict
    ) -> Optional[float]:
        """Calcula nivel de stop-loss basado en volatilidad."""
        current_price = market_context.get("current_price", 0)
        if current_price <= 0:
            return None
        
        volatility = market_context.get("volatility", 0.02)
        
        # Stop-loss dinámico: 2x la volatilidad diaria
        if decision["type"] == DecisionType.BUY:
            stop_distance = volatility * 2
            return current_price * (1 - stop_distance)
        elif decision["type"] == DecisionType.SELL:
            stop_distance = volatility * 2
            return current_price * (1 + stop_distance)
        
        return None
    
    def _calculate_take_profit(
        self,
        asset_symbol: str,
        market_context: Dict,
        decision: Dict
    ) -> Optional[float]:
        """Calcula nivel de take-profit basado en riesgo/recompensa."""
        current_price = market_context.get("current_price", 0)
        if current_price <= 0:
            return None
        
        expected_return = abs(decision.get("expected_return", 0.02))
        
        # Risk/Reward ratio 1:2
        if decision["type"] == DecisionType.BUY:
            return current_price * (1 + expected_return * 2)
        elif decision["type"] == DecisionType.SELL:
            return current_price * (1 - expected_return * 2)
        
        return None
    
    def _calculate_position_size(
        self,
        decision: Dict,
        market_context: Dict
    ) -> Optional[float]:
        """Calcula tamaño de posición usando Kelly Criterion modificado."""
        confidence = decision.get("confidence", 0.5)
        regime = market_context.get("regime", "NORMAL")
        
        # Kelly fraction: f = (p * b - q) / b
        # donde p=probabilidad de ganar, q=probabilidad de perder, b=odds
        p = confidence
        q = 1 - p
        b = 2  # Assumir risk/reward 1:2
        
        kelly_fraction = (p * b - q) / b if b > 0 else 0
        
        # Aplicar cap según régimen
        if regime in ["CRISIS", "HIGH_VOL"]:
            max_position = 0.02  # 2% máximo en crisis
        elif regime == "RANGING":
            max_position = 0.03  # 3% en rango
        else:
            max_position = 0.05  # 5% máximo normal
        
        # Kelly medio (más conservador)
        position_size = min(kelly_fraction / 2, max_position)
        position_size = max(position_size, 0.01)  # Mínimo 1%
        
        return round(position_size, 4)
    
    def _build_reasoning(
        self,
        decision: Dict,
        consensus_analysis: Dict,
        signals: List[Dict]
    ) -> str:
        """Construye explicación de la decisión para XAI."""
        reason_parts = []
        
        # Dirección y confianza
        reason_parts.append(
            f"Decisión: {decision['type'].value} (confianza: {decision['confidence']:.1%})"
        )
        
        # Consenso
        reason_parts.append(
            f"Consenso: {consensus_analysis.get('agreement', 'unknown')} "
            f"({consensus_analysis.get('score', 0):.1%})"
        )
        
        # Fuentes contribuyentes
        valid_sources = [s.get("source") for s in signals if s.get("direction") != "error"]
        if valid_sources:
            reason_parts.append(f"Fuentes: {', '.join(valid_sources)}")
        
        # Razón específica
        if "reason" in decision:
            reason_parts.append(decision["reason"])
        
        return " | ".join(reason_parts)
    
    def _conservative_hold(self, asset_symbol: str, reason: str) -> TradingSignal:
        """Genera señal HOLD conservadora cuando no hay datos suficientes."""
        return TradingSignal(
            decision=DecisionType.HOLD,
            confidence=0.5,
            asset_symbol=asset_symbol,
            expected_return=0.0,
            reasoning=f"HOLD conservador: {reason}",
            metadata={"fallback": True},
        )
    
    def _fallback_decision(
        self,
        asset_symbol: str,
        partial_signals: List[Dict],
        elapsed_ms: float
    ) -> TradingSignal:
        """Genera decisión fallback cuando se excede timeout."""
        self._fallback_count += 1
        
        # Usar señales parciales si hay alguna válida
        valid_signals = [s for s in partial_signals if s.get("direction") != "error"]
        
        if valid_signals:
            # Promedio simple de señales disponibles
            avg_return = np.mean([s.get("expected_return", 0.0) for s in valid_signals])
            avg_confidence = np.mean([s.get("confidence", 0.5) for s in valid_signals]) * 0.8  # Penalizar por timeout
            
            if avg_return > 0.02:
                decision = DecisionType.BUY
            elif avg_return < -0.02:
                decision = DecisionType.SELL
            else:
                decision = DecisionType.HOLD
            
            return TradingSignal(
                decision=decision,
                confidence=avg_confidence,
                asset_symbol=asset_symbol,
                expected_return=avg_return,
                reasoning=f"Fallback con {len(valid_signals)} señales (timeout: {elapsed_ms:.0f}ms)",
                metadata={"fallback": True, "timeout_exceeded": True},
            )
        else:
            return self._conservative_hold(asset_symbol, f"Timeout ({elapsed_ms:.0f}ms) sin señales válidas")
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas del Arbiter."""
        return {
            "total_decisions": self._decisions_count,
            "fallback_count": self._fallback_count,
            "fallback_rate": self._fallback_count / max(self._decisions_count, 1),
            "providers_count": len(self.providers),
            "config": {
                "min_confidence": self.config.min_confidence_threshold,
                "agreement_threshold": self.config.agreement_threshold,
                "max_latency_ms": self.config.max_latency_ms,
            },
            "last_decision_time": self._last_decision_time.isoformat() if self._last_decision_time else None,
        }


# Factory function
def create_arbiter(
    config_dict: Optional[Dict] = None,
    providers: Optional[Dict[str, ForecastProvider]] = None,
    calibrator: Optional[ConfidenceCalibrator] = None,
) -> Arbiter:
    """Factory para crear Arbiter."""
    config = ArbiterConfig(**config_dict) if config_dict else ArbiterConfig()
    return Arbiter(config=config, forecast_providers=providers, calibrator=calibrator)
