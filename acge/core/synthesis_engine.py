"""
Synthesis Engine - Motor de síntesis que fusiona señales cuantitativas y cualitativas.

Integra:
- Resultados del ContextRouter (CAG/GraphRAG/Hybrid)
- Hipótesis de MiroFish u otros motores de simulación
- Señales de modelos cuantitativos (TimesFM, XGBoost)
- Principios de riesgo y gobernanza

Para generar decisiones de trading coherentes y explicables.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
import numpy as np

from acge.interfaces import SimulationHypothesis, MarketState, ContextResult


class QuantitativeSignal(BaseModel):
    """Señal generada por modelo cuantitativo."""
    source: str  # "timesfm", "xgboost", "technical_analysis"
    signal_type: str  # "directional", "volatility", "regime_detection"
    direction: Optional[str] = None  # "up", "down", "neutral"
    confidence: float = Field(ge=0.0, le=1.0)
    target_return_pct: Optional[float] = None
    time_horizon_hours: Optional[int] = None
    metadata: dict = {}
    
    class Config:
        extra = "allow"


class SynthesizedDecision(BaseModel):
    """Decisión sintetizada lista para evaluación de gobernanza."""
    decision_id: str
    query: str
    recommendation: str  # "BUY", "SELL", "HOLD", "WAIT_MORE_DATA"
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    supporting_evidence: List[str]
    conflicting_evidence: List[str]
    quantitative_signals: List[QuantitativeSignal] = []
    qualitative_hypotheses: List[SimulationHypothesis] = []
    context_sources: List[str] = []
    regime_context: Optional[str] = None
    risk_factors: List[str] = []
    suggested_position_size_pct: Optional[float] = None
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        extra = "allow"


class SynthesisEngine:
    """
    Motor de síntesis que integra múltiples fuentes de señal.
    
    Proceso:
    1. Recibe contexto del ContextRouter
    2. Recibe hipótesis de SimulationEngine (MiroFish, etc.)
    3. Recibe señales de modelos cuantitativos
    4. Fusiona con ponderación adaptativa según régimen
    5. Genera decisión estructurada con trazabilidad completa
    """
    
    def __init__(
        self,
        regime_weights: Optional[Dict[str, Dict[str, float]]] = None
    ):
        # Pesos por tipo de fuente según régimen
        self.regime_weights = regime_weights or {
            "trending_bull": {"quantitative": 0.5, "qualitative": 0.3, "contextual": 0.2},
            "trending_bear": {"quantitative": 0.5, "qualitative": 0.3, "contextual": 0.2},
            "ranging": {"quantitative": 0.4, "qualitative": 0.4, "contextual": 0.2},
            "high_volatility": {"quantitative": 0.3, "qualitative": 0.5, "contextual": 0.2},
            "crisis_liquidity": {"quantitative": 0.2, "qualitative": 0.6, "contextual": 0.2},
        }
        
        # Pesos default
        self.default_weights = {"quantitative": 0.5, "qualitative": 0.3, "contextual": 0.2}
    
    def synthesize(
        self,
        query: str,
        context_result: ContextResult,
        hypotheses: Optional[List[SimulationHypothesis]] = None,
        quant_signals: Optional[List[QuantitativeSignal]] = None,
        market_regime: Optional[str] = None
    ) -> SynthesizedDecision:
        """
        Sintetiza decisión a partir de múltiples fuentes.
        
        Args:
            query: Consulta original
            context_result: Resultado del ContextRouter
            hypotheses: Hipótesis de motores de simulación
            quant_signals: Señales de modelos cuantitativos
            market_regime: Régimen actual del mercado
            
        Returns:
            Decisión sintetizada con trazabilidad completa
        """
        # 1. Obtener pesos según régimen
        weights = self._get_weights_for_regime(market_regime)
        
        # 2. Extraer evidencias y razonamiento de cada fuente
        contextual_evidence = self._extract_contextual_evidence(context_result)
        qualitative_evidence = self._extract_qualitative_evidence(hypotheses or [])
        quantitative_evidence = self._extract_quantitative_evidence(quant_signals or [])
        
        # 3. Calcular confianza ponderada por fuente
        confidence_scores = []
        
        if contextual_evidence and weights["contextual"] > 0:
            confidence_scores.append((context_result.confidence, weights["contextual"]))
        
        if qualitative_evidence and weights["qualitative"] > 0:
            avg_qual_confidence = np.mean([h.confidence for h in hypotheses]) if hypotheses else 0.5
            confidence_scores.append((avg_qual_confidence, weights["qualitative"]))
        
        if quantitative_evidence and weights["quantitative"] > 0:
            avg_quant_confidence = np.mean([s.confidence for s in quant_signals]) if quant_signals else 0.5
            confidence_scores.append((avg_quant_confidence, weights["quantitative"]))
        
        # Confianza combinada (promedio ponderado)
        if confidence_scores:
            combined_confidence = sum(c * w for c, w in confidence_scores) / sum(w for _, w in confidence_scores)
        else:
            combined_confidence = 0.5  # Neutral si no hay evidencia
        
        # 4. Determinar recomendación basada en consenso
        recommendation, reasoning = self._determine_recommendation(
            query=query,
            context=context_result.content,
            hypotheses=hypotheses,
            quant_signals=quant_signals,
            combined_confidence=combined_confidence,
            regime=market_regime
        )
        
        # 5. Identificar evidencias conflictivas
        conflicting = self._identify_conflicts(hypotheses or [], quant_signals or [])
        
        # 6. Calcular sugerencias de position sizing y risk management
        position_size, stop_loss, take_profit = self._calculate_risk_params(
            confidence=combined_confidence,
            regime=market_regime,
            recommendation=recommendation
        )
        
        # 7. Identificar factores de riesgo
        risk_factors = self._identify_risk_factors(
            hypotheses=hypotheses or [],
            quant_signals=quant_signals or [],
            regime=market_regime
        )
        
        return SynthesizedDecision(
            decision_id=f"dec_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
            query=query,
            recommendation=recommendation,
            confidence=round(combined_confidence, 3),
            reasoning=reasoning,
            supporting_evidence=contextual_evidence + qualitative_evidence[:3] + quantitative_evidence[:3],
            conflicting_evidence=conflicting,
            quantitative_signals=quant_signals or [],
            qualitative_hypotheses=hypotheses or [],
            context_sources=context_result.sources_used,
            regime_context=market_regime,
            risk_factors=risk_factors,
            suggested_position_size_pct=position_size,
            stop_loss_pct=stop_loss,
            take_profit_pct=take_profit,
        )
    
    def _get_weights_for_regime(self, regime: Optional[str]) -> Dict[str, float]:
        """Obtiene pesos de fusión según régimen."""
        if regime and regime in self.regime_weights:
            return self.regime_weights[regime]
        return self.default_weights
    
    def _extract_contextual_evidence(self, context_result: ContextResult) -> List[str]:
        """Extrae evidencias del contexto recuperado."""
        evidence = []
        
        # Puntos clave del contenido
        content_lines = context_result.content.split('\n')
        for line in content_lines[:10]:  # Primeras líneas suelen ser más relevantes
            if line.strip() and len(line.strip()) > 20:
                evidence.append(f"[Contexto] {line.strip()}")
        
        return evidence[:5]  # Máximo 5 evidencias contextuales
    
    def _extract_qualitative_evidence(self, hypotheses: List[SimulationHypothesis]) -> List[str]:
        """Extrae evidencias de hipótesis cualitativas."""
        evidence = []
        
        for hyp in hypotheses:
            evidence.append(
                f"[Hipótesis] {hyp.hypothesis[:100]} (confianza: {hyp.confidence:.2f}, fuente: {hyp.source})"
            )
        
        return evidence
    
    def _extract_quantitative_evidence(self, signals: List[QuantitativeSignal]) -> List[str]:
        """Extrae evidencias de señales cuantitativas."""
        evidence = []
        
        for sig in signals:
            direction_str = sig.direction or "neutral"
            evidence.append(
                f"[Quant] {sig.source}: {direction_str.upper()} con confianza {sig.confidence:.2f}"
                + (f", target: {sig.target_return_pct}%" if sig.target_return_pct else "")
            )
        
        return evidence
    
    def _determine_recommendation(
        self,
        query: str,
        context: str,
        hypotheses: Optional[List[SimulationHypothesis]],
        quant_signals: Optional[List[QuantitativeSignal]],
        combined_confidence: float,
        regime: Optional[str]
    ) -> tuple:
        """Determina recomendación basada en consenso de fuentes."""
        
        # Contar direcciones
        bullish_count = 0
        bearish_count = 0
        
        # De hipótesis
        if hypotheses:
            for hyp in hypotheses:
                if hyp.predicted_direction == "up":
                    bullish_count += 1
                elif hyp.predicted_direction == "down":
                    bearish_count += 1
        
        # De señales cuantitativas
        if quant_signals:
            for sig in quant_signals:
                if sig.direction == "up":
                    bullish_count += 1
                elif sig.direction == "down":
                    bearish_count += 1
        
        total_signals = bullish_count + bearish_count
        
        # Si no hay señales direccionales claras → WAIT_MORE_DATA o HOLD
        if total_signals == 0:
            if combined_confidence < 0.5:
                return "WAIT_MORE_DATA", "Insuficiente evidencia direccional para tomar posición"
            else:
                return "HOLD", "Evidencia mixta sugiere mantener posiciones actuales"
        
        # Calcular proporción
        bull_ratio = bullish_count / total_signals
        
        # Determinar recomendación
        if bull_ratio >= 0.7 and combined_confidence >= 0.65:
            return "BUY", f"Consenso alcista ({bull_ratio:.0%} de señales) con confianza {combined_confidence:.2f}"
        elif bull_ratio <= 0.3 and combined_confidence >= 0.65:
            return "SELL", f"Consenso bajista ({1-bull_ratio:.0%} de señales) con confianza {combined_confidence:.2f}"
        elif combined_confidence < 0.5:
            return "WAIT_MORE_DATA", f"Confianza insuficiente ({combined_confidence:.2f}) para entrar"
        else:
            return "HOLD", f"Señales mixtas (bull: {bull_ratio:.0%}) con confianza moderada"
    
    def _identify_conflicts(
        self,
        hypotheses: List[SimulationHypothesis],
        quant_signals: List[QuantitativeSignal]
    ) -> List[str]:
        """Identifica conflictos entre fuentes."""
        conflicts = []
        
        # Direcciones de hipótesis
        hyp_directions = set(h.predicted_direction for h in hypotheses if h.predicted_direction)
        
        # Direcciones de señales quant
        quant_directions = set(s.direction for s in quant_signals if s.direction)
        
        # Conflicto si hay direcciones opuestas
        if "up" in hyp_directions and "down" in hyp_directions:
            conflicts.append("Hipótesis cualitativas muestran direcciones contradictorias")
        
        if "up" in quant_directions and "down" in quant_directions:
            conflicts.append("Señales cuantitativas muestran direcciones contradictorias")
        
        if hyp_directions and quant_directions:
            if ("up" in hyp_directions and "down" in quant_directions) or \
               ("down" in hyp_directions and "up" in quant_directions):
                conflicts.append("Desacuerdo entre análisis cualitativo y cuantitativo")
        
        # Conflicto de confianza
        if hypotheses and quant_signals:
            avg_hyp_conf = np.mean([h.confidence for h in hypotheses])
            avg_quant_conf = np.mean([s.confidence for s in quant_signals])
            
            if abs(avg_hyp_conf - avg_quant_conf) > 0.3:
                conflicts.append(
                    f"Discrepancia de confianza: cualitativo={avg_hyp_conf:.2f}, cuantitativo={avg_quant_conf:.2f}"
                )
        
        return conflicts
    
    def _calculate_risk_params(
        self,
        confidence: float,
        regime: Optional[str],
        recommendation: str
    ) -> tuple:
        """Calcula parámetros de gestión de riesgo."""
        
        # Position sizing basado en confianza
        base_position = 0.02  # 2% base
        if confidence >= 0.75:
            position_size = base_position * 2.0  # Hasta 4%
        elif confidence >= 0.65:
            position_size = base_position * 1.5  # Hasta 3%
        else:
            position_size = base_position  # 2%
        
        # Ajustar por régimen
        if regime in ["high_volatility", "crisis_liquidity"]:
            position_size *= 0.5  # Reducir 50% en alta volatilidad/crisis
        
        # Stop loss y take profit
        if recommendation in ["BUY", "SELL"]:
            # Stop loss más amplio en alta volatilidad
            if regime in ["high_volatility", "crisis_liquidity"]:
                stop_loss = 0.05  # 5%
                take_profit = 0.10  # 10% (R:R = 2:1)
            else:
                stop_loss = 0.03  # 3%
                take_profit = 0.06  # 6% (R:R = 2:1)
        else:
            stop_loss = None
            take_profit = None
        
        return position_size, stop_loss, take_profit
    
    def _identify_risk_factors(
        self,
        hypotheses: List[SimulationHypothesis],
        quant_signals: List[QuantitativeSignal],
        regime: Optional[str]
    ) -> List[str]:
        """Identifica factores de riesgo relevantes."""
        risks = []
        
        # Riesgos por régimen
        if regime == "high_volatility":
            risks.append("Alta volatilidad puede causar slippage significativo")
        elif regime == "crisis_liquidity":
            risks.append("Liquidez reducida dificulta entrada/salida de posiciones")
        elif regime == "ranging":
            risks.append("Mercado lateral puede generar whipsaws")
        
        # Riesgos por baja confianza
        avg_confidence = (
            np.mean([h.confidence for h in hypotheses]) if hypotheses else 0.5
        )
        if avg_confidence < 0.6:
            risks.append("Confianza promedio baja aumenta probabilidad de error")
        
        # Riesgos por conflictos
        if len(self._identify_conflicts(hypotheses, quant_signals)) > 0:
            risks.append("Conflictos entre fuentes aumentan incertidumbre")
        
        return risks
