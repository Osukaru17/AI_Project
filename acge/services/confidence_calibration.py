"""
Confidence Calibrator - Calibración de confianza basada en Brier Score

Este módulo calibra la confianza de las hipótesis generadas por los motores
de simulación (MiroFish, TimesFM, etc.) usando el Brier Score histórico
para corregir sobreconfianza o subconfianza.
"""
from typing import List, Optional, Dict
from datetime import datetime, timedelta
import numpy as np
from pydantic import BaseModel, Field

from interfaces.simulation import SimulationHypothesis


class PredictionRecord(BaseModel):
    """Registro de predicción histórica para calibración."""
    hypothesis: str
    predicted_confidence: float = Field(ge=0.0, le=1.0)
    actual_outcome: bool  # True si la hipótesis fue correcta
    timestamp: datetime
    regime_context: str
    source: str  # "mirofish", "timesfm", "xgboost", etc.
    asset_symbol: Optional[str] = None
    time_horizon_hours: Optional[int] = None
    

class CalibrationReport(BaseModel):
    """Reporte de calibración para monitoreo."""
    window_days: int
    total_predictions: int
    by_source: Dict[str, dict]
    target_brier: float
    overall_brier: float
    calibration_quality: str  # "excellent", "good", "fair", "poor"


class ConfidenceCalibrator:
    """
    Calibra confianza de hipótesis usando Brier Score histórico.
    
    El Brier Score mide la precisión de predicciones probabilísticas:
    BS = mean((predicted_prob - actual_outcome)^2)
    
    - BS = 0: Predicción perfecta
    - BS = 0.25: Aleatorio (para binario)
    - BS = 1: Completamente incorrecto
    
    Target típico: < 0.25 para sistemas de trading
    """
    
    def __init__(
        self,
        brier_target: float = 0.25,
        window_days: int = 30,
        min_samples: int = 10,
        regime_aware: bool = True,
    ):
        self.brier_target = brier_target
        self.window_days = window_days
        self.min_samples = min_samples
        self.regime_aware = regime_aware
        self.history: List[PredictionRecord] = []
        self._last_calibration_time: Optional[datetime] = None
    
    def record_prediction(
        self,
        hypothesis: str,
        predicted_confidence: float,
        actual_outcome: bool,
        regime_context: str,
        source: str,
        asset_symbol: Optional[str] = None,
        time_horizon_hours: Optional[int] = None,
    ):
        """
        Registra una predicción para calibración futura.
        
        Debe llamarse cuando se conoce el resultado real de la predicción.
        """
        record = PredictionRecord(
            hypothesis=hypothesis,
            predicted_confidence=predicted_confidence,
            actual_outcome=actual_outcome,
            timestamp=datetime.utcnow(),
            regime_context=regime_context,
            source=source,
            asset_symbol=asset_symbol,
            time_horizon_hours=time_horizon_hours,
        )
        self.history.append(record)
        
        # Mantener ventana deslizante
        self._prune_history()
    
    def _prune_history(self):
        """Elimina registros fuera de la ventana de tiempo."""
        cutoff = datetime.utcnow() - timedelta(days=self.window_days)
        self.history = [r for r in self.history if r.timestamp > cutoff]
    
    def calibrate(
        self,
        hypothesis: SimulationHypothesis,
        context_features: Optional[Dict] = None
    ) -> SimulationHypothesis:
        """
        Ajusta confianza reportada usando Brier Score histórico.
        
        Args:
            hypothesis: Hipótesis a calibrar
            context_features: Contexto opcional (regime, volatility, etc.)
        
        Returns:
            Hipótesis con confianza calibrada y metadatos de calibración
        """
        if not self.history:
            # Sin historial, devolver confianza original
            hypothesis.calibration_metadata = {
                "calibrated": False,
                "reason": "insufficient_history",
            }
            return hypothesis
        
        # Determinar contexto para filtrar historial relevante
        regime = context_features.get("regime", "UNKNOWN") if context_features else "ALL"
        source = hypothesis.source
        
        # 1. Filtrar historial relevante
        relevant = self._filter_relevant_history(source, regime, context_features)
        
        if len(relevant) < self.min_samples:
            hypothesis.calibration_metadata = {
                "calibrated": False,
                "reason": f"insufficient_samples ({len(relevant)} < {self.min_samples})",
                "sample_size": len(relevant),
            }
            return hypothesis
        
        # 2. Calcular Brier Score para este contexto
        brier = self._calculate_brier_score(relevant)
        
        # 3. Calcular factor de ajuste
        # Si Brier > target: modelo sobreconfiado → reducir confianza
        # Si Brier < target: modelo bien calibrado → mantener o aumentar ligeramente
        adjustment_factor = 1.0 - (brier - self.brier_target)
        adjustment_factor = np.clip(adjustment_factor, 0.7, 1.2)  # Límites razonables
        
        # 4. Aplicar ajuste con clipping final
        raw_confidence = hypothesis.confidence
        calibrated_confidence = np.clip(raw_confidence * adjustment_factor, 0.1, 0.95)
        
        # 5. Registrar metadatos de calibración para XAI
        hypothesis.calibration_metadata = {
            "calibrated": True,
            "original_confidence": round(raw_confidence, 4),
            "calibrated_confidence": round(calibrated_confidence, 4),
            "brier_score": round(brier, 4),
            "brier_target": self.brier_target,
            "adjustment_factor": round(adjustment_factor, 4),
            "sample_size": len(relevant),
            "regime": regime,
            "source": source,
            "calibration_timestamp": datetime.utcnow().isoformat(),
        }
        hypothesis.confidence = round(calibrated_confidence, 4)
        
        self._last_calibration_time = datetime.utcnow()
        
        return hypothesis
    
    def _filter_relevant_history(
        self,
        source: str,
        regime: str,
        context_features: Optional[Dict]
    ) -> List[PredictionRecord]:
        """Filtra historial relevante para calibración contextual."""
        
        if not self.regime_aware:
            # No considerar régimen, solo fuente
            return [r for r in self.history if r.source == source]
        
        # Filtrar por fuente y régimen
        relevant = [
            r for r in self.history
            if r.source == source and r.regime_context == regime
        ]
        
        # Si hay pocos samples, relajar filtro de régimen
        if len(relevant) < self.min_samples:
            relevant = [r for r in self.history if r.source == source]
        
        return relevant
    
    def _calculate_brier_score(self, records: List[PredictionRecord]) -> float:
        """Calcula Brier Score para un conjunto de registros."""
        if not records:
            return 0.5  # Valor neutral si no hay datos
        
        brier_scores = [
            (r.predicted_confidence - (1.0 if r.actual_outcome else 0.0)) ** 2
            for r in records
        ]
        
        return float(np.mean(brier_scores))
    
    def get_calibration_report(self) -> CalibrationReport:
        """Genera reporte completo de calibración para monitoreo."""
        if not self.history:
            return CalibrationReport(
                window_days=self.window_days,
                total_predictions=0,
                by_source={},
                target_brier=self.brier_target,
                overall_brier=0.0,
                calibration_quality="insufficient_data",
            )
        
        # Calcular Brier Score por fuente
        by_source = {}
        sources = set(r.source for r in self.history)
        
        for source in sources:
            relevant = [r for r in self.history if r.source == source]
            brier = self._calculate_brier_score(relevant)
            
            by_source[source] = {
                "brier_score": round(brier, 4),
                "sample_size": len(relevant),
                "avg_confidence": round(np.mean([r.predicted_confidence for r in relevant]), 4),
                "accuracy": round(np.mean([r.actual_outcome for r in relevant]), 4),
                "target_brier": self.brier_target,
                "calibration_status": self._get_calibration_status(brier),
            }
        
        # Calcular Brier Score overall
        overall_brier = self._calculate_brier_score(self.history)
        
        # Determinar calidad de calibración
        calibration_quality = self._get_calibration_status(overall_brier)
        
        return CalibrationReport(
            window_days=self.window_days,
            total_predictions=len(self.history),
            by_source=by_source,
            target_brier=self.brier_target,
            overall_brier=round(overall_brier, 4),
            calibration_quality=calibration_quality,
        )
    
    def _get_calibration_status(self, brier: float) -> str:
        """Determina estado de calibración basado en Brier Score."""
        if brier < 0.15:
            return "excellent"
        elif brier < 0.25:
            return "good"
        elif brier < 0.35:
            return "fair"
        else:
            return "poor"
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas descriptivas del historial."""
        if not self.history:
            return {"status": "no_data"}
        
        confidences = [r.predicted_confidence for r in self.history]
        outcomes = [r.actual_outcome for r in self.history]
        
        return {
            "total_predictions": len(self.history),
            "window_days": self.window_days,
            "avg_confidence": round(np.mean(confidences), 4),
            "std_confidence": round(np.std(confidences), 4),
            "min_confidence": round(min(confidences), 4),
            "max_confidence": round(max(confidences), 4),
            "accuracy": round(np.mean(outcomes), 4),
            "positive_outcomes": sum(outcomes),
            "negative_outcomes": len(outcomes) - sum(outcomes),
            "sources": list(set(r.source for r in self.history)),
            "regimes": list(set(r.regime_context for r in self.history)),
        }
    
    def clear_history(self):
        """Limpia todo el historial de calibración."""
        self.history = []
        self._last_calibration_time = None
    
    def export_history(self) -> List[Dict]:
        """Exporta historial para análisis externo o persistencia."""
        return [
            {
                "hypothesis": r.hypothesis,
                "predicted_confidence": r.predicted_confidence,
                "actual_outcome": r.actual_outcome,
                "timestamp": r.timestamp.isoformat(),
                "regime_context": r.regime_context,
                "source": r.source,
                "asset_symbol": r.asset_symbol,
                "time_horizon_hours": r.time_horizon_hours,
            }
            for r in self.history
        ]
    
    def import_history(self, records: List[Dict]):
        """Importa historial desde datos externos."""
        for record_data in records:
            try:
                record = PredictionRecord(**record_data)
                # Ajustar timestamp si es string
                if isinstance(record.timestamp, str):
                    record.timestamp = datetime.fromisoformat(record.timestamp)
                self.history.append(record)
            except Exception as e:
                # Ignorar registros inválidos pero continuar
                continue
        
        self._prune_history()


# Factory function
def create_calibrator(
    brier_target: float = 0.25,
    window_days: int = 30,
    min_samples: int = 10,
    regime_aware: bool = True,
) -> ConfidenceCalibrator:
    """Factory para crear ConfidenceCalibrator."""
    return ConfidenceCalibrator(
        brier_target=brier_target,
        window_days=window_days,
        min_samples=min_samples,
        regime_aware=regime_aware,
    )
