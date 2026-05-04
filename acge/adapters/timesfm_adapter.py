"""
TimesFM Adapter - Integración con el modelo de forecasting de series temporales

Este adapter conecta ACGE con TimesFM 2.5 para pronósticos de precios,
volatilidad y volumen en múltiples activos crypto.

Referencia: https://github.com/google-research/timesfm
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
from pydantic import BaseModel, Field

from interfaces.simulation import ForecastProvider, ForecastResult


class TimesFMConfig(BaseModel):
    """Configuración para el adapter de TimesFM."""
    model_name: str = "timesfm-2.5"
    checkpoint_path: Optional[str] = None
    context_length: int = 512
    prediction_horizon: int = 24  # horas
    frequency: str = "1h"  # frecuencia de datos
    device: str = "cuda"  # o "cpu"
    quantiles: List[float] = [0.1, 0.5, 0.9]  # para intervalos de confianza
    

class TimesFMPrediction(BaseModel):
    """Resultado crudo de predicción de TimesFM."""
    timestamp: datetime
    mean: float
    median: float
    lower_bound: float  # quantil 0.1
    upper_bound: float  # quantil 0.9
    volatility_estimate: float
    confidence_interval_width: float


class TimesFMAdapter(ForecastProvider):
    """
    Adapter para integrar TimesFM como proveedor de forecasting.
    
    Implementa el patrón Adapter para mantener interoperabilidad
    con otros proveedores (MiroFish, XGBoost fallback).
    """
    
    def __init__(self, config: Optional[TimesFMConfig] = None):
        self.config = config or TimesFMConfig()
        self._model = None
        self._is_loaded = False
        self._last_prediction_time: Optional[datetime] = None
        
    def load_model(self):
        """Carga el modelo TimesFM en memoria."""
        try:
            # Import diferido para evitar dependencias pesadas si no se usa
            import timesfm
            
            self._model = timesfm.TimeSFM(
                checkpoint=self.config.checkpoint_path,
                context_length=self.config.context_length,
                horizon=self.config.prediction_horizon,
                freq=self.config.frequency,
                quantiles=self.config.quantiles,
            )
            
            if self.config.device == "cuda":
                self._model.to_gpu()
            
            self._is_loaded = True
            
        except ImportError as e:
            raise RuntimeError(
                f"TimesFM no está instalado. Ejecuta: pip install timesfm. Error: {e}"
            )
        except Exception as e:
            raise RuntimeError(f"Error cargando TimesFM: {e}")
    
    def predict(self, context: Dict) -> ForecastResult:
        """
        Genera predicción usando TimesFM.
        
        Args:
            context: Diccionario con:
                - historical_prices: List[Tuple[datetime, float]]
                - asset_symbol: str
                - regime: str (opcional)
                - include_volatility: bool (default True)
        
        Returns:
            ForecastResult con predicciones estructuradas
        """
        if not self._is_loaded:
            self.load_model()
        
        # Extraer datos del contexto
        historical_prices = context.get("historical_prices", [])
        asset_symbol = context.get("asset_symbol", "UNKNOWN")
        include_volatility = context.get("include_volatility", True)
        
        if len(historical_prices) < self.config.context_length:
            raise ValueError(
                f"Se requieren al menos {self.config.context_length} puntos históricos. "
                f"Recibidos: {len(historical_prices)}"
            )
        
        # Preparar serie temporal para TimesFM
        prices_array = np.array([p[1] for p in historical_prices[-self.config.context_length:]])
        
        # Ejecutar predicción
        try:
            predictions = self._model.forecast(prices_array)
            
            # Construir predicciones estructuradas
            forecast_points: List[TimesFMPrediction] = []
            current_time = datetime.utcnow()
            
            for i, pred in enumerate(predictions):
                timestamp = current_time + timedelta(hours=i+1)
                
                # TimesFM retorna medios, medianas y quantiles
                mean_pred = float(pred["mean"])
                median_pred = float(pred["median"])
                lower = float(pred[f"q{self.config.quantiles[0]}"])
                upper = float(pred[f"q{self.config.quantiles[-1]}"])
                
                # Estimación de volatilidad (usando width del intervalo)
                vol_estimate = (upper - lower) / median_pred if median_pred > 0 else 0.0
                
                forecast_points.append(TimesFMPrediction(
                    timestamp=timestamp,
                    mean=mean_pred,
                    median=median_pred,
                    lower_bound=lower,
                    upper_bound=upper,
                    volatility_estimate=vol_estimate,
                    confidence_interval_width=upper - lower,
                ))
            
            # Calcular métricas agregadas
            final_price = forecast_points[-1].median if forecast_points else prices_array[-1]
            initial_price = prices_array[-1]
            expected_return = (final_price - initial_price) / initial_price if initial_price > 0 else 0.0
            
            avg_volatility = np.mean([p.volatility_estimate for p in forecast_points])
            
            # Determinar dirección y confianza
            direction = "bullish" if expected_return > 0.02 else "bearish" if expected_return < -0.02 else "neutral"
            confidence = min(abs(expected_return) * 5, 0.95)  # Escalar retorno a confianza
            
            self._last_prediction_time = datetime.utcnow()
            
            return ForecastResult(
                provider="timesfm",
                asset_symbol=asset_symbol,
                direction=direction,
                confidence=confidence,
                expected_return=expected_return,
                predicted_price=final_price,
                current_price=initial_price,
                volatility_forecast=avg_volatility,
                forecast_points=[
                    {
                        "timestamp": p.timestamp.isoformat(),
                        "price": p.median,
                        "lower": p.lower_bound,
                        "upper": p.upper_bound,
                        "volatility": p.volatility_estimate,
                    }
                    for p in forecast_points
                ],
                metadata={
                    "model_version": self.config.model_name,
                    "context_length": self.config.context_length,
                    "prediction_horizon": self.config.prediction_horizon,
                    "generated_at": self._last_prediction_time.isoformat(),
                },
                latency_ms=self._estimate_latency(),
            )
            
        except Exception as e:
            raise RuntimeError(f"Error en predicción TimesFM: {e}")
    
    def get_capabilities(self) -> Dict:
        """Describe las capacidades de este proveedor."""
        return {
            "provider": "timesfm",
            "version": self.config.model_name,
            "supported_frequencies": ["1m", "5m", "15m", "1h", "4h", "1d"],
            "max_context_length": 512,
            "max_prediction_horizon": 24,  # horas
            "quantile_based_uncertainty": True,
            "gpu_accelerated": self.config.device == "cuda",
            "avg_latency_ms": 150,  # estimado
            "license": "Apache-2.0",
            "best_for": ["crypto_spot", "futures", "volatility_forecasting"],
        }
    
    def _estimate_latency(self) -> float:
        """Estima latencia basada en tamaño de contexto y dispositivo."""
        base_latency = 50 if self.config.device == "cuda" else 200
        context_factor = self.config.context_length / 512
        return base_latency * context_factor * 1.2  # 20% margen
    
    def batch_predict(self, contexts: List[Dict]) -> List[ForecastResult]:
        """Predicción batch para múltiples activos."""
        results = []
        for ctx in contexts:
            try:
                result = self.predict(ctx)
                results.append(result)
            except Exception as e:
                # Registrar error pero continuar con otros activos
                results.append(ForecastResult(
                    provider="timesfm",
                    asset_symbol=ctx.get("asset_symbol", "UNKNOWN"),
                    direction="error",
                    confidence=0.0,
                    expected_return=0.0,
                    predicted_price=0.0,
                    current_price=0.0,
                    volatility_forecast=0.0,
                    forecast_points=[],
                    metadata={"error": str(e)},
                    latency_ms=0,
                ))
        return results


# Factory function para facilitar creación
def create_timesfm_adapter(config_dict: Optional[Dict] = None) -> TimesFMAdapter:
    """Factory para crear TimesFMAdapter desde diccionario de configuración."""
    if config_dict:
        config = TimesFMConfig(**config_dict)
    else:
        config = TimesFMConfig()
    return TimesFMAdapter(config=config)
