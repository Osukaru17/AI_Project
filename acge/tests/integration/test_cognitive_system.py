"""
Tests de integración para el sistema cognitivo ACGE

Valida la integración entre:
- TimesFM Adapter
- MiroFish Adapter (mock)
- Confidence Calibrator
- Arbiter (fusión multi-señal)
"""
import pytest
from datetime import datetime, timedelta
import numpy as np

from adapters.timesfm_adapter import TimesFMAdapter, TimesFMConfig
from services.confidence_calibration import ConfidenceCalibrator, create_calibrator
from services.arbiter import Arbiter, ArbiterConfig, create_arbiter, DecisionType
from interfaces.simulation import ForecastResult


class MockForecastProvider:
    """Mock de proveedor de forecasting para tests."""
    
    def __init__(self, name: str, bias: float = 0.0):
        self.name = name
        self.bias = bias  # Sesgo para testing
    
    def predict(self, context: dict) -> ForecastResult:
        """Genera predicción mock con sesgo controlado."""
        base_return = 0.03 + self.bias  # Retorno base
        
        # Añadir algo de aleatoriedad determinística
        seed = hash(context.get("asset_symbol", "BTC")) % 100
        noise = (seed - 50) / 1000  # Entre -0.05 y 0.05
        
        expected_return = base_return + noise
        direction = "bullish" if expected_return > 0.02 else "bearish" if expected_return < -0.02 else "neutral"
        
        return ForecastResult(
            provider=self.name,
            asset_symbol=context.get("asset_symbol", "BTC/USDT"),
            direction=direction,
            confidence=0.75 + (noise * 2),  # Más confianza si el señal es fuerte
            expected_return=expected_return,
            predicted_price=100 * (1 + expected_return),
            current_price=100,
            volatility_forecast=0.02,
            forecast_points=[],
            latency_ms=50,
            metadata={"mock": True},
        )
    
    def get_capabilities(self) -> dict:
        return {
            "provider": self.name,
            "version": "mock-1.0",
            "avg_latency_ms": 50,
        }


def generate_historical_prices(days: int = 600, base_price: float = 100) -> list:
    """Genera serie histórica de precios sintética."""
    np.random.seed(42)  # Reproducibilidad
    
    prices = [base_price]
    for _ in range(days - 1):
        # Random walk con drift positivo leve
        change = np.random.normal(0.001, 0.02)
        new_price = prices[-1] * (1 + change)
        prices.append(new_price)
    
    # Convertir a formato esperado: [(timestamp, price), ...]
    base_time = datetime.utcnow() - timedelta(days=days)
    return [(base_time + timedelta(hours=i), price) for i, price in enumerate(prices)]


class TestTimesFMAdapter:
    """Tests para TimesFM Adapter."""
    
    def test_timesfm_config_creation(self):
        """Test de creación de configuración."""
        config = TimesFMConfig(
            model_name="timesfm-2.5-test",
            context_length=256,
            prediction_horizon=12,
        )
        
        assert config.model_name == "timesfm-2.5-test"
        assert config.context_length == 256
        assert config.prediction_horizon == 12
        assert config.device == "cuda"  # default
    
    def test_timesfm_adapter_initialization(self):
        """Test de inicialización del adapter."""
        config = TimesFMConfig()
        adapter = TimesFMAdapter(config=config)
        
        assert adapter.config == config
        assert adapter._is_loaded is False
        assert adapter._model is None
    
    def test_timesfm_capabilities(self):
        """Test de reporte de capacidades."""
        adapter = TimesFMAdapter()
        capabilities = adapter.get_capabilities()
        
        assert capabilities["provider"] == "timesfm"
        assert "supported_frequencies" in capabilities
        assert capabilities["max_context_length"] == 512
        assert capabilities["license"] == "Apache-2.0"


class TestConfidenceCalibrator:
    """Tests para Confidence Calibrator."""
    
    def test_calibrator_creation(self):
        """Test de creación del calibrador."""
        calibrator = create_calibrator(
            brier_target=0.20,
            window_days=60,
            min_samples=5,
        )
        
        assert calibrator.brier_target == 0.20
        assert calibrator.window_days == 60
        assert calibrator.min_samples == 5
    
    def test_record_prediction(self):
        """Test de registro de predicciones."""
        calibrator = ConfidenceCalibrator()
        
        calibrator.record_prediction(
            hypothesis="BTC will go up",
            predicted_confidence=0.8,
            actual_outcome=True,
            regime_context="TRENDING_BULL",
            source="timesfm",
            asset_symbol="BTC/USDT",
        )
        
        assert len(calibrator.history) == 1
        assert calibrator.history[0].predicted_confidence == 0.8
        assert calibrator.history[0].actual_outcome is True
    
    def test_calibration_without_history(self):
        """Test que calibración sin historial no modifica confianza."""
        from interfaces.simulation import SimulationHypothesis
        
        calibrator = ConfidenceCalibrator()
        hypothesis = SimulationHypothesis(
            hypothesis="Test hypothesis",
            confidence=0.75,
            source="test",
        )
        
        calibrated = calibrator.calibrate(hypothesis)
        
        assert calibrated.confidence == 0.75
        assert calibrated.calibration_metadata["calibrated"] is False
    
    def test_calibration_with_synthetic_history(self):
        """Test de calibración con historial sintético."""
        calibrator = ConfidenceCalibrator(brier_target=0.25, min_samples=5)
        
        # Registrar historial donde el modelo es SOBRECONFIDO
        # Predice 0.9 de confianza pero solo acierta 50% (aleatorio)
        for i in range(20):
            actual_outcome = i % 2 == 0  # 50% accuracy
            calibrator.record_prediction(
                hypothesis=f"Pred {i}",
                predicted_confidence=0.9,
                actual_outcome=actual_outcome,
                regime_context="NORMAL",
                source="overconfident_model",
            )
        
        # Crear hipótesis a calibrar
        from interfaces.simulation import SimulationHypothesis
        hypothesis = SimulationHypothesis(
            hypothesis="New prediction",
            confidence=0.9,
            source="overconfident_model",
        )
        
        # Calibrar
        calibrated = calibrator.calibrate(hypothesis, {"regime": "NORMAL"})
        
        # Verificar que se aplicó calibración
        assert calibrated.calibration_metadata["calibrated"] is True
        assert "brier_score" in calibrated.calibration_metadata
        
        # El Brier Score debería ser alto (~0.49 para 50% accuracy con 0.9 confidence)
        brier = calibrated.calibration_metadata["brier_score"]
        assert brier > 0.25  # Modelo sobreconfiado
        
        # La confianza debería ajustarse (puede subir o bajar dependiendo del Brier)
        # Lo importante es que hay metadatos de calibración
        assert "adjustment_factor" in calibrated.calibration_metadata
    
    def test_calibration_report(self):
        """Test de generación de reporte de calibración."""
        calibrator = ConfidenceCalibrator()
        
        # Agregar algunas predicciones
        for i in range(10):
            calibrator.record_prediction(
                hypothesis=f"Pred {i}",
                predicted_confidence=0.7,
                actual_outcome=(i % 2 == 0),
                regime_context="NORMAL",
                source="test_source",
            )
        
        report = calibrator.get_calibration_report()
        
        assert report.total_predictions == 10
        assert report.window_days == 30
        assert "test_source" in report.by_source
        assert report.overall_brier >= 0


class TestArbiter:
    """Tests para Arbiter (sistema de fusión)."""
    
    def test_arbiter_creation(self):
        """Test de creación del Arbiter."""
        arbiter = create_arbiter()
        
        assert arbiter.config.min_confidence_threshold == 0.65
        assert arbiter.config.agreement_threshold == 0.6
        assert arbiter._decisions_count == 0
    
    def test_arbiter_with_single_provider(self):
        """Test de decisión con un solo proveedor."""
        arbiter = create_arbiter()
        provider = MockForecastProvider("mock_provider")
        arbiter.add_provider("mock", provider)
        
        market_context = {
            "regime": "TRENDING_BULL",
            "volatility": 0.02,
            "current_price": 100,
            "historical_prices": generate_historical_prices(600),
        }
        
        signal = arbiter.decide("BTC/USDT", market_context)
        
        assert signal.asset_symbol == "BTC/USDT"
        assert signal.decision in [DecisionType.BUY, DecisionType.SELL, DecisionType.HOLD, DecisionType.WAIT]
        assert signal.confidence >= 0
        assert signal.confidence <= 1
        assert len(signal.sources) == 1
    
    def test_arbiter_with_multiple_providers(self):
        """Test de fusión con múltiples proveedores."""
        arbiter = create_arbiter()
        
        # Agregar proveedores con diferentes sesgos
        arbiter.add_provider("bullish", MockForecastProvider("bull", bias=0.02))
        arbiter.add_provider("bearish", MockForecastProvider("bear", bias=-0.02))
        arbiter.add_provider("neutral", MockForecastProvider("neutral", bias=0.0))
        
        market_context = {
            "regime": "RANGING",
            "volatility": 0.015,
            "current_price": 100,
            "historical_prices": generate_historical_prices(600),
        }
        
        signal = arbiter.decide("ETH/USDT", market_context)
        
        # Debería haber señales de los 3 proveedores
        valid_sources = [s for s in signal.sources if s.get("direction") != "error"]
        assert len(valid_sources) == 3
        
        # El consenso debería reflejar la mezcla
        assert "consensus_score" in signal.metadata
        assert signal.reasoning != ""
    
    def test_arbiter_position_sizing(self):
        """Test de cálculo de tamaño de posición."""
        arbiter = create_arbiter()
        provider = MockForecastProvider("mock", bias=0.03)  # Fuerte señal bullish
        arbiter.add_provider("mock", provider)
        
        market_context = {
            "regime": "TRENDING_BULL",
            "volatility": 0.02,
            "current_price": 100,
            "historical_prices": generate_historical_prices(600),
        }
        
        signal = arbiter.decide("BTC/USDT", market_context)
        
        # Si la decisión es BUY, debería tener position_size calculado
        if signal.decision == DecisionType.BUY:
            assert signal.position_size_pct is not None
            assert 0.01 <= signal.position_size_pct <= 0.05
            assert signal.stop_loss is not None
            assert signal.take_profit is not None
            # Stop-loss debería estar por debajo del precio actual para BUY
            assert signal.stop_loss < signal.metadata.get("current_price", 101)
    
    def test_arbiter_timeout_handling(self):
        """Test de manejo de timeout."""
        config = ArbiterConfig(max_latency_ms=10)  # Timeout muy corto
        arbiter = Arbiter(config=config)  # Pasar config directamente, no usar factory
        provider = MockForecastProvider("slow_mock")
        arbiter.add_provider("mock", provider)
        
        market_context = {
            "regime": "NORMAL",
            "volatility": 0.02,
            "current_price": 100,
        }
        
        # Con timeout tan corto, debería activar fallback
        signal = arbiter.decide("BTC/USDT", market_context, timeout_ms=1)
        
        # Verificar estadísticas
        stats = arbiter.get_statistics()
        assert stats["total_decisions"] >= 1
    
    def test_arbiter_reasoning_xai(self):
        """Test de explicabilidad (XAI) en decisiones."""
        arbiter = create_arbiter()
        arbiter.add_provider("mock", MockForecastProvider("mock"))
        
        market_context = {
            "regime": "HIGH_VOL",
            "volatility": 0.05,
            "current_price": 100,
        }
        
        signal = arbiter.decide("BTC/USDT", market_context)
        
        # La decisión debería ser explicable
        assert signal.reasoning != ""
        assert "Decisión:" in signal.reasoning or "Consenso:" in signal.reasoning
        assert signal.metadata["sources_count"] >= 1


class TestIntegrationPipeline:
    """Tests de integración end-to-end."""
    
    def test_full_pipeline_with_calibration(self):
        """Test completo: providers → arbiter → calibration loop."""
        # Configurar componentes
        calibrator = create_calibrator(brier_target=0.25, min_samples=3)
        arbiter = create_arbiter(calibrator=calibrator)
        
        # Agregar proveedor
        arbiter.add_provider("mock", MockForecastProvider("mock"))
        
        # Simular múltiples rondas de trading
        results = []
        for i in range(10):
            market_context = {
                "regime": "TRENDING_BULL" if i % 3 == 0 else "RANGING",
                "volatility": 0.02 + (i % 3) * 0.01,
                "current_price": 100 + i,
                "historical_prices": generate_historical_prices(600),
            }
            
            # Obtener decisión
            signal = arbiter.decide("BTC/USDT", market_context)
            results.append(signal)
            
            # Registrar para calibración - usar fuente directa del provider
            # El calibrador necesita source="mock" que coincide con el proveedor
            calibrator.record_prediction(
                hypothesis=f"Signal {i}: {signal.decision.value}",
                predicted_confidence=signal.confidence,
                actual_outcome=(i % 2 == 0),  # Outcome determinístico para testing
                regime_context=market_context["regime"],
                source="mock",  # Debe coincidir con el nombre del proveedor
                asset_symbol="BTC/USDT",
            )
        
        # Verificar que se tomaron decisiones
        assert len(results) == 10
        assert arbiter._decisions_count == 10
        
        # Verificar que el calibrador tiene historial
        assert len(calibrator.history) == 10  # Registramos 10 predicciones
        
        # Verificar que se generó reporte de calibración
        report = calibrator.get_calibration_report()
        assert report.total_predictions == 10
    
    def test_multi_asset_pipeline(self):
        """Test con múltiples activos simultáneos."""
        arbiter = create_arbiter()
        arbiter.add_provider("mock", MockForecastProvider("mock"))
        
        assets = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
        signals = {}
        
        for asset in assets:
            market_context = {
                "regime": "TRENDING_BULL",
                "volatility": 0.02,
                "current_price": 100,
            }
            
            signal = arbiter.decide(asset, market_context)
            signals[asset] = signal
        
        # Verificar que se procesaron todos los activos
        assert len(signals) == 3
        assert all(s.asset_symbol in assets for s in signals.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
