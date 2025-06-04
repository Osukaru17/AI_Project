import pytest
from main import PredictorFactory, SimplePricePredictor

def test_predictor_factory_with_missing_model():
    factory = PredictorFactory()
    predictor = factory.get_predictor()
    assert isinstance(predictor, SimplePricePredictor)

def test_simple_price_predictor_initialization():
    predictor = SimplePricePredictor()
    with pytest.raises(TypeError):
        predictor.predict_next_5min()

def test_advanced_predictor_warning(caplog):
    with caplog.at_level(logging.WARNING):
        factory = PredictorFactory()
        factory.get_predictor()
    assert "Modelo no encontrado" in caplog.text

def test_simple_predictor_valid_data():
    predictor = SimplePricePredictor()
    result = predictor.predict_next_5min(data=[1, 2, 3])
    assert result is not None