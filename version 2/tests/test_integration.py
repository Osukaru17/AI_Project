import pytest
from main import SimplePricePredictor, PredictorFactory

def test_simple_predictor_initialization():
    predictor = SimplePricePredictor()
    assert predictor is not None

def test_predictor_factory_with_missing_model():
    factory = PredictorFactory()
    predictor = factory.get_predictor()
    assert isinstance(predictor, SimplePricePredictor)

def test_integration_with_advanced_predictor_unavailable():
    factory = PredictorFactory()
    predictor = factory.get_predictor()
    assert predictor is not None
    assert predictor.__class__.__name__ == 'SimplePricePredictor'

def test_full_integration():
    factory = PredictorFactory()
    predictor = factory.get_predictor()
    data = [1, 2, 3]  # Example data
    result = predictor.predict_next_5min(data)
    assert result is not None

def test_warning_for_deprecated_frequency():
    with pytest.warns(FutureWarning):
        pd.date_range(start='2024-01-01', periods=100, freq='1H')