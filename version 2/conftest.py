import pytest

@pytest.fixture
def setup_predictor():
    from main import SimplePricePredictor
    predictor = SimplePricePredictor()
    return predictor

@pytest.fixture
def setup_data():
    import pandas as pd
    dates = pd.date_range(start='2024-01-01', periods=100, freq='h')
    return dates

@pytest.fixture(autouse=True)
def capsys(capfd):
    yield capfd

@pytest.fixture
def setup_integration():
    # Setup code for integration tests
    pass