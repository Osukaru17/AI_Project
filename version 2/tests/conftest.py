import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
from unittest.mock import Mock, patch

@pytest.fixture
def sample_config():
    """Configuración de prueba"""
    return {
        'paths': {
            'data_dir': 'test_data',
            'models_dir': 'test_models',
            'reports_dir': 'test_reports',
            'log_file': 'test.log'
        },
        'trading': {
            'trade_amount': 0.001,
            'min_confidence': 0.6
        },
        'model': {
            'sequence_length': 10,
            'feature_columns': ['close', 'volume', 'rsi']
        }
    }

@pytest.fixture
def sample_market_data():
    """Datos de mercado de prueba"""
    dates = pd.date_range('2024-01-01', periods=100, freq='1H')
    np.random.seed(42)
    
    data = {
        'open': 50000 + np.random.randn(100).cumsum() * 100,
        'high': 50000 + np.random.randn(100).cumsum() * 100 + 100,
        'low': 50000 + np.random.randn(100).cumsum() * 100 - 100,
        'close': 50000 + np.random.randn(100).cumsum() * 100,
        'volume': np.random.uniform(1000, 10000, 100),
        'rsi': np.random.uniform(20, 80, 100),
        'bollinger_width': np.random.uniform(0.01, 0.05, 100),
        'volatility': np.random.uniform(0.001, 0.02, 100)
    }
    
    df = pd.DataFrame(data, index=dates)
    # Asegurar consistencia OHLC
    df['high'] = df[['open', 'close', 'high']].max(axis=1)
    df['low'] = df[['open', 'close', 'low']].min(axis=1)
    
    return df

@pytest.fixture
def temp_directory():
    """Directorio temporal para pruebas"""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)

@pytest.fixture
def mock_model():
    """Mock de modelo TensorFlow"""
    model = Mock()
    model.predict.return_value = np.random.rand(10, 1)
    return model