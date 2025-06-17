"""
Configuración simple para predictor de Bitcoin
"""

import os
from pathlib import Path

class Config:
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / 'data'
    RAW_DATA_DIR = DATA_DIR / 'raw'
    PROCESSED_DATA_DIR = DATA_DIR / 'processed'
    MODELS_DIR = BASE_DIR / 'models'
    
    # Datos
    SYMBOL = 'BTC-USD'
    TIMEFRAME = '1h'  # 1h, 4h, 1d
    
    # Features
    LOOKBACK_PERIODS = [5, 10, 20, 50]  # Períodos para indicadores técnicos
    
    # Modelo
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Target
    PREDICTION_HORIZON = 1  # Predecir movimiento en próxima hora
    THRESHOLD = 0.0  # % mínimo para considerar movimiento significativo
    
    def __init__(self):
        # Crear directorios
        for dir_path in [self.DATA_DIR, self.RAW_DATA_DIR, 
                        self.PROCESSED_DATA_DIR, self.MODELS_DIR]:
            dir_path.mkdir(exist_ok=True)