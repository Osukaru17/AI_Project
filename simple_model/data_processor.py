"""
Procesador de datos simple para Bitcoin
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from config import Config

class DataProcessor:
    def __init__(self, config: Config):
        self.config = config
    
    def download_data(self, period='2y', save=True):
        """Descarga datos de Yahoo Finance"""
        print(f"📥 Descargando datos de {self.config.SYMBOL}...")
        
        ticker = yf.Ticker(self.config.SYMBOL)
        data = ticker.history(period=period, interval=self.config.TIMEFRAME)
        
        # Limpiar columnas
        data.columns = [col.lower() for col in data.columns]
        data = data.reset_index()
        data.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        
        if save:
            filepath = self.config.RAW_DATA_DIR / f'{self.config.SYMBOL}_{period}.csv'
            data.to_csv(filepath, index=False)
            print(f"💾 Datos guardados: {filepath}")
        
        return data
    
    def load_data(self, filepath=None):
        """Carga datos desde CSV"""
        if filepath is None:
            filepath = self.config.RAW_DATA_DIR / f'{self.config.SYMBOL}_2y.csv'
        
        print(f"📂 Cargando datos: {filepath}")
        data = pd.read_csv(filepath)
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        return data
    
    def create_target(self, data):
        """Crea variable objetivo: 1=Subir, 0=Bajar"""
        # Calcular retorno futuro
        future_price = data['close'].shift(-self.config.PREDICTION_HORIZON)
        current_price = data['close']
        
        # Calcular cambio porcentual
        price_change = (future_price - current_price) / current_price
        
        # Crear target binario
        target = (price_change > self.config.THRESHOLD).astype(int)
        
        # Información del target
        print(f"📊 Distribución del target:")
        print(f"   Subir (1): {target.sum()} ({target.mean():.2%})")
        print(f"   Bajar (0): {len(target) - target.sum()} ({1-target.mean():.2%})")
        
        return target, price_change