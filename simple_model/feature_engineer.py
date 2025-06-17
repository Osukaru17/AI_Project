"""
Ingeniería de características técnicas simples
"""

import pandas as pd
import numpy as np
import ta

class FeatureEngineer:
    def __init__(self, config):
        self.config = config
    
    def create_features(self, data):
        """Crea todas las características técnicas"""
        print("🔧 Creando características técnicas...")
        
        df = data.copy()
        
        # Características básicas
        df = self._add_price_features(df)
        df = self._add_volume_features(df)
        df = self._add_technical_indicators(df)
        df = self._add_momentum_features(df)
        
        # Limpiar datos
        df = df.dropna()
        
        print(f"📈 Características creadas: {len(df.columns)} columnas")
        return df
    
    def _add_price_features(self, df):
        """Características de precio"""
        # Retornos
        df['returns'] = df['close'].pct_change()
        
        # Rangos
        df['hl_ratio'] = (df['high'] - df['low']) / df['close']
        df['oc_ratio'] = (df['close'] - df['open']) / df['open']
        
        # Precios promedio
        df['hlc3'] = (df['high'] + df['low'] + df['close']) / 3
        df['ohlc4'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
        
        return df
    
    def _add_volume_features(self, df):
        """Características de volumen"""
        # Volume features
        df['volume_sma_10'] = df['volume'].rolling(10).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_10']
        
        # Price-Volume
        df['vwap'] = (df['close'] * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
        df['price_volume'] = df['close'] * df['volume']
        
        return df
    
    def _add_technical_indicators(self, df):
        """Indicadores técnicos populares"""
        # SMAs
        for period in [5, 10, 20, 50]:
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
            df[f'price_sma_{period}_ratio'] = df['close'] / df[f'sma_{period}']
        
        # EMAs
        for period in [12, 26]:
            df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # RSI
        df['rsi'] = ta.momentum.RSIIndicator(df['close']).rsi()
        
        # Bollinger Bands
        bb_indicator = ta.volatility.BollingerBands(df['close'])
        df['bb_upper'] = bb_indicator.bollinger_hband()
        df['bb_lower'] = bb_indicator.bollinger_lband()
        df['bb_middle'] = bb_indicator.bollinger_mavg()
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        return df
    
    def _add_momentum_features(self, df):
        """Características de momento"""
        # Cambios porcentuales en diferentes períodos
        for period in [1, 3, 5, 10]:
            df[f'change_{period}d'] = df['close'].pct_change(period)
        
        # Volatilidad rolling
        for period in [5, 10, 20]:
            df[f'volatility_{period}d'] = df['returns'].rolling(period).std()
        
        # Máximos y mínimos rolling
        for period in [5, 10, 20]:
            df[f'high_{period}d'] = df['high'].rolling(period).max()
            df[f'low_{period}d'] = df['low'].rolling(period).min()
            df[f'close_to_high_{period}d'] = df['close'] / df[f'high_{period}d']
            df[f'close_to_low_{period}d'] = df['close'] / df[f'low_{period}d']
        
        return df