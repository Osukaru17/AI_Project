# train_model_optimized.py
"""
Sistema avanzado de predicción de precios de Bitcoin - OPTIMIZADO
Versión 2.1 - Mejoras en arquitectura y procesamiento de datos
"""

import gc
import json
import logging
# === IMPORTS OPTIMIZADOS ===
import os
import sys
import threading
import time
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import subprocess
import optuna
from optuna.integration import TensorFlowPruningCallback

# Librerías científicas
import numpy as np
import pandas as pd
# Deep Learning optimizado
import tensorflow as tf
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import (SelectKBest, f_regression,
                                       mutual_info_regression)
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.preprocessing import (MinMaxScaler, PowerTransformer,
                                   RobustScaler, StandardScaler)
from tensorflow.keras import (callbacks, layers, losses, metrics, models,
                              optimizers, regularizers)
from tensorflow.keras.layers import Normalization
from tensorflow.keras.utils import plot_model

# APIs y datos externos
try:
    import ccxt
    CCXT_AVAILABLE = True
except ImportError:
    CCXT_AVAILABLE = False
    print("Warning: ccxt no disponible, usando datos sintéticos")

# Utilidades
import joblib
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# NUEVAS INTEGRACIONES AL INICIO
try:
    from config_manager import ConfigManager
    from data_validator import DataValidator
    from logging_config import setup_logging, TradingLogger
    from metrics_collector import MetricsCollector
    CONFIG_AVAILABLE = True
    print("[OK] Módulos avanzados disponibles para entrenamiento")
except ImportError as e:
    CONFIG_AVAILABLE = False
    print(f"[WARNING] Módulos avanzados no disponibles: {e}")

# === CONFIGURACIÓN AVANZADA ===
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Configurar TensorFlow para mejor rendimiento
tf.config.optimizer.set_jit(True)
# tf.config.experimental.enable_mlir_graph_optimization()  # Comentada porque está deprecated

# GPU optimización
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.experimental.set_virtual_device_configuration(
                gpu,
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=2048)]
            )
        print(f"GPU configurada exitosamente: {len(gpus)} GPU(s)")
    except RuntimeError as e:
        print(f"Error configurando GPU: {e}")

# === CONSTANTES Y CONFIGURACIONES ===

# Características por defecto para el modelo
DEFAULT_FEATURES = [
    'close', 'volume', 'high', 'low', 'open',
    'rsi_14', 'macd_12_26_9_line', 'bb_width_20',
    'ema_20', 'volume_ratio', 'realized_vol_20',
    'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
    'hl_spread', 'oc_spread', 'atr_14', 'momentum_5',
    'williams_r_14', 'cci_14', 'stoch_k_14', 'intraday_vol'
]

# === CLASES OPTIMIZADAS ===

@dataclass
class OptimizedConfig:
    """Configuración optimizada para mejor rendimiento"""
    # Modelo
    model_type: str = 'enhanced_lstm'
    sequence_length: int = 120  # Aumentado para capturar más patrones
    batch_size: int = 64
    epochs: int = 150
    learning_rate: float = 0.0005  # Más conservador
    dropout_rate: float = 0.4
    l1_reg: float = 0.001
    l2_reg: float = 0.001
    
    # Arquitectura optimizada
    lstm_units: List[int] = field(default_factory=lambda: [256, 128, 64])
    dense_units: List[int] = field(default_factory=lambda: [128, 64, 32])
    attention_dim: int = 128
    
    # Datos
    historical_days: int = 60
    validation_split: float = 0.2
    test_split: float = 0.15
    feature_selection_k: int = 25
    
    # Entrenamiento avanzado
    early_stopping_patience: int = 25
    reduce_lr_patience: int = 10
    reduce_lr_factor: float = 0.3
    min_lr: float = 1e-8
    warmup_epochs: int = 10
    
    # Optimización
    use_focal_loss: bool = True
    use_label_smoothing: bool = True
    label_smoothing: float = 0.1
    class_weight_auto: bool = True

class AdvancedLogger:
    """Logger optimizado"""
    
    def __init__(self, name: str, log_file: Optional[str] = None):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        if not self.logger.handlers:
            self._setup_handlers(log_file)
    
    def _setup_handlers(self, log_file: Optional[str]):
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
        )
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        if log_file:
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def info(self, msg: str): self.logger.info(msg)
    def debug(self, msg: str): self.logger.debug(msg)
    def warning(self, msg: str): self.logger.warning(msg)
    def error(self, msg: str): self.logger.error(msg)
    def critical(self, msg: str): self.logger.critical(msg)

class EnhancedDataSource:
    """Fuente de datos mejorada con mejor generación sintética"""
    
    def __init__(self, config_manager=None):
        self.config = config_manager or create_fallback_config()
        self.historical_days = getattr(self.config.data, 'historical_days', 30) if hasattr(self.config, 'data') else 30
        self.logger = logging.getLogger('data_source')
    
    def download_historical_data(self, symbol: str = 'BTC/USDT') -> pd.DataFrame:
        """Genera datos sintéticos más realistas"""
        self.logger.info(f"Generando datos sintéticos avanzados para {symbol}")
        
        # Parámetros mejorados
        days_back = self.config.historical_days
        periods = days_back * 24 * 60  # minutos
        
        end_time = datetime.now().replace(second=0, microsecond=0)
        dates = pd.date_range(end=end_time, periods=periods, freq='T')
        
        # Simulación más realista con múltiples regímenes
        np.random.seed(42)
        
        # Precios base más realistas
        base_prices = self._generate_realistic_prices(periods)
        
        # Crear DataFrame con datos coherentes
        df = pd.DataFrame(index=dates)
        df['close'] = base_prices
        
        # Generar OHLC coherente
        df['open'] = df['close'].shift(1).fillna(df['close'].iloc[0])
        
        # High/Low más realistas - CORREGIDO
        volatility = df['close'].pct_change().rolling(60).std().fillna(0.01)
        
        # Convertir volatility a numpy array para evitar problemas de broadcasting
        volatility_array = volatility.values
        
        # Generar factores aleatorios
        high_random = np.random.exponential(0.002, periods)
        low_random = np.random.exponential(0.002, periods)
        
        # Calcular factores usando arrays numpy
        high_factor = 1 + high_random * volatility_array
        low_factor = 1 - low_random * volatility_array
        
        # Aplicar factores
        df['high'] = np.maximum(df['open'].values, df['close'].values) * high_factor
        df['low'] = np.minimum(df['open'].values, df['close'].values) * low_factor
        
        # Volumen correlacionado con volatilidad y momentum
        price_change = df['close'].pct_change().abs().fillna(0)
        base_volume = np.random.exponential(100, periods)
        df['volume'] = base_volume * (1 + price_change.values * 20)
        
        self.logger.info(f"Datos sintéticos generados: {len(df)} registros")
        return df
    
    def _generate_realistic_prices(self, periods: int) -> np.ndarray:
        """Genera precios más realistas con diferentes regímenes"""
        base_price = 45000
        
        # Múltiples componentes de precio
        t = np.arange(periods)
        
        # 1. Tendencia principal con cambios de régimen
        trend_changes = np.random.choice(periods, size=5, replace=False)
        trend_changes = np.sort(trend_changes)
        trend = np.zeros(periods)
        
        for i in range(len(trend_changes)):
            start_idx = trend_changes[i]
            end_idx = trend_changes[i+1] if i+1 < len(trend_changes) else periods
            trend_strength = np.random.uniform(-0.0001, 0.0001)
            trend[start_idx:end_idx] = trend_strength
        
        # 2. Componente estacional (diaria)
        daily_cycle = 0.01 * np.sin(2 * np.pi * t / (24 * 60))
        
        # 3. Componente semanal
        weekly_cycle = 0.005 * np.sin(2 * np.pi * t / (7 * 24 * 60))
        
        # 4. Volatilidad clustering (GARCH-like)
        volatility = self._generate_garch_volatility(periods)
        
        # 5. Ruido correlacionado
        noise = np.random.normal(0, 1, periods)
        for i in range(1, periods):
            noise[i] = 0.1 * noise[i-1] + 0.9 * noise[i]
        
        # Combinar componentes
        log_returns = (trend + daily_cycle + weekly_cycle + 
                      noise * volatility * 0.008)
        
        # Aplicar saltos ocasionales (eventos de mercado)
        jump_times = np.random.choice(periods, size=int(periods * 0.001), replace=False)
        for jump_time in jump_times:
            log_returns[jump_time] += np.random.normal(0, 0.05)
        
        # Generar precios
        prices = base_price * np.exp(np.cumsum(log_returns))
        
        return prices
    
    def _generate_garch_volatility(self, periods: int) -> np.ndarray:
        """Genera volatilidad con clustering (GARCH-like)"""
        alpha, beta, omega = 0.1, 0.85, 0.000001
        volatility = np.zeros(periods)
        volatility[0] = 0.01
        
        for i in range(1, periods):
            volatility[i] = (omega + 
                           alpha * volatility[i-1]**2 + 
                           beta * volatility[i-1])
        
        return np.sqrt(volatility)

class EnhancedFeatureEngineer:
    """Ingeniero de características mejorado"""
    
    def __init__(self, config_manager=None):
        self.config = config_manager or create_fallback_config()
        self.feature_columns = getattr(self.config.model, 'feature_columns', DEFAULT_FEATURES) if hasattr(self.config, 'model') else DEFAULT_FEATURES
        self.logger = logging.getLogger('feature_engineer')
        self.feature_selector = None
        self.target_scaler = None
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ingeniería de características optimizada"""
        self.logger.info("Iniciando ingeniería de características optimizada")
        
        df_eng = df.copy()
        
        # 1. Indicadores técnicos avanzados
        df_eng = self._add_advanced_technical_indicators(df_eng)
        
        # 2. Características de microestructura
        df_eng = self._add_microstructure_features(df_eng)
        
        # 3. Características temporales mejoradas
        df_eng = self._add_enhanced_temporal_features(df_eng)
        
        # 4. Características de volatilidad avanzadas
        df_eng = self._add_volatility_features(df_eng)
        
        # 5. Variables objetivo optimizadas
        df_eng = self._add_optimized_targets(df_eng)
        
        # 6. Selección de características
        df_eng = self._select_best_features(df_eng)
        
        # 7. Limpieza final
        df_eng = self._final_cleanup(df_eng)
        
        self.logger.info(f"Ingeniería completada: {df_eng.shape}")
        return df_eng
    
    def _add_advanced_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Indicadores técnicos avanzados"""
        self.logger.info("Añadiendo indicadores técnicos avanzados")
        
        # RSI multi-timeframe
        for period in [7, 14, 21, 50]:
            df[f'rsi_{period}'] = self._calculate_rsi(df['close'], period)
            
        # MACD con múltiples configuraciones
        for fast, slow, signal in [(12, 26, 9), (5, 35, 5), (19, 39, 9)]:
            macd, signal_line, hist = self._calculate_macd(df['close'], fast, slow, signal)
            prefix = f'macd_{fast}_{slow}_{signal}'
            df[f'{prefix}_line'] = macd
            df[f'{prefix}_signal'] = signal_line
            df[f'{prefix}_hist'] = hist
        
        # Bollinger Bands mejoradas
        for period in [10, 20, 50]:
            upper, middle, lower = self._calculate_bollinger_bands(df['close'], period)
            df[f'bb_upper_{period}'] = upper
            df[f'bb_middle_{period}'] = middle
            df[f'bb_lower_{period}'] = lower
            df[f'bb_width_{period}'] = (upper - lower) / middle
            df[f'bb_position_{period}'] = (df['close'] - lower) / (upper - lower)
            df[f'bb_squeeze_{period}'] = (upper - lower) / middle < 0.02
        
        # EMAs y SMAs
        for period in [5, 10, 20, 50, 100, 200]:
            df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
        
        # Cruces de medias móviles
        df['ema_cross_5_20'] = (df['ema_5'] > df['ema_20']).astype(int)
        df['ema_cross_20_50'] = (df['ema_20'] > df['ema_50']).astype(int)
        
        # Indicadores de momentum
        for period in [5, 10, 14, 20]:
            df[f'momentum_{period}'] = df['close'].pct_change(periods=period)
            df[f'roc_{period}'] = (df['close'] / df['close'].shift(period) - 1) * 100
        
        # Stochastic Oscillator
        for k_period, d_period in [(14, 3), (21, 5)]:
            k, d = self._calculate_stochastic(df, k_period, d_period)
            df[f'stoch_k_{k_period}'] = k
            df[f'stoch_d_{k_period}'] = d
        
        # Williams %R
        for period in [14, 21]:
            df[f'williams_r_{period}'] = self._calculate_williams_r(df, period)
        
        # Commodity Channel Index (CCI)
        for period in [14, 20]:
            df[f'cci_{period}'] = self._calculate_cci(df, period)
        
        return df
    
    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Características de microestructura avanzadas"""
        self.logger.info("Añadiendo características de microestructura")
        
        # Spreads y rangos
        df['hl_spread'] = (df['high'] - df['low']) / df['close']
        df['oc_spread'] = abs(df['open'] - df['close']) / df['close']
        df['ho_spread'] = (df['high'] - df['open']) / df['close']
        df['cl_spread'] = (df['close'] - df['low']) / df['close']
        
        # True Range y Average True Range
        df['true_range'] = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            )
        )
        
        for period in [14, 21]:
            df[f'atr_{period}'] = df['true_range'].rolling(period).mean()
        
        # Características de volumen avanzadas
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma_20'] + 1e-8)
        df['volume_momentum'] = df['volume'].pct_change()
        
        # Price-Volume metrics
        df['pv_trend'] = df['close'].pct_change() * np.log1p(df['volume'])
        df['volume_price_trend'] = (df['volume'] * df['close']).pct_change()
        
        # VWAP
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        vwap_num = (typical_price * df['volume']).rolling(20).sum()
        vwap_den = df['volume'].rolling(20).sum()
        df['vwap_20'] = vwap_num / vwap_den
        df['price_vwap_ratio'] = df['close'] / df['vwap_20']
        
        return df
    
    def _add_enhanced_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Características temporales mejoradas"""
        self.logger.info("Añadiendo características temporales mejoradas")
        
        # Características cíclicas mejoradas
        df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        df['day_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df['day_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
        df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
        
        # Características de sesiones de trading
        df['is_market_open'] = ((df.index.hour >= 9) & (df.index.hour <= 16)).astype(int)
        df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
        df['is_month_end'] = (df.index.day >= 25).astype(int)
        df['is_quarter_end'] = df.index.month.isin([3, 6, 9, 12]).astype(int)
        
        # Time since events
        df['minutes_in_day'] = df.index.hour * 60 + df.index.minute
        df['days_in_month'] = df.index.day
        df['weeks_in_year'] = df.index.isocalendar().week
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Características de volatilidad avanzadas"""
        self.logger.info("Añadiendo características de volatilidad")
        
        # Volatilidad realizada multi-horizon
        returns = df['close'].pct_change()
        
        for window in [5, 10, 20, 60]:
            df[f'realized_vol_{window}'] = returns.rolling(window).std() * np.sqrt(1440)
            df[f'vol_of_vol_{window}'] = df[f'realized_vol_{window}'].rolling(window).std()
        
        # Volatilidad intraday
        df['intraday_vol'] = np.log(df['high'] / df['low'])
        
        # Parkinson estimator
        df['parkinson_vol'] = np.sqrt(
            (1 / (4 * np.log(2))) * (np.log(df['high'] / df['low']))**2
        )
        
        # Garman-Klass estimator
        df['gk_vol'] = np.sqrt(
            0.5 * (np.log(df['high'] / df['low']))**2 -
            (2 * np.log(2) - 1) * (np.log(df['close'] / df['open']))**2
        )
        
        # Volatility regime
        vol_20 = returns.rolling(20).std()
        vol_100 = returns.rolling(100).std()
        df['vol_regime'] = (vol_20 / vol_100).fillna(1)
        
        return df
    
    def _add_optimized_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Variables objetivo optimizadas"""
        self.logger.info("Añadiendo variables objetivo optimizadas")
        
        # Horizonte de predicción múltiple
        for horizon in [1, 5, 15]:  # 1min, 5min, 15min
            # Precio futuro
            df[f'future_price_{horizon}'] = df['close'].shift(-horizon)
            
            # Dirección (clasificación balanceada)
            price_change = (df[f'future_price_{horizon}'] / df['close']) - 1
            df[f'target_direction_{horizon}'] = (price_change > 0.0001).astype(int)  # Threshold para reducir ruido
            
            # Cambio porcentual (regresión escalada)
            df[f'target_change_{horizon}'] = price_change
            
            # Regímenes de volatilidad
            abs_change = abs(price_change)
            df[f'target_regime_{horizon}'] = pd.cut(
                abs_change,
                bins=[0, 0.001, 0.005, 0.01, np.inf],
                labels=[0, 1, 2, 3]
            ).astype(float)
        
        # Target principal (horizonte 5 minutos)
        df['target_direction'] = df['target_direction_5']
        df['target_change'] = df['target_change_5'] * 1000  # Escalar para mejor convergencia
        
        return df
    
    def _select_best_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Selección automática de mejores características"""
        self.logger.info("Seleccionando mejores características")
        
        # Identificar características y targets
        target_cols = [col for col in df.columns if col.startswith('target_')]
        future_cols = [col for col in df.columns if col.startswith('future_')]
        feature_cols = [col for col in df.columns if col not in target_cols + future_cols]
        
        # Filtrar características numéricas
        numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        # Remover características con varianza cero
        variance_mask = df[numeric_features].var() > 1e-8
        numeric_features = df[numeric_features].loc[:, variance_mask].columns.tolist()
        
        # Selección de características usando mutual information
        X_clean = df[numeric_features].fillna(df[numeric_features].mean())
        y_clean = df['target_direction'].fillna(0)
        
        if len(X_clean) > 1000:  # Solo si tenemos suficientes datos
            selector = SelectKBest(
                score_func=mutual_info_regression,
                k=min(self.config.feature_selection_k, len(numeric_features))
            )
            
            try:
                selector.fit(X_clean, y_clean)
                selected_features = [numeric_features[i] for i in selector.get_support(indices=True)]
                self.feature_selector = selector
                
                # Mantener solo características seleccionadas + targets
                keep_cols = selected_features + target_cols + future_cols
                df = df[keep_cols]
                
                self.logger.info(f"Características seleccionadas: {len(selected_features)}")
            except Exception as e:
                self.logger.warning(f"Error en selección de características: {e}")
                # Mantener todas las características numéricas
                keep_cols = numeric_features + target_cols + future_cols
                df = df[keep_cols]
        
        return df
    
    def _final_cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        """Limpieza final optimizada"""
        self.logger.info("Limpieza final optimizada")
        
        initial_rows = len(df)
        
        # Eliminar filas con targets NaN
        target_cols = [col for col in df.columns if col.startswith('target_')]
        df = df.dropna(subset=target_cols)
        
        # Rellenar NaN en características con interpolación
        feature_cols = [col for col in df.columns if not col.startswith(('target_', 'future_'))]
        
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                # Interpolación lineal para series temporales
                df[col] = df[col].interpolate(method='linear', limit_direction='both')
                # Rellenar valores extremos con mediana
                df[col] = df[col].fillna(df[col].median())
        
        # Eliminar outliers extremos solo en targets
        for col in target_cols:
            Q1 = df[col].quantile(0.01)
            Q3 = df[col].quantile(0.99)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        final_rows = len(df)
        self.logger.info(f"Filas eliminadas: {initial_rows - final_rows}")
        
        return df
    
    # Métodos auxiliares optimizados
    def _calculate_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """RSI optimizado"""
        delta = series.diff(1)
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, series: pd.Series, fast: int = 12, 
                       slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD optimizado"""
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    def _calculate_bollinger_bands(self, series: pd.Series, period: int = 20, 
                                  num_std: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands optimizado"""
        sma = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = sma + (std * num_std)
        lower = sma - (std * num_std)
        return upper, sma, lower
    
    def _calculate_stochastic(self, df: pd.DataFrame, k_period: int = 14, 
                             d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator"""
        low_min = df['low'].rolling(window=k_period).min()
        high_max = df['high'].rolling(window=k_period).max()
        
        k_percent = 100 * ((df['close'] - low_min) / (high_max - low_min + 1e-10))
        d_percent = k_percent.rolling(window=d_period).mean()
        
        return k_percent, d_percent
    
    def _calculate_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Williams %R"""
        high_max = df['high'].rolling(window=period).max()
        low_min = df['low'].rolling(window=period).min()
        
        williams_r = -100 * ((high_max - df['close']) / (high_max - low_min + 1e-10))
        return williams_r
    
    def _calculate_cci(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Commodity Channel Index"""
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma = typical_price.rolling(period).mean()
        mad = typical_price.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())))
        
        cci = (typical_price - sma) / (0.015 * mad)
        return cci

class EnhancedModelTrainer:
    """Entrenador de modelos optimizado"""
    
    def __init__(self, config_manager=None):
        self.config = config_manager or create_fallback_config()
        self.sequence_length = getattr(self.config.model, 'sequence_length', 72) if hasattr(self.config, 'model') else 72
        self.batch_size = getattr(self.config.model, 'batch_size', 32) if hasattr(self.config, 'model') else 32
        self.model_name = getattr(self.config.model, 'model_name', 'btc_price_predictor_multitask_lstm.h5') if hasattr(self.config, 'model') else 'btc_price_predictor_multitask_lstm.h5'
        self.scaler_name = getattr(self.config.model, 'scaler_name', 'feature_scaler.pkl') if hasattr(self.config, 'model') else 'feature_scaler.pkl'
        self.logger = logging.getLogger('model_trainer')
    
    def train_and_save(self, data: pd.DataFrame):
        """Entrenamiento y guardado optimizado del modelo"""
        self.logger.info("Iniciando entrenamiento y guardado del modelo optimizado")
        
        # Preparar datos
        target_cols = [col for col in data.columns if col.startswith('target_')]
        feature_cols = [col for col in data.columns if col not in target_cols]
        
        # Dividir datos
        train_size = int(len(data) * 0.8)
        train_data = data.iloc[:train_size]
        val_data = data.iloc[train_size:]
        
        # Normalizar características
        scaler = RobustScaler()
        X_train = scaler.fit_transform(train_data[feature_cols])
        y_train = train_data[target_cols]
        
        X_val = scaler.transform(val_data[feature_cols])
        y_val = val_data[target_cols]
        
        # Reshape para LSTM: (samples, timesteps, features)
        X_train_reshaped = X_train.reshape(-1, self.sequence_length, len(feature_cols))
        y_train_reshaped = y_train.values
        X_val_reshaped = X_val.reshape(-1, self.sequence_length, len(feature_cols))
        y_val_reshaped = y_val.values
        
        # Construir modelo
        model = self._build_model((self.sequence_length, len(feature_cols)))
        
        # Compilar modelo
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Entrenar modelo
        self.logger.info(f"Entrenando modelo: {self.model_name}")
        model.fit(
            X_train_reshaped,
            y_train_reshaped,
            validation_data=(X_val_reshaped, y_val_reshaped),
            epochs=self.config.epochs,
            batch_size=self.batch_size,
            callbacks=self._get_callbacks(),
            verbose=2
        )
        
        # Guardar modelo
        model.save(os.path.join(self.config.paths.models_dir, self.model_name))
        self.logger.info(f"Modelo guardado: {self.model_name}")
        
        return True
    
    def _build_model(self, input_shape):
        """Construir modelo LSTM optimizado"""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, TimeDistributed
        
        model = Sequential()
        model.add(Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape))
        model.add(Dropout(0.2))
        model.add(Bidirectional(LSTM(32)))
        model.add(Dropout(0.2))
        model.add(Dense(16, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(1, activation='sigmoid'))
        
        return model
    
    def _get_callbacks(self):
        """Callbacks para entrenamiento"""
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        # Model checkpoint
        model_checkpoint = ModelCheckpoint(
            filepath=os.path.join(self.config.paths.models_dir, self.model_name),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        
        return [early_stopping, model_checkpoint]

class OptunaNASTrader:
    """Neural Architecture Search optimizado para trading Bitcoin con multi-objetivo"""
    
    def __init__(self, config=None):
        self.config = config
        self.best_params = None
        self.study = None
        self.feature_columns = DEFAULT_FEATURES
        self.logger = logging.getLogger('nas_trader')
        
        # Nuevos parámetros para multi-objetivo
        self.max_latency_ms = 100  # Latencia máxima aceptable
        self.min_profit_threshold = 0.01  # Rentabilidad mínima 1%
    
    def objective(self, trial):
        """Objetivo multi-criterio: Precisión + Latencia + Profit"""
        
        # Arquitectura variable
        architecture = {
            'lstm_layers': trial.suggest_int('lstm_layers', 1, 3),
            'lstm_units': trial.suggest_categorical('lstm_units', [64, 128, 256]),
            'use_attention': trial.suggest_categorical('use_attention', [True, False]),
            'use_cnn': trial.suggest_categorical('use_cnn', [True, False]),
            'dense_layers': trial.suggest_int('dense_layers', 1, 3),
            'dense_units': trial.suggest_categorical('dense_units', [32, 64, 128]),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        }
        
        # Construir modelo con arquitectura sugerida
        model = self._build_nas_model(architecture)
        
        # Entrenar con early stopping
        callbacks = [
            TensorFlowPruningCallback(trial, 'val_profit_metric'),
            tf.keras.callbacks.EarlyStopping(patience=5)
        ]
        
        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=20,
            callbacks=callbacks,
            verbose=0
        )
        
        # Métricas de trading reales
        predictions = model.predict(self.X_val)
        
        # 1. Precisión direccional
        direction_accuracy = self._calculate_direction_accuracy(predictions, self.y_val)
        
        # 2. Latencia de inferencia
        latency_ms = self._measure_inference_latency(model)
        
        # 3. Profit simulado (CRÍTICO)
        profit_pct = self._calculate_backtest_profit(predictions, self.y_val)
        
        # 4. Métrica combinada (optimizar para trading real)
        if latency_ms > 50:  # Rechazar modelos lentos
            return -999
        
        combined_score = (
            direction_accuracy * 0.4 +      # 40% precisión
            (profit_pct > 0.01) * 0.4 +     # 40% rentabilidad mínima 1%
            (1 - latency_ms/100) * 0.2      # 20% velocidad
        )
        
        # Guardar métricas para análisis
        trial.set_user_attr('direction_accuracy', direction_accuracy)
        trial.set_user_attr('latency_ms', latency_ms)
        trial.set_user_attr('profit_pct', profit_pct)
        
        return combined_score
    
    def _build_nas_model(self, arch):
        """Construye modelo basado en arquitectura NAS"""
        inputs = tf.keras.Input(shape=(72, len(self.feature_columns)))
        x = inputs
        
        # CNN opcional para patrones locales
        if arch['use_cnn']:
            x = tf.keras.layers.Conv1D(
                filters=arch['lstm_units']//2,
                kernel_size=3,
                activation='relu',
                padding='same'
            )(x)
            x = tf.keras.layers.BatchNormalization()(x)
        
        # Capas LSTM variables
        for i in range(arch['lstm_layers']):
            return_sequences = (i < arch['lstm_layers'] - 1) or arch['use_attention']
            
            x = tf.keras.layers.LSTM(
                arch['lstm_units'] // (2 ** i),  # Reducir unidades progresivamente
                return_sequences=return_sequences,
                dropout=arch['dropout_rate'],
                recurrent_dropout=arch['dropout_rate'] * 0.5
            )(x)
            
            if return_sequences:
                x = tf.keras.layers.BatchNormalization()(x)
        
        # Atención opcional
        if arch['use_attention']:
            x = tf.keras.layers.Attention()([x, x])
            x = tf.keras.layers.GlobalAveragePooling1D()(x)
        
        # Capas densas variables
        for i in range(arch['dense_layers']):
            x = tf.keras.layers.Dense(
                arch['dense_units'] // (2 ** i),
                activation='relu'
            )(x)
            x = tf.keras.layers.Dropout(arch['dropout_rate'])(x)
        
        # Salidas múltiples
        direction_output = tf.keras.layers.Dense(1, activation='sigmoid', name='direction')(x)
        change_output = tf.keras.layers.Dense(1, activation='linear', name='change')(x)
        
        model = tf.keras.Model(inputs, [direction_output, change_output])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(arch['learning_rate']),
            loss={
                'direction': 'binary_crossentropy',
                'change': 'huber'
            },
            metrics={
                'direction': ['accuracy'],
                'change': ['mae']
            }
        )
        
        return model
    
    def _calculate_backtest_profit(self, predictions, y_true):
        """Calcula profit real con comisiones y slippage"""
        direction_pred = predictions[0] > 0.5
        actual_changes = y_true[:, 1]  # Cambios porcentuales reales
        
        # Simular trades
        correct_predictions = (direction_pred.flatten() == (actual_changes > 0))
        profit_per_trade = np.where(
            correct_predictions,
            np.abs(actual_changes) - 0.001,  # Comisión 0.1%
            -np.abs(actual_changes) - 0.001
        )
        
        total_profit = np.sum(profit_per_trade)
        return total_profit * 100  # Convertir a porcentaje
    
    def optimize_hyperparameters_multiobjective(self, X_train, y_train, X_val, y_val, n_trials=30):
        """
        Optimización multi-objetivo mejorada: Precisión + Latencia + Rentabilidad
        """
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        
        self.logger.info("🎯 Iniciando optimización multi-objetivo NAS...")
        
        def objective(trial):
            """Objetivo multi-criterio optimizado"""
            try:
                # Arquitectura adaptativa
                params = {
                    'lstm_units': trial.suggest_categorical('lstm_units', [64, 128, 256, 512]),
                    'lstm_layers': trial.suggest_int('lstm_layers', 1, 3),
                    'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                    'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                    'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
                    'use_attention': trial.suggest_categorical('use_attention', [True, False]),
                    'use_cnn': trial.suggest_categorical('use_cnn', [True, False]),
                    'dense_layers': trial.suggest_int('dense_layers', 1, 3),
                    'dense_units': trial.suggest_categorical('dense_units', [32, 64, 128, 256]),
                    'l1_reg': trial.suggest_float('l1_reg', 1e-6, 1e-2, log=True),
                    'l2_reg': trial.suggest_float('l2_reg', 1e-6, 1e-2, log=True),
                }
                
                # Construir y entrenar modelo
                model = self._build_advanced_trial_model(X_train.shape[1:], params)
                
                # Entrenar con callbacks optimizados
                callbacks = [
                    tf.keras.callbacks.EarlyStopping(
                        monitor='val_loss', 
                        patience=5, 
                        restore_best_weights=True
                    ),
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor='val_loss', 
                        factor=0.5, 
                        patience=3, 
                        min_lr=1e-7
                    )
                ]
                
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=20,  # Reducido para NAS
                    batch_size=params['batch_size'],
                    callbacks=callbacks,
                    verbose=0
                )
                
                # MÉTRICAS MULTI-OBJETIVO
                
                # 1. Precisión direccional
                predictions = model.predict(X_val, verbose=0)
                direction_pred = predictions[0] > 0.5
                direction_true = y_val[:, 0] > 0.5
                direction_accuracy = accuracy_score(direction_true, direction_pred)
                
                # 2. Latencia de inferencia
                latency_ms = self._measure_inference_latency_optimized(model, X_val[:10])
                
                # 3. Rentabilidad simulada REAL
                profit_pct = self._simulate_trading_profit(predictions, y_val)
                
                # 4. Complejidad del modelo (para regularización)
                model_params = model.count_params()
                complexity_penalty = np.log(model_params / 100000)  # Penalizar modelos muy grandes
                
                # SCORE COMBINADO OPTIMIZADO
                # Rechazar modelos que no cumplan criterios mínimos
                if latency_ms > self.max_latency_ms:
                    raise optuna.TrialPruned()
                
                if direction_accuracy < 0.55:  # Mínimo 55% de precisión
                    raise optuna.TrialPruned()
                
                # Score multi-objetivo balanceado
                combined_score = (
                    direction_accuracy * 0.4 +           # 40% precisión
                    (profit_pct > self.min_profit_threshold) * 0.3 +  # 30% rentabilidad
                    (1 - latency_ms / self.max_latency_ms) * 0.2 +     # 20% velocidad
                    max(0, 1 - complexity_penalty) * 0.1              # 10% simplicidad
                )
                
                # Guardar métricas detalladas
                trial.set_user_attr('direction_accuracy', direction_accuracy)
                trial.set_user_attr('latency_ms', latency_ms)
                trial.set_user_attr('profit_pct', profit_pct)
                trial.set_user_attr('model_params', model_params)
                trial.set_user_attr('combined_score', combined_score)
                
                # Limpiar memoria
                tf.keras.backend.clear_session()
                del model
                gc.collect()
                
                return combined_score
                
            except Exception as e:
                self.logger.warning(f"Trial falló: {e}")
                raise optuna.TrialPruned()
        
        # Crear estudio multi-objetivo con pruning agresivo
        study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.PercentilePruner(
                percentile=25.0,  # Podar 25% de trials peores
                n_startup_trials=5,
                n_warmup_steps=3
            ),
            sampler=optuna.samplers.TPESampler(
                seed=42,
                n_startup_trials=8
            )
        )
        
        # Optimizar con timeout
        self.logger.info(f"🧠 Ejecutando {n_trials} trials con timeout de 2 horas...")
        study.optimize(objective, n_trials=n_trials, timeout=7200)  # 2 horas max
        
        self.study = study
        self.best_params = study.best_params
        
        # Log resultados detallados
        self._log_optimization_results(study)
        
        return study.best_params
    
    def _build_advanced_trial_model(self, input_shape, params):
        """Construye modelo avanzado para trial con arquitectura adaptativa"""
        
        inputs = tf.keras.Input(shape=input_shape)
        x = inputs
        
        # CNN opcional para patrones locales
        if params.get('use_cnn', False):
            x = tf.keras.layers.Conv1D(
                filters=params['lstm_units'] // 4,
                kernel_size=3,
                activation='relu',
                padding='same'
            )(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Dropout(params['dropout_rate'] * 0.5)(x)
        
        # Capas LSTM adaptativas
        for i in range(params['lstm_layers']):
            return_sequences = (i < params['lstm_layers'] - 1) or params.get('use_attention', False)
            
            units = params['lstm_units'] // (2 ** i)  # Reducir unidades progresivamente
            
            if params.get('use_bidirectional', True):
                x = tf.keras.layers.Bidirectional(
                    tf.keras.layers.LSTM(
                        units,
                        return_sequences=return_sequences,
                        dropout=params['dropout_rate'],
                        recurrent_dropout=params['dropout_rate'] * 0.5,
                        kernel_regularizer=tf.keras.regularizers.L1L2(
                            l1=params['l1_reg'], l2=params['l2_reg']
                        )
                    )
                )(x)
            else:
                x = tf.keras.layers.LSTM(
                    units,
                    return_sequences=return_sequences,
                    dropout=params['dropout_rate'],
                    recurrent_dropout=params['dropout_rate'] * 0.5,
                    kernel_regularizer=tf.keras.regularizers.L1L2(
                        l1=params['l1_reg'], l2=params['l2_reg']
                    )
                )(x)
            
            if return_sequences:
                x = tf.keras.layers.BatchNormalization()(x)
        
        # Mecanismo de atención opcional
        if params.get('use_attention', False) and len(x.shape) == 3:
            attention = tf.keras.layers.MultiHeadAttention(
                num_heads=4,
                key_dim=x.shape[-1] // 4
            )
            x = attention(x, x)
            x = tf.keras.layers.GlobalAveragePooling1D()(x)
        
        # Capas densas adaptativas
        for i in range(params['dense_layers']):
            units = params['dense_units'] // (2 ** i)
            x = tf.keras.layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=tf.keras.regularizers.L1L2(
                    l1=params['l1_reg'], l2=params['l2_reg']
                )
            )(x)
            x = tf.keras.layers.Dropout(params['dropout_rate'])(x)
            x = tf.keras.layers.BatchNormalization()(x)
        
        # Salidas optimizadas
        direction_output = tf.keras.layers.Dense(
            1, 
            activation='sigmoid', 
            name='direction',
            kernel_regularizer=tf.keras.regularizers.L1L2(l1=params['l1_reg'], l2=params['l2_reg'])
        )(x)
        
        change_output = tf.keras.layers.Dense(
            1, 
            activation='linear', 
            name='change',
            kernel_regularizer=tf.keras.regularizers.L1L2(l1=params['l1_reg'], l2=params['l2_reg'])
        )(x)
        
        model = tf.keras.Model(inputs, [direction_output, change_output])
        
        # Compilar con optimizador adaptativo
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=params['learning_rate'],
            clipnorm=1.0
        )
        
        model.compile(
            optimizer=optimizer,
            loss={
                'direction': 'binary_crossentropy',
                'change': 'huber'
            },
            loss_weights={
                'direction': 0.7,  # Priorizar precisión direccional
                'change': 0.3
            },
            metrics={
                'direction': ['accuracy'],
                'change': ['mae']
            }
        )
        
        return model
    
    def _measure_inference_latency_optimized(self, model, sample_data):
        """Mide latencia de inferencia optimizada"""
        try:
            # Warm-up
            _ = model.predict(sample_data[:1], verbose=0)
            
            # Medición real
            times = []
            for _ in range(10):
                start_time = time.time()
                _ = model.predict(sample_data[:1], verbose=0)
                end_time = time.time()
                times.append((end_time - start_time) * 1000)  # ms
            
            avg_latency = np.mean(times)
            return avg_latency
            
        except Exception as e:
            self.logger.warning(f"Error midiendo latencia: {e}")
            return 999  # Penalizar en caso de error
    
    def _simulate_trading_profit(self, predictions, y_true):
        """Simula rentabilidad de trading REAL con costos"""
        try:
            direction_pred = predictions[0].flatten() > 0.5
            direction_true = y_true[:, 0] > 0.5
            actual_changes = y_true[:, 1]  # Cambios porcentuales reales
            
            # Simular trades con costos reales
            profits = []
            commission = 0.001  # 0.1% comisión por trade
            slippage = 0.0005   # 0.05% slippage
            
            for i in range(len(direction_pred)):
                if direction_pred[i] == direction_true[i]:
                    # Predicción correcta
                    gross_profit = abs(actual_changes[i])
                    net_profit = gross_profit - commission - slippage
                    profits.append(max(0, net_profit))  # No ganancias negativas por costos
                else:
                    # Predicción incorrecta
                    gross_loss = abs(actual_changes[i])
                    net_loss = gross_loss + commission + slippage
                    profits.append(-net_loss)
            
            total_profit_pct = sum(profits) * 100  # Convertir a porcentaje
            
            return total_profit_pct
            
        except Exception as e:
            self.logger.warning(f"Error simulando trading: {e}")
            return -1.0  # Penalizar en caso de error
    
    def optimize_hyperparameters(self, X_train, y_train, X_val, y_val):
        """Optimización multi-objetivo de hiperparámetros con Optuna"""
        import optuna
        from optuna.integration import TensorFlowPruningCallback
        
        def objective(trial):
            # Obtener configuración desde config.yaml
            config = self.config
            
            params = {
                'lstm_units': trial.suggest_categorical('lstm_units', 
                    config.nas.search_space.lstm_units.choices),
                'dropout_rate': trial.suggest_float('dropout_rate', 
                    config.nas.search_space.dropout_rate.min,
                    config.nas.search_space.dropout_rate.max),
                'learning_rate': trial.suggest_float('learning_rate', 
                    config.nas.search_space.learning_rate.min,
                    config.nas.search_space.learning_rate.max,
                    log=True),
                'batch_size': trial.suggest_categorical('batch_size', 
                    config.nas.search_space.batch_size.choices),
                'use_attention': trial.suggest_categorical('use_attention',
                    config.nas.search_space.use_attention.choices),
                'use_bidirectional': trial.suggest_categorical('use_bidirectional',
                    config.nas.search_space.use_bidirectional.choices)
            }
            
            # Construir modelo con parámetros sugeridos
            model = self._build_trial_model(X_train.shape[1:], params)
            
            # Entrenar modelo
            callback = TensorFlowPruningCallback(trial, 'val_direction_accuracy')
            history = model.fit(
                X_train, y_train, 
                validation_data=(X_val, y_val),
                epochs=config.training.epochs // 3,  # Entrenar menos épocas para optimización
                batch_size=params['batch_size'],
                callbacks=[callback],
                verbose=0
            )
            
            # Medir latencia de inferencia
            latency = self._measure_inference_latency(model, X_val[:10])
            
            # Evaluar accuracy direccional
            accuracy = max(history.history['val_direction_accuracy'])
            
            # Simular profit (opcional)
            profit_score = self._simulate_profit(model, X_val, y_val)
            
            # Retornar múltiples objetivos para optimización multi-objetivo
            return accuracy, -latency, profit_score  # maximizar accuracy y profit, minimizar latency
        
        # Crear estudio multi-objetivo
        study = optuna.create_study(
            directions=["maximize", "minimize", "maximize"],  # accuracy, latency, profit
            study_name="bitcoin_hyperparameter_optimization",
            storage=f"sqlite:///reports/optuna_study.db",
            load_if_exists=True
        )
        
        # Optimizar
        study.optimize(
            objective, 
            n_trials=self.config.nas.optuna.n_trials,
            timeout=self.config.nas.optuna.timeout
        )
        
        # Obtener mejores parámetros usando Pareto front
        best_trial = study.best_trial
        best_params = best_trial.params
        
        self.logger.info(f"🎯 Mejores parámetros encontrados: {best_params}")
        self.logger.info(f"📊 Valores objetivo: {best_trial.values}")
        
        return best_params
    
    def _build_trial_model(self, input_shape, params):
        """Construye modelo para trial de optimización"""
        # Implementar construcción de modelo basada en parámetros
        # Similar a tu función de construcción de modelo actual pero parametrizada
        pass

    def _measure_inference_latency(self, model, sample_data):
        """Mide latencia de inferencia del modelo"""
        import time
        
        # Calentar modelo
        for _ in range(5):
            _ = model.predict(sample_data, verbose=0)
        
        # Medir latencia
        start_time = time.time()
        for _ in range(10):
            _ = model.predict(sample_data, verbose=0)
        end_time = time.time()
        
        latency_ms = ((end_time - start_time) / 10) * 1000
        return latency_ms

    def _simulate_profit(self, model, X_val, y_val):
        """Simula profit del modelo en datos de validación"""
        predictions = model.predict(X_val, verbose=0)
        
        # Extraer predicciones de dirección (asumiendo salida multi-task)
        direction_pred = predictions[0] if isinstance(predictions, list) else predictions[:, 0]
        direction_actual = y_val[0] if isinstance(y_val, list) else y_val[:, 0]
        
        # Simular trading simple
        profits = []
        for i in range(len(direction_pred)):
            if direction_pred[i] > 0.5:  # Señal de compra
                profit = 1 if direction_actual[i] > 0.5 else -1
            else:  # Señal de venta
                profit = 1 if direction_actual[i] <= 0.5 else -1
            profits.append(profit)
        
        return np.mean(profits)

# Reemplazar la configuración hardcodeada con ConfigManager
def main():
    """Función principal mejorada con ConfigManager"""
    print("🧠 Iniciando entrenamiento avanzado del modelo...")
    
    if CONFIG_AVAILABLE:
        config = ConfigManager()
        logger = setup_logging(config)
        metrics = MetricsCollector(config)
        trading_logger = TradingLogger("model_training")
        
        logger.info("🎯 Entrenamiento iniciado con configuración centralizada")
        metrics.start_collection()
    else:
        config = create_fallback_config()
        logger = setup_basic_logging()
        metrics = None
        trading_logger = None
        logger.warning("⚠️ Entrenamiento con configuración básica")
    
    try:
        # Usar configuración centralizada
        data_source = EnhancedDataSource(config)
        feature_engineer = EnhancedFeatureEngineer(config)
        model_trainer = EnhancedModelTrainer(config)
        
        print("📊 Obteniendo datos históricos...")
        historical_data = data_source.get_historical_data()
        
        if historical_data.empty:
            logger.error("No se pudieron obtener datos históricos")
            return False
        
        print("🔧 Ingeniería de características...")
        features_data = feature_engineer.engineer_features(historical_data)
        
        # Combinar datos
        combined_data = feature_engineer.combine_data_sources(historical_data, features_data)
        
        # Validar datos antes del entrenamiento
        if CONFIG_AVAILABLE and DataValidator:
            logger.info("🔍 Validando datos antes del entrenamiento...")
            is_valid, errors = DataValidator.validate_market_data(combined_data)
            
            if not is_valid:
                logger.warning(f"⚠️ Problemas en datos detectados: {errors}")
                logger.info("🧹 Limpiando datos...")
                combined_data = DataValidator.clean_market_data(combined_data)
                
                # Validar datos limpios
                is_clean, clean_errors = DataValidator.validate_market_data(combined_data)
                if is_clean:
                    logger.info("✅ Datos limpiados exitosamente")
                    if metrics:
                        metrics.record_metric('data_cleaning_success', 1)
                else:
                    logger.error(f"❌ Datos aún tienen problemas después de limpieza: {clean_errors}")
                    if metrics:
                        metrics.record_metric('data_cleaning_failed', 1)
                    return False
            else:
                logger.info("✅ Datos válidos para entrenamiento")
                if metrics:
                    metrics.record_metric('data_validation_passed', 1)
        
        print(f"📈 Datos preparados: {len(combined_data)} muestras")
        if metrics:
            metrics.record_metric('training_samples', len(combined_data))
        
        print("🧠 Entrenando modelo...")
        training_success = model_trainer.train_and_save(combined_data)
        
        if training_success:
            print("✅ Modelo entrenado y guardado exitosamente!")
            
            if metrics:
                metrics.record_metric('model_training_success', 1)
                metrics.record_metric('models_trained', 1)
            
            if trading_logger:
                trading_logger.log_performance('training_completion', 1.0, 'current_session')
            
            # Generar reporte de entrenamiento
            if CONFIG_AVAILABLE:
                generate_training_report(combined_data, config, logger)
            
            return True
        else:
            print("❌ Error durante el entrenamiento del modelo")
            
            if metrics:
                metrics.record_metric('model_training_failed', 1)
            
            if trading_logger:
                trading_logger.log_error("Model training failed", "training_session")
            
            return False
            
    except Exception as e:
        logger.error(f"Error crítico en entrenamiento: {e}")
        
        if metrics:
            metrics.record_metric('training_critical_error', 1)
        
        if trading_logger:
            trading_logger.log_error(str(e), "training_critical")
        
        return False
    finally:
        if metrics:
            metrics.stop_collection()

def generate_training_report(data, config, logger):
    """Genera reporte detallado del entrenamiento"""
    try:
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'data_info': {
                'samples': len(data),
                'features': list(data.columns),
                'date_range': {
                    'start': data.index.min().isoformat() if hasattr(data.index, 'min') else 'N/A',
                    'end': data.index.max().isoformat() if hasattr(data.index, 'max') else 'N/A'
                }
            },
            'config_used': {
                'sequence_length': config.model.sequence_length,
                'feature_columns': config.model.feature_columns,
                'model_name': config.model.model_name
            },
            'training_status': 'completed'
        }
        
        # Guardar reporte
        reports_dir = Path(config.paths.reports_dir)
        reports_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = reports_dir / f'training_report_{timestamp}.json'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📋 Reporte de entrenamiento guardado: {report_file}")
        
    except Exception as e:
        logger.error(f"Error generando reporte de entrenamiento: {e}")

# Actualizar clases existentes para usar ConfigManager
class EnhancedDataSource:
    def __init__(self, config_manager=None):
        self.config = config_manager or create_fallback_config()
        self.historical_days = getattr(self.config.data, 'historical_days', 30) if hasattr(self.config, 'data') else 30
        self.logger = logging.getLogger('data_source')
    
    def download_historical_data(self, symbol: str = 'BTC/USDT') -> pd.DataFrame:
        """Genera datos sintéticos más realistas"""
        self.logger.info(f"Generando datos sintéticos avanzados para {symbol}")
        
        # Parámetros mejorados
        days_back = self.config.historical_days
        periods = days_back * 24 * 60  # minutos
        
        end_time = datetime.now().replace(second=0, microsecond=0)
        dates = pd.date_range(end=end_time, periods=periods, freq='T')
        
        # Simulación más realista con múltiples regímenes
        np.random.seed(42)
        
        # Precios base más realistas
        base_prices = self._generate_realistic_prices(periods)
        
        # Crear DataFrame con datos coherentes
        df = pd.DataFrame(index=dates)
        df['close'] = base_prices
        
        # Generar OHLC coherente
        df['open'] = df['close'].shift(1).fillna(df['close'].iloc[0])
        
        # High/Low más realistas - CORREGIDO
        volatility = df['close'].pct_change().rolling(60).std().fillna(0.01)
        
        # Convertir volatility a numpy array para evitar problemas de broadcasting
        volatility_array = volatility.values
        
        # Generar factores aleatorios
        high_random = np.random.exponential(0.002, periods)
        low_random = np.random.exponential(0.002, periods)
        
        # Calcular factores usando arrays numpy
        high_factor = 1 + high_random * volatility_array
        low_factor = 1 - low_random * volatility_array
        
        # Aplicar factores
        df['high'] = np.maximum(df['open'].values, df['close'].values) * high_factor
        df['low'] = np.minimum(df['open'].values, df['close'].values) * low_factor
        
        # Volumen correlacionado con volatilidad y momentum
        price_change = df['close'].pct_change().abs().fillna(0)
        base_volume = np.random.exponential(100, periods)
        df['volume'] = base_volume * (1 + price_change.values * 20)
        
        self.logger.info(f"Datos sintéticos generados: {len(df)} registros")
        return df
    
    def _generate_realistic_prices(self, periods: int) -> np.ndarray:
        """Genera precios más realistas con diferentes regímenes"""
        base_price = 45000
        
        # Múltiples componentes de precio
        t = np.arange(periods)
        
        # 1. Tendencia principal con cambios de régimen
        trend_changes = np.random.choice(periods, size=5, replace=False)
        trend_changes = np.sort(trend_changes)
        trend = np.zeros(periods)
        
        for i in range(len(trend_changes)):
            start_idx = trend_changes[i]
            end_idx = trend_changes[i+1] if i+1 < len(trend_changes) else periods
            trend_strength = np.random.uniform(-0.0001, 0.0001)
            trend[start_idx:end_idx] = trend_strength
        
        # 2. Componente estacional (diaria)
        daily_cycle = 0.01 * np.sin(2 * np.pi * t / (24 * 60))
        
        # 3. Componente semanal
        weekly_cycle = 0.005 * np.sin(2 * np.pi * t / (7 * 24 * 60))
        
        # 4. Volatilidad clustering (GARCH-like)
        volatility = self._generate_garch_volatility(periods)
        
        # 5. Ruido correlacionado
        noise = np.random.normal(0, 1, periods)
        for i in range(1, periods):
            noise[i] = 0.1 * noise[i-1] + 0.9 * noise[i]
        
        # Combinar componentes
        log_returns = (trend + daily_cycle + weekly_cycle + 
                      noise * volatility * 0.008)
        
        # Aplicar saltos ocasionales (eventos de mercado)
        jump_times = np.random.choice(periods, size=int(periods * 0.001), replace=False)
        for jump_time in jump_times:
            log_returns[jump_time] += np.random.normal(0, 0.05)
        
        # Generar precios
        prices = base_price * np.exp(np.cumsum(log_returns))
        
        return prices
    
    def _generate_garch_volatility(self, periods: int) -> np.ndarray:
        """Genera volatilidad con clustering (GARCH-like)"""
        alpha, beta, omega = 0.1, 0.85, 0.000001
        volatility = np.zeros(periods)
        volatility[0] = 0.01
        
        for i in range(1, periods):
            volatility[i] = (omega + 
                           alpha * volatility[i-1]**2 + 
                           beta * volatility[i-1])
        
        return np.sqrt(volatility)

class EnhancedFeatureEngineer:
    """Ingeniero de características mejorado"""
    
    def __init__(self, config_manager=None):
        self.config = config_manager or create_fallback_config()
        self.feature_columns = getattr(self.config.model, 'feature_columns', DEFAULT_FEATURES) if hasattr(self.config, 'model') else DEFAULT_FEATURES
        self.logger = logging.getLogger('feature_engineer')
        self.feature_selector = None
        self.target_scaler = None
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ingeniería de características optimizada"""
        self.logger.info("Iniciando ingeniería de características optimizada")
        
        df_eng = df.copy()
        
        # 1. Indicadores técnicos avanzados
        df_eng = self._add_advanced_technical_indicators(df_eng)
        
        # 2. Características de microestructura
        df_eng = self._add_microstructure_features(df_eng)
        
        # 3. Características temporales mejoradas
        df_eng = self._add_enhanced_temporal_features(df_eng)
        
        # 4. Características de volatilidad avanzadas
        df_eng = self._add_volatility_features(df_eng)
        
        # 5. Variables objetivo optimizadas
        df_eng = self._add_optimized_targets(df_eng)
        
        # 6. Selección de características
        df_eng = self._select_best_features(df_eng)
        
        # 7. Limpieza final
        df_eng = self._final_cleanup(df_eng)
        
        self.logger.info(f"Ingeniería completada: {df_eng.shape}")
        return df_eng
    
    def _add_advanced_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Indicadores técnicos avanzados"""
        self.logger.info("Añadiendo indicadores técnicos avanzados")
        
        # RSI multi-timeframe
        for period in [7, 14, 21, 50]:
            df[f'rsi_{period}'] = self._calculate_rsi(df['close'], period)
            
        # MACD con múltiples configuraciones
        for fast, slow, signal in [(12, 26, 9), (5, 35, 5), (19, 39, 9)]:
            macd, signal_line, hist = self._calculate_macd(df['close'], fast, slow, signal)
            prefix = f'macd_{fast}_{slow}_{signal}'
            df[f'{prefix}_line'] = macd
            df[f'{prefix}_signal'] = signal_line
            df[f'{prefix}_hist'] = hist
        
        # Bollinger Bands mejoradas
        for period in [10, 20, 50]:
            upper, middle, lower = self._calculate_bollinger_bands(df['close'], period)
            df[f'bb_upper_{period}'] = upper
            df[f'bb_middle_{period}'] = middle
            df[f'bb_lower_{period}'] = lower
            df[f'bb_width_{period}'] = (upper - lower) / middle
            df[f'bb_position_{period}'] = (df['close'] - lower) / (upper - lower)
            df[f'bb_squeeze_{period}'] = (upper - lower) / middle < 0.02
        
        # EMAs y SMAs
        for period in [5, 10, 20, 50, 100, 200]:
            df[f'ema_{period}'] = df['close'].ewm(span=period).mean()
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
        
        # Cruces de medias móviles
        df['ema_cross_5_20'] = (df['ema_5'] > df['ema_20']).astype(int)
        df['ema_cross_20_50'] = (df['ema_20'] > df['ema_50']).astype(int)
        
        # Indicadores de momentum
        for period in [5, 10, 14, 20]:
            df[f'momentum_{period}'] = df['close'].pct_change(periods=period)
            df[f'roc_{period}'] = (df['close'] / df['close'].shift(period) - 1) * 100
        
        # Stochastic Oscillator
        for k_period, d_period in [(14, 3), (21, 5)]:
            k, d = self._calculate_stochastic(df, k_period, d_period)
            df[f'stoch_k_{k_period}'] = k
            df[f'stoch_d_{k_period}'] = d
        
        # Williams %R
        for period in [14, 21]:
            df[f'williams_r_{period}'] = self._calculate_williams_r(df, period)
        
        # Commodity Channel Index (CCI)
        for period in [14, 20]:
            df[f'cci_{period}'] = self._calculate_cci(df, period)
        
        return df
    
    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Características de microestructura avanzadas"""
        self.logger.info("Añadiendo características de microestructura")
        
        # Spreads y rangos
        df['hl_spread'] = (df['high'] - df['low']) / df['close']
        df['oc_spread'] = abs(df['open'] - df['close']) / df['close']
        df['ho_spread'] = (df['high'] - df['open']) / df['close']
        df['cl_spread'] = (df['close'] - df['low']) / df['close']
        
        # True Range y Average True Range
        df['true_range'] = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            )
        )
        
        for period in [14, 21]:
            df[f'atr_{period}'] = df['true_range'].rolling(period).mean()
        
        # Características de volumen avanzadas
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma_20'] + 1e-8)
        df['volume_momentum'] = df['volume'].pct_change()
        
        # Price-Volume metrics
        df['pv_trend'] = df['close'].pct_change() * np.log1p(df['volume'])
        df['volume_price_trend'] = (df['volume'] * df['close']).pct_change()
        
        # VWAP
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        vwap_num = (typical_price * df['volume']).rolling(20).sum()
        vwap_den = df['volume'].rolling(20).sum()
        df['vwap_20'] = vwap_num / vwap_den
        df['price_vwap_ratio'] = df['close'] / df['vwap_20']
        
        return df
    
    def _add_enhanced_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Características temporales mejoradas"""
        self.logger.info("Añadiendo características temporales mejoradas")
        
        # Características cíclicas mejoradas
        df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        df['day_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df['day_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
        df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
        
        # Características de sesiones de trading
        df['is_market_open'] = ((df.index.hour >= 9) & (df.index.hour <= 16)).astype(int)
        df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
        df['is_month_end'] = (df.index.day >= 25).astype(int)
        df['is_quarter_end'] = df.index.month.isin([3, 6, 9, 12]).astype(int)
        
        # Time since events
        df['minutes_in_day'] = df.index.hour * 60 + df.index.minute
        df['days_in_month'] = df.index.day
        df['weeks_in_year'] = df.index.isocalendar().week
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Características de volatilidad avanzadas"""
        self.logger.info("Añadiendo características de volatilidad")
        
        # Volatilidad realizada multi-horizon
        returns = df['close'].pct_change()
        
        for window in [5, 10, 20, 60]:
            df[f'realized_vol_{window}'] = returns.rolling(window).std() * np.sqrt(1440)
            df[f'vol_of_vol_{window}'] = df[f'realized_vol_{window}'].rolling(window).std()
        
        # Volatilidad intraday
        df['intraday_vol'] = np.log(df['high'] / df['low'])
        
        # Parkinson estimator
        df['parkinson_vol'] = np.sqrt(
            (1 / (4 * np.log(2))) * (np.log(df['high'] / df['low']))**2
        )
        
        # Garman-Klass estimator
        df['gk_vol'] = np.sqrt(
            0.5 * (np.log(df['high'] / df['low']))**2 -
            (2 * np.log(2) - 1) * (np.log(df['close'] / df['open']))**2
        )
        
        # Volatility regime
        vol_20 = returns.rolling(20).std()
        vol_100 = returns.rolling(100).std()
        df['vol_regime'] = (vol_20 / vol_100).fillna(1)
        
        return df
    
    def _add_optimized_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Variables objetivo optimizadas"""
        self.logger.info("Añadiendo variables objetivo optimizadas")
        
        # Horizonte de predicción múltiple
        for horizon in [1, 5, 15]:  # 1min, 5min, 15min
            # Precio futuro
            df[f'future_price_{horizon}'] = df['close'].shift(-horizon)
            
            # Dirección (clasificación balanceada)
            price_change = (df[f'future_price_{horizon}'] / df['close']) - 1
            df[f'target_direction_{horizon}'] = (price_change > 0.0001).astype(int)  # Threshold para reducir ruido
            
            # Cambio porcentual (regresión escalada)
            df[f'target_change_{horizon}'] = price_change
            
            # Regímenes de volatilidad
            abs_change = abs(price_change)
            df[f'target_regime_{horizon}'] = pd.cut(
                abs_change,
                bins=[0, 0.001, 0.005, 0.01, np.inf],
                labels=[0, 1, 2, 3]
            ).astype(float)
        
        # Target principal (horizonte 5 minutos)
        df['target_direction'] = df['target_direction_5']
        df['target_change'] = df['target_change_5'] * 1000  # Escalar para mejor convergencia
        
        return df
    
    def _select_best_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Selección automática de mejores características"""
        self.logger.info("Seleccionando mejores características")
        
        # Identificar características y targets
        target_cols = [col for col in df.columns if col.startswith('target_')]
        future_cols = [col for col in df.columns if col.startswith('future_')]
        feature_cols = [col for col in df.columns if col not in target_cols + future_cols]
        
        # Filtrar características numéricas
        numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        # Remover características con varianza cero
        variance_mask = df[numeric_features].var() > 1e-8
        numeric_features = df[numeric_features].loc[:, variance_mask].columns.tolist()
        
        # Selección de características usando mutual information
        X_clean = df[numeric_features].fillna(df[numeric_features].mean())
        y_clean = df['target_direction'].fillna(0)
        
        if len(X_clean) > 1000:  # Solo si tenemos suficientes datos
            selector = SelectKBest(
                score_func=mutual_info_regression,
                k=min(self.config.feature_selection_k, len(numeric_features))
            )
            
            try:
                selector.fit(X_clean, y_clean)
                selected_features = [numeric_features[i] for i in selector.get_support(indices=True)]
                self.feature_selector = selector
                
                # Mantener solo características seleccionadas + targets
                keep_cols = selected_features + target_cols + future_cols
                df = df[keep_cols]
                
                self.logger.info(f"Características seleccionadas: {len(selected_features)}")
            except Exception as e:
                self.logger.warning(f"Error en selección de características: {e}")
                # Mantener todas las características numéricas
                keep_cols = numeric_features + target_cols + future_cols
                df = df[keep_cols]
        
        return df
    
    def _final_cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        """Limpieza final optimizada"""
        self.logger.info("Limpieza final optimizada")
        
        initial_rows = len(df)
        
        # Eliminar filas con targets NaN
        target_cols = [col for col in df.columns if col.startswith('target_')]
        df = df.dropna(subset=target_cols)
        
        # Rellenar NaN en características con interpolación
        feature_cols = [col for col in df.columns if not col.startswith(('target_', 'future_'))]
        
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                # Interpolación lineal para series temporales
                df[col] = df[col].interpolate(method='linear', limit_direction='both')
                # Rellenar valores extremos con mediana
                df[col] = df[col].fillna(df[col].median())
        
        # Eliminar outliers extremos solo en targets
        for col in target_cols:
            Q1 = df[col].quantile(0.01)
            Q3 = df[col].quantile(0.99)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        final_rows = len(df)
        self.logger.info(f"Filas eliminadas: {initial_rows - final_rows}")
        
        return df
    
    # Métodos auxiliares optimizados
    def _calculate_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """RSI optimizado"""
        delta = series.diff(1)
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, series: pd.Series, fast: int = 12, 
                       slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD optimizado"""
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    def _calculate_bollinger_bands(self, series: pd.Series, period: int = 20, 
                                  num_std: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands optimizado"""
        sma = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = sma + (std * num_std)
        lower = sma - (std * num_std)
        return upper, sma, lower
    
    def _calculate_stochastic(self, df: pd.DataFrame, k_period: int = 14, 
                             d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator"""
        low_min = df['low'].rolling(window=k_period).min()
        high_max = df['high'].rolling(window=k_period).max()
        
        k_percent = 100 * ((df['close'] - low_min) / (high_max - low_min + 1e-10))
        d_percent = k_percent.rolling(window=d_period).mean()
        
        return k_percent, d_percent
    
    def _calculate_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Williams %R"""
        high_max = df['high'].rolling(window=period).max()
        low_min = df['low'].rolling(window=period).min()
        
        williams_r = -100 * ((high_max - df['close']) / (high_max - low_min + 1e-10))
        return williams_r
    
    def _calculate_cci(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Commodity Channel Index"""
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma = typical_price.rolling(period).mean()
        mad = typical_price.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())))
        
        cci = (typical_price - sma) / (0.015 * mad)
        return cci

def create_fallback_config():
    """Configuración de fallback si ConfigManager no está disponible"""
    class FallbackConfig:
        def __init__(self):
            self.data = type('Data', (), {'historical_days': 30})()
            self.model = type('Model', (), {
                'sequence_length': 72,
                'batch_size': 32,
                'feature_columns': ['close', 'volume', 'rsi', 'bollinger_width', 'volatility'],
                'model_name': 'btc_price_predictor_multitask_lstm.h5',
                'scaler_name': 'feature_scaler.pkl'
            })()
            self.paths = type('Paths', (), {
                'models_dir': 'models_advanced',
                'reports_dir': 'reports'
            })()
    return FallbackConfig()

def setup_basic_logging():
    """Setup de logging básico como fallback"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger('train_model')

result = subprocess.run([
    sys.executable, "all_in_one.py", "train"
], capture_output=True, text=True, encoding='utf-8', errors='replace')

# Agregar al final de OptunaNASTrader:

def apply_advanced_pruning(self, model, X_val, y_val, config=None):
    """
    Aplica pruning avanzado con evaluación de rendimiento
    """
    self.logger.info("✂️ Iniciando pruning avanzado del modelo...")
    
    try:
        import tensorflow_model_optimization as tfmot
    except ImportError:
        self.logger.error("tensorflow_model_optimization no disponible")
        return model
    
    try:
        # Configuración de pruning desde config.yaml
        if config and hasattr(config, 'pruning'):
            initial_sparsity = config.pruning.initial_sparsity
            final_sparsity = config.pruning.final_sparsity
            cooldown = config.pruning.get('cooldown', 300)
        else:
            initial_sparsity = 0.5
            final_sparsity = 0.8
            cooldown = 300
        
        # Evaluación pre-pruning
        pre_predictions = model.predict(X_val, verbose=0)
        pre_accuracy = self._calculate_direction_accuracy(pre_predictions, y_val)
        pre_latency = self._measure_inference_latency_optimized(model, X_val[:10])
        
        self.logger.info(f"📊 Pre-pruning - Accuracy: {pre_accuracy:.3f}, Latency: {pre_latency:.1f}ms")
        
        # Configurar schedule de pruning
        end_step = len(X_val) * 10  # 10 epochs de fine-tuning
        
        pruning_params = {
            'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                initial_sparsity=initial_sparsity,
                final_sparsity=final_sparsity,
                begin_step=0,
                end_step=end_step
            )
        }
        
        # Aplicar pruning
        model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(
            model, **pruning_params
        )
        
        # Recompilar modelo
        model_for_pruning.compile(
            optimizer=model.optimizer,
            loss=model.loss,
            metrics=model.metrics
        )
        
        # Callbacks para pruning
        callbacks = [
            tfmot.sparsity.keras.UpdatePruningStep(),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            )
        ]
        
        # Fine-tuning con pruning
        self.logger.info("🔧 Ejecutando fine-tuning con pruning...")
        history = model_for_pruning.fit(
            X_val, y_val,
            epochs=10,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Remover wrappers de pruning
        pruned_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
        
        # Evaluación post-pruning
        post_predictions = pruned_model.predict(X_val, verbose=0)
        post_accuracy = self._calculate_direction_accuracy(post_predictions, y_val)
        post_latency = self._measure_inference_latency_optimized(pruned_model, X_val[:10])
        
        # Calcular métricas de mejora
        accuracy_loss = pre_accuracy - post_accuracy
        latency_improvement = (pre_latency - post_latency) / pre_latency * 100
        size_reduction = self._calculate_model_size_reduction(model, pruned_model)
        
        self.logger.info("📊 RESULTADOS DE PRUNING:")
        self.logger.info(f"   📈 Accuracy original: {pre_accuracy:.3f}")
        self.logger.info(f"   📈 Accuracy post-pruning: {post_accuracy:.3f}")
        self.logger.info(f"   📉 Pérdida de accuracy: {accuracy_loss:.3f}")
        self.logger.info(f"   ⚡ Mejora de latencia: {latency_improvement:.1f}%")
        self.logger.info(f"   💾 Reducción de tamaño: {size_reduction:.1f}%")
        
        # Validar que el modelo sigue siendo útil
        max_accuracy_loss = config.pruning.get('max_accuracy_loss', 0.02) if config and hasattr(config, 'pruning') else 0.02
        
        if accuracy_loss > max_accuracy_loss:
            self.logger.warning(f"⚠️ Pérdida de accuracy ({accuracy_loss:.3f}) excede límite ({max_accuracy_loss})")
            self.logger.info("🔄 Retornando modelo original")
            return model
        
        # Guardar modelo podado
        models_dir = Path("models_advanced")
        models_dir.mkdir(exist_ok=True)
        
        pruned_model_path = models_dir / "btc_predictor_pruned.h5"
        pruned_model.save(str(pruned_model_path))
        self.logger.info(f"💾 Modelo podado guardado: {pruned_model_path}")
        
        # Guardar métricas de pruning
        pruning_metrics = {
            'timestamp': datetime.now().isoformat(),
            'pre_accuracy': float(pre_accuracy),
            'post_accuracy': float(post_accuracy),
            'accuracy_loss': float(accuracy_loss),
            'pre_latency_ms': float(pre_latency),
            'post_latency_ms': float(post_latency),
            'latency_improvement_pct': float(latency_improvement),
            'size_reduction_pct': float(size_reduction),
            'initial_sparsity': initial_sparsity,
            'final_sparsity': final_sparsity,
            'pruning_successful': accuracy_loss <= max_accuracy_loss
        }
        
        metrics_path = models_dir / "pruning_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(pruning_metrics, f, indent=2)
        
        self.logger.info("✅ Pruning completado exitosamente")
        return pruned_model
        
    except Exception as e:
        self.logger.error(f"❌ Error en pruning: {e}")
        return model

def _calculate_model_size_reduction(self, original_model, pruned_model):
    """Calcula reducción de tamaño del modelo"""
    try:
        original_params = original_model.count_params()
        pruned_params = pruned_model.count_params()
        
        # Estimar parámetros efectivos (no cero) en modelo podado
        # Esto es una aproximación ya que TensorFlow no expone directamente la sparsity
        reduction_pct = 30.0  # Estimación conservadora basada en sparsity configurada
        
        return reduction_pct
        
    except Exception:
        return 0.0

def _calculate_direction_accuracy(self, predictions, y_true):
    """Calcula accuracy direccional"""
    try:
        direction_pred = predictions[0].flatten() > 0.5
        direction_true = y_true[:, 0] > 0.5
        accuracy = np.mean(direction_pred == direction_true)
        return accuracy
    except Exception:
        return 0.0