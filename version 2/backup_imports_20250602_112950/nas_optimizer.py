#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Neural Architecture Search (NAS) v2.0 para Bitcoin Trading
Integra mejores prácticas de Optuna + KerasTuner + Pruning
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import optuna
from optuna.integration import KerasPruningCallback
import keras_tuner as kt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from pathlib import Path
import json
import logging
from datetime import datetime
import warnings
import time
import yaml

# Importar TensorFlow Model Optimization para pruning
try:
    import tensorflow_model_optimization as tfmot
    PRUNING_AVAILABLE = True
except ImportError:
    PRUNING_AVAILABLE = False
    logging.warning("TensorFlow Model Optimization no disponible. Instalar con: pip install tensorflow-model-optimization")

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TradingNASOptimizerV2:
    """Optimizador NAS v2.0 con mejores prácticas integradas"""
    
    def __init__(self, config_path=None):
        self.config = self._load_config(config_path)
        self.best_optuna_params = None
        self.best_kerastuner_model = None
        self.pruned_model = None
        
        # Features básicas (expandibles)
        self.feature_columns = [
            'close', 'volume', 'rsi', 'macd', 'macd_signal', 'macd_histogram',
            'bb_width', 'bb_position', 'volatility', 'momentum_5', 'momentum_10',
            'volume_ratio', 'price_sma20_ratio', 'price_sma50_ratio'
        ]
        
        # Variables de estado
        self.X_nas = None
        self.y_direction = None
        self.y_change = None
        self.sequence_length = self.config['model']['sequence_length']
        self.n_features = 14
        self.tscv = None
        self.scaler = None
        
        # Configurar TensorFlow
        self._configure_tensorflow()
    
    def _load_config(self, config_path):
        """Carga configuración desde YAML o usa valores por defecto"""
        default_config = {
            'model': {
                'sequence_length': 60,
                'lstm_units': 128,
                'dropout_rate': 0.3,
                'use_attention': True,
                'use_cnn': False
            },
            'training': {
                'learning_rate': 1e-3,
                'batch_size': 32,
                'epochs': 20
            },
            'nas': {
                'enabled': True,
                'algorithm': 'optuna_multiobjective',
                'optuna_trials': 15,
                'kerastuner_trials': 8,
                'max_latency_ms': 100
            },
            'pruning': {
                'enabled': True,
                'initial_sparsity': 0.5,
                'final_sparsity': 0.8
            },
            'dataset': {
                'n_samples': 2000,
                'validation_splits': 5
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                # Merge configs
                for key in user_config:
                    if key in default_config:
                        default_config[key].update(user_config[key])
        
        return default_config
    
    def _configure_tensorflow(self):
        """Configuración optimizada de TensorFlow"""
        try:
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"✅ GPU configurada: {len(gpus)} GPU(s)")
            else:
                logger.info("💻 Usando CPU para NAS")
                
            # Optimizaciones para CPU
            tf.config.threading.set_inter_op_parallelism_threads(0)
            tf.config.threading.set_intra_op_parallelism_threads(0)
            
        except Exception as e:
            logger.warning(f"⚠️ Error configurando TensorFlow: {e}")

    # === MEJORADO: CustomModelBuilder con tu arquitectura ===
    class TradingHyperModel(kt.HyperModel):
        """HyperModel personalizado para trading Bitcoin"""
        
        def __init__(self, input_shape, base_config):
            self.input_shape = input_shape
            self.base_config = base_config
        
        def build(self, hp):
            """Construye modelo con hiperparámetros optimizados"""
            
            inputs = tf.keras.Input(shape=self.input_shape)
            x = inputs
            
            # === CNN PREPROCESSING OPCIONAL ===
            use_cnn = hp.Boolean('use_cnn', default=self.base_config.get('use_cnn', False))
            if use_cnn:
                cnn_filters = hp.Int('cnn_filters', 32, 128, step=32)
                x = layers.Conv1D(
                    filters=cnn_filters,
                    kernel_size=hp.Int('cnn_kernel', 3, 7, step=2),
                    activation='relu',
                    padding='same'
                )(x)
                x = layers.BatchNormalization()(x)
                x = layers.Dropout(hp.Float('cnn_dropout', 0.1, 0.3))(x)
            
            # === LSTM BIDIRECCIONAL (MEJORADO) ===
            lstm_layers = hp.Int('lstm_layers', 1, 3)
            for i in range(lstm_layers):
                lstm_units = hp.Int(f'lstm_units_{i}', 64, 256, step=32)
                return_sequences = (i < lstm_layers - 1) or hp.Boolean('use_attention')
                
                # Bidireccional LSTM
                lstm_layer = layers.LSTM(
                    units=lstm_units,
                    return_sequences=return_sequences,
                    dropout=hp.Float(f'lstm_dropout_{i}', 0.2, 0.5),
                    recurrent_dropout=hp.Float(f'lstm_recurrent_dropout_{i}', 0.1, 0.3),
                    kernel_regularizer=regularizers.l2(hp.Float('l2_reg', 1e-6, 1e-2, sampling='log'))
                )
                
                if hp.Boolean('use_bidirectional', default=True):
                    x = layers.Bidirectional(lstm_layer)(x)
                else:
                    x = lstm_layer(x)
                
                if return_sequences and i < lstm_layers - 1:
                    x = layers.BatchNormalization()(x)
            
            # === MECANISMO DE ATENCIÓN MEJORADO ===
            if hp.Boolean('use_attention', default=self.base_config.get('use_attention', True)):
                if len(x.shape) == 3:  # Secuencia disponible
                    # Self-attention más sofisticado
                    attention_units = hp.Int('attention_units', 32, 128, step=32)
                    attention_weights = layers.Dense(attention_units, activation='tanh')(x)
                    attention_weights = layers.Dense(1, activation='softmax')(attention_weights)
                    x = layers.Multiply()([x, attention_weights])
                    x = layers.GlobalAveragePooling1D()(x)
            
            # === CAPAS DENSAS CON RESIDUAL CONNECTIONS ===
            dense_layers = hp.Int('dense_layers', 1, 3)
            residual_x = x
            
            for i in range(dense_layers):
                dense_units = hp.Int(f'dense_units_{i}', 32, 256, step=32)
                x = layers.Dense(
                    dense_units, 
                    activation='relu',
                    kernel_regularizer=regularizers.l2(hp.Float('dense_l2', 1e-6, 1e-3, sampling='log'))
                )(x)
                x = layers.BatchNormalization()(x)
                x = layers.Dropout(hp.Float(f'dense_dropout_{i}', 0.2, 0.5))(x)
                
                # Residual connection si las dimensiones coinciden
                if i == 0 and x.shape[-1] == residual_x.shape[-1]:
                    x = layers.Add()([x, residual_x])
            
            # === SALIDAS MÚLTIPLES ===
            # Dirección del precio
            direction_output = layers.Dense(1, activation='sigmoid', name='direction')(x)
            
            # Cambio porcentual (opcional)
            if hp.Boolean('predict_change', default=False):
                change_output = layers.Dense(1, activation='tanh', name='change')(x)
                outputs = [direction_output, change_output]
                losses = {'direction': 'binary_crossentropy', 'change': 'mse'}
                metrics = {'direction': ['accuracy'], 'change': ['mae']}
            else:
                outputs = direction_output
                losses = 'binary_crossentropy'
                metrics = ['accuracy']
            
            # === COMPILAR MODELO ===
            model = tf.keras.Model(inputs, outputs)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=hp.Float('learning_rate', 1e-5, 1e-2, sampling='log'),
                    clipnorm=hp.Float('clipnorm', 0.5, 2.0)
                ),
                loss=losses,
                metrics=metrics
            )
            
            return model
    
    # === MEJORADO: Función objetivo multi-métrica ===
    def optuna_objective_multimetric(self, trial):
        """Función objetivo que optimiza múltiples métricas de trading"""
        
        try:
            # Parámetros de arquitectura
            params = {
                'lstm_layers': trial.suggest_int('lstm_layers', 1, 3),
                'lstm_units': trial.suggest_int('lstm_units', 64, 256, step=32),
                'use_bidirectional': trial.suggest_categorical('use_bidirectional', [True, False]),
                'use_cnn': trial.suggest_categorical('use_cnn', [True, False]),
                'use_attention': trial.suggest_categorical('use_attention', [True, False]),
                'dense_layers': trial.suggest_int('dense_layers', 1, 2),
                'dense_units': trial.suggest_int('dense_units', 32, 128, step=32),
                'dropout_rate': trial.suggest_float('dropout_rate', 0.2, 0.5),
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
                'l2_reg': trial.suggest_float('l2_reg', 1e-6, 1e-2, log=True)
            }
            
            # Construir modelo
            model = self._build_model_from_params(params)
            
            # === VALIDACIÓN TEMPORAL ESTRICTA ===
            tscv = TimeSeriesSplit(n_splits=self.config['dataset']['validation_splits'])
            scores = []
            latencies = []
            profits = []
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(self.X_nas)):
                if fold > 1:  # Usar solo 2 folds para velocidad
                    break
                    
                X_train, X_val = self.X_nas[train_idx], self.X_nas[val_idx]
                y_train, y_val = self.y_direction[train_idx], self.y_direction[val_idx]
                
                # Verificar balance de clases
                if len(np.unique(y_train)) < 2:
                    continue
                
                # Callbacks optimizados
                callbacks = [
                    tf.keras.callbacks.EarlyStopping(
                        patience=3, 
                        restore_best_weights=True,
                        monitor='val_accuracy'
                    ),
                    KerasPruningCallback(trial, 'val_accuracy')
                ]
                
                # Entrenar
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=self.config['training']['epochs'] // 2,  # Menos épocas para NAS
                    batch_size=params['batch_size'],
                    verbose=0,
                    callbacks=callbacks
                )
                
                # === MÉTRICAS MÚLTIPLES ===
                predictions = model.predict(X_val, verbose=0)
                y_pred = (predictions > 0.5).astype(int).flatten()
                
                # 1. Métricas de clasificación
                accuracy = accuracy_score(y_val, y_pred)
                f1 = f1_score(y_val, y_pred, zero_division=0.5)
                precision = precision_score(y_val, y_pred, zero_division=0.5)
                
                # 2. Latencia de inferencia
                latency = self._measure_inference_latency(model)
                
                # 3. Rentabilidad simulada
                profit = self._calculate_backtest_profit(predictions, y_val, self.y_change[val_idx])
                
                # Score combinado
                combined_score = (
                    accuracy * 0.4 +
                    f1 * 0.3 +
                    precision * 0.2 +
                    (profit > 0.01) * 0.1  # Bonus si es rentable
                )
                
                scores.append(combined_score)
                latencies.append(latency)
                profits.append(profit)
                
                # Verificar pruning
                if trial.should_prune():
                    raise optuna.TrialPruned()
            
            # === PENALIZACIONES ===
            if not scores:
                return 0.0
            
            avg_score = np.mean(scores)
            avg_latency = np.mean(latencies)
            avg_profit = np.mean(profits)
            
            # Penalización por latencia alta
            latency_penalty = 0.0
            max_latency = self.config['nas']['max_latency_ms']
            if avg_latency > max_latency:
                latency_penalty = (avg_latency - max_latency) / 1000
            
            # Score final
            final_score = max(0.0, avg_score - latency_penalty)
            
            # Guardar métricas adicionales
            trial.set_user_attr("avg_latency_ms", avg_latency)
            trial.set_user_attr("avg_profit", avg_profit)
            trial.set_user_attr("model_complexity", model.count_params())
            
            # Limpiar memoria
            del model
            tf.keras.backend.clear_session()
            
            return final_score
            
        except optuna.TrialPruned:
            raise
        except Exception as e:
            logger.error(f"Error en trial Optuna: {e}")
            return 0.0
    
    def _calculate_backtest_profit(self, predictions, y_actual, y_change):
        """Calcula rentabilidad simulada del modelo"""
        try:
            # Convertir predicciones a señales de trading
            signals = (predictions.flatten() > 0.5).astype(int)
            
            # Calcular retornos cuando el modelo predice correctamente
            correct_predictions = (signals == y_actual)
            returns = y_change * signals  # Solo cuando predice compra
            
            # Aplicar costos de trading
            trading_cost = 0.001  # 0.1% por operación
            gross_profit = np.sum(returns[correct_predictions])
            trading_costs = np.sum(signals) * trading_cost
            
            net_profit = gross_profit - trading_costs
            
            return net_profit
            
        except Exception as e:
            logger.warning(f"Error calculando profit: {e}")
            return 0.0
    
    def _measure_inference_latency(self, model):
        """Mide latencia de inferencia optimizada"""
        try:
            batch_size = 10
            sample_input = np.random.random((batch_size, self.sequence_length, self.n_features)).astype(np.float32)
            
            # Warm-up
            for _ in range(3):
                _ = model.predict(sample_input, verbose=0)
            
            # Medir latencia
            times = []
            for _ in range(10):
                start = time.perf_counter()
                _ = model.predict(sample_input, verbose=0)
                end = time.perf_counter()
                times.append((end - start) * 1000 / batch_size)
            
            return np.median(times)
            
        except Exception as e:
            logger.warning(f"Error midiendo latencia: {e}")
            return 200.0
    
    # === NUEVO: Pruning con TensorFlow Model Optimization ===
    def apply_model_pruning(self, model, X_val, y_val):
        """Aplica pruning al modelo para reducir tamaño y latencia"""
        
        if not PRUNING_AVAILABLE:
            logger.warning("Pruning no disponible, devolviendo modelo original")
            return model
        
        try:
            logger.info("🔧 Aplicando pruning al modelo...")
            
            # Configuración de pruning
            pruning_params = {
                'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                    initial_sparsity=self.config['pruning']['initial_sparsity'],
                    final_sparsity=self.config['pruning']['final_sparsity'],
                    begin_step=0,
                    end_step=np.ceil(len(X_val)/32) * 5  # 5 épocas de fine-tuning
                )
            }
            
            # Aplicar pruning
            model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(model, **pruning_params)
            model_for_pruning.compile(
                optimizer=model.optimizer,
                loss=model.loss,
                metrics=model.metrics
            )
            
            # Fine-tuning con pruning
            callbacks = [
                tfmot.sparsity.keras.UpdatePruningStep(),
                tf.keras.callbacks.EarlyStopping(patience=3)
            ]
            
            model_for_pruning.fit(
                X_val, y_val,
                epochs=5,
                batch_size=32,
                callbacks=callbacks,
                verbose=0
            )
            
            # Remover wrapper de pruning
            self.pruned_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
            
            # Comparar tamaños
            original_size = model.count_params()
            pruned_size = self.pruned_model.count_params()
            reduction = (1 - pruned_size/original_size) * 100
            
            logger.info(f"✅ Pruning completado:")
            logger.info(f"   Reducción de parámetros: {reduction:.1f}%")
            logger.info(f"   Parámetros: {original_size:,} → {pruned_size:,}")
            
            return self.pruned_model
            
        except Exception as e:
            logger.error(f"Error en pruning: {e}")
            return model
    
    # === RESTO DE MÉTODOS (mismas que antes pero mejoradas) ===
    def create_trading_dataset(self, n_samples=None):
        """Crea dataset usando configuración"""
        if n_samples is None:
            n_samples = self.config['dataset']['n_samples']
        
        logger.info(f"🔧 Creando dataset para NAS: {n_samples} muestras")
        
        np.random.seed(42)
        
        # Generar datos más realistas con múltiples regímenes
        base_price = 50000
        dates = pd.date_range(start='2024-01-01', periods=n_samples, freq='1H')
        
        # Volatilidad con clustering (alta persistencia)
        volatility_regimes = np.random.choice([0.015, 0.035, 0.075], n_samples, p=[0.6, 0.3, 0.1])
        
        # Aplicar persistencia en volatilidad
        for i in range(1, n_samples):
            if np.random.random() < 0.85:  # 85% probabilidad de mantener régimen
                volatility_regimes[i] = volatility_regimes[i-1]
        
        # Retornos con autocorrelación ligera
        returns = np.random.normal(0, volatility_regimes / 24)
        for i in range(1, len(returns)):
            returns[i] += 0.05 * returns[i-1]  # Autocorrelación
        
        # Tendencias y saltos de mercado
        macro_trend = np.sin(np.linspace(0, 4*np.pi, n_samples)) * 0.05
        news_jumps = np.random.binomial(1, 0.002, n_samples) * np.random.normal(0, 0.03, n_samples)
        
        # Serie de precios
        log_returns = returns + macro_trend/n_samples + news_jumps
        prices = base_price * np.exp(np.cumsum(log_returns))
        
        # Volumen correlacionado con volatilidad y precio
        volume_base = np.random.lognormal(15, 0.8, n_samples)
        volume_spike = volatility_regimes * 3  # Más volumen en alta volatilidad
        volume = volume_base * (1 + volume_spike)
        
        # DataFrame base
        df = pd.DataFrame({
            'close': prices,
            'volume': volume,
            'timestamp': dates
        })
        df.set_index('timestamp', inplace=True)
        
        # Calcular indicadores técnicos
        df = self._calculate_technical_indicators(df)
        
        logger.info(f"✅ Dataset creado: {len(df)} muestras, {len(df.columns)} columnas")
        return df
    
    def _calculate_technical_indicators(self, df):
        """Calcula indicadores técnicos robustos"""
        
        # RSI (14 períodos)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-8)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        sma_20 = df['close'].rolling(20).mean()
        std_20 = df['close'].rolling(20).std()
        df['bb_upper'] = sma_20 + (std_20 * 2)
        df['bb_lower'] = sma_20 - (std_20 * 2)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (sma_20 + 1e-8)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-8)
        
        # Volatilidad realizada (anualizada)
        df['volatility'] = df['close'].pct_change().rolling(20).std() * np.sqrt(24*365)
        
        # Momentum múltiple
        df['momentum_5'] = df['close'].pct_change(5)
        df['momentum_10'] = df['close'].pct_change(10)
        
        # Ratios de volumen
        df['volume_sma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1e-8)
        
        # Ratios de precio vs medias móviles
        df['price_sma20'] = df['close'].rolling(20).mean()
        df['price_sma50'] = df['close'].rolling(50).mean()
        df['price_sma20_ratio'] = df['close'] / (df['price_sma20'] + 1e-8)
        df['price_sma50_ratio'] = df['close'] / (df['price_sma50'] + 1e-8)
        
        # Limpiar NaN
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Verificar que no hay valores infinitos
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return df
    
    def prepare_sequences_for_nas(self, df, sequence_length=60):
        """Prepara secuencias con manejo robusto de errores"""
        
        # Filtrar features disponibles
        available_features = [col for col in self.feature_columns if col in df.columns]
        
        if len(available_features) < 8:
            raise ValueError(f"Insuficientes features: {len(available_features)} < 8")
        
        logger.info(f"🎯 Features seleccionadas: {available_features}")
        
        # Normalización robusta
        scaler = RobustScaler()
        df_features = df[available_features].copy()
        
        # Clip outliers (percentil 1-99)
        for col in available_features:
            q01, q99 = df_features[col].quantile([0.01, 0.99])
            df_features[col] = df_features[col].clip(q01, q99)
        
        # Normalizar
        df_scaled = pd.DataFrame(
            scaler.fit_transform(df_features),
            columns=available_features,
            index=df_features.index
        )
        
        # Crear secuencias
        X, y_direction, y_change = [], [], []
        
        for i in range(sequence_length, len(df_scaled) - 1):
            # Secuencia de entrada
            sequence = df_scaled.iloc[i-sequence_length:i][available_features].values
            X.append(sequence)
            
            # Targets
            current_price = df['close'].iloc[i]
            future_price = df['close'].iloc[i + 1]
            
            # Dirección binaria
            direction = 1 if future_price > current_price else 0
            y_direction.append(direction)
            
            # Cambio porcentual
            change_pct = (future_price - current_price) / current_price
            y_change.append(change_pct)
        
        X = np.array(X, dtype=np.float32)
        y_direction = np.array(y_direction, dtype=np.int32)
        y_change = np.array(y_change, dtype=np.float32)
        
        # Validación de shapes
        if X.shape[0] == 0:
            raise ValueError("No se generaron secuencias válidas")
        
        # TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=3)
        
        logger.info(f"✅ Secuencias preparadas:")
        logger.info(f"   X: {X.shape}")
        logger.info(f"   y_direction: {y_direction.shape} (balance: {y_direction.mean():.3f})")
        logger.info(f"   y_change: {y_change.shape} (std: {y_change.std():.6f})")
        
        return X, y_direction, y_change, scaler, tscv, available_features
    
    def optuna_objective(self, trial):
        """Función objetivo corregida"""
        
        try:
            # Parámetros de arquitectura
            params = {
                'lstm_layers': trial.suggest_int('lstm_layers', 1, 3),
                'lstm_units': trial.suggest_categorical('lstm_units', [64, 128, 256]),
                'use_cnn': trial.suggest_categorical('use_cnn', [True, False]),
                'use_attention': trial.suggest_categorical('use_attention', [True, False]),
                'dense_layers': trial.suggest_int('dense_layers', 1, 2),
                'dense_units': trial.suggest_categorical('dense_units', [32, 64, 128]),
                'dropout_rate': trial.suggest_float('dropout_rate', 0.2, 0.5),
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'l2_reg': trial.suggest_float('l2_reg', 1e-6, 1e-2, log=True)
            }
            
            # Construir modelo con parámetros correctos
            model = self._build_optuna_model(params)
            
            # Entrenar con validación temporal
            scores = []
            
            for fold, (train_idx, val_idx) in enumerate(self.tscv.split(self.X_nas)):
                if fold > 0:  # Solo primer fold para velocidad
                    break
                    
                X_train, X_val = self.X_nas[train_idx], self.X_nas[val_idx]
                y_train, y_val = self.y_direction[train_idx], self.y_direction[val_idx]
                
                # Verificar balance de clases
                if len(np.unique(y_train)) < 2:
                    logger.warning(f"Fold {fold}: clases desbalanceadas")
                    return 0.0
                
                # Callbacks
                callbacks = [
                    tf.keras.callbacks.EarlyStopping(
                        patience=3, 
                        restore_best_weights=True,
                        monitor='val_accuracy'
                    )
                ]
                
                # Agregar pruning callback si funciona
                try:
                    pruning_callback = KerasPruningCallback(trial, 'val_accuracy')
                    callbacks.append(pruning_callback)
                except Exception:
                    pass  # Continuar sin pruning si hay problemas
                
                # Entrenar modelo
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=8,  # Épocas reducidas para velocidad
                    batch_size=32,
                    verbose=0,
                    callbacks=callbacks
                )
                
                # Evaluar
                predictions = model.predict(X_val, verbose=0)
                y_pred = (predictions > 0.5).astype(int).flatten()
                
                # Calcular métricas
                accuracy = accuracy_score(y_val, y_pred)
                f1 = f1_score(y_val, y_pred, zero_division=0.5)
                
                # Score combinado
                combined_score = 0.6 * accuracy + 0.4 * f1
                scores.append(combined_score)
                
                # Verificar pruning
                if trial.should_prune():
                    raise optuna.TrialPruned()
            
            # Penalización por latencia
            latency_ms = self._measure_inference_latency(model)
            latency_penalty = 0.0
            if latency_ms > 150:  # Más tolerante
                latency_penalty = (latency_ms - 150) / 1000
            
            # Score final
            if scores:
                avg_score = np.mean(scores)
                final_score = max(0.0, avg_score - latency_penalty)
            else:
                final_score = 0.0
            
            # Limpiar memoria
            del model
            tf.keras.backend.clear_session()
            
            return final_score
            
        except optuna.TrialPruned:
            raise
        except Exception as e:
            logger.error(f"Error en trial Optuna: {e}")
            return 0.0
    
    def _build_optuna_model(self, params):
        """Construye modelo con shape correcto - CORRIGIENDO EL ERROR"""
        
        # CORREGIR: Usar self.n_features en lugar de len(self.current_features)
        inputs = tf.keras.Input(shape=(self.sequence_length, self.n_features))
        x = inputs
        
        # CNN preprocessing opcional
        if params['use_cnn']:
            x = layers.Conv1D(
                filters=params['lstm_units'] // 2,
                kernel_size=3,
                activation='relu',
                padding='same',
                kernel_regularizer=regularizers.l2(params['l2_reg'])
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(params['dropout_rate'] * 0.5)(x)
        
        # Stack LSTM
        for i in range(params['lstm_layers']):
            units = max(32, params['lstm_units'] // (2 ** i))
            return_sequences = (i < params['lstm_layers'] - 1) or params['use_attention']
            
            x = layers.LSTM(
                units=units,
                return_sequences=return_sequences,
                dropout=params['dropout_rate'],
                recurrent_dropout=params['dropout_rate'] * 0.5,
                kernel_regularizer=regularizers.l2(params['l2_reg'])
            )(x)
            
            if return_sequences and i < params['lstm_layers'] - 1:
                x = layers.BatchNormalization()(x)
        
        # Mecanismo de atención simplificado
        if params['use_attention']:
            if len(x.shape) == 3:  # Secuencia disponible
                # Self-attention simplificado
                attention = layers.Dense(x.shape[-1], activation='softmax')(x)
                x = layers.Multiply()([x, attention])
                x = layers.GlobalAveragePooling1D()(x)
            # Si no hay secuencia, continuar normal
        
        # Capas densas
        for i in range(params['dense_layers']):
            units = max(16, params['dense_units'] // (2 ** i))
            x = layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=regularizers.l2(params['l2_reg'])
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(params['dropout_rate'])(x)
        
        # Salida
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        # Compilar
        model = tf.keras.Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=params['learning_rate'],
                clipnorm=1.0
            ),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _measure_inference_latency(self, model):
        """Mide latencia de inferencia corregida"""
        import time
        
        try:
            # Batch de prueba
            batch_size = 5
            sample_input = np.random.random((batch_size, self.sequence_length, self.n_features)).astype(np.float32)
            
            # Warm-up
            for _ in range(3):
                _ = model.predict(sample_input, verbose=0)
            
            # Medir latencia
            times = []
            for _ in range(10):
                start = time.perf_counter()
                _ = model.predict(sample_input, verbose=0)
                end = time.perf_counter()
                times.append((end - start) * 1000 / batch_size)  # ms por muestra
            
            return np.median(times)
            
        except Exception as e:
            logger.warning(f"Error midiendo latencia: {e}")
            return 100.0  # Valor por defecto
    
    def optimize_with_optuna(self, X, y_direction, y_change, n_trials=20):
        """Optimización corregida con Optuna"""
        
        # CORREGIR: Asignar variables de instancia correctamente
        self.X_nas = X
        self.y_direction = y_direction
        self.y_change = y_change
        self.sequence_length = X.shape[1]
        self.n_features = X.shape[2]  # CORREGIR: usar n_features en lugar de current_features
        
        # TimeSeriesSplit
        self.tscv = TimeSeriesSplit(n_splits=3)
        
        logger.info(f"🚀 Iniciando Optuna NAS:")
        logger.info(f"   Trials: {n_trials}")
        logger.info(f"   Shape: {X.shape}")
        logger.info(f"   Features: {self.n_features}")
        logger.info(f"   Balance clases: {y_direction.mean():.3f}")
        
        # Crear estudio
        study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.PercentilePruner(
                percentile=30.0,
                n_startup_trials=3,
                n_warmup_steps=2
            ),
            sampler=optuna.samplers.TPESampler(
                seed=42,
                n_startup_trials=3
            )
        )
        
        try:
            # Optimizar
            study.optimize(
                self.optuna_objective, 
                n_trials=n_trials, 
                timeout=1800  # 30 minutos
            )
            
            self.best_optuna_params = study.best_params
            
            logger.info(f"✅ Optuna completado:")
            logger.info(f"   Mejor score: {study.best_value:.4f}")
            logger.info(f"   Trials completados: {len(study.trials)}")
            
            return self.best_optuna_params, study.best_value
            
        except Exception as e:
            logger.error(f"Error en optimización Optuna: {e}")
            return self._get_default_params(), 0.5
    
    def _get_default_params(self):
        """Parámetros por defecto robustos"""
        return {
            'lstm_layers': 2,
            'lstm_units': 128,
            'use_cnn': False,
            'use_attention': False,
            'dense_layers': 1,
            'dense_units': 64,
            'dropout_rate': 0.3,
            'learning_rate': 0.001,
            'l2_reg': 0.0001
        }
    
    def optimize_with_kerastuner(self, X, y_direction, best_optuna_params):
        """KerasTuner con manejo robusto de errores"""
        
        logger.info("🔧 Iniciando refinamiento con KerasTuner...")
        
        try:
            # División temporal
            split_idx = int(0.8 * len(X))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y_direction[:split_idx], y_direction[split_idx:]
            
            # Verificar balance
            if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
                logger.warning("Datos muy desbalanceados para KerasTuner")
                return None
            
            # HyperModel simplificado
            class SimpleTradingHyperModel(kt.HyperModel):
                def __init__(self, input_shape, base_params, n_features):
                    self.input_shape = input_shape
                    self.base_params = base_params
                    self.n_features = n_features
                
                def build(self, hp):
                    inputs = tf.keras.Input(shape=self.input_shape)
                    
                    # LSTM simplificado
                    base_units = self.base_params.get('lstm_units', 128)
                    lstm_units = hp.Int(
                        'lstm_units',
                        max(64, base_units - 32),
                        base_units + 32,
                        step=32
                    )
                    
                    x = layers.LSTM(
                        units=lstm_units,
                        dropout=hp.Float('dropout', 0.2, 0.4, step=0.05),
                        recurrent_dropout=0.2
                    )(inputs)
                    
                    # Dense
                    x = layers.Dense(
                        hp.Int('dense_units', 32, 128, step=32),
                        activation='relu'
                    )(x)
                    x = layers.Dropout(hp.Float('final_dropout', 0.2, 0.5))(x)
                    
                    outputs = layers.Dense(1, activation='sigmoid')(x)
                    
                    model = tf.keras.Model(inputs, outputs)
                    model.compile(
                        optimizer=tf.keras.optimizers.Adam(
                            hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')
                        ),
                        loss='binary_crossentropy',
                        metrics=['accuracy']
                    )
                    
                    return model
            
            # Configurar tuner
            tuner = kt.RandomSearch(
                SimpleTradingHyperModel(X.shape[1:], best_optuna_params, self.n_features),
                objective='val_accuracy',
                max_trials=8,
                directory='kerastuner_results',
                project_name='btc_nas_simple',
                overwrite=True
            )
            
            # Búsqueda
            tuner.search(
                X_train, y_train,
                epochs=12,
                validation_data=(X_val, y_val),
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(patience=3),
                    tf.keras.callbacks.ReduceLROnPlateau(patience=2)
                ],
                verbose=0
            )
            
            # Obtener mejor modelo
            self.best_kerastuner_model = tuner.get_best_models(num_models=1)[0]
            
            logger.info("✅ KerasTuner completado")
            return self.best_kerastuner_model
            
        except Exception as e:
            logger.error(f"Error en KerasTuner: {e}")
            return None
    
    def run_complete_nas_v2(self):
        """Ejecuta NAS v2.0 completo con todas las mejoras"""
        
        print("🧠 NEURAL ARCHITECTURE SEARCH v2.0 para Bitcoin Trading")
        print("=" * 60)
        
        try:
            # Paso 1: Dataset
            print("📊 Paso 1: Creando dataset...")
            df = self.create_trading_dataset()
            
            # Paso 2: Preparación
            print("⚙️ Paso 2: Preparando secuencias...")
            X, y_direction, y_change, scaler, tscv, feature_cols = self.prepare_sequences_for_nas(df)
            
            self.X_nas = X
            self.y_direction = y_direction
            self.y_change = y_change
            self.n_features = len(feature_cols)
            self.scaler = scaler
            
            # Paso 3: Optuna Multi-objetivo
            print("🚀 Paso 3: Optimización multi-objetivo con Optuna...")
            study = optuna.create_study(
                directions=["maximize"],  # Podemos agregar "minimize" para latencia
                pruner=optuna.pruners.PercentilePruner(percentile=25.0),
                sampler=optuna.samplers.TPESampler(seed=42)
            )
            
            study.optimize(
                self.optuna_objective_multimetric,
                n_trials=self.config['nas']['optuna_trials'],
                timeout=3600  # 1 hora máximo
            )
            
            self.best_optuna_params = study.best_params
            
            # Paso 4: KerasTuner refinamiento
            print("🔧 Paso 4: Refinamiento con KerasTuner...")
            tuner = kt.RandomSearch(
                self.TradingHyperModel(X.shape[1:], self.config['model']),
                objective='val_accuracy',
                max_trials=self.config['nas']['kerastuner_trials'],
                directory='kerastuner_results',
                project_name='bitcoin_nas_v2'
            )
            
            # División temporal para KerasTuner
            split_idx = int(0.8 * len(X))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y_direction[:split_idx], y_direction[split_idx:]
            
            tuner.search(
                X_train, y_train,
                epochs=self.config['training']['epochs'],
                validation_data=(X_val, y_val),
                verbose=0
            )
            
            self.best_kerastuner_model = tuner.get_best_models(num_models=1)[0]
            
            # Paso 5: Pruning del modelo
            if self.config['pruning']['enabled'] and self.best_kerastuner_model:
                print("✂️ Paso 5: Aplicando pruning...")
                self.best_kerastuner_model = self.apply_model_pruning(
                    self.best_kerastuner_model, X_val, y_val
                )
            
            # Paso 6: Evaluación final
            print("📊 Paso 6: Evaluación final...")
            final_results = self._evaluate_final_model(self.best_kerastuner_model, X, y_direction)
            
            # Paso 7: Guardar resultados
            self._save_nas_results_v2(study, final_results)
            
            print("\n" + "=" * 60)
            print("🎉 NAS v2.0 COMPLETADO EXITOSAMENTE")
            print("=" * 60)
            print(f"🎯 Mejor Score: {study.best_value:.4f}")
            print(f"📊 Accuracy Final: {final_results['accuracy']:.4f}")
            print(f"🚀 Latencia: {final_results['latency_ms']:.2f}ms")
            print(f"💰 Profit Simulado: {final_results.get('profit', 0):.4f}")
            
            return {
                'best_params': self.best_optuna_params,
                'best_model': self.best_kerastuner_model,
                'pruned_model': self.pruned_model,
                'results': final_results,
                'study': study
            }
            
        except Exception as e:
            logger.error(f"❌ Error en NAS v2.0: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """Función principal"""
    print("🧠 NEURAL ARCHITECTURE SEARCH v2.0 para Bitcoin Trading")
    
    # Cargar configuración
    config_path = "nas_config.yaml"
    if not Path(config_path).exists():
        print("⚠️ Creando configuración por defecto...")
        create_default_config(config_path)
    
    # Ejecutar NAS
    optimizer = TradingNASOptimizerV2(config_path)
    results = optimizer.run_complete_nas_v2()
    
    if results:
        print("\n✅ ¡NAS v2.0 completado exitosamente!")
        print("🔧 Próximos pasos:")
        print("   1. python train_model.py --use-nas-v2")
        print("   2. python manage.py --nas-optimize")

def create_default_config(config_path):
    """Crea archivo de configuración por defecto"""
    default_config = {
        'model': {
            'sequence_length': 60,
            'lstm_units': 128,
            'dropout_rate': 0.3,
            'use_attention': True,
            'use_cnn': False
        },
        'training': {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 20
        },
        'nas': {
            'enabled': True,
            'algorithm': 'optuna_multiobjective',
            'optuna_trials': 15,
            'kerastuner_trials': 8,
            'max_latency_ms': 100
        },
        'pruning': {
            'enabled': True,
            'initial_sparsity': 0.5,
            'final_sparsity': 0.8
        },
        'dataset': {
            'n_samples': 2000,
            'validation_splits': 5
        }
    }
    
    with open(config_path, 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False)

if __name__ == "__main__":
    main()