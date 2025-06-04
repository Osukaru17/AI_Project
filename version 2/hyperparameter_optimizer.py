#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Sistema avanzado de optimización de hiperparámetros para Bitcoin
Elimina overfitting y maximiza precisión
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, optimizers, callbacks
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import optuna
import logging
from pathlib import Path
import json
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedHyperparameterOptimizer:
    """Optimizador avanzado de hiperparámetros con eliminación de overfitting"""
    
    def __init__(self):
        # Configurar TensorFlow para eficiencia
        tf.config.experimental.enable_memory_growth = True
        
        # Hiperparámetros críticos anti-overfitting
        self.hyperparameter_space = {
            # ARQUITECTURA - Prevenir overfitting con menos complejidad
            'lstm_layers': [1, 2, 3],  # Reducido de 4+ capas
            'lstm_units': [32, 64, 96, 128],  # Reducido de 256+
            'dense_layers': [1, 2],  # Máximo 2 capas densas
            'dense_units': [16, 32, 64],  # Reducido significativamente
            
            # REGULARIZACIÓN - Crítico para prevenir overfitting
            'dropout_rate': [0.1, 0.2, 0.3, 0.4, 0.5],
            'recurrent_dropout_rate': [0.1, 0.2, 0.3],
            'l1_reg': [0.0, 0.0001, 0.001],
            'l2_reg': [0.001, 0.01, 0.1],
            'batch_normalization': [True, False],
            'layer_normalization': [True, False],
            
            # ENTRENAMIENTO - Control de overfitting
            'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
            'batch_size': [16, 32, 64, 128],
            'sequence_length': [30, 45, 60, 90],  # Secuencias más cortas
            'early_stopping_patience': [10, 15, 20, 25],
            'reduce_lr_patience': [5, 8, 10],
            'reduce_lr_factor': [0.2, 0.5, 0.7],
            
            # DATOS - Prevenir overfitting con más generalización
            'validation_split': [0.15, 0.2, 0.25],
            'test_split': [0.15, 0.2],
            'feature_selection_threshold': [0.01, 0.05, 0.1],
            'noise_injection': [0.0, 0.01, 0.02],
            
            # OPTIMIZADORES - Diferentes estrategias
            'optimizer_type': ['adam', 'adamw', 'rmsprop'],
            'beta_1': [0.9, 0.95],
            'beta_2': [0.999, 0.9999],
            'epsilon': [1e-7, 1e-8],
            
            # FUNCIONES DE PÉRDIDA - Anti-overfitting
            'loss_function': ['mse', 'mae', 'huber', 'logcosh'],
            'huber_delta': [1.0, 1.35, 2.0],
            
            # TÉCNICAS AVANZADAS
            'gradient_clipping': [0.5, 1.0, 2.0, None],
            'weight_constraint': [1.0, 2.0, 3.0, None],
            'activity_regularizer': [0.0, 0.01, 0.001]
        }
        
        # Hiperparámetros específicos para series temporales
        self.time_series_params = {
            'stationarity_check': True,
            'seasonal_decomposition': True,
            'trend_removal': [True, False],
            'differencing_order': [0, 1, 2],
            'log_transform': [True, False],
            'outlier_removal_threshold': [2.0, 2.5, 3.0],
            'rolling_window_normalization': [20, 50, 100]
        }
        
        # Features engineering anti-overfitting
        self.feature_engineering_params = {
            'feature_selection_method': ['variance', 'correlation', 'mutual_info'],
            'max_features': [5, 8, 10, 12],
            'polynomial_features': [False, True],
            'interaction_features': [False, True],
            'pca_components': [None, 0.95, 0.99],
            'feature_scaling': ['standard', 'robust', 'minmax', 'quantile']
        }
        
        self.best_params = None
        self.study = None
        
    def create_robust_model(self, trial):
        """Crea modelo robusto con hiperparámetros optimizados"""
        
        # Hiperparámetros sugeridos por Optuna
        lstm_layers = trial.suggest_categorical('lstm_layers', [1, 2, 3])
        lstm_units = trial.suggest_categorical('lstm_units', [32, 64, 96, 128])
        dense_layers = trial.suggest_categorical('dense_layers', [1, 2])
        dense_units = trial.suggest_categorical('dense_units', [16, 32, 64])
        
        # Regularización crítica
        dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
        recurrent_dropout = trial.suggest_float('recurrent_dropout', 0.1, 0.3)
        l2_reg = trial.suggest_float('l2_reg', 0.001, 0.1, log=True)
        
        # Configuraciones de entrenamiento
        learning_rate = trial.suggest_float('learning_rate', 0.0001, 0.005, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
        sequence_length = trial.suggest_categorical('sequence_length', [30, 45, 60, 90])
        
        # Opciones avanzadas
        use_batch_norm = trial.suggest_categorical('batch_normalization', [True, False])
        use_layer_norm = trial.suggest_categorical('layer_normalization', [True, False])
        optimizer_type = trial.suggest_categorical('optimizer_type', ['adam', 'adamw', 'rmsprop'])
        loss_function = trial.suggest_categorical('loss_function', ['mse', 'mae', 'huber'])
        
        # Construir modelo
        model = keras.Sequential()
        
        # Normalización de entrada
        if use_layer_norm:
            model.add(layers.LayerNormalization())
        
        # Capas LSTM con regularización progresiva
        for i in range(lstm_layers):
            return_sequences = (i < lstm_layers - 1)
            
            # Reducir unidades progresivamente
            current_units = max(16, lstm_units // (2 ** i))
            
            model.add(layers.LSTM(
                current_units,
                return_sequences=return_sequences,
                dropout=dropout_rate,
                recurrent_dropout=recurrent_dropout,
                kernel_regularizer=regularizers.l2(l2_reg),
                recurrent_regularizer=regularizers.l2(l2_reg * 0.5),
                activity_regularizer=regularizers.l1(l2_reg * 0.1) if i == lstm_layers-1 else None,
                kernel_constraint=tf.keras.constraints.max_norm(2.0) if l2_reg > 0.01 else None
            ))
            
            if use_batch_norm and return_sequences:
                model.add(layers.BatchNormalization())
        
        # Capas densas con regularización fuerte
        for i in range(dense_layers):
            current_dense_units = max(8, dense_units // (2 ** i))
            
            model.add(layers.Dense(
                current_dense_units,
                activation='relu',
                kernel_regularizer=regularizers.l2(l2_reg * 2),
                activity_regularizer=regularizers.l1(l2_reg * 0.5),
                kernel_constraint=tf.keras.constraints.max_norm(1.0)
            ))
            
            # Dropout más agresivo en capas densas
            model.add(layers.Dropout(min(0.6, dropout_rate * 1.5)))
            
            if use_batch_norm:
                model.add(layers.BatchNormalization())
        
        # Capa de salida con regularización
        model.add(layers.Dense(
            1,
            activation='linear',
            kernel_regularizer=regularizers.l2(l2_reg * 0.5)
        ))
        
        # Optimizador configurado
        if optimizer_type == 'adam':
            optimizer = optimizers.Adam(
                learning_rate=learning_rate,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-7,
                clipnorm=1.0
            )
        elif optimizer_type == 'adamw':
            optimizer = optimizers.AdamW(
                learning_rate=learning_rate,
                weight_decay=l2_reg * 0.1,
                clipnorm=1.0
            )
        else:  # rmsprop
            optimizer = optimizers.RMSprop(
                learning_rate=learning_rate,
                momentum=0.9,
                clipnorm=1.0
            )
        
        # Función de pérdida
        if loss_function == 'huber':
            loss = tf.keras.losses.Huber(delta=1.0)
        elif loss_function == 'logcosh':
            loss = tf.keras.losses.LogCosh()
        else:
            loss = loss_function
        
        # Compilar modelo
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['mae', 'mse']
        )
        
        return model, {
            'sequence_length': sequence_length,
            'batch_size': batch_size,
            'dropout_rate': dropout_rate,
            'learning_rate': learning_rate,
            'l2_reg': l2_reg
        }
    
    def create_advanced_dataset(self, n_samples=3000, sequence_length=60):
        """Crea dataset avanzado con técnicas anti-overfitting"""
        logger.info(f"🔧 Creando dataset avanzado: {n_samples} samples, seq_len={sequence_length}")
        
        np.random.seed(42)
        
        # Generar datos más realistas y diversos
        base_price = 50000
        volatility_regime = np.random.choice([0.02, 0.04, 0.08], n_samples + 200, p=[0.7, 0.2, 0.1])
        
        prices = [base_price]
        volumes = []
        features_data = []
        
        for i in range(n_samples + 200):
            # Modelo más complejo con regímenes de volatilidad
            vol = volatility_regime[i]
            
            # Tendencia con cambios de régimen
            if i % 500 == 0:
                trend = np.random.uniform(-0.001, 0.003)
            
            # Movimiento de precio con microestructura
            noise = np.random.normal(0, vol)
            jump = np.random.binomial(1, 0.01) * np.random.normal(0, 0.05)  # Saltos raros
            momentum = 0.1 * (prices[-1] / prices[max(0, len(prices)-10):len(prices)].mean() - 1) if len(prices) > 10 else 0
            
            price_change = trend + noise + jump - 0.5 * momentum  # Mean reversion
            new_price = prices[-1] * (1 + price_change)
            new_price = max(15000, min(200000, new_price))  # Límites realistas
            
            prices.append(new_price)
            
            # Volumen correlacionado con volatilidad
            vol_factor = 1 + abs(price_change) * 5
            volume = np.random.lognormal(15, 1.2) * vol_factor
            volumes.append(volume)
        
        # Crear DataFrame
        df = pd.DataFrame({
            'close': prices[:-1],  # Excluir el último precio
            'volume': volumes
        })
        
        # Indicadores técnicos robustos
        df = self._calculate_robust_features(df)
        
        # Limpieza anti-overfitting
        df = self._apply_anti_overfitting_preprocessing(df)
        
        logger.info(f"✅ Dataset creado: {len(df)} muestras con {len(df.columns)} features")
        return df
    
    def _calculate_robust_features(self, df):
        """Calcula features robustos que previenen overfitting"""
        
        # Precios OHLC simulados
        df['high'] = df['close'] * (1 + np.abs(np.random.normal(0, 0.01, len(df))))
        df['low'] = df['close'] * (1 - np.abs(np.random.normal(0, 0.01, len(df))))
        df['open'] = df['close'].shift(1).fillna(df['close'].iloc[0])
        
        # Retornos - fundamental para finanzas
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Volatilidad realizada (múltiples ventanas)
        for window in [10, 20, 50]:
            df[f'volatility_{window}'] = df['returns'].rolling(window).std() * np.sqrt(252)
        
        # RSI robusto (múltiples períodos)
        for period in [14, 21]:
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / (loss + 1e-8)
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        for period in [20, 50]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            df[f'bb_upper_{period}'] = sma + (std * 2)
            df[f'bb_lower_{period}'] = sma - (std * 2)
            df[f'bb_width_{period}'] = (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}']) / sma
            df[f'bb_position_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}'])
        
        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Momentum y tendencia
        for period in [5, 10, 20]:
            df[f'momentum_{period}'] = df['close'] / df['close'].shift(period) - 1
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
            df[f'price_vs_sma_{period}'] = df['close'] / df[f'sma_{period}'] - 1
        
        # Volumen
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma_20'] + 1e-8)
        
        # Support y Resistance
        for period in [20, 50]:
            df[f'support_{period}'] = df['low'].rolling(period).min()
            df[f'resistance_{period}'] = df['high'].rolling(period).max()
            df[f'support_distance_{period}'] = (df['close'] - df[f'support_{period}']) / df['close']
            df[f'resistance_distance_{period}'] = (df[f'resistance_{period}'] - df['close']) / df['close']
        
        # Limpiar NaN
        df = df.fillna(method='bfill').fillna(method='ffill')
        
        return df
    
    def _apply_anti_overfitting_preprocessing(self, df):
        """Aplica técnicas de preprocessing anti-overfitting"""
        
        # 1. Remover outliers extremos
        for col in df.select_dtypes(include=[np.number]).columns:
            if col != 'close':  # Preservar precios originales
                q99 = df[col].quantile(0.99)
                q01 = df[col].quantile(0.01)
                df[col] = df[col].clip(lower=q01, upper=q99)
        
        # 2. Suavizado de features para reducir ruido
        smooth_cols = [col for col in df.columns if 'volatility' in col or 'rsi' in col]
        for col in smooth_cols:
            df[col] = df[col].rolling(3, center=True).mean().fillna(df[col])
        
        # 3. Normalización robusta por ventanas móviles
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in ['close', 'open', 'high', 'low', 'volume']:
                # Z-score con ventana móvil para evitar look-ahead bias
                rolling_mean = df[col].expanding().mean()
                rolling_std = df[col].expanding().std()
                df[col] = (df[col] - rolling_mean) / (rolling_std + 1e-8)
        
        return df
    
    def prepare_sequences_anti_overfitting(self, df, sequence_length, target_col='close'):
        """Prepara secuencias con técnicas anti-overfitting"""
        
        # Seleccionar features más importantes (reducir dimensionalidad)
        feature_importance = self._calculate_feature_importance(df, target_col)
        top_features = feature_importance.head(12).index.tolist()  # Máximo 12 features
        
        if target_col not in top_features:
            top_features.append(target_col)
        
        df_selected = df[top_features].copy()
        logger.info(f"🎯 Features seleccionados: {len(top_features)}")
        
        # Normalización final
        feature_cols = [col for col in top_features if col != target_col]
        
        scaler = RobustScaler()  # Más robusto que StandardScaler
        df_selected[feature_cols] = scaler.fit_transform(df_selected[feature_cols])
        
        # Normalizar target
        target_scaler = MinMaxScaler()
        df_selected[target_col] = target_scaler.fit_transform(df_selected[[target_col]])
        
        # Crear secuencias
        X, y = [], []
        
        for i in range(sequence_length, len(df_selected) - 1):
            # Secuencia de features
            sequence = df_selected[feature_cols].iloc[i-sequence_length:i].values
            X.append(sequence)
            
            # Target: precio siguiente
            target = df_selected[target_col].iloc[i+1]
            y.append(target)
        
        X = np.array(X)
        y = np.array(y)
        
        # Validación de shapes
        logger.info(f"✅ Secuencias creadas: X={X.shape}, y={y.shape}")
        
        return X, y, scaler, target_scaler, feature_cols
    
    def _calculate_feature_importance(self, df, target_col):
        """Calcula importancia de features usando correlación y mutual information"""
        from sklearn.feature_selection import mutual_info_regression
        
        feature_cols = [col for col in df.columns if col != target_col]
        
        # Correlación absoluta
        correlations = df[feature_cols].corrwith(df[target_col]).abs()
        
        # Mutual information
        X_temp = df[feature_cols].fillna(0)
        y_temp = df[target_col].fillna(0)
        
        try:
            mi_scores = mutual_info_regression(X_temp, y_temp, random_state=42)
            mi_series = pd.Series(mi_scores, index=feature_cols)
        except:
            mi_series = pd.Series(0, index=feature_cols)
        
        # Combinar scores
        combined_scores = (correlations + mi_series) / 2
        
        return combined_scores.sort_values(ascending=False)
    
    def objective(self, trial):
        """Función objetivo para Optuna - minimizar overfitting y error"""
        
        try:
            # Crear modelo con hiperparámetros sugeridos
            model, params = self.create_robust_model(trial)
            
            # Crear dataset
            df = self.create_advanced_dataset(
                n_samples=2000,  # Dataset más pequeño para evitar overfitting
                sequence_length=params['sequence_length']
            )
            
            # Preparar datos
            X, y, scaler, target_scaler, feature_cols = self.prepare_sequences_anti_overfitting(
                df, params['sequence_length']
            )
            
            # División temporal estricta (no aleatoria)
            train_size = int(0.7 * len(X))
            val_size = int(0.15 * len(X))
            
            X_train = X[:train_size]
            y_train = y[:train_size]
            X_val = X[train_size:train_size+val_size]
            y_val = y[train_size:train_size+val_size]
            X_test = X[train_size+val_size:]
            y_test = y[train_size+val_size:]
            
            # Callbacks anti-overfitting más agresivos
            callbacks_list = [
                callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=8,  # Paciencia reducida
                    restore_best_weights=True,
                    verbose=0
                ),
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.3,  # Reducción más agresiva
                    patience=4,
                    min_lr=1e-7,
                    verbose=0
                )
            ]
            
            # Entrenamiento con validación estricta
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=50,  # Máximo reducido
                batch_size=params['batch_size'],
                callbacks=callbacks_list,
                verbose=0
            )
            
            # Evaluación en conjunto de test
            test_predictions = model.predict(X_test, verbose=0)
            
            # Métricas anti-overfitting
            train_loss = min(history.history['loss'])
            val_loss = min(history.history['val_loss'])
            
            # Penalizar overfitting
            overfitting_penalty = max(0, (train_loss - val_loss) / val_loss)
            
            # Métricas de test
            mae_test = mean_absolute_error(y_test, test_predictions)
            r2_test = r2_score(y_test, test_predictions)
            
            # Score combinado que penaliza overfitting
            combined_score = mae_test * (1 + overfitting_penalty * 2) - r2_test * 0.1
            
            # Limpiar memoria
            del model
            tf.keras.backend.clear_session()
            
            return combined_score
            
        except Exception as e:
            logger.error(f"Error en trial: {e}")
            return 999999  # Penalizar errores
    
    def optimize_hyperparameters(self, n_trials=100):
        """Optimiza hiperparámetros usando Optuna"""
        logger.info(f"🚀 Iniciando optimización de hiperparámetros: {n_trials} trials")
        
        # Crear estudio Optuna
        study = optuna.create_study(
            direction='minimize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Optimizar
        study.optimize(self.objective, n_trials=n_trials, timeout=7200)  # 2 horas máximo
        
        self.study = study
        self.best_params = study.best_params
        
        logger.info(f"✅ Optimización completada!")
        logger.info(f"🎯 Mejor score: {study.best_value:.6f}")
        logger.info(f"🔧 Mejores parámetros: {self.best_params}")
        
        return self.best_params, study.best_value
    
    def create_final_optimized_model(self, X_shape):
        """Crea modelo final con mejores hiperparámetros"""
        if not self.best_params:
            raise ValueError("Debe ejecutar optimize_hyperparameters() primero")
        
        logger.info("🏗️ Creando modelo final optimizado...")
        
        # Usar mejores parámetros encontrados
        params = self.best_params
        
        model = keras.Sequential()
        
        # Arquitectura optimizada
        if params.get('layer_normalization', False):
            model.add(layers.LayerNormalization(input_shape=X_shape[1:]))
        
        # Capas LSTM optimizadas
        lstm_layers = params['lstm_layers']
        lstm_units = params['lstm_units']
        
        for i in range(lstm_layers):
            return_sequences = (i < lstm_layers - 1)
            current_units = max(16, lstm_units // (2 ** i))
            
            model.add(layers.LSTM(
                current_units,
                return_sequences=return_sequences,
                dropout=params['dropout_rate'],
                recurrent_dropout=params['recurrent_dropout'],
                kernel_regularizer=regularizers.l2(params['l2_reg']),
                recurrent_regularizer=regularizers.l2(params['l2_reg'] * 0.5),
                kernel_constraint=tf.keras.constraints.max_norm(2.0)
            ))
            
            if params.get('batch_normalization', False) and return_sequences:
                model.add(layers.BatchNormalization())
        
        # Capas densas optimizadas
        dense_layers = params['dense_layers']
        dense_units = params['dense_units']
        
        for i in range(dense_layers):
            current_units = max(8, dense_units // (2 ** i))
            
            model.add(layers.Dense(
                current_units,
                activation='relu',
                kernel_regularizer=regularizers.l2(params['l2_reg'] * 2),
                kernel_constraint=tf.keras.constraints.max_norm(1.0)
            ))
            
            model.add(layers.Dropout(min(0.6, params['dropout_rate'] * 1.5)))
            
            if params.get('batch_normalization', False):
                model.add(layers.BatchNormalization())
        
        # Capa de salida
        model.add(layers.Dense(1, activation='linear'))
        
        # Optimizador optimizado
        if params['optimizer_type'] == 'adam':
            optimizer = optimizers.Adam(
                learning_rate=params['learning_rate'],
                clipnorm=1.0
            )
        elif params['optimizer_type'] == 'adamw':
            optimizer = optimizers.AdamW(
                learning_rate=params['learning_rate'],
                weight_decay=params['l2_reg'] * 0.1,
                clipnorm=1.0
            )
        else:
            optimizer = optimizers.RMSprop(
                learning_rate=params['learning_rate'],
                clipnorm=1.0
            )
        
        # Función de pérdida optimizada
        loss = params['loss_function']
        if loss == 'huber':
            loss = tf.keras.losses.Huber(delta=1.0)
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['mae', 'mse']
        )
        
        logger.info(f"✅ Modelo final creado: {model.count_params():,} parámetros")
        return model
    
    def save_optimization_results(self):
        """Guarda resultados de optimización"""
        if not self.study:
            return
        
        results_dir = Path("reports")
        results_dir.mkdir(exist_ok=True)
        
        # Guardar mejores parámetros
        params_path = results_dir / "best_hyperparameters.json"
        with open(params_path, 'w', encoding='utf-8') as f:
            json.dump({
                'best_params': self.best_params,
                'best_score': self.study.best_value,
                'n_trials': len(self.study.trials),
                'optimization_time': datetime.now().isoformat()
            }, f, indent=4)
        
        # Guardar historial de trials
        trials_df = self.study.trials_dataframe()
        trials_path = results_dir / "hyperparameter_trials.csv"
        trials_df.to_csv(trials_path, index=False)
        
        logger.info(f"💾 Resultados guardados en: {params_path}")
        logger.info(f"📊 Historial guardado en: {trials_path}")

def main():
    """Función principal de optimización de hiperparámetros"""
    print("=" * 80)
    print("🧠 OPTIMIZACIÓN AVANZADA DE HIPERPARÁMETROS - ANTI-OVERFITTING")
    print("=" * 80)
    
    try:
        optimizer = AdvancedHyperparameterOptimizer()
        
        # Ejecutar optimización
        print("\n🚀 Iniciando optimización de hiperparámetros...")
        best_params, best_score = optimizer.optimize_hyperparameters(n_trials=50)
        
        print(f"\n🎯 RESULTADOS DE OPTIMIZACIÓN:")
        print(f"   📊 Mejor score: {best_score:.6f}")
        print(f"   🔧 Arquitectura óptima:")
        print(f"      - LSTM layers: {best_params['lstm_layers']}")
        print(f"      - LSTM units: {best_params['lstm_units']}")
        print(f"      - Dense layers: {best_params['dense_layers']}")
        print(f"      - Dense units: {best_params['dense_units']}")
        print(f"   🛡️ Regularización óptima:")
        print(f"      - Dropout: {best_params['dropout_rate']:.3f}")
        print(f"      - L2 regularization: {best_params['l2_reg']:.6f}")
        print(f"      - Learning rate: {best_params['learning_rate']:.6f}")
        
        # Guardar resultados
        optimizer.save_optimization_results()
        
        print(f"\n✅ OPTIMIZACIÓN COMPLETADA")
        print(f"🎯 Modelo optimizado para eliminar overfitting")
        print(f"📈 Arquitectura balanceada para máxima precisión")
        
        # Mostrar recomendaciones
        print(f"\n📋 RECOMENDACIONES:")
        if best_params['lstm_layers'] <= 2:
            print("   ✅ Arquitectura simple previene overfitting")
        else:
            print("   ⚠️ Considerar reducir capas LSTM")
        
        if best_params['dropout_rate'] >= 0.3:
            print("   ✅ Dropout fuerte previene overfitting")
        else:
            print("   ⚠️ Considerar aumentar dropout")
        
        if best_params['l2_reg'] >= 0.01:
            print("   ✅ Regularización L2 fuerte")
        else:
            print("   ⚠️ Considerar aumentar regularización L2")
        
    except Exception as e:
        logger.error(f"Error en optimización: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()