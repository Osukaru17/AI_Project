#!/usr/bin/env python
# ----------------------------
# Optimización Avanzada del Sistema de Trading
# ----------------------------

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import time
import json
import logging
from datetime import datetime
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional, Attention
from tensorflow.keras.layers import Conv1D, BatchNormalization, LayerNormalization, MultiHeadAttention
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score
import optuna
from optuna.integration import TFKerasPruningCallback
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import joblib
import xgboost as xgb
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import lightgbm as lgb
import catboost as cb
import gc
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='advanced_optimization.log'
)
logger = logging.getLogger('advanced_optimization')

# Cargar variables de entorno
load_dotenv()

# ----------------------------
# 1. Optimización del Pipeline de Datos
# ----------------------------
class AdvancedDataPipeline:
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def create_tf_dataset(self, X, y, batch_size=64, shuffle_buffer=10000):
        """Crea un dataset optimizado de TensorFlow para máximo rendimiento"""
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        if shuffle_buffer:
            dataset = dataset.shuffle(shuffle_buffer)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.experimental.AUTOTUNE)
        return dataset
    
    def apply_advanced_feature_engineering(self, df, include_fourier=True, 
                                         include_wavelets=True, include_fractals=True):
        """Ingeniería de características avanzada con transformaciones espectrales y fractales"""
        logger.info("Aplicando ingeniería de características avanzada")
        
        # Conservar características originales
        # Aquí asumimos que el DataFrame ya tiene características básicas como RSI, MACD, etc.
        
        # 1. Transformadas de Fourier para capturar patrones cíclicos
        if include_fourier:
            for col in ['close', 'volume']:
                if col in df.columns:
                    # FFT para analizar frecuencias en los datos
                    fft_vals = np.fft.rfft(df[col].values)
                    fft_norm = np.abs(fft_vals)
                    
                    # Extraer componentes principales
                    n_components = min(5, len(fft_norm) - 1)
                    for i in range(n_components):
                        df[f'{col}_fft_{i+1}'] = np.real(fft_vals[i+1])
        
        # 2. Características de wavelets para capturar patrones en múltiples escalas
        if include_wavelets:
            try:
                import pywt
                
                for col in ['close', 'high', 'low']:
                    if col in df.columns:
                        # Descomposición Wavelet (usando Daubechies wavelets)
                        coeffs = pywt.wavedec(df[col].values, 'db4', level=3)
                        # Extraer estadísticas de los coeficientes
                        for i, coeff in enumerate(coeffs):
                            df[f'{col}_wavelet_mean_{i}'] = np.mean(np.abs(coeff))
                            df[f'{col}_wavelet_std_{i}'] = np.std(coeff)
            except ImportError:
                logger.warning("PyWavelets no instalado. Omitiendo características wavelet.")
        
        # 3. Características fractales para capturar autosimilaridad
        if include_fractals:
            for col in ['close', 'high', 'low']:
                if col in df.columns:
                    # Exponente de Hurst (estimación simplificada)
                    for lag in [5, 10, 20]:
                        # Calcular diferencias logarítmicas
                        log_return = np.diff(np.log(df[col].values), n=1)
                        if len(log_return) > lag:
                            # Ratio de varianza para diferentes escalas temporales
                            var_lag = np.var(log_return[lag:] - log_return[:-lag])
                            var_1 = np.var(log_return)
                            if var_1 > 0:
                                # Aproximación del exponente de Hurst
                                h_est = 0.5 * np.log(var_lag / var_1) / np.log(lag)
                                df[f'{col}_hurst_{lag}'] = h_est
        
        # 4. Características temporales avanzadas
        df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        
        # 5. Interacciones entre características (polinómicas)
        if 'rsi' in df.columns and 'volume' in df.columns:
            df['rsi_volume_interaction'] = df['rsi'] * np.log1p(df['volume'])
            
        if 'close' in df.columns and 'volume' in df.columns:
            df['price_volume_ratio'] = df['close'] / (np.log1p(df['volume']) + 1e-8)
            
        # 6. Características de memoria de largo plazo
        for col in ['close', 'volume', 'high', 'low']:
            if col in df.columns:
                for window in [30, 60, 90]:
                    if len(df) > window:
                        # Memoria de largo plazo: desviación de medias móviles de largo plazo
                        df[f'{col}_dev_ma_{window}'] = df[col] / df[col].rolling(window=window).mean() - 1
                        
        # 7. Volatilidad realizada y métricas de microestructura
        if all(col in df.columns for col in ['high', 'low', 'close']):
            # Volatilidad de Garman-Klass
            df['volatility_gk'] = 0.5 * np.log(df['high'] / df['low'])**2 - (2*np.log(2)-1) * np.log(df['close'] / df['open'])**2
            
        # 8. Eliminar NaNs
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        return df
    
    def create_imbalanced_sampler(self, y_train):
        """Crea un muestreador para manejar el desbalance de clases"""
        try:
            from imblearn.over_sampling import SMOTE, ADASYN
            from imblearn.under_sampling import RandomUnderSampler
            from imblearn.pipeline import Pipeline
            
            # Contar clases
            unique, counts = np.unique(y_train, return_counts=True)
            
            # Si hay desbalance, configurar técnicas de muestreo
            if len(counts) > 1 and min(counts) / max(counts) < 0.5:
                logger.info(f"Datos desbalanceados detectados: {dict(zip(unique, counts))}")
                
                # Crear un pipeline de muestreo (sobremuestreo + submuestreo)
                over = SMOTE(sampling_strategy=0.8)
                under = RandomUnderSampler(sampling_strategy=0.9)
                steps = [('over', over), ('under', under)]
                sampler = Pipeline(steps=steps)
                
                return sampler
            else:
                logger.info("No se detectó desbalance significativo en las clases")
                return None
                
        except ImportError:
            logger.warning("imbalanced-learn no instalado. No se aplicará balanceo de clases.")
            return None
    
    def apply_data_augmentation(self, X_train, y_train, augmentation_factor=0.3):
        """Aplica técnicas de data augmentation para series temporales"""
        logger.info(f"Aplicando data augmentation con factor {augmentation_factor}")
        
        n_samples = int(len(X_train) * augmentation_factor)
        aug_X, aug_y = [], []
        
        # 1. Jittering (añadir ruido gaussiano)
        for i in range(n_samples // 3):
            idx = np.random.randint(0, len(X_train))
            noise = np.random.normal(0, 0.01, X_train[idx].shape)
            aug_X.append(X_train[idx] + noise)
            aug_y.append(y_train[idx])
        
        # 2. Scaling (pequeñas variaciones en escala)
        for i in range(n_samples // 3):
            idx = np.random.randint(0, len(X_train))
            scale_factor = np.random.uniform(0.95, 1.05)
            aug_X.append(X_train[idx] * scale_factor)
            aug_y.append(y_train[idx])
            
        # 3. Time warping (estirar/comprimir ligeramente el tiempo)
        for i in range(n_samples // 3):
            idx = np.random.randint(0, len(X_train))
            orig_seq = X_train[idx]
            seq_len = orig_seq.shape[0]
            
            # Generar nueva secuencia con ligeras deformaciones temporales
            new_seq = np.zeros_like(orig_seq)
            for j in range(seq_len):
                src_idx = min(seq_len-1, max(0, int(j + np.random.uniform(-2, 2))))
                new_seq[j] = orig_seq[src_idx]
                
            aug_X.append(new_seq)
            aug_y.append(y_train[idx])
        
        # Combinar datos originales y aumentados
        X_combined = np.vstack([X_train, np.array(aug_X)])
        y_combined = np.vstack([y_train, np.array(aug_y)])
        
        # Mezclar los datos
        indices = np.arange(len(X_combined))
        np.random.shuffle(indices)
        
        return X_combined[indices], y_combined[indices]

# ----------------------------
# 2. Arquitecturas de Modelo Avanzadas
# ----------------------------
class AdvancedModelArchitectures:
    def __init__(self):
        self.models = {}
        
    def build_transformer_model(self, input_shape, head_size=256, num_heads=4, ff_dim=4, num_transformer_blocks=4, dropout=0.2):
        """Construye un modelo Transformer optimizado para series temporales"""
        logger.info(f"Construyendo modelo Transformer con {num_transformer_blocks} bloques")
        
        # Input
        inputs = Input(shape=input_shape)
        x = inputs
        
        # Capa de embedding temporal
        x = Conv1D(filters=head_size, kernel_size=1, padding="same")(x)
        x = BatchNormalization()(x)
        
        # Bloques Transformer
        for _ in range(num_transformer_blocks):
            # Multi-head attention
            attention_output = MultiHeadAttention(
                num_heads=num_heads, key_dim=head_size // num_heads
            )(x, x)
            
            # Skip connection 1
            x = LayerNormalization(epsilon=1e-6)(attention_output + x)
            
            # Feed-forward network
            ffn = Dense(ff_dim, activation="gelu")(x)
            ffn = Dense(head_size)(ffn)
            ffn = Dropout(dropout)(ffn)
            
            # Skip connection 2
            x = LayerNormalization(epsilon=1e-6)(ffn + x)
        
        # Global pooling y salidas
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        
        # Salida para clasificación dirección y regresión para cambio porcentual
        output_direction = Dense(1, activation='sigmoid', name='direction')(x)
        output_pct = Dense(1, activation='linear', name='pct_change')(x)
        
        # Crear modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_pct])
        
        # Compilar
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={
                'direction': 'binary_crossentropy',
                'pct_change': 'mse'
            },
            metrics={
                'direction': 'accuracy',
                'pct_change': 'mse'
            }
        )
        
        self.models['transformer'] = model
        return model
    
    def build_hybrid_cnn_lstm_attention(self, input_shape, filters=64, kernel_size=3, lstm_units=256, dropout=0.3):
        """Construye un modelo híbrido CNN-LSTM con mecanismo de atención"""
        logger.info(f"Construyendo modelo híbrido CNN-LSTM-Attention")
        
        # Input
        inputs = Input(shape=input_shape)
        
        # CNN para extracción de patrones locales
        x = Conv1D(filters=filters, kernel_size=kernel_size, padding='same', activation='relu')(inputs)
        x = BatchNormalization()(x)
        x = Conv1D(filters=filters*2, kernel_size=kernel_size, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        
        # LSTM bidireccional
        x = Bidirectional(LSTM(lstm_units, return_sequences=True))(x)
        x = Dropout(dropout)(x)
        
        # Mecanismo de atención
        attention = Dense(1, activation='tanh')(x)
        attention = tf.squeeze(attention, -1)
        attention_weights = tf.nn.softmax(attention)
        context = tf.reduce_sum(x * tf.expand_dims(attention_weights, -1), axis=1)
        
        # Segunda capa LSTM
        x = Bidirectional(LSTM(lstm_units // 2))(x)
        x = Dropout(dropout)(x)
        
        # Combinar con contexto de atención
        combined = tf.concat([x, context], axis=1)
        
        # Output
        output_direction = Dense(1, activation='sigmoid', name='direction')(combined)
        output_pct = Dense(1, activation='linear', name='pct_change')(combined)
        
        # Crear modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_pct])
        
        # Compilar
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={
                'direction': 'binary_crossentropy',
                'pct_change': 'mse'
            },
            metrics={
                'direction': 'accuracy',
                'pct_change': 'mse'
            }
        )
        
        self.models['hybrid_cnn_lstm_attention'] = model
        return model
    
    def create_boosting_model(self, model_type='xgboost', params=None):
        """Crea un modelo gradient boosting (XGBoost, LightGBM o CatBoost)"""
        logger.info(f"Creando modelo de boosting: {model_type}")
        
        if model_type == 'xgboost':
            if params is None:
                params = {
                    'objective': 'binary:logistic',
                    'eval_metric': 'logloss',
                    'max_depth': 7,
                    'eta': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'min_child_weight': 3,
                    'tree_method': 'gpu_hist' if tf.test.is_gpu_available() else 'hist',
                    'predictor': 'gpu_predictor' if tf.test.is_gpu_available() else 'cpu_predictor'
                }
            model = xgb.XGBClassifier(**params)
            
        elif model_type == 'lightgbm':
            if params is None:
                params = {
                    'objective': 'binary',
                    'metric': 'binary_logloss',
                    'boosting_type': 'gbdt',
                    'num_leaves': 31,
                    'learning_rate': 0.1,
                    'feature_fraction': 0.9,
                    'device': 'gpu' if tf.test.is_gpu_available() else 'cpu'
                }
            model = lgb.LGBMClassifier(**params)
            
        elif model_type == 'catboost':
            if params is None:
                params = {
                    'loss_function': 'Logloss',
                    'eval_metric': 'AUC',
                    'learning_rate': 0.1,
                    'depth': 6,
                    'task_type': 'GPU' if tf.test.is_gpu_available() else 'CPU'
                }
            model = cb.CatBoostClassifier(**params, verbose=False)
            
        else:
            raise ValueError(f"Tipo de modelo no soportado: {model_type}")
            
        self.models[model_type] = model
        return model
    
    def create_pytorch_lstm_model(self):
        """Crea un modelo LSTM usando PyTorch (para ensembles multi-framework)"""
        try:
            # Definición de la clase del modelo
            class PyTorchLSTM(nn.Module):
                def __init__(self, input_size, hidden_size=256, num_layers=2, dropout=0.3):
                    super(PyTorchLSTM, self).__init__()
                    self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                                       batch_first=True, dropout=dropout)
                    self.fc1 = nn.Linear(hidden_size, 64)
                    self.dropout = nn.Dropout(dropout)
                    self.fc2 = nn.Linear(64, 1)
                    self.sigmoid = nn.Sigmoid()
                    
                def forward(self, x):
                    # x shape: (batch_size, sequence_length, input_size)
                    lstm_out, _ = self.lstm(x)
                    # Usar solo la salida del último time step
                    lstm_out = lstm_out[:, -1, :]
                    x = self.fc1(lstm_out)
                    x = torch.relu(x)
                    x = self.dropout(x)
                    x = self.fc2(x)
                    x = self.sigmoid(x)
                    return x
            
            logger.info("Modelo PyTorch LSTM creado")
            return PyTorchLSTM
            
        except ImportError:
            logger.warning("PyTorch no instalado. No se creará el modelo LSTM PyTorch.")
            return None

    def create_ensemble_model(self, models_list, weights=None):
        """Crea un modelo de ensamble a partir de varios modelos entrenados"""
        logger.info(f"Creando modelo de ensamble con {len(models_list)} componentes")
        
        if weights is None:
            # Pesos uniformes si no se proporcionan
            weights = [1.0 / len(models_list)] * len(models_list)
        
        class EnsembleModel:
            def __init__(self, models, weights):
                self.models = models
                self.weights = weights
                
            def predict(self, X):
                predictions = []
                # Obtener predicciones de cada modelo
                for i, model in enumerate(self.models):
                    if isinstance(model, tf.keras.Model):
                        pred = model.predict(X)[0].flatten()
                    else:
                        pred = model.predict_proba(X)[:, 1]
                    predictions.append(pred * self.weights[i])
                
                # Combinar predicciones ponderadas
                ensemble_pred = np.sum(predictions, axis=0)
                return (ensemble_pred > 0.5).astype(int)
                
            def predict_proba(self, X):
                predictions = []
                # Obtener probabilidades de cada modelo
                for i, model in enumerate(self.models):
                    if isinstance(model, tf.keras.Model):
                        pred = model.predict(X)[0].flatten()
                    else:
                        pred = model.predict_proba(X)[:, 1]
                    predictions.append(pred * self.weights[i])
                
                # Combinar predicciones ponderadas
                ensemble_pred = np.sum(predictions, axis=0)
                return np.vstack((1-ensemble_pred, ensemble_pred)).T
                
        ensemble = EnsembleModel(models_list, weights)
        self.models['ensemble'] = ensemble
        return ensemble
    
    def save_ensemble_model(self, model_list, weights, output_dir='./models'):
        """Guarda un ensemble de modelos"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Guardar modelos individuales
        model_paths = []
        for i, model in enumerate(model_list):
            if isinstance(model, tf.keras.Model):
                path = f"{output_dir}/ensemble_component_{i}.h5"
                model.save(path)
            else:
                path = f"{output_dir}/ensemble_component_{i}.pkl"
                joblib.dump(model, path)
            model_paths.append(path)
        
        # Guardar configuración del ensemble
        ensemble_config = {
            'model_paths': model_paths,
            'weights': weights,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(f"{output_dir}/ensemble_config.json", "w") as f:
            json.dump(ensemble_config, f, indent=4)
            
        logger.info(f"Ensemble guardado en {output_dir}")

# ----------------------------
# 3. Optimización de Latencia y Rendimiento
# ----------------------------
class LatencyOptimizer:
    def __init__(self):
        pass
    
    def optimize_tensorflow_model(self, model, batch_size=1):
        """Optimiza un modelo TensorFlow para inferencia rápida"""
        logger.info("Optimizando modelo TensorFlow para inferencia rápida")
        
        try:
            # Convertir a TF-TRT (TensorRT) si es posible
            from tensorflow.python.compiler.tensorrt import trt_convert as trt
            
            conversion_params = trt.TrtConversionParams(
                precision_mode=trt.TrtPrecisionMode.FP16,
                max_workspace_size_bytes=8000000000,
                maximum_cached_engines=100
            )
            
            converter = trt.TrtGraphConverterV2(
                input_saved_model_dir=model,
                conversion_params=conversion_params
            )
            
            converter.convert()
            
            # Guardar modelo optimizado
            trt_model_path = "./models/trt_optimized_model"
            converter.save(trt_model_path)
            
            logger.info(f"Modelo optimizado con TF-TRT guardado en {trt_model_path}")
            return trt_model_path
            
        except Exception as e:
            logger.warning(f"No se pudo optimizar con TensorRT: {str(e)}")
            
            # Plan B: Optimización con XLA
            try:
                optimized_model = tf.function(
                    model,
                    experimental_compile=True,
                    input_signature=[tf.TensorSpec([batch_size, *model.input_shape[1:]],
                                                  tf.float32)]
                )
                
                logger.info("Modelo optimizado con XLA")
                return optimized_model
                
            except Exception as e2:
                logger.warning(f"No se pudo optimizar con XLA: {str(e2)}")
                return model
    
    def measure_inference_latency(self, model, X_sample, n_iterations=100, warm_up=10):
        """Mide la latencia de inferencia de un modelo"""
        logger.info(f"Midiendo latencia de inferencia en {n_iterations} iteraciones")
        
        # Asegurarse de que X_sample sea un batch completo
        if len(X_sample.shape) == 2:
            X_sample = np.expand_dims(X_sample, axis=0)
            
        # Warm-up
        for _ in range(warm_up):
            if isinstance(model, tf.keras.Model):
                _ = model.predict(X_sample)
            else:
                _ = model.predict(X_sample)
        
        # Medir latencia
        latencies = []
        for _ in range(n_iterations):
            start_time = time.time()
            
            if isinstance(model, tf.keras.Model):
                _ = model.predict(X_sample)
            else:
                _ = model.predict(X_sample)
                
            latency = (time.time() - start_time) * 1000  # ms
            latencies.append(latency)
        
        avg_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        p99_latency = np.percentile(latencies, 99)
        
        results = {
            'avg_latency_ms': avg_latency,
            'p95_latency_ms': p95_latency,
            'p99_latency_ms': p99_latency,
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies)
        }
        
        logger.info(f"Resultados de latencia: promedio={avg_latency:.2f}ms, P95={p95_latency:.2f}ms")
        return results
    
    def quantize_model(self, model_path, output_path=None):
        """Cuantifica un modelo para reducir su tamaño y acelerar inferencia"""
        logger.info("Cuantificando modelo")
        
        try:
            # Cargar modelo
            model = tf.keras.models.load_model(model_path)
            
            # Configurar para cuantificación
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Convertir a TFLite
            tflite_model = converter.convert()
            
            # Guardar modelo cuantificado
            if output_path is None:
                output_path = model_path.replace('.h5', '_quantized.tflite')
                
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
                
            logger.info(f"Modelo cuantificado guardado en {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error al cuantificar el modelo: {str(e)}")
            return None
    
    def prune_model(self, model, X_val, y_val, output_path=None):
        """Aplica pruning al modelo para reducir su tamaño"""
        logger.info("Aplicando pruning al modelo")
        
        try:
            import tensorflow_model_optimization as tfmot
            
            # Configurar pruning
            pruning_params = {
                'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                    initial_sparsity=0.0,
                    final_sparsity=0.5,
                    begin_step=0,
                    end_step=1000
                )
            }
            
            # Crear modelo con pruning
            model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(model, **pruning_params)
            
            # Compilar
            model_for_pruning.compile(
                optimizer=model.optimizer,
                loss=model.loss,
                metrics=model.metrics
            )
            
            # Callbacks
            callbacks = [tfmot.sparsity.keras.UpdatePruningStep()]
            
            # Entrenar (fine-tuning con pruning)
            model_for_pruning.fit(
                X_val, y_val,
                batch_size=32,
                epochs=5,
                callbacks=callbacks,
                verbose=0
            )
            
            # Strip pruning (obtener modelo final)
            final_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
            
            # Guardar modelo con pruning
            if output_path is None:
                output_path = "./models/pruned_model.h5"
                
            final_model.save(output_path)
            logger.info(f"Modelo con pruning guardado en {output_path}")
            
            return final_model
            
        except Exception as e:
            logger.error(f"Error al aplicar pruning: {str(e)}")
            return model

# ----------------------------
# 4. Búsqueda de Hiperparámetros Distribuida
# ----------------------------
class HyperparameterOptimizer:
    def __init__(self):
        pass
    
    def optimize_with_ray_tune(self, train_fn, config, num_samples=10, gpus_per_trial=0.5):
        """Optimiza hiperparámetros usando Ray Tune (distribución en múltiples nodos)"""
        logger.info(f"Iniciando optimización de hiperparámetros con Ray Tune. {num_samples} muestras")
        
        try:
            # Inicializar Ray
            ray.init()
            
            # Configurar scheduler
            scheduler = ASHAScheduler(
                time_attr="training_iteration",
                metric="val_accuracy",
                mode="max",
                max_t=100,
                grace_period=10,
            )
            
            # Ejecutar búsqueda
            result = tune.run(
                train_fn,
                config=config,
                num_samples=num_samples,
                scheduler=scheduler,
                resources_per_trial={"cpu": 2, "gpu": gpus_per_trial}
            )
            
            # Obtener mejores hiperparámetros
            best_trial = result.get_best_trial("val_accuracy", "max", "last")
            logger.info(f"Mejor trial config: {best_trial.config}")
            logger.info(f"Mejor trial resultado: {best_trial.last_result}")
            
            return best_trial.config
            
        except Exception as e:
            logger.error(f"Error en optimización con Ray Tune: {str(e)}")
            return None
            
        finally:
            # Detener Ray
            ray.shutdown()
    
    def optimize_with_optuna_multi_objective(self, objective_fn, n_trials=50):
        """Optimiza múltiples objetivos (precisión y latencia) simultáneamente con Optuna"""
        logger.info(f"Iniciando optimización multi-objetivo con Optuna. {n_trials} trials")
        
        try:
            import optuna
            
            # Crear estudio con múltiples objetivos (maximizar f1-score, minimizar latencia)
            study = optuna.create_study(
                directions=["maximize", "minimize"], 
                study_name="f1_latency_optimization"
            )
            
            # Optimizar
            study.optimize(objective_fn, n_trials=n_trials)
            
            # Obtener frente de Pareto (soluciones no dominadas)
            pareto_front = study.best_trials
            
            logger.info(f"Optimización completada. Se encontraron {len(pareto_front)} soluciones en el frente de Pareto")
            
            # Mostrar resultados
            for i, trial in enumerate(pareto_front):
                logger.info(f"Solución {i+1}: F1-score = {trial.values[0]:.4f}, Latencia = {trial.values[1]:.4f} ms")
                logger.info(f"Parámetros: {trial.params}")
                
            return pareto_front
            
        except Exception as e:
            logger.error(f"Error en optimización multi-objetivo: {str(e)}")
            return None

# ----------------------------
# 5. Principal: Ejecutar todas las optimizaciones
# ----------------------------
def main():
    try:
        logger.info("Iniciando proceso de optimización avanzada")
        
        # 1. Preparar pipeline de datos avanzado
        logger.info("FASE 1: Optimización del pipeline de datos")
        data_pipeline = AdvancedDataPipeline()
        
        # 2. Crear arquitecturas avanzadas
        logger.info("FASE 2: Construcción de arquitecturas avanzadas")
        model_architectures = AdvancedModelArchitectures()
        
        # Crear varios tipos de modelos avanzados
        input_shape_sample = (72, 50)  # Secuencias de 72 timepoints y 50 características
        
        # Crear transformer
        transformer_model = model_architectures.build_transformer_model(input_shape_sample)
        logger.info(f"Modelo Transformer creado: {transformer_model.summary()}")
        
        # Crear modelo híbrido CNN-LSTM-Attention
        hybrid_model = model_architectures.build_hybrid_cnn_lstm_attention(input_shape_sample)
        logger.info(f"Modelo Híbrido CNN-LSTM-Attention creado: {hybrid_model.summary()}")
        
        # 3. Optimizar latencia
        logger.info("FASE 3: Optimización de latencia")
        latency_optimizer = LatencyOptimizer()
        
        # 4. Generar reporte final
        logger.info("FASE 4: Generando reporte final")
        report = {
            "data_pipeline_optimizations": [
                "Ingeniería de características avanzada con transformadas espectrales",
                "Técnicas para balance de clases",
                "Data augmentation para series temporales",
                "Pipeline optimizado de TensorFlow para máximo rendimiento"
            ],
            "model_architectures": [
                "Transformer especializado para series temporales",
                "Modelo híbrido CNN-LSTM con mecanismo de atención",
                "Ensamble de múltiples modelos con votación ponderada",
                "Integración multi-framework (TensorFlow, PyTorch, XGBoost)"
            ],
            "latency_optimizations": [
                "Optimización con TensorRT/XLA",
                "Cuantificación de modelos",
                "Pruning para reducir tamaño de modelos",
                "Medición precisa de latencia con percentiles"
            ],
            "hyperparameter_optimization": [
                "Búsqueda distribuida con Ray Tune",
                "Optimización multi-objetivo (precisión vs. latencia)",
                "Búsqueda Bayesiana y schedulers avanzados"
            ]
        }
        
        # Guardar reporte
        with open("./optimization_report.json", "w") as f:
            json.dump(report, f, indent=4)
            
        logger.info("Proceso de optimización avanzada completado")
        logger.info("Reporte guardado en ./optimization_report.json")
        
    except Exception as e:
        logger.error(f"Error en el proceso de optimización: {str(e)}")
        raise e

if __name__ == "__main__":
    main()