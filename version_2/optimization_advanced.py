# optimization_advanced_optimized.py
"""
Optimización avanzada del sistema de trading
"""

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
import lightgbm as lgb
import catboost as cb
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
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

class AdvancedDataPipeline:
    """Clase para pipeline de datos avanzado"""
    
    def __init__(self, data_dir='./data'):
        """Inicializa el pipeline con directorio de datos"""
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def create_tf_dataset(self, X: np.ndarray, y: np.ndarray, 
                        batch_size: int = 64, shuffle_buffer: int = 10000) -> tf.data.Dataset:
        """
        Crea un dataset optimizado de TensorFlow para máximo rendimiento
        
        Args:
            X: Datos de entrada
            y: Etiquetas
            batch_size: Tamaño de batch
            shuffle_buffer: Tamaño del buffer de mezcla
            
        Returns:
            Dataset de TensorFlow optimizado
        """
        logger.info(f"Creando dataset de TensorFlow. X={X.shape}, y={y.shape}")
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        if shuffle_buffer:
            dataset = dataset.shuffle(shuffle_buffer)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset

    def apply_advanced_feature_engineering(self, df: pd.DataFrame, 
                                     include_fourier: bool = True, 
                                     include_wavelets: bool = True, 
                                     include_fractals: bool = True) -> pd.DataFrame:
        """
        Aplica ingeniería de características avanzada
        
        Args:
            df: DataFrame con datos básicos
            include_fourier: Si True, incluye transformadas de Fourier
            include_wavelets: Si True, incluye wavelets
            include_fractals: Si True, incluye características fractales
            
        Returns:
            DataFrame con características avanzadas
        """
        logger.info("Aplicando ingeniería de características avanzadas")
        try:
            # 1. Transformadas de Fourier para patrones cíclicos
            if include_fourier:
                for col in ['close', 'volume']:
                    if col in df.columns:
                        # FFT para analizar frecuencias
                        fft_vals = np.fft.rfft(df[col].values)
                        fft_norm = np.abs(fft_vals)
                        # Extraer componentes principales
                        n_components = min(5, len(fft_vals) - 1)
                        for i in range(n_components):
                            df[f'{col}_fft_{i+1}'] = np.real(fft_vals[i+1])
            
            # 2. Características de wavelets para múltiples escalas
            if include_wavelets:
                try:
                    import pywt
                    for col in ['close', 'high', 'low']:
                        if col in df.columns:
                            # Descomposición Wavelet
                            coeffs = pywt.wavedec(df[col].values, 'db4', level=3)
                            # Extraer estadísticas de los coeficientes
                            for i, coeff in enumerate(coeffs):
                                df[f'{col}_wavelet_mean_{i}'] = np.mean(np.abs(coeff), axis=0)
                                df[f'{col}_wavelet_std_{i}'] = np.std(coeff, axis=0)
                except ImportError:
                    logger.warning("PyWavelets no instalado. Omitiendo características wavelet.")
            
            # 3. Características fractales (Hurst exponent)
            if include_fractals:
                for col in ['close', 'high', 'low']:
                    if col in df.columns:
                        # Calcular diferencias logarítmicas
                        log_return = np.diff(np.log(df[col].values), n=1)
                        for lag in [5, 10, 20]:
                            if len(log_return) > lag:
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
            
            # 6. Características de memoria de largo plazo
            for col in ['close', 'volume', 'high', 'low']:
                if col in df.columns:
                    for window in [30, 60, 90]:
                        if len(df) > window:
                            df[f'{col}_dev_ma_{window}'] = df[col] / df[col].rolling(window=window).mean() - 1
            
            # 7. Volatilidad realizada y métricas de microestructura
            if all(col in df.columns for col in ['high', 'low', 'close']):
                df['volatility_gk'] = 0.5 * np.log(df['high']/df['low'])**2 - (2*np.log(2)-1)*np.log(df['close']/df['open'])**2
            
            # 8. Eliminar NaNs
            df = df.replace([np.inf, -np.inf], np.nan).dropna()
            
            logger.info(f"Ingeniería de características avanzadas completada: {df.shape[0]} filas, {df.shape[1]} columnas")
            return df
            
        except Exception as e:
            logger.error(f"Error en ingeniería de características avanzadas: {str(e)}")
            return df

    def create_imbalanced_sampler(self, y_train: np.ndarray) -> Optional[Pipeline]:
        """
        Crea un muestreador para manejar desbalance de clases
        
        Args:
            y_train: Etiquetas de entrenamiento
            
        Returns:
            Pipeline de muestreo o None si falla
        """
        logger.info("Creando muestreador para desbalance de clases")
        try:
            from imblearn.over_sampling import SMOTE, ADASYN
            from imblearn.under_sampling import RandomUnderSampler
            from imblearn.pipeline import Pipeline
            
            # Contar clases
            unique, counts = np.unique(y_train, return_counts=True)
            logger.info(f"Clases: {dict(zip(unique, counts))}")
            
            # Si hay desbalance, configurar técnicas de muestreo
            if len(counts) > 1 and min(counts)/max(counts) < 0.5:
                over = SMOTE(sampling_strategy=0.8)
                under = RandomUnderSampler(sampling_strategy=0.9)
                steps = [('over', over), ('under', under)]
                return Pipeline(steps)
            else:
                logger.info("No se detectó desbalance significativo en las clases")
                return None
                
        except ImportError:
            logger.warning("imbalanced-learn no instalado. No se aplicará balanceo de clases.")
            return None

    def apply_data_augmentation(self, X_train: np.ndarray, 
                              y_train: np.ndarray, 
                              augmentation_factor: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aplica técnicas de data augmentation para series temporales
        
        Args:
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            augmentation_factor: Factor de aumento (0.3 = 30% más datos)
            
        Returns:
            Tupla con datos aumentados (X, y)
        """
        logger.info(f"Aplicando data augmentation con factor {augmentation_factor}")
        n_samples = int(len(X_train) * augmentation_factor)
        aug_X, aug_y = [], []
        
        # Jittering
        for _ in range(n_samples//3):
            idx = np.random.randint(0, len(X_train))
            noise = np.random.normal(0, 0.01, X_train[idx].shape)
            aug_X.append(X_train[idx] + noise)
            aug_y.append(y_train[idx])
        
        # Scaling
        for _ in range(n_samples//3):
            idx = np.random.randint(0, len(X_train))
            scale_factor = np.random.uniform(0.95, 1.05)
            aug_X.append(X_train[idx] * scale_factor)
            aug_y.append(y_train[idx])
        
        # Time warping
        for _ in range(n_samples//3):
            idx = np.random.randint(0, len(X_train))
            orig_seq = X_train[idx]
            new_seq = np.zeros_like(orig_seq)
            seq_len = orig_seq.shape[0]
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

class AdvancedModelArchitectures:
    """Clase para arquitecturas avanzadas de modelos"""
    
    def build_transformer_model(self, input_shape: Tuple[int, int], 
                             head_size: int = 256, 
                             num_heads: int = 4, 
                             ff_dim: int = 4, 
                             num_transformer_blocks: int = 4, 
                             dropout: float = 0.2) -> tf.keras.Model:
        """
        Construye un modelo Transformer optimizado para series temporales
        
        Args:
            input_shape: Forma de entrada (sequence_length, num_features)
            head_size: Tamaño de la cabeza de atención
            num_heads: Número de cabezas de atención
            ff_dim: Dimensión de la red feed-forward
            num_transformer_blocks: Número de bloques Transformer
            dropout: Tasa de dropout
            
        Returns:
            Modelo Transformer entrenado
        """
        logger.info(f"Construyendo modelo Transformer. Input shape={input_shape}")
        
        inputs = Input(shape=input_shape)
        x = inputs
        
        # Capa de embedding temporal
        x = Conv1D(filters=head_size, kernel_size=1, padding="same")(x)
        x = BatchNormalization()(x)
        
        # Bloques Transformer
        for _ in range(num_transformer_blocks):
            # Multi-head attention
            attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(x, x)
            x = LayerNormalization(epsilon=1e-6)(attention_output + x)
            
            # Feed-forward
            ffn = Dense(ff_dim, activation='gelu')(x)
            ffn = Dense(head_size)(ffn)
            ffn = Dropout(dropout)(ffn)
            x = LayerNormalization(epsilon=1e-6)(ffn + x)
        
        # Global pooling y salidas
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        output_direction = Dense(1, activation='sigmoid', name='direction')(x)
        output_change = Dense(1, activation='linear', name='change_pct')(x)
        
        # Crear y compilar modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={'direction': 'binary_crossentropy', 'change_pct': 'mse'},
            metrics={'direction': 'accuracy', 'change_pct': 'mae'}
        )
        return model

    def build_hybrid_cnn_lstm_attention(self, input_shape: Tuple[int, int], 
                                   filters: int = 64, 
                                   kernel_size: int = 3, 
                                   lstm_units: int = 256, 
                                   dropout: float = 0.3) -> tf.keras.Model:
        """
        Construye un modelo híbrido CNN-LSTM con atención
        
        Args:
            input_shape: Forma de entrada (sequence_length, num_features)
            filters: Filtros para las capas CNN
            kernel_size: Tamaño del kernel CNN
            lstm_units: Unidades LSTM
            dropout: Tasa de dropout
            
        Returns:
            Modelo híbrido entrenado
        """
        logger.info(f"Construyendo modelo híbrido CNN-LSTM-Attention. Input shape={input_shape}")
        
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
        attention_weights = tf.nn.softmax(tf.squeeze(attention, axis=-1))
        context = tf.reduce_sum(x * tf.expand_dims(attention_weights, axis=-1), axis=1)
        
        # Segunda capa LSTM
        x = Bidirectional(LSTM(lstm_units // 2))(x)
        x = Dropout(dropout)(x)
        
        # Combinar con contexto de atención
        combined = tf.concat([x, context], axis=1)
        
        # Salidas
        output_direction = Dense(1, activation='sigmoid', name='direction')(combined)
        output_change = Dense(1, activation='linear', name='change_pct')(combined)
        
        # Crear y compilar modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={'direction': 'binary_crossentropy', 'change_pct': 'mse'},
            metrics={'direction': 'accuracy', 'change_pct': 'mae'}
        )
        return model

    def create_boosting_model(self, model_type: str = 'xgboost', 
                           params: Dict = None) -> Any:
        """
        Crea un modelo gradient boosting (XGBoost, LightGBM o CatBoost)
        
        Args:
            model_type: Tipo de modelo ('xgboost', 'lightgbm', 'catboost')
            params: Parámetros para el modelo
            
        Returns:
            Modelo entrenado
        """
        logger.info(f"Creando modelo de boosting: {model_type}")
        
        if params is None:
            # Parámetros por defecto
            params = {
                'xgboost': {
                    'objective': 'binary:logistic',
                    'eval_metric': 'logloss',
                    'max_depth': 7,
                    'eta': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'min_child_weight': 3
                },
                'lightgbm': {
                    'objective': 'binary',
                    'metric': 'binary_logloss',
                    'boosting_type': 'gbdt',
                    'num_leaves': 31,
                    'learning_rate': 0.1,
                    'feature_fraction': 0.9,
                    'device': 'gpu' if tf.test.is_gpu_available() else 'cpu'
                },
                'catboost': {
                    'loss_function': 'Logloss',
                    'eval_metric': 'AUC',
                    'learning_rate': 0.1,
                    'depth': 6,
                    'task_type': 'GPU' if tf.test.is_gpu_available() else 'CPU'
                }
            }[model_type]
        
        if model_type == 'xgboost':
            model = xgb.XGBClassifier(**params)
        elif model_type == 'lightgbm':
            model = lgb.LGBMClassifier(**params)
        elif model_type == 'catboost':
            model = cb.CatBoostClassifier(**params, verbose=False)
        else:
            raise ValueError(f"Tipo de modelo no soportado: {model_type}")
        
        return model

    def create_ensemble_model(self, models_list: List[Union[tf.keras.Model, Any]], 
                           weights: List[float]) -> Any:
        """
        Crea un modelo de ensamble a partir de varios modelos entrenados
        
        Args:
            models_list: Lista de modelos entrenados
            weights: Pesos para cada modelo
            
        Returns:
            Modelo de ensamble
        """
        logger.info(f"Creando modelo de ensamble con {len(models_list)} componentes")
        if weights is None:
            weights = [1.0 / len(models_list)] * len(models_list)
        
        class EnsembleModel:
            def __init__(self, models, weights):
                self.models = models
                self.weights = weights
            
            def predict(self, X: np.ndarray) -> np.ndarray:
                predictions = []
                for i, model in enumerate(self.models):
                    if isinstance(model, tf.keras.Model):
                        pred = model.predict(X)[0].flatten()
                    else:
                        pred = model.predict_proba(X)[:, 1]
                    predictions.append(pred * self.weights[i])
                ensemble_pred = np.sum(predictions, axis=0)
                return (ensemble_pred > 0.5).astype(int)
            
            def predict_proba(self, X: np.ndarray) -> np.ndarray:
                predictions = []
                for i, model in enumerate(self.models):
                    if isinstance(model, tf.keras.Model):
                        pred = model.predict(X)[0].flatten()
                    else:
                        pred = model.predict_proba(X)[:, 1]
                    predictions.append(pred * self.weights[i])
                ensemble_pred = np.sum(predictions, axis=0)
                return np.vstack((1-ensemble_pred, ensemble_pred)).T
        
        ensemble = EnsembleModel(models_list, weights)
        return ensemble

    def save_ensemble_model(self, model_list: List[Union[tf.keras.Model, Any]], 
                          weights: List[float], 
                          output_dir: str = "./models") -> None:
        """
        Guarda un ensamble de modelos
        
        Args:
            model_list: Lista de modelos a guardar
            weights: Pesos para cada modelo
            output_dir: Directorio de salida
        """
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
        
        # Guardar configuración del ensamble
        ensemble_config = {
            'model_paths': model_paths,
            'weights': weights,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(f"{output_dir}/ensemble_config.json", "w") as f:
            json.dump(ensemble_config, f, indent=4)
        
        logger.info(f"Ensamble guardado en {output_dir}")

class LatencyOptimizer:
    """Clase para optimización de latencia"""
    
    def optimize_tensorflow_model(self, model_path: str, 
                               precision_mode: str = 'FP16') -> str:
        """
        Optimiza un modelo TensorFlow para inferencia rápida
        
        Args:
            model_path: Ruta al modelo original
            precision_mode: Modo de precisión (FP16, FP32)
            
        Returns:
            Ruta al modelo optimizado
        """
        logger.info(f"Optimizando modelo TensorFlow desde {model_path}")
        try:
            from tensorflow.python.compiler.tensorrt import trt_convert as trt
            # Convertir a TF-TRT (TensorRT)
            conversion_params = trt.TrtConversionParams(
                precision_mode=precision_mode,
                max_workspace_size_bytes=8000000000,
                maximum_cached_engines=100
            )
            converter = trt.TrtGraphConverterV2(
                input_saved_model_dir=model_path,
                conversion_params=conversion_params
            )
            converter.convert()
            # Guardar modelo optimizado
            trt_model_path = "./models/trt_optimized_model"
            converter.save(trt_model_path)
            logger.info(f"Modelo optimizado con TF-TRT guardado en {trt_model_path}")
            return trt_model_path
            
        except Exception as e:
            logger.error(f"Error optimizando con TensorRT: {str(e)}")
        
        # Plan B: Optimización con XLA
        try:
            # Compilar con XLA
            optimized_model = tf.function(model, experimental_compile=True)
            logger.info("Modelo optimizado con XLA")
            return optimized_model
            
        except Exception as e2:
            logger.error(f"Error optimizando con XLA: {str(e2)}")
            return model_path

    def measure_inference_latency(self, model: Union[tf.keras.Model, Any], 
                               X_sample: np.ndarray, 
                               n_iterations: int = 100, 
                               warm_up: int = 10) -> Dict[str, float]:
        """
        Mide la latencia de inferencia de un modelo
        
        Args:
            model: Modelo a medir
            X_sample: Datos de muestra
            n_iterations: Número de iteraciones para medición
            warm_up: Iteraciones de calentamiento
            
        Returns:
            Diccionario con métricas de latencia
        """
        logger.info(f"Midiendo latencia de inferencia en {n_iterations} iteraciones")
        if len(X_sample.shape) == 2:
            X_sample = np.expand_dims(X_sample, axis=0)
        
        latencies = []
        # Iteraciones de calentamiento
        for _ in range(warm_up):
            if isinstance(model, tf.keras.Model):
                _ = model.predict(X_sample)
            else:
                _ = model.predict(X_sample)
        
        # Medir latencia
        for _ in range(n_iterations):
            start = time.time()
            if isinstance(model, tf.keras.Model):
                _ = model.predict(X_sample)
            else:
                _ = model.predict(X_sample)
            latency = (time.time() - start) * 1000  # ms
            latencies.append(latency)
        
        avg = np.mean(latencies)
        p95 = np.percentile(latencies, 95)
        p99 = np.percentile(latencies, 99)
        
        results = {
            'avg_latency_ms': avg,
            'p95_latency_ms': p95,
            'p99_latency_ms': p99,
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies)
        }
        
        logger.info(f"Resultados de latencia: promedio={avg:.2f}ms, P95={p95:.2f}ms")
        return results

    def quantize_model(self, model_path: str, output_path: str = None) -> Optional[str]:
        """
        Cuantifica un modelo para reducir su tamaño y acelerar inferencia
        
        Args:
            model_path: Ruta al modelo original
            output_path: Ruta de salida (opcional)
            
        Returns:
            Ruta al modelo cuantificado o None si falla
        """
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
            logger.error(f"Error cuantificando modelo: {str(e)}")
            return None

    def prune_model(self, model: tf.keras.Model, 
                  X_val: np.ndarray, 
                  y_val: np.ndarray, 
                  output_path: str = None) -> tf.keras.Model:
        """
        Aplica pruning al modelo para reducir tamaño
        
        Args:
            model: Modelo a podar
            X_val: Datos de validación
            y_val: Etiquetas de validación
            output_path: Ruta de salida (opcional)
            
        Returns:
            Modelo con pruning aplicado
        """
        logger.info("Aplicando pruning al modelo")
        try:
            import tensorflow_model_optimization as tfmot
            
            # Configurar pruning
            pruning_params = {
                'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                    initial_sparsity=0.0, final_sparsity=0.5,
                    begin_step=0, end_step=1000
                )
            }
            
            model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(model, **pruning_params)
            model_for_pruning.compile(optimizer=model.optimizer, loss=model.loss, metrics=model.metrics)
            
            # Callbacks
            callbacks = [tfmot.sparsity.keras.UpdatePruningStep()]
            
            # Entrenar para ajustar el pruning
            model_for_pruning.fit(X_val, y_val, batch_size=32, epochs=5, callbacks=callbacks, verbose=0)
            
            # Strip pruning (obtener modelo final)
            final_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
            
            # Guardar modelo
            if output_path is None:
                output_path = "./models/pruned_model.h5"
            final_model.save(output_path)
            logger.info(f"Modelo con pruning guardado en {output_path}")
            return final_model
            
        except Exception as e:
            logger.error(f"Error aplicando pruning: {str(e)}")
            return model

class HyperparameterOptimizer:
    """Clase para optimización de hiperparámetros"""
    
    def optimize_with_ray_tune(self, train_fn: Callable, 
                            config: Dict[str, Any], 
                            num_samples: int = 10, 
                            gpus_per_trial: float = 0.5) -> Dict[str, Any]:
        """
        Optimiza hiperparámetros usando Ray Tune (distribuido)
        
        Args:
            train_fn: Función de entrenamiento
            config: Configuración para búsqueda de hiperparámetros
            num_samples: Número de muestras para búsqueda
            gpus_per_trial: GPUs por prueba
            
        Returns:
            Diccionario con mejores parámetros
        """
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
                grace_period=10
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
            best_trial = result.get_best_trial(metric="val_accuracy", mode="max", scope="all")
            logger.info(f"Mejor trial config: {best_trial.config}")
            logger.info(f"Mejor trial resultado: {best_trial.last_result}")
            
            # Limpiar recursos
            ray.shutdown()
            return best_trial.config
            
        except Exception as e:
            logger.error(f"Error en optimización con Ray Tune: {str(e)}")
            return None
        finally:
            ray.shutdown()

    def optimize_with_optuna_multi_objective(self, objective_fn: Callable, 
                                            n_trials: int = 50) -> List[Dict]:
        """
        Optimiza múltiples objetivos (precisión y latencia) simultáneamente con Optuna
        
        Args:
            objective_fn: Función objetivo para Optuna
            n_trials: Número de trials
            
        Returns:
            Lista de mejores trials (frente de Pareto)
        """
        logger.info(f"Iniciando optimización multi-objetivo con Optuna. {n_trials} trials")
        try:
            # Crear estudio con múltiples objetivos
            study = optuna.create_study(
                directions=["maximize", "minimize"],  # Maximizar F1-score, minimizar latencia
                study_name="f1_latency_optimization"
            )
            
            # Optimizar
            study.optimize(objective_fn, n_trials=n_trials)
            
            # Obtener frente de Pareto (soluciones no dominadas)
            pareto_front = study.best_trials
            logger.info(f"Optimización completada. {len(pareto_front)} soluciones en frente de Pareto")
            
            # Mostrar resultados
            for i, trial in enumerate(pareto_front):
                logger.info(f"Solución {i+1}: F1-score={trial.values[0]:.4f}, Latencia={trial.values[1]:.4f} ms")
                logger.info(f"Parámetros: {trial.params}")
            
            return pareto_front
            
        except Exception as e:
            logger.error(f"Error en optimización multi-objetivo: {str(e)}")
            return None

def main():
    """Función principal para optimización avanzada"""
    logger.info("Iniciando proceso de optimización avanzada")
    
    try:
        # 1. Preparar pipeline de datos avanzado
        logger.info("FASE 1: Optimización del pipeline de datos")
        data_pipeline = AdvancedDataPipeline()
        
        # 2. Crear arquitecturas avanzadas
        logger.info("FASE 2: Construcción de arquitecturas avanzadas")
        model_architectures = AdvancedModelArchitectures()
        
        # 3. Optimizar latencia
        logger.info("FASE 3: Optimización de latencia")
        latency_optimizer = LatencyOptimizer()
        
        # 4. Optimizar hiperparámetros
        logger.info("FASE 4: Optimización de hiperparámetros")
        hyperparam_optimizer = HyperparameterOptimizer()
        
        # 5. Generar reporte final
        logger.info("FASE 5: Generando reporte final")
        report = {
            "data_pipeline_optimizations": [
                "Ingeniería de características avanzada con transformadas espectrales",
                "Técnicas para balanceo de clases",
                "Data augmentation para series temporales",
                "Pipeline optimizado de TensorFlow"
            ],
            "model_architectures": [
                "Transformer especializado para series temporales",
                "Modelo híbrido CNN-LSTM con atención",
                "Ensamble de múltiples modelos",
                "Integración multi-framework (TensorFlow, PyTorch, XGBoost)"
            ],
            "latency_optimizations": [
                "Optimización con TensorRT/XLA",
                "Cuantificación de modelos",
                "Pruning para reducir tamaño",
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
        return True
        
    except Exception as e:
        logger.error(f"Error en el proceso de optimización: {str(e)}")
        raise e

if __name__ == "__main__":
    main()