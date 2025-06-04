# Configuración compatible de TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    
    # Limpiar objetos personalizados para evitar conflictos
    if hasattr(tf.keras.utils, 'get_custom_objects'):
        tf.keras.utils.get_custom_objects().clear()
    
    # Configurar métricas estándar sin funciones personalizadas
    print("✅ TensorFlow configurado sin funciones personalizadas")
    
except ImportError:
    print("Warning: TensorFlow no disponible")
except Exception as e:
    print(f"Info: Configuración TensorFlow: {e}")

import os
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional
from tensorflow.keras.models import load_model
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, mean_squared_error, mean_absolute_error, r2_score
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Sistema de evaluación real de modelos"""
    
    def __init__(self, config_manager):
        self.config = config_manager
        self.model = None
        self.scaler = None
        
    def load_model_and_scaler(self, model_path: Optional[str] = None, scaler_path: Optional[str] = None):
        """Carga modelo y escalador"""
        try:
            model_path = model_path or self.config.get_model_path()
            scaler_path = scaler_path or self.config.get_scaler_path()
            
            if Path(model_path).exists():
                self.model = load_model(str(model_path))
            if Path(scaler_path).exists():
                self.scaler = joblib.load(scaler_path)
            
            logger.info(f"Model and scaler loaded successfully")
            return self.model is not None
            
        except Exception as e:
            logger.error(f"Error loading model/scaler: {e}")
            return False
    
    def evaluate_on_historical_data(self, data: pd.DataFrame, target_column: str = 'close') -> Dict:
        """Evaluación real en datos históricos"""
        try:
            if self.model is None:
                raise ValueError("Model not loaded")
                
            # Preparar características
            features = self._prepare_features(data)
            if features is None:
                return {"error": "Failed to prepare features"}
            
            # Hacer predicciones
            predictions = self.model.predict(features)
            
            # Si es predicción multitarea, tomar la primera salida
            if isinstance(predictions, list):
                predictions = predictions[0]
                
            # Calcular métricas
            targets = self._prepare_targets(data, target_column)
            metrics = self._calculate_real_metrics(predictions.flatten(), targets)
            
            # Agregar metadatos
            metrics.update({
                'model_path': str(self.config.get_model_path()),
                'evaluation_timestamp': datetime.now().isoformat(),
                'data_samples': len(targets),
                'feature_count': features.shape[1] if len(features.shape) > 1 else 1
            })
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error in evaluation: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}
    
    def _prepare_features(self, data: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Prepara características para evaluación"""
        try:
            # Usar las mismas características que en entrenamiento
            feature_cols = self.config.model.feature_columns
            
            # Verificar columnas disponibles
            available_cols = [col for col in feature_cols if col in data.columns]
            if not available_cols:
                logger.error("No feature columns available in data")
                return None
                
            features = data[available_cols].copy()
            
            # Aplicar escalado si está disponible
            if self.scaler is not None:
                try:
                    features_scaled = self.scaler.transform(features)
                    features = pd.DataFrame(features_scaled, columns=available_cols, index=features.index)
                except Exception as e:
                    logger.warning(f"Scaling failed: {e}. Using raw features.")
            
            # Crear secuencias si es necesario
            sequence_length = self.config.model.sequence_length
            if sequence_length > 1:
                features = self._create_sequences(features, sequence_length)
                
            return features
            
        except Exception as e:
            logger.error(f"Error preparing features: {e}")
            return None
    
    def _prepare_targets(self, data: pd.DataFrame, target_column: str) -> np.ndarray:
        """Prepara targets para evaluación"""
        sequence_length = self.config.model.sequence_length
        targets = data[target_column].values
        
        if sequence_length > 1:
            # Ajustar targets para secuencias
            targets = targets[sequence_length-1:]
            
        return targets
    
    def _create_sequences(self, data: pd.DataFrame, sequence_length: int) -> np.ndarray:
        """Crea secuencias temporales"""
        sequences = []
        for i in range(sequence_length - 1, len(data)):
            sequences.append(data.iloc[i-sequence_length+1:i+1].values)
        return np.array(sequences)
    
    def _calculate_real_metrics(self, predictions: np.ndarray, actual_values: np.ndarray) -> Dict:
        """Calcula métricas reales de rendimiento"""
        try:
            # Asignar targets = actual_values para compatibilidad
            targets = actual_values
            
            # Métricas de regresión
            mse = mean_squared_error(targets, predictions)
            mae = mean_absolute_error(targets, predictions)
            r2 = r2_score(targets, predictions)
            
            # Convertir a clasificación binaria para F1-score
            # (subida/bajada de precio)
            target_changes = np.diff(targets) > 0
            pred_changes = np.diff(predictions) > 0
            
            if len(target_changes) > 0 and len(pred_changes) > 0:
                f1 = f1_score(target_changes, pred_changes, zero_division=0)
                precision = precision_score(target_changes, pred_changes, zero_division=0)
                recall = recall_score(target_changes, pred_changes, zero_division=0)
                accuracy = accuracy_score(target_changes, pred_changes)
            else:
                f1 = precision = recall = accuracy = 0.0
            
            # Métricas adicionales
            directional_accuracy = np.mean(target_changes == pred_changes) if len(target_changes) > 0 else 0.0
            
            return {
                'f1_score': float(f1),
                'precision': float(precision),
                'recall': float(recall),
                'accuracy': float(accuracy),
                'directional_accuracy': float(directional_accuracy),
                'mse': float(mse),
                'mae': float(mae),
                'r2_score': float(r2),
                'rmse': float(np.sqrt(mse))
            }
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {'error': str(e)}