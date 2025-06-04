#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Factory Pattern para Predictores Adaptativos de Bitcoin
Selecciona el modelo óptimo basado en contexto de mercado
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import yaml
from datetime import datetime
import joblib

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

logger = logging.getLogger('predictor_factory')

class BitcoinPredictorFactory:
    """Factory para crear predictores adaptativos de Bitcoin"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.models = {}
        self.current_model = None
        self.market_context_analyzer = MarketContextAnalyzer()
        self.model_performance_tracker = {}
        
        # Cargar modelos disponibles
        self._load_available_models()
        
        logger.info("🏭 BitcoinPredictorFactory inicializado")
    
    def _load_config(self, config_path: str) -> Dict:
        """Carga configuración"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error cargando config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Configuración por defecto"""
        return {
            'adaptive_models': {
                'enabled': True,
                'market_contexts': {
                    'high_volatility': {'threshold': 0.05},
                    'low_volatility': {'threshold': 0.02},
                    'high_manipulation': {'threshold': 0.1}
                },
                'specialized_models': {
                    'default_model': 'btc_predictor_multitask_lstm.h5',
                    'high_volatility_model': 'btc_predictor_robust.h5',
                    'precision_model': 'btc_predictor_precision.h5',
                    'resistant_model': 'btc_predictor_resistant.h5'
                }
            }
        }
    
    def _load_available_models(self):
        """Carga modelos disponibles"""
        models_dir = Path("models_advanced")
        specialized_models = self.config.get('adaptive_models', {}).get('specialized_models', {})
        
        for model_type, model_file in specialized_models.items():
            model_path = models_dir / model_file
            
            if model_path.exists() and TF_AVAILABLE:
                try:
                    model = tf.keras.models.load_model(str(model_path))
                    self.models[model_type] = {
                        'model': model,
                        'path': str(model_path),
                        'loaded_at': datetime.now(),
                        'performance_history': []
                    }
                    logger.info(f"✅ Modelo cargado: {model_type}")
                except Exception as e:
                    logger.warning(f"⚠️ Error cargando {model_type}: {e}")
            else:
                logger.warning(f"⚠️ Modelo no encontrado: {model_file}")
        
        # Establecer modelo por defecto
        if 'default_model' in self.models:
            self.current_model = 'default_model'
        elif self.models:
            self.current_model = list(self.models.keys())[0]
        else:
            logger.error("❌ No hay modelos disponibles")
            self.current_model = None
    
    def select_optimal_model(self, market_data: pd.DataFrame) -> str:
        """
        Selecciona el modelo óptimo basado en contexto de mercado
        
        Args:
            market_data: DataFrame con datos de mercado recientes
            
        Returns:
            str: Nombre del modelo seleccionado
        """
        if not self.config.get('adaptive_models', {}).get('enabled', False):
            return self.current_model or 'default_model'
        
        try:
            # Analizar contexto de mercado
            context = self.market_context_analyzer.analyze_context(market_data)
            
            # Seleccionar modelo basado en contexto
            selected_model = self._select_model_by_context(context)
            
            # Validar que el modelo esté disponible
            if selected_model not in self.models:
                logger.warning(f"⚠️ Modelo {selected_model} no disponible, usando default")
                selected_model = 'default_model'
            
            # Log cambio de modelo si es necesario
            if selected_model != self.current_model:
                logger.info(f"🔄 Cambiando modelo: {self.current_model} → {selected_model}")
                logger.info(f"   Contexto: {context}")
                self.current_model = selected_model
            
            return selected_model
            
        except Exception as e:
            logger.error(f"Error seleccionando modelo: {e}")
            return self.current_model or 'default_model'
    
    def _select_model_by_context(self, context: Dict) -> str:
        """Selecciona modelo basado en contexto analizado"""
        
        volatility = context.get('volatility', 0.02)
        manipulation_score = context.get('manipulation_score', 0.0)
        trend_strength = context.get('trend_strength', 0.0)
        
        market_contexts = self.config.get('adaptive_models', {}).get('market_contexts', {})
        
        # Priorizar por manipulación (mayor riesgo)
        if manipulation_score > market_contexts.get('high_manipulation', {}).get('threshold', 0.1):
            return 'resistant_model'
        
        # Seleccionar por volatilidad
        elif volatility > market_contexts.get('high_volatility', {}).get('threshold', 0.05):
            return 'high_volatility_model'
        
        elif volatility < market_contexts.get('low_volatility', {}).get('threshold', 0.02):
            return 'precision_model'
        
        # Contexto normal
        else:
            return 'default_model'
    
    def predict_with_optimal_model(self, market_data: pd.DataFrame) -> Tuple[float, float, Dict]:
        """
        Realiza predicción con el modelo óptimo
        
        Returns:
            Tuple[float, float, Dict]: (precio_predicho, confianza, metadata)
        """
        try:
            # Seleccionar modelo óptimo
            selected_model = self.select_optimal_model(market_data)
            
            if selected_model not in self.models:
                raise ValueError(f"Modelo {selected_model} no disponible")
            
            model_info = self.models[selected_model]
            model = model_info['model']
            
            # Preparar datos para predicción
            X = self._prepare_prediction_data(market_data)
            
            if X is None:
                raise ValueError("Error preparando datos")
            
            # Realizar predicción
            start_time = datetime.now()
            prediction = model.predict(X, verbose=0)
            end_time = datetime.now()
            
            # Procesar resultado
            direction_prob = float(prediction[0][0])
            price_change = float(prediction[1][0])
            
            # Calcular precio predicho
            current_price = market_data['close'].iloc[-1]
            predicted_price = current_price * (1 + price_change)
            
            # Calcular confianza
            confidence = self._calculate_confidence(direction_prob, price_change, market_data)
            
            # Metadata de la predicción
            prediction_metadata = {
                'model_used': selected_model,
                'model_path': model_info['path'],
                'prediction_time': end_time.isoformat(),
                'inference_latency_ms': (end_time - start_time).total_seconds() * 1000,
                'market_context': self.market_context_analyzer.get_last_context(),
                'direction_probability': direction_prob,
                'price_change_pct': price_change * 100,
                'current_price': current_price,
                'input_features_count': X.shape[-1] if X is not None else 0
            }
            
            # Registrar performance
            self._track_model_performance(selected_model, prediction_metadata)
            
            logger.debug(f"🔮 Predicción: ${predicted_price:,.2f} (Confianza: {confidence:.2%}) - Modelo: {selected_model}")
            
            return predicted_price, confidence, prediction_metadata
            
        except Exception as e:
            logger.error(f"Error en predicción: {e}")
            return self._fallback_prediction(market_data)
    
    def _prepare_prediction_data(self, market_data: pd.DataFrame) -> Optional[np.ndarray]:
        """Prepara datos para predicción del modelo"""
        try:
            # Características básicas requeridas
            required_features = ['close', 'volume', 'high', 'low', 'open']
            
            # Verificar que tenemos las características mínimas
            missing_features = [f for f in required_features if f not in market_data.columns]
            if missing_features:
                logger.error(f"Características faltantes: {missing_features}")
                return None
            
            # Generar características técnicas básicas
            df = market_data.copy()
            df = self._add_technical_indicators(df)
            
            # Seleccionar características para el modelo
            feature_columns = [
                'close', 'volume', 'high', 'low', 'open',
                'rsi_14', 'ema_20', 'volatility', 'momentum_5'
            ]
            
            available_features = [f for f in feature_columns if f in df.columns]
            
            if len(available_features) < 5:
                logger.error("Insuficientes características disponibles")
                return None
            
            # Tomar secuencia para LSTM (últimos 60 períodos)
            sequence_length = 60
            if len(df) < sequence_length:
                # Repetir datos si no hay suficientes
                repeats = (sequence_length // len(df)) + 1
                df_extended = pd.concat([df] * repeats)
                data_subset = df_extended[available_features].tail(sequence_length)
            else:
                data_subset = df[available_features].tail(sequence_length)
            
            # Normalizar datos (simple min-max scaling)
            normalized_data = self._simple_normalize(data_subset.values)
            
            # Reshape para LSTM: (1, sequence_length, features)
            X = normalized_data.reshape(1, sequence_length, -1)
            
            return X
            
        except Exception as e:
            logger.error(f"Error preparando datos: {e}")
            return None
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Añade indicadores técnicos básicos"""
        try:
            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)
            avg_gain = gain.rolling(14).mean()
            avg_loss = loss.rolling(14).mean()
            rs = avg_gain / (avg_loss + 1e-10)
            df['rsi_14'] = 100 - (100 / (1 + rs))
            
            # EMA
            df['ema_20'] = df['close'].ewm(span=20).mean()
            
            # Volatilidad
            df['volatility'] = df['close'].pct_change().rolling(20).std()
            
            # Momentum
            df['momentum_5'] = df['close'].pct_change(5)
            
            return df.fillna(method='ffill').fillna(0)
            
        except Exception as e:
            logger.error(f"Error calculando indicadores: {e}")
            return df
    
    def _simple_normalize(self, data: np.ndarray) -> np.ndarray:
        """Normalización simple min-max"""
        try:
            data_min = np.min(data, axis=0)
            data_max = np.max(data, axis=0)
            return (data - data_min) / (data_max - data_min + 1e-8)
        except Exception:
            return data
    
    def _calculate_confidence(self, direction_prob: float, price_change: float, market_data: pd.DataFrame) -> float:
        """Calcula confianza de la predicción"""
        try:
            # Confianza basada en probabilidad direccional
            direction_confidence = abs(direction_prob - 0.5) * 2  # 0.5 -> 0, 1.0 -> 1.0
            
            # Confianza basada en magnitud de cambio
            change_confidence = min(abs(price_change) * 50, 1.0)  # Normalizar cambio
            
            # Confianza basada en volatilidad reciente
            recent_volatility = market_data['close'].pct_change().tail(10).std()
            volatility_confidence = 1 / (1 + recent_volatility * 100)
            
            # Combinar confianzas
            combined_confidence = (
                direction_confidence * 0.5 +
                change_confidence * 0.3 +
                volatility_confidence * 0.2
            )
            
            return np.clip(combined_confidence, 0.1, 0.9)
            
        except Exception:
            return 0.5
    
    def _track_model_performance(self, model_name: str, metadata: Dict):
        """Registra performance del modelo"""
        try:
            if model_name not in self.model_performance_tracker:
                self.model_performance_tracker[model_name] = []
            
            performance_entry = {
                'timestamp': datetime.now().isoformat(),
                'latency_ms': metadata.get('inference_latency_ms', 0),
                'confidence': metadata.get('confidence', 0),
                'market_context': metadata.get('market_context', {})
            }
            
            self.model_performance_tracker[model_name].append(performance_entry)
            
            # Mantener solo últimas 100 entradas
            if len(self.model_performance_tracker[model_name]) > 100:
                self.model_performance_tracker[model_name] = \
                    self.model_performance_tracker[model_name][-100:]
                    
        except Exception as e:
            logger.error(f"Error tracking performance: {e}")
    
    def _fallback_prediction(self, market_data: pd.DataFrame) -> Tuple[float, float, Dict]:
        """Predicción de fallback"""
        try:
            current_price = market_data['close'].iloc[-1]
            # Predicción conservadora: pequeño incremento
            predicted_price = current_price * 1.001
            confidence = 0.5
            
            metadata = {
                'model_used': 'fallback',
                'prediction_time': datetime.now().isoformat(),
                'current_price': current_price,
                'note': 'Fallback prediction due to error'
            }
            
            return predicted_price, confidence, metadata
            
        except Exception:
            return 50000.0, 0.5, {'model_used': 'emergency_fallback'}
    
    def get_model_stats(self) -> Dict:
        """Obtiene estadísticas de los modelos"""
        stats = {
            'available_models': list(self.models.keys()),
            'current_model': self.current_model,
            'model_count': len(self.models),
            'performance_tracking': {}
        }
        
        for model_name, entries in self.model_performance_tracker.items():
            if entries:
                latencies = [e['latency_ms'] for e in entries]
                confidences = [e.get('confidence', 0) for e in entries]
                
                stats['performance_tracking'][model_name] = {
                    'predictions_count': len(entries),
                    'avg_latency_ms': np.mean(latencies),
                    'avg_confidence': np.mean(confidences),
                    'last_used': entries[-1]['timestamp']
                }
        
        return stats


class MarketContextAnalyzer:
    """Analizador de contexto de mercado"""
    
    def __init__(self):
        self.last_context = {}
        
    def analyze_context(self, market_data: pd.DataFrame) -> Dict:
        """Analiza contexto actual del mercado"""
        try:
            if market_data.empty or 'close' not in market_data.columns:
                return {'volatility': 0.02, 'manipulation_score': 0.0, 'trend_strength': 0.0}
            
            # Calcular volatilidad
            returns = market_data['close'].pct_change().dropna()
            volatility = returns.std() * np.sqrt(24 * 365) if len(returns) > 1 else 0.02
            
            # Detectar manipulación (simplificado)
            manipulation_score = self._detect_manipulation(market_data)
            
            # Fuerza de tendencia
            if len(market_data) >= 20:
                sma_short = market_data['close'].rolling(5).mean().iloc[-1]
                sma_long = market_data['close'].rolling(20).mean().iloc[-1]
                trend_strength = abs((sma_short - sma_long) / sma_long) if sma_long > 0 else 0
            else:
                trend_strength = 0.0
            
            context = {
                'volatility': float(volatility),
                'manipulation_score': float(manipulation_score),
                'trend_strength': float(trend_strength),
                'timestamp': datetime.now().isoformat()
            }
            
            self.last_context = context
            return context
            
        except Exception as e:
            logger.error(f"Error analizando contexto: {e}")
            return {'volatility': 0.02, 'manipulation_score': 0.0, 'trend_strength': 0.0}
    
    def _detect_manipulation(self, market_data: pd.DataFrame) -> float:
        """Detecta señales de manipulación de mercado (simple)"""
        try:
            if len(market_data) < 10:
                return 0.0
            
            # Detectar spikes de volumen
            if 'volume' in market_data.columns:
                volume_mean = market_data['volume'].rolling(20).mean().iloc[-1]
                current_volume = market_data['volume'].iloc[-1]
                volume_spike = (current_volume / volume_mean) if volume_mean > 0 else 1
                
                return min(1.0, max(0.0, (volume_spike - 2) / 10))
            
            return 0.0
            
        except Exception:
            return 0.0
    
    def get_last_context(self) -> Dict:
        """Obtiene el último contexto analizado"""
        return self.last_context.copy()


# Factory instance global para facilitar uso
predictor_factory = BitcoinPredictorFactory()

def get_predictor_factory() -> BitcoinPredictorFactory:
    """Obtiene instancia global del factory"""
    return predictor_factory

def predict_with_context(market_data: pd.DataFrame) -> Tuple[float, float, Dict]:
    """Función de conveniencia para predicción con contexto"""
    return predictor_factory.predict_with_optimal_model(market_data)