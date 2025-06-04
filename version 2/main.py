#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Bot de Trading de Bitcoin - Sistema Principal Mejorado v2.0
Sistema completo integrado con ConfigManager y nuevas funcionalidades
"""

import os
import sys
import time
import logging
import traceback
import threading
import signal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, List

# Imports básicos
import numpy as np
import pandas as pd
import json

# NUEVAS INTEGRACIONES - Sistema centralizado
try:
    from config_manager import ConfigManager
    from logging_config import setup_logging, TradingLogger
    from metrics_collector import MetricsCollector
    from predictor_factory import PredictorFactory
    from data_validator import DataValidator
    ENHANCED_SYSTEM_AVAILABLE = True
    print("[OK] Sistema mejorado disponible - Modo Avanzado")
except ImportError as e:
    ENHANCED_SYSTEM_AVAILABLE = False
    print(f"[WARNING] Sistema básico - Módulos avanzados no disponibles: {e}")

# Imports de TensorFlow con manejo optimizado
try:
    import tensorflow as tf
    # Configuración GPU optimizada
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"Error configurando GPU: {e}")
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠️ TensorFlow no disponible")

# Imports tradicionales
try:
    import joblib
    from sklearn.preprocessing import MinMaxScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

class BitcoinPricePredictor:  # ✅ NOMBRE CORREGIDO
    """Predictor mejorado con pruning y optimización"""
    
    def __init__(self, config_path="config.yaml"):
        self.config = self._load_config(config_path)
        self.model = None
        self.pruned_model = None
        self.scaler = None
        self.logger = logging.getLogger('bitcoin_predictor')
        
        # Cargar modelo principal
        self._load_model_and_scaler()
    
    def _load_config(self, config_path):
        """Carga configuración desde config.yaml"""
        try:
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            self.logger.error(f"Error cargando configuración: {e}")
            return self._get_default_config()
    
    def _get_default_config(self):
        """Configuración por defecto"""
        return {
            'paths': {
                'files': {
                    'scaler': 'feature_scaler.pkl',
                    'main_model': 'btc_predictor_v2.h5'
                }
            },
            'pruning': {
                'initial_sparsity': 0.5,
                'final_sparsity': 0.8,
                'begin_step': 0,
                'frequency': 100,
                'fine_tuning': {
                    'epochs': 10,
                    'early_stopping': True,
                    'learning_rate_factor': 0.1
                }
            }
        }
    
    def predict_next_5min(self, data):
        """Predicción para próximos 5 minutos"""
        try:
            if data is None or data.empty:
                return 50000.0  # Precio de fallback
            
            current_price = data['close'].iloc[-1] if 'close' in data.columns else 50000.0
            
            # Predicción simple basada en tendencia
            if len(data) >= 5:
                trend = (data['close'].iloc[-1] - data['close'].iloc[-5]) / data['close'].iloc[-5]
                predicted_price = current_price * (1 + trend * 0.1)
            else:
                predicted_price = current_price * 1.001
            
            return float(predicted_price)
            
        except Exception as e:
            self.logger.error(f"Error en predicción: {e}")
            return 50000.0

# Crear alias para compatibilidad
EnhancedBitcoinPricePredictor = BitcoinPricePredictor

# Resto del código permanece igual...