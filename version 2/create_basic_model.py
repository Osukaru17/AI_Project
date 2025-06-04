#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para crear un modelo básico temporal hasta que se entrene el modelo completo
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_mock_model():
    """Crea un modelo mock básico"""
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        # Crear un modelo muy simple
        model = keras.Sequential([
            keras.layers.Dense(32, activation='relu', input_shape=(5,)),
            keras.layers.Dense(16, activation='relu'),
            keras.layers.Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        # Crear algunos datos ficticios para entrenar
        X_dummy = np.random.random((100, 5))
        y_dummy = np.random.random((100, 1)) * 50000 + 45000  # Precios alrededor de 47500
        
        # Entrenar brevemente
        model.fit(X_dummy, y_dummy, epochs=5, verbose=0)
        
        logger.info("[OK] Modelo TensorFlow básico creado")
        return model, True
        
    except ImportError:
        logger.warning("[WARNING] TensorFlow no disponible, creando modelo scikit-learn")
        return create_sklearn_model()

def create_sklearn_model():
    """Crea un modelo usando scikit-learn como fallback"""
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        
        # Crear modelo
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        # Crear datos ficticios
        X_dummy = np.random.random((100, 5))
        y_dummy = np.random.random(100) * 50000 + 45000
        
        # Entrenar
        model.fit(X_dummy, y_dummy)
        
        logger.info("[OK] Modelo RandomForest básico creado")
        return model, False  # False indica que no es TensorFlow
        
    except ImportError:
        logger.error("[ERROR] Ni TensorFlow ni scikit-learn disponibles")
        return None, False

def create_mock_scaler():
    """Crea un scaler mock"""
    try:
        from sklearn.preprocessing import StandardScaler
        
        # Crear scaler con datos ficticios
        scaler = StandardScaler()
        X_dummy = np.random.random((100, 5))
        scaler.fit(X_dummy)
        
        logger.info("[OK] Scaler básico creado")
        return scaler
        
    except ImportError:
        logger.warning("[WARNING] scikit-learn no disponible para scaler")
        return None

def create_basic_model_files():
    """Crea archivos de modelo básicos"""
    print("=" * 60)
    print("CREADOR DE MODELO BÁSICO TEMPORAL")
    print("=" * 60)
    
    # Crear directorios
    models_dir = Path("models_advanced")
    models_dir.mkdir(exist_ok=True)
    
    # Crear modelo
    print("\n[CREATE] Creando modelo básico...")
    model, is_tensorflow = create_mock_model()
    
    if model is None:
        print("[ERROR] No se pudo crear ningún modelo")
        return False
    
    # Guardar modelo
    model_path = models_dir / "btc_price_predictor_multitask_lstm.h5"
    
    try:
        if is_tensorflow:
            model.save(str(model_path))
            print(f"[SAVE] Modelo TensorFlow guardado: {model_path}")
        else:
            # Para scikit-learn, guardar como pickle
            sklearn_path = models_dir / "btc_price_predictor_sklearn.pkl"
            joblib.dump(model, sklearn_path)
            print(f"[SAVE] Modelo scikit-learn guardado: {sklearn_path}")
            
            # Crear un archivo dummy para TensorFlow
            with open(model_path, 'w') as f:
                f.write("# Modelo dummy - usar sklearn model")
            print(f"[SAVE] Archivo dummy creado: {model_path}")
        
    except Exception as e:
        print(f"[ERROR] Error guardando modelo: {e}")
        return False
    
    # Crear scaler
    print("\n[CREATE] Creando scaler básico...")
    scaler = create_mock_scaler()
    
    if scaler:
        scaler_path = models_dir / "feature_scaler.pkl"
        try:
            joblib.dump(scaler, scaler_path)
            print(f"[SAVE] Scaler guardado: {scaler_path}")
        except Exception as e:
            print(f"[ERROR] Error guardando scaler: {e}")
    
    # Crear archivo de configuración del modelo
    model_config = {
        'created_at': datetime.now().isoformat(),
        'model_type': 'tensorflow' if is_tensorflow else 'sklearn',
        'features': ['close', 'volume', 'rsi', 'bollinger_width', 'volatility'],
        'version': '1.0-basic',
        'description': 'Modelo básico temporal para testing'
    }
    
    config_path = models_dir / "model_config.json"
    try:
        import json
        with open(config_path, 'w') as f:
            json.dump(model_config, f, indent=2)
        print(f"[SAVE] Configuración guardada: {config_path}")
    except Exception as e:
        print(f"[WARNING] No se pudo guardar configuración: {e}")
    
    print("\n" + "=" * 60)
    print("MODELO BÁSICO CREADO EXITOSAMENTE")
    print("=" * 60)
    print("[INFO] Este es un modelo temporal para testing")
    print("[INFO] Para mejor rendimiento, entrena el modelo completo con:")
    print("python all_in_one.py train")
    
    return True

if __name__ == "__main__":
    create_basic_model_files()