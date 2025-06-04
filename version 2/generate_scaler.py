"""
Script para generar un escalador de características de prueba
y otros archivos necesarios para la ejecución del sistema.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import RobustScaler
import joblib
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import logging
import yaml

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('files_generator')

def generate_feature_scaler():
    """Genera un escalador de características de prueba y lo guarda"""
    logger.info("Generando escalador de características...")
    
    # Crear directorio de datos si no existe
    data_dir = Path("data")
    models_dir = Path("models")
    data_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    
    # Crear datos de ejemplo
    features = ['close', 'volume', 'rsi', 'bollinger_width', 'macd', 'momentum', 'volatility']
    
    # Generar datos aleatorios para el escalador
    sample_data = np.random.rand(1000, len(features))
    df = pd.DataFrame(sample_data, columns=features)
    
    # Crear escalador
    scaler = RobustScaler()
    scaler.fit(df)
    
    # Guardar escalador
    scaler_path = data_dir / "feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)
    logger.info(f"Escalador guardado en {scaler_path}")
    
    return scaler

def generate_simple_model():
    """Genera un modelo LSTM simple y lo guarda"""
    logger.info("Generando modelo LSTM simple...")
    
    # Crear un modelo LSTM simple
    input_shape = (72, 7)  # 72 timesteps, 7 features
    
    inputs = Input(shape=input_shape)
    lstm_out = LSTM(128, return_sequences=False)(inputs)
    lstm_out = Dropout(0.2)(lstm_out)
    
    # Dos salidas: dirección y cambio porcentual
    output_direction = Dense(1, activation='sigmoid', name='direction')(lstm_out)
    output_change = Dense(1, activation='linear', name='change_pct')(lstm_out)
    
    model = Model(inputs=inputs, outputs=[output_direction, output_change])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss={
            'direction': 'binary_crossentropy',
            'change_pct': 'mse'
        }
    )
    
    # Guardar el modelo
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "lstm_attention_model.h5"
    model.save(model_path)
    logger.info(f"Modelo guardado en {model_path}")
    
    # Guardar configuración óptima
    config = {
        "model": {
            "components": [
                {
                    "type": "lstm_attention",
                    "weight": 1.0
                }
            ]
        }
    }
    
    with open(models_dir / "optimal_config.json", 'w') as f:
        import json
        json.dump(config, f, indent=2)
    
    return model

def verify_config():
    """Verifica la configuración y crea un archivo de ejemplo si no existe"""
    config_path = Path("config.yaml")
    
    if not config_path.exists():
        logger.info("Creando archivo config.yaml de ejemplo")
        
        config = {
            'paths': {
                'log_file': 'trading_bot.log',
                'report_dir': './reports',
                'data_dir': './data',
                'models_dir': './models'
            },
            'data': {
                'historical_days': 60,
                'onchain_days': 30,
                'mempool_url': 'https://mempool.space/api',
                'default_infura': 'https://mainnet.infura.io/v3/your-infura-key'
            },
            'features': {
                'rsi_window': 14,
                'bollinger_window': 20,
                'macd_fast': 12,
                'macd_slow': 26,
                'momentum_window': 10
            },
            'model': {
                'dropout_rate': 0.2
            },
            'training': {
                'epochs': 50,
                'batch_size': 32,
                'learning_rate': 0.001,
                'early_stopping_patience': 10,
                'lr_reduce_patience': 5,
                'test_size': 0.1,
                'cv_splits': 5,
                'target_f1': 0.95,
                'loss_weights': {
                    'direction': 0.7,
                    'change_pct': 0.3
                }
            },
            'xgboost': {
                'enabled': True,
                'params': {
                    'objective': 'binary:logistic',
                    'eval_metric': 'logloss',
                    'max_depth': 7,
                    'eta': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'min_child_weight': 3
                }
            },
            'optuna': {
                'trials': 20,
                'epochs': 30
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
            
        logger.info(f"Archivo de configuración creado en {config_path}")

if __name__ == "__main__":
    print("="*60)
    print("GENERADOR DE ARCHIVOS PARA SISTEMA DE TRADING")
    print("="*60)
    
    # Verificar configuración
    verify_config()
    
    # Generar escalador
    scaler = generate_feature_scaler()
    
    # Generar modelo simple
    model = generate_simple_model()
    
    print("\n" + "="*60)
    print("ARCHIVOS GENERADOS CORRECTAMENTE")
    print("="*60)
    print("Feature Scaler: ./data/feature_scaler.pkl")
    print("Modelo LSTM: ./models/lstm_attention_model.h5")
    print("Configuración: ./models/optimal_config.json")
    print("="*60)
