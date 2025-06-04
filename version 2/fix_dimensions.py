#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para corregir dimensiones del modelo
"""

import logging
from pathlib import Path
import shutil
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fix_model_dimensions():
    """Corrige las dimensiones del modelo para que coincidan con train_model.py"""
    try:
        import tensorflow as tf
        from tensorflow import keras
        import numpy as np
        import joblib
        
        logger.info("🔧 Corrigiendo dimensiones del modelo...")
        
        models_dir = Path("models_advanced")
        models_dir.mkdir(exist_ok=True)
        
        # Hacer backup de modelos existentes
        backup_dir = models_dir / "backup"
        backup_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        for model_file in ["btc_price_predictor_multitask_lstm.h5", "btc_price_predictor_multitask_lstm.keras"]:
            model_path = models_dir / model_file
            if model_path.exists():
                backup_path = backup_dir / f"{model_file.split('.')[0]}_backup_{timestamp}.{model_file.split('.')[1]}"
                shutil.copy2(model_path, backup_path)
                logger.info(f"📦 Backup creado: {backup_path}")
        
        # Crear nuevo modelo con dimensiones correctas
        logger.info("🛠️ Creando modelo con dimensiones (72, 5)...")
        
        model = keras.Sequential([
            keras.layers.LSTM(128, return_sequences=True, input_shape=(72, 5)),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(64, return_sequences=True),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(32, return_sequences=False),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(50),
            keras.layers.Dense(25),
            keras.layers.Dense(1)
        ])
        
        # Compilar con métricas estándar
        model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=['mean_absolute_error']
        )
        
        # Generar datos de entrenamiento con dimensiones correctas
        logger.info("📊 Generando datos de entrenamiento (72, 5)...")
        
        n_samples = 2000
        sequence_length = 72
        n_features = 5
        
        X_train = []
        y_train = []
        
        # Generar serie de precios realista
        np.random.seed(42)
        base_price = 50000
        price_series = [base_price]
        
        for i in range(n_samples + sequence_length):
            change = np.random.normal(0, 0.015)  # 1.5% volatilidad
            new_price = price_series[-1] * (1 + change)
            price_series.append(max(new_price, 1000))
        
        # Crear secuencias de entrenamiento
        for i in range(n_samples):
            start_idx = i
            end_idx = i + sequence_length
            
            sequence = np.zeros((sequence_length, n_features))
            prices_window = price_series[start_idx:end_idx]
            
            for j in range(sequence_length):
                # 5 features específicas que usa train_model.py
                sequence[j, 0] = prices_window[j] / 100000                    # close normalizado
                sequence[j, 1] = np.random.lognormal(12, 1.5) / 1000000      # volume normalizado
                sequence[j, 2] = np.random.uniform(20, 80) / 100             # rsi normalizado
                sequence[j, 3] = np.random.uniform(0.01, 0.1)                # bollinger_width
                sequence[j, 4] = np.random.uniform(0.005, 0.03)              # volatility
            
            X_train.append(sequence)
            
            # Target: próximo precio normalizado
            target_price = price_series[end_idx] / 100000
            y_train.append(target_price)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train).reshape(-1, 1)
        
        logger.info(f"✅ Datos generados: X={X_train.shape}, y={y_train.shape}")
        
        # Entrenar modelo
        logger.info("🧠 Entrenando modelo con dimensiones correctas...")
        
        history = model.fit(
            X_train, y_train,
            epochs=15,
            batch_size=64,
            validation_split=0.2,
            verbose=1
        )
        
        # Guardar modelo en ambos formatos
        model_path_h5 = models_dir / "btc_price_predictor_multitask_lstm.h5"
        model_path_keras = models_dir / "btc_price_predictor_multitask_lstm.keras"
        
        model.save(str(model_path_keras))
        logger.info(f"✅ Modelo guardado: {model_path_keras}")
        
        try:
            model.save(str(model_path_h5))
            logger.info(f"✅ Modelo guardado: {model_path_h5}")
        except Exception as h5_error:
            logger.warning(f"No se pudo guardar en .h5: {h5_error}")
        
        # Crear scaler con 5 features
        logger.info("🔧 Creando scaler para 5 features...")
        
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        
        # Datos para scaler (aplanar secuencias)
        X_scaler = X_train.reshape(-1, n_features)
        scaler.fit(X_scaler)
        
        scaler_path = models_dir / "feature_scaler.pkl"
        joblib.dump(scaler, scaler_path)
        logger.info(f"✅ Scaler guardado: {scaler_path}")
        
        # Verificar carga del modelo
        logger.info("🔍 Verificando carga del modelo...")
        
        test_model = keras.models.load_model(str(model_path_keras))
        test_input = np.random.random((1, 72, 5))
        prediction = test_model.predict(test_input, verbose=0)
        
        logger.info(f"✅ Modelo verificado - Input: {test_input.shape}, Output: {prediction.shape}")
        logger.info(f"✅ Predicción de prueba: {prediction[0][0]*100000:.2f}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error corrigiendo dimensiones: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Función principal"""
    print("=" * 60)
    print("CORRECTOR DE DIMENSIONES DE MODELO")
    print("=" * 60)
    
    if fix_model_dimensions():
        print("\n✅ CORRECCIÓN COMPLETADA EXITOSAMENTE")
        print("🎯 El modelo ahora tiene las dimensiones correctas (72, 5)")
        print("\n🚀 Próximos pasos:")
        print("1. python all_in_one.py train")
        print("2. python manage.py --evaluate-model --enhanced-eval")
    else:
        print("\n❌ ERROR EN LA CORRECCIÓN")
        print("Revisar logs para más detalles")

if __name__ == "__main__":
    main()