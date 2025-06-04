#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para corregir problemas de carga de modelos TensorFlow (Compatible con múltiples versiones)
"""

import os
import logging
import time
from pathlib import Path

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fix_tensorflow_model_loading():
    """Corrige problemas de carga de modelos TensorFlow (Compatible con versiones múltiples)"""
    try:
        import tensorflow as tf
        
        # Verificar versión de TensorFlow
        tf_version = tf.__version__
        logger.info(f"TensorFlow version: {tf_version}")
        
        # Compatibilidad con diferentes versiones de TensorFlow
        try:
            # TensorFlow 2.13+
            from tensorflow import keras
            
            # Método moderno (TF 2.13+)
            if hasattr(keras.utils, 'register_keras_serializable'):
                register_func = keras.utils.register_keras_serializable
                logger.info("Usando keras.utils.register_keras_serializable")
            elif hasattr(keras.saving, 'register_keras_serializable'):
                register_func = keras.saving.register_keras_serializable
                logger.info("Usando keras.saving.register_keras_serializable")
            else:
                # Método legacy para versiones más antiguas
                logger.info("Usando método legacy para versiones antiguas de TensorFlow")
                register_func = None
            
            # Registrar funciones de métricas personalizadas
            if register_func:
                @register_func()
                def mse(y_true, y_pred):
                    """Mean Squared Error personalizada"""
                    return keras.metrics.mean_squared_error(y_true, y_pred)
                
                @register_func()
                def mae(y_true, y_pred):
                    """Mean Absolute Error personalizada"""
                    return keras.metrics.mean_absolute_error(y_true, y_pred)
                
                @register_func()
                def rmse(y_true, y_pred):
                    """Root Mean Squared Error personalizada"""
                    return keras.backend.sqrt(keras.metrics.mean_squared_error(y_true, y_pred))
                
                logger.info("✅ Funciones de métricas registradas exitosamente")
            else:
                logger.info("⚠️ No se pueden registrar funciones personalizadas en esta versión")
            
            return True
            
        except Exception as inner_e:
            logger.warning(f"Error específico de registro: {inner_e}")
            logger.info("✅ TensorFlow disponible pero sin registro personalizado")
            return True
        
    except ImportError:
        logger.error("❌ TensorFlow no disponible")
        return False
    except Exception as e:
        logger.error(f"❌ Error general: {e}")
        return False

def create_simple_model():
    """Crea un modelo simple sin funciones personalizadas"""
    try:
        import tensorflow as tf
        from tensorflow import keras
        import numpy as np
        
        logger.info("Creando modelo simple sin funciones personalizadas...")
        
        # DIMENSIONES CORREGIDAS para coincidir con train_model.py
        sequence_length = 72  # Cambiar de 60 a 72
        n_features = 5        # Cambiar de 10 a 5
        
        # Crear modelo LSTM simple con dimensiones correctas
        model = keras.Sequential([
            keras.layers.LSTM(64, return_sequences=True, input_shape=(sequence_length, n_features)),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(32, return_sequences=False),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(25),
            keras.layers.Dense(1)
        ])
        
        # Compilar SOLO con strings estándar - sin objetos custom
        model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=['mean_absolute_error']
        )
        
        logger.info("✅ Modelo creado exitosamente con dimensiones (72, 5)")
        return model
        
    except Exception as e:
        logger.error(f"❌ Error creando modelo: {e}")
        return None

def rebuild_model_if_needed():
    """Reconstruye el modelo si hay problemas de carga"""
    try:
        import tensorflow as tf
        from tensorflow import keras
        import joblib
        import numpy as np
        import shutil
        
        models_dir = Path("models_advanced")
        models_dir.mkdir(exist_ok=True)
        
        # CAMBIAR A FORMATO .keras EN LUGAR DE .h5
        model_path_h5 = models_dir / "btc_price_predictor_multitask_lstm.h5"
        model_path_keras = models_dir / "btc_price_predictor_multitask_lstm.keras"
        
        # Estrategia 1: Intentar cargar modelo existente
        for model_path in [model_path_keras, model_path_h5]:
            if model_path.exists():
                try:
                    logger.info(f"Intentando cargar modelo existente: {model_path.name}")
                    model = keras.models.load_model(str(model_path), compile=False)  # No compilar
                    
                    # RE-COMPILAR con métricas estándar
                    model.compile(
                        optimizer='adam',
                        loss='mean_squared_error',
                        metrics=['mean_absolute_error']
                    )
                    
                    # Guardar en formato .keras
                    model.save(str(model_path_keras))
                    logger.info("✅ Modelo existente cargado y convertido a formato .keras")
                    
                    # Eliminar versión .h5 si existe
                    if model_path_h5.exists() and model_path_h5 != model_path:
                        backup_path = models_dir / f"btc_price_predictor_backup_{int(time.time())}.h5"
                        shutil.move(str(model_path_h5), str(backup_path))
                        logger.info(f"Modelo .h5 respaldado en: {backup_path}")
                    
                    return True
                    
                except Exception as load_error:
                    logger.warning(f"Error cargando {model_path.name}: {load_error}")
                    # Hacer backup del modelo problemático
                    backup_path = models_dir / f"btc_price_predictor_backup_{int(time.time())}{model_path.suffix}"
                    shutil.move(str(model_path), str(backup_path))
                    logger.info(f"Modelo problemático respaldado en: {backup_path}")
        
        # Estrategia 2: Crear nuevo modelo
        logger.info("Creando nuevo modelo desde cero...")
        model = create_simple_model()
        
        if model is None:
            logger.error("❌ No se pudo crear el modelo")
            return False
        
        # Entrenar con datos sintéticos
        logger.info("Entrenando modelo con datos sintéticos...")
        
        # Crear datos sintéticos realistas con dimensiones correctas
        np.random.seed(42)
        n_samples = 1000
        sequence_length = 72  # Cambiar a 72
        n_features = 5        # Cambiar a 5
        
        # Generar secuencias temporales sintéticas
        X_dummy = []
        y_dummy = []
        
        # Simular serie de tiempo de precios más realista
        base_price = 50000
        price_series = [base_price]
        
        # Generar serie de precios con walk aleatorio
        for i in range(n_samples + sequence_length):
            change = np.random.normal(0, 0.02)  # 2% volatilidad promedio
            new_price = price_series[-1] * (1 + change)
            price_series.append(max(new_price, 1000))  # Precio mínimo
        
        # Crear features realistas (solo 5 features)
        for i in range(n_samples):
            start_idx = i
            end_idx = i + sequence_length
            
            # Crear secuencia de features (solo 5 columnas)
            sequence = np.zeros((sequence_length, n_features))
            prices_window = price_series[start_idx:end_idx]
            
            for j in range(sequence_length):
                sequence[j, 0] = prices_window[j] / 100000      # close normalizado
                sequence[j, 1] = np.random.lognormal(8, 1)      # volume
                sequence[j, 2] = np.random.uniform(20, 80)      # rsi
                sequence[j, 3] = np.random.uniform(0.01, 0.1)   # bollinger_width
                sequence[j, 4] = np.random.uniform(0.01, 0.05)  # volatility
        
            X_dummy.append(sequence)
            
            # Precio objetivo (siguiente precio en la serie)
            target_price = price_series[end_idx] / 100000  # Normalizado
            y_dummy.append(target_price)
        
        X_dummy = np.array(X_dummy)
        y_dummy = np.array(y_dummy).reshape(-1, 1)
        
        logger.info(f"Datos sintéticos creados: X={X_dummy.shape}, y={y_dummy.shape}")
        
        # Entrenar modelo
        history = model.fit(
            X_dummy, y_dummy,
            epochs=5,  # Reducir epochs para testing
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )
        
        logger.info("✅ Entrenamiento completado")
        
        # Guardar modelo en formato .keras (recomendado)
        model.save(str(model_path_keras))
        logger.info(f"✅ Nuevo modelo guardado: {model_path_keras}")
        
        # TAMBIÉN guardar en .h5 para compatibilidad con código existente
        try:
            model.save(str(model_path_h5))
            logger.info(f"✅ Modelo también guardado en formato .h5: {model_path_h5}")
        except Exception as h5_error:
            logger.warning(f"No se pudo guardar en .h5: {h5_error}")
        
        # Crear scaler compatible
        logger.info("Creando scaler...")
        try:
            from sklearn.preprocessing import StandardScaler
            
            scaler = StandardScaler()
            # Usar features del entrenamiento (aplanar las secuencias)
            X_scaler_data = X_dummy.reshape(-1, n_features)
            scaler.fit(X_scaler_data)
            
            scaler_path = models_dir / "feature_scaler.pkl"
            joblib.dump(scaler, scaler_path)
            logger.info(f"✅ Scaler guardado: {scaler_path}")
            
        except Exception as scaler_error:
            logger.warning(f"Error creando scaler: {scaler_error}")
        
        # Crear archivo de configuración del modelo
        model_config = {
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'tensorflow_version': tf.__version__,
            'model_type': 'lstm_sequential',
            'input_shape': [72, 5],
            'output_shape': [1],
            'features': ['close_norm', 'volume', 'rsi', 'bollinger_width', 'volatility'],
            'training_samples': n_samples,
            'metrics': ['mean_absolute_error'],
            'loss': 'mean_squared_error',
            'optimizer': 'adam',
            'format': 'keras_native',
            'note': 'Compatible con TensorFlow sin funciones personalizadas'
        }
        
        config_path = models_dir / "model_config.json"
        try:
            import json
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(model_config, f, indent=4, ensure_ascii=False)
            logger.info(f"✅ Configuración guardada: {config_path}")
        except Exception as config_error:
            logger.warning(f"Error guardando configuración: {config_error}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error reconstruyendo modelo: {e}")
        import traceback
        traceback.print_exc()
        return False

def verify_model_loading():
    """Verifica que el modelo se puede cargar correctamente"""
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        models_dir = Path("models_advanced")
        
        # Intentar cargar desde .keras primero, luego .h5
        model_paths = [
            models_dir / "btc_price_predictor_multitask_lstm.keras",
            models_dir / "btc_price_predictor_multitask_lstm.h5"
        ]
        
        model = None
        model_loaded_from = None
        
        for model_path in model_paths:
            if model_path.exists():
                try:
                    logger.info(f"Verificando carga del modelo: {model_path.name}")
                    model = keras.models.load_model(str(model_path))
                    model_loaded_from = model_path
                    break
                except Exception as e:
                    logger.warning(f"Error cargando {model_path.name}: {e}")
                    continue
        
        if model is None:
            logger.error("No se pudo cargar ningún modelo")
            return False
        
        # Verificar que el modelo funciona con datos de prueba
        import numpy as np
        test_input = np.random.random((1, 72, 5))
        prediction = model.predict(test_input, verbose=0)
        
        logger.info(f"✅ Modelo carga correctamente desde {model_loaded_from.name}")
        logger.info(f"✅ Predicción de prueba: {prediction[0][0]*100000:.2f} (precio desnormalizado)")
        
        # Verificar arquitectura del modelo
        logger.info(f"📊 Arquitectura del modelo:")
        logger.info(f"   - Input shape: {model.input_shape}")
        logger.info(f"   - Output shape: {model.output_shape}")
        logger.info(f"   - Total params: {model.count_params():,}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error verificando modelo: {e}")
        return False

def main():
    """Función principal"""
    print("=" * 70)
    print("CORRECTOR DE PROBLEMAS DE CARGA DE MODELOS TENSORFLOW")
    print("=" * 70)
    
    # Paso 1: Verificar TensorFlow
    print("\n🔧 Paso 1: Verificando TensorFlow...")
    if fix_tensorflow_model_loading():
        print("✅ TensorFlow configurado exitosamente")
    else:
        print("❌ Error con TensorFlow")
        return
    
    # Paso 2: Crear/verificar modelo
    print("\n🔧 Paso 2: Creando/verificando modelo...")
    if rebuild_model_if_needed():
        print("✅ Modelo creado/verificado exitosamente")
    else:
        print("❌ Error con el modelo")
        return
    
    # Paso 3: Verificar carga
    print("\n🔧 Paso 3: Verificando carga del modelo...")
    if verify_model_loading():
        print("✅ Modelo se carga correctamente")
    else:
        print("❌ Error cargando modelo")
        return
    
    print("\n" + "=" * 70)
    print("CORRECCIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 70)
    print("✅ Modelo listo para usar")
    print("\n📋 Próximos pasos:")
    print("1. python all_in_one.py train")
    print("2. python manage.py --evaluate-model --enhanced-eval")
    print("3. python manage.py --generate-report")

if __name__ == "__main__":
    main()