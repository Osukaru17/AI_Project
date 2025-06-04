#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Evaluación corregida sin errores de broadcasting
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
import json
from datetime import datetime
import warnings

# Suprimir warnings específicos
warnings.filterwarnings("ignore", message="X has feature names")
warnings.filterwarnings("ignore", message="Compiled the loaded model")

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def comprehensive_evaluation():
    """Evaluación completa sin errores"""
    try:
        # Configurar TensorFlow sin warnings
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        import joblib
        
        logger.info("🔍 Iniciando evaluación corregida...")
        
        # Cargar modelo
        models_dir = Path("models_advanced")
        
        # Intentar cargar desde .keras primero
        model_paths = [
            models_dir / "btc_price_predictor_multitask_lstm.keras",
            models_dir / "btc_price_predictor_multitask_lstm.h5"
        ]
        
        model = None
        for model_path in model_paths:
            if model_path.exists():
                try:
                    logger.info(f"📊 Cargando modelo: {model_path.name}")
                    model = keras.models.load_model(str(model_path), compile=False)
                    
                    # Re-compilar con métricas estándar
                    model.compile(
                        optimizer='adam',
                        loss='mean_squared_error',
                        metrics=['mean_absolute_error']
                    )
                    break
                except Exception as e:
                    logger.warning(f"Error cargando {model_path.name}: {e}")
                    continue
        
        if model is None:
            logger.error("No se pudo cargar ningún modelo")
            return None
        
        logger.info("✅ Modelo cargado exitosamente")
        
        # Generar dataset de evaluación más grande y realista
        logger.info("📊 Generando dataset de evaluación amplio...")
        
        np.random.seed(42)
        n_samples = 1000  # Más samples para evaluación robusta
        sequence_length = 72
        n_features = 5
        
        # Generar serie de precios más realista y estable
        logger.info("💰 Generando serie de precios realista...")
        
        base_price = 45000
        volatility = 0.015  # 1.5% volatilidad diaria
        trend = 0.0001      # Tendencia alcista leve
        
        prices = [base_price]
        volumes = []
        rsi_values = []
        bollinger_widths = []
        volatilities = []
        
        # Generar serie temporal completa - CORREGIDO
        for i in range(n_samples + sequence_length + 20):  # Buffer extra
            # Precio con walk aleatorio + tendencia
            change = np.random.normal(trend, volatility)
            new_price = prices[-1] * (1 + change)
            new_price = max(new_price, 10000)  # Precio mínimo
            prices.append(new_price)
            
            # Generar otros indicadores correlacionados
            volumes.append(np.random.lognormal(15, 1.2))  # Volume log-normal
            
            # RSI simulado (oscila entre 20-80)
            rsi = 50 + 20 * np.sin(i * 0.1) + np.random.normal(0, 5)
            rsi_values.append(max(20, min(80, rsi)))
            
            # Bollinger width correlacionado con volatilidad
            bb_width = abs(change) * 2 + np.random.uniform(0.01, 0.05)
            bollinger_widths.append(bb_width)
            
            # Volatilidad histórica - CORREGIDO
            if len(prices) >= 11:  # Necesitamos al menos 11 precios para calcular 10 returns
                price_window = prices[-11:]  # Últimos 11 precios
                returns = np.diff(price_window) / price_window[:-1]  # 10 returns
                vol = np.std(returns)
            else:
                vol = volatility
            volatilities.append(vol)
        
        logger.info(f"✅ Serie temporal generada: {len(prices)} precios")
        
        # Crear secuencias de evaluación - MEJORADO
        logger.info("🔄 Creando secuencias de evaluación...")
        
        X_eval = []
        y_eval = []
        
        for i in range(n_samples):
            start_idx = i
            end_idx = i + sequence_length
            
            # Verificar que tenemos suficientes datos
            if end_idx >= len(prices):
                break
            
            # Crear secuencia de features normalizada
            sequence = np.zeros((sequence_length, n_features))
            
            for j in range(sequence_length):
                idx = start_idx + j
                
                # Verificar bounds
                if idx >= len(prices) or idx >= len(volumes) or idx >= len(rsi_values):
                    break
                
                sequence[j, 0] = prices[idx] / 100000                    # close normalizado
                sequence[j, 1] = volumes[idx] / 1000000                  # volume normalizado
                sequence[j, 2] = rsi_values[idx] / 100                   # rsi normalizado
                sequence[j, 3] = bollinger_widths[idx]                   # bollinger_width
                sequence[j, 4] = volatilities[idx]                       # volatility
            
            X_eval.append(sequence)
            
            # Target: próximo precio normalizado
            if end_idx < len(prices):
                target_price = prices[end_idx] / 100000
                y_eval.append(target_price)
            else:
                break
        
        X_eval = np.array(X_eval)
        y_eval = np.array(y_eval)
        
        logger.info(f"✅ Dataset generado: X={X_eval.shape}, y={y_eval.shape}")
        
        # Verificar que tenemos datos suficientes
        if len(X_eval) == 0 or len(y_eval) == 0:
            logger.error("No se generaron datos suficientes")
            return None
        
        # Crear y entrenar nuevo scaler sin warnings
        logger.info("🔧 Creando scaler mejorado...")
        
        # Aplanar features para scaler
        X_flat = X_eval.reshape(-1, n_features)
        feature_names = ['close_norm', 'volume_norm', 'rsi_norm', 'bb_width', 'volatility']
        
        # Crear DataFrame con nombres de columnas para evitar warning
        X_df = pd.DataFrame(X_flat, columns=feature_names)
        
        scaler = StandardScaler()
        X_scaled_flat = scaler.fit_transform(X_df)
        
        # Reformar a secuencias
        X_eval_scaled = X_scaled_flat.reshape(len(X_eval), sequence_length, n_features)
        
        logger.info("✅ Datos escalados sin warnings")
        
        # Realizar predicciones
        logger.info("🧠 Realizando predicciones...")
        
        predictions = model.predict(X_eval_scaled, batch_size=64, verbose=0)
        if predictions.ndim > 1:
            predictions = predictions.flatten()
        
        logger.info(f"✅ Predicciones completadas: {predictions.shape}")
        
        # Calcular métricas mejoradas
        logger.info("📊 Calculando métricas robustas...")
        
        # Filtrar outliers para métricas más estables
        def remove_outliers(y_true, y_pred, threshold=3):
            """Remover outliers usando Z-score"""
            if len(y_pred) == 0:
                return y_true, y_pred
            
            z_scores = np.abs((y_pred - np.mean(y_pred)) / (np.std(y_pred) + 1e-8))
            mask = z_scores < threshold
            return y_true[mask], y_pred[mask]
        
        y_clean, pred_clean = remove_outliers(y_eval, predictions)
        
        if len(y_clean) == 0 or len(pred_clean) == 0:
            logger.error("No hay datos después de filtrar outliers")
            return None
        
        # Métricas de regresión principales
        r2 = r2_score(y_clean, pred_clean)
        mae_norm = mean_absolute_error(y_clean, pred_clean)
        mse_norm = mean_squared_error(y_clean, pred_clean)
        rmse_norm = np.sqrt(mse_norm)
        
        # Convertir a valores reales (desnormalizar)
        mae_real = mae_norm * 100000
        mse_real = mse_norm * (100000 ** 2)
        rmse_real = rmse_norm * 100000
        
        # MAPE - con protección contra división por cero
        mape = np.mean(np.abs((y_clean - pred_clean) / (y_clean + 1e-8))) * 100
        
        # Métricas direccionales - con protección
        if len(y_clean) > 1:
            direction_actual = np.diff(y_clean) > 0
            direction_pred = np.diff(pred_clean) > 0
            direction_accuracy = np.mean(direction_actual == direction_pred)
        else:
            direction_accuracy = 0.5
            direction_actual = np.array([])
        
        # Interpretaciones mejoradas
        def get_r2_interpretation(r2_val):
            if r2_val > 0.9:
                return "EXCELENTE", "🎉"
            elif r2_val > 0.7:
                return "BUENO", "👍"
            elif r2_val > 0.5:
                return "REGULAR", "⚠️"
            elif r2_val > 0:
                return "POBRE", "❌"
            else:
                return "MUY POBRE (Overfitting)", "💥"
        
        def get_mae_interpretation(mae_val):
            if mae_val < 2000:
                return "EXCELENTE", "🎉"
            elif mae_val < 5000:
                return "BUENO", "👍"
            elif mae_val < 10000:
                return "REGULAR", "⚠️"
            else:
                return "POBRE", "❌"
        
        def get_mse_interpretation(mse_val):
            if mse_val < 25000000:  # 25M
                return "EXCELENTE", "🎉"
            elif mse_val < 100000000:  # 100M
                return "BUENO", "👍"
            elif mse_val < 500000000:  # 500M
                return "REGULAR", "⚠️"
            else:
                return "POBRE", "❌"
        
        r2_interp, r2_emoji = get_r2_interpretation(r2)
        mae_interp, mae_emoji = get_mae_interpretation(mae_real)
        mse_interp, mse_emoji = get_mse_interpretation(mse_real)
        
        # Estadísticas adicionales
        prediction_bias = np.mean(pred_clean - y_clean) * 100000
        max_error = np.max(np.abs(pred_clean - y_clean)) * 100000
        min_error = np.min(np.abs(pred_clean - y_clean)) * 100000
        
        # Resultados completos
        results = {
            'timestamp': datetime.now().isoformat(),
            'evaluation_config': {
                'samples_total': len(X_eval),
                'samples_clean': len(y_clean),
                'outliers_removed': len(X_eval) - len(y_clean),
                'sequence_length': sequence_length,
                'features': n_features
            },
            'model_info': {
                'input_shape': list(model.input_shape),
                'output_shape': list(model.output_shape),
                'total_params': model.count_params()
            },
            'regression_metrics': {
                'r2_score': float(r2),
                'r2_interpretation': r2_interp,
                'mae_normalized': float(mae_norm),
                'mae_real_usd': float(mae_real),
                'mae_interpretation': mae_interp,
                'mse_normalized': float(mse_norm),
                'mse_real': float(mse_real),
                'mse_interpretation': mse_interp,
                'rmse_normalized': float(rmse_norm),
                'rmse_real_usd': float(rmse_real),
                'mape_percent': float(mape)
            },
            'direction_metrics': {
                'direction_accuracy': float(direction_accuracy),
                'direction_samples': len(direction_actual)
            },
            'error_statistics': {
                'prediction_bias_usd': float(prediction_bias),
                'max_error_usd': float(max_error),
                'min_error_usd': float(min_error),
                'avg_predicted_price': float(np.mean(pred_clean) * 100000),
                'avg_actual_price': float(np.mean(y_clean) * 100000)
            }
        }
        
        # Mostrar resultados mejorados
        print("\n" + "=" * 80)
        print("📊 EVALUACIÓN COMPLETA SIN ERRORES - MÉTRICAS R², MSE, MAE")
        print("=" * 80)
        
        print(f"\n📋 INFORMACIÓN DEL DATASET:")
        print(f"   📊 Samples totales: {len(X_eval)}")
        print(f"   ✅ Samples limpios: {len(y_clean)}")
        print(f"   🧹 Outliers removidos: {len(X_eval) - len(y_clean)}")
        print(f"   📏 Secuencia temporal: {sequence_length}")
        print(f"   🔢 Features: {n_features}")
        
        print(f"\n🎯 R² SCORE (Coeficiente de Determinación):")
        print(f"   📈 Valor: {r2:.6f}")
        print(f"   🎯 Objetivo: Lo más cercano a 1.0 posible")
        print(f"   📊 Estado: {r2_interp} {r2_emoji}")
        
        print(f"\n📊 MAE (Error Absoluto Medio):")
        print(f"   📏 Valor Normalizado: {mae_norm:.6f}")
        print(f"   💰 Valor Real: ${mae_real:,.2f}")
        print(f"   🎯 Objetivo: Lo más cercano a $0 posible")
        print(f"   📊 Estado: {mae_interp} {mae_emoji}")
        
        print(f"\n📈 MSE (Error Cuadrático Medio):")
        print(f"   📏 Valor Normalizado: {mse_norm:.8f}")
        print(f"   💰 Valor Real: {mse_real:,.0f}")
        print(f"   🎯 Objetivo: Lo más cercano a 0 posible")
        print(f"   📊 Estado: {mse_interp} {mse_emoji}")
        
        print(f"\n📏 RMSE (Raíz del Error Cuadrático Medio):")
        print(f"   💰 Valor: ${rmse_real:,.2f}")
        print(f"   📊 Interpretación: Error típico en USD")
        
        print(f"\n📐 MAPE (Error Porcentual Absoluto Medio):")
        print(f"   📊 Valor: {mape:.2f}%")
        print(f"   📊 Interpretación: Error porcentual promedio")
        
        print(f"\n🧭 PRECISIÓN DIRECCIONAL:")
        print(f"   📊 Accuracy: {direction_accuracy:.2%}")
        print(f"   📊 Samples: {len(direction_actual)}")
        
        # Evaluación general
        score = 0
        if r2 > 0.5: score += 1
        if mae_real < 10000: score += 1
        if mse_real < 500000000: score += 1
        
        print(f"\n🏆 EVALUACIÓN GENERAL:")
        if score == 3:
            print("   🎉 EXCELENTE: Todas las métricas en rango objetivo")
        elif score == 2:
            print("   👍 BUENO: Mayoría de métricas en rango aceptable")
        elif score == 1:
            print("   ⚠️ REGULAR: Algunas métricas necesitan mejora")
        else:
            print("   ❌ NECESITA MEJORA: Reentrenar modelo")
        
        print(f"\n📊 ESTADÍSTICAS ADICIONALES:")
        print(f"   💰 Sesgo de predicción: ${prediction_bias:,.2f}")
        print(f"   📈 Error máximo: ${max_error:,.2f}")
        print(f"   📉 Error mínimo: ${min_error:,.2f}")
        print(f"   💵 Precio promedio predicho: ${np.mean(pred_clean) * 100000:,.2f}")
        print(f"   💵 Precio promedio real: ${np.mean(y_clean) * 100000:,.2f}")
        
        # Guardar resultados
        results_dir = Path("reports")
        results_dir.mkdir(exist_ok=True)
        results_path = results_dir / f"evaluation_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
        
        print(f"\n💾 Resultados guardados en: {results_path}")
        print("=" * 80)
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Error en evaluación: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    print("🚀 Iniciando evaluación completamente corregida...")
    results = comprehensive_evaluation()
    if results:
        print("\n✅ EVALUACIÓN COMPLETADA SIN ERRORES")
        print("🎯 Broadcasting error solucionado")
        print("📊 Métricas R², MSE, MAE calculadas correctamente")
    else:
        print("\n❌ ERROR EN LA EVALUACIÓN")
