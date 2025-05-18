# ----------------------------
# Script de entrenamiento del modelo predictivo
# ----------------------------

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional, Attention
from tensorflow.keras.layers import Conv1D, BatchNormalization, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score, precision_score, recall_score
import optuna
from optuna.integration import TFKerasPruningCallback
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import json
import ccxt
import requests
import logging
from datetime import datetime, timedelta
import joblib
import xgboost as xgb

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='training.log'
)
logger = logging.getLogger('btc_model_training')

# Cargar variables de entorno
load_dotenv()

class DataProcessor:
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Configuración para descarga de datos
        self.exchange = ccxt.binance({
            'apiKey': os.getenv("BINANCE_API_KEY"),
            'secret': os.getenv("BINANCE_SECRET"),
            'enableRateLimit': True
        })
        
        self.start_date = (datetime.now() - timedelta(days=60)).strftime('%Y-%m-%d')
        self.mempool_url = "https://mempool.space/api"
        
    def download_historical_data(self, symbol='BTC/USDT', timeframe='1m', days_back=60):
        """Descarga datos históricos OHLCV"""
        logger.info(f"Descargando datos históricos para {symbol}, {timeframe}, {days_back} días")
        
        try:
            # Calcular timestamp de inicio
            since = int((datetime.now() - timedelta(days=days_back)).timestamp() * 1000)
            
            # Descargar datos
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            
            # Convertir a DataFrame
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Guardar datos
            csv_file = f"{self.data_dir}/{symbol.replace('/', '_')}_{timeframe}_{days_back}d.csv"
            df.to_csv(csv_file)
            logger.info(f"Datos guardados en {csv_file}: {len(df)} registros")
            
            return df
            
        except Exception as e:
            logger.error(f"Error descargando datos históricos: {str(e)}")
            return None
    
    def fetch_onchain_data(self, days_back=30):
        """Descarga datos on-chain desde Mempool.space"""
        logger.info("Descargando datos on-chain...")
        
        try:
            # Crear rango de fechas
            dates = pd.date_range(
                end=datetime.now(), 
                periods=days_back * 24,  # Datos por hora
                freq='H'
            )
            
            # Inicializar DataFrame
            onchain_data = pd.DataFrame(index=dates)
            
            # Simular datos onchain (en producción, usar API real)
            onchain_data['mempool_tx_count'] = np.random.randint(1000, 5000, size=len(dates))
            onchain_data['mempool_size_bytes'] = onchain_data['mempool_tx_count'] * np.random.randint(300, 500, size=len(dates))
            onchain_data['whale_transactions'] = np.random.randint(0, 5, size=len(dates))
            
            # Guardar datos
            csv_file = f"{self.data_dir}/onchain_data_{days_back}d.csv"
            onchain_data.to_csv(csv_file)
            logger.info(f"Datos on-chain guardados en {csv_file}: {len(onchain_data)} registros")
            
            return onchain_data
            
        except Exception as e:
            logger.error(f"Error descargando datos on-chain: {str(e)}")
            return None
    
    def combine_datasets(self, price_data, onchain_data):
        """Combina datos de precio y on-chain"""
        logger.info("Combinando datasets...")
        
        try:
            # Asegurar que ambos tengan el mismo índice de tiempo
            combined = price_data.copy()
            
            # Reindexar datos on-chain para que coincidan con price_data
            onchain_resampled = onchain_data.resample('1T').ffill()
            
            # Unir datasets
            combined = combined.join(onchain_resampled, how='left')
            
            # Llenar valores NaN
            combined.fillna(method='ffill', inplace=True)
            
            return combined
            
        except Exception as e:
            logger.error(f"Error combinando datasets: {str(e)}")
            return None
    
    def engineer_features(self, df):
        """Aplica ingeniería de características"""
        logger.info("Aplicando ingeniería de características...")
        
        try:
            # Características técnicas
            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=14).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['ma20'] = df['close'].rolling(window=20).mean()
            df['std20'] = df['close'].rolling(window=20).std()
            df['bollinger_upper'] = df['ma20'] + 2 * df['std20']
            df['bollinger_lower'] = df['ma20'] - 2 * df['std20']
            df['bollinger_width'] = (df['bollinger_upper'] - df['bollinger_lower']) / df['ma20']
            
            # MACD
            df['ma12'] = df['close'].rolling(window=12).mean()
            df['ma26'] = df['close'].rolling(window=26).mean()
            df['macd'] = df['ma12'] - df['ma26']
            df['signal_line'] = df['macd'].rolling(window=9).mean()
            df['macd_hist'] = df['macd'] - df['signal_line']
            
            # Momentum
            df['momentum'] = df['close'].pct_change(periods=10)
            
            # Volatilidad
            df['volatility'] = df['close'].rolling(window=20).std() / df['close'].rolling(window=20).mean()
            
            # Características on-chain (si están disponibles)
            if 'mempool_tx_count' in df.columns:
                # Normalizar
                df['mempool_norm'] = df['mempool_tx_count'] / df['mempool_tx_count'].rolling(window=24).max()
                
                # Momento de transacciones
                df['mempool_change'] = df['mempool_tx_count'].pct_change(periods=12)
            
            # Target: movimiento de precio futuro (5 minutos adelante)
            df['future_price'] = df['close'].shift(-5)
            df['price_direction'] = (df['future_price'] > df['close']).astype(int)
            df['price_change_pct'] = df['future_price'] / df['close'] - 1
            
            # Eliminar NaNs
            df.dropna(inplace=True)
            
            logger.info(f"Ingeniería de características completada: {df.shape[0]} filas, {df.shape[1]} columnas")
            return df
            
        except Exception as e:
            logger.error(f"Error en ingeniería de características: {str(e)}")
            return df
    
    def prepare_data_for_training(self, df, sequence_length=72):
        """Prepara los datos para el entrenamiento del modelo"""
        logger.info(f"Preparando datos para entrenamiento (sequence_length={sequence_length})...")
        
        try:
            # Seleccionar características
            feature_columns = ['close', 'volume', 'rsi', 'bollinger_width', 'macd', 'momentum', 'volatility']
            
            # Agregar características on-chain si están disponibles
            if 'mempool_norm' in df.columns:
                feature_columns.extend(['mempool_norm', 'mempool_change', 'whale_transactions'])
                
            # Target
            target_columns = ['price_direction', 'price_change_pct']
            
            # Escalar características
            scaler = RobustScaler()
            df_scaled = pd.DataFrame(
                scaler.fit_transform(df[feature_columns]),
                columns=feature_columns,
                index=df.index
            )
            
            # Crear secuencias X y valores y
            X, y = [], []
            
            for i in range(len(df_scaled) - sequence_length):
                X.append(df_scaled.iloc[i:i+sequence_length].values)
                y.append(df[target_columns].iloc[i+sequence_length].values)
                
            X = np.array(X)
            y = np.array(y)
            
            # División temporal (los datos más recientes para test)
            train_split = int(len(X) * 0.8)
            val_split = int(len(X) * 0.9)
            
            X_train, y_train = X[:train_split], y[:train_split]
            X_val, y_val = X[train_split:val_split], y[train_split:val_split]
            X_test, y_test = X[val_split:], y[val_split:]
            
            logger.info(f"Preparación completada: X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")
            
            # Guardar el scaler para uso futuro
            joblib.dump(scaler, f"{self.data_dir}/feature_scaler.pkl")
            
            return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler
            
        except Exception as e:
            logger.error(f"Error preparando datos: {str(e)}")
            return None

class ModelBuilder:
    def __init__(self):
        self.models = {}
        
    def build_lstm_attention_model(self, input_shape):
        """Construye un modelo LSTM con mecanismo de atención"""
        logger.info(f"Construyendo modelo LSTM con atención. Input shape: {input_shape}")
        
        # Input
        inputs = Input(shape=input_shape)
        
        # Primera capa LSTM bidireccional
        lstm_out = Bidirectional(LSTM(256, return_sequences=True))(inputs)
        lstm_out = Dropout(0.2)(lstm_out)
        
        # Segunda capa LSTM
        lstm_out = Bidirectional(LSTM(128, return_sequences=True))(lstm_out)
        
        # Mecanismo de atención
        attention = Dense(1, activation='tanh')(lstm_out)
        attention = tf.squeeze(attention, axis=-1)
        attention_weights = tf.nn.softmax(attention)
        
        # Aplicar pesos de atención
        context = tf.reduce_sum(lstm_out * tf.expand_dims(attention_weights, axis=-1), axis=1)
        
        # Salidas: clasificación binaria y regresión
        output_direction = Dense(1, activation='sigmoid', name='direction')(context)
        output_change = Dense(1, activation='linear', name='change_pct')(context)
        
        # Crear y compilar modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss={
                'direction': 'binary_crossentropy',
                'change_pct': 'mse'
            },
            metrics={
                'direction': 'accuracy',
                'change_pct': 'mae'
            },
            loss_weights={
                'direction': 0.7,  # Ponderación mayor a predecir la dirección
                'change_pct': 0.3
            }
        )
        
        self.models['lstm_attention'] = model
        return model
    
    def build_cnn_lstm_model(self, input_shape):
        """Construye un modelo híbrido CNN-LSTM"""
        logger.info(f"Construyendo modelo CNN-LSTM. Input shape: {input_shape}")
        
        # Input
        inputs = Input(shape=input_shape)
        
        # Capas CNN para extracción de patrones
        conv1 = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu')(inputs)
        conv1 = BatchNormalization()(conv1)
        
        conv2 = Conv1D(filters=128, kernel_size=3, padding='same', activation='relu')(conv1)
        conv2 = BatchNormalization()(conv2)
        
        # LSTM
        lstm_out = Bidirectional(LSTM(128, return_sequences=False))(conv2)
        lstm_out = Dropout(0.2)(lstm_out)
        
        # Salidas
        output_direction = Dense(1, activation='sigmoid', name='direction')(lstm_out)
        output_change = Dense(1, activation='linear', name='change_pct')(lstm_out)
        
        # Crear y compilar modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss={
                'direction': 'binary_crossentropy',
                'change_pct': 'mse'
            },
            metrics={
                'direction': 'accuracy',
                'change_pct': 'mae'
            }
        )
        
        self.models['cnn_lstm'] = model
        return model
    
    def build_xgboost_model(self, X_train_flat, y_train_direction):
        """Construye y entrena un modelo XGBoost"""
        logger.info("Construyendo modelo XGBoost")
        
        # Configuración XGBoost
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 7,
            'eta': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3
        }
        
        # Entrenar modelo
        model = xgb.XGBClassifier(**params)
        model.fit(X_train_flat, y_train_direction)
        
        self.models['xgboost'] = model
        return model
        
    def optimize_hyperparameters(self, X_train, y_train, X_val, y_val):
        """Optimiza hiperparámetros usando Optuna"""
        logger.info("Optimizando hiperparámetros con Optuna")
        
        # Definir objetivo para Optuna
        def objective(trial):
            # Sugerir hiperparámetros
            lstm_units = trial.suggest_int('lstm_units', 64, 256, log=True)
            dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
            learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
            batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
            
            # Construir modelo
            model = self._build_trial_model(X_train.shape[1:], lstm_units, dropout_rate, learning_rate)
            
            # Callbacks
            callbacks = [
                EarlyStopping(
                    monitor='val_direction_accuracy',
                    patience=5,
                    restore_best_weights=True
                ),
                TFKerasPruningCallback(trial, 'val_direction_accuracy')
            ]
            
            # Entrenar
            history = model.fit(
                X_train, [y_train[:, 0], y_train[:, 1]],
                validation_data=(X_val, [y_val[:, 0], y_val[:, 1]]),
                epochs=30,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=0
            )
            
            # Retornar métrica de validación
            return history.history['val_direction_accuracy'][-1]
            
        # Crear estudio Optuna
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=20)
        
        # Obtener mejores hiperparámetros
        best_params = study.best_params
        logger.info(f"Mejores hiperparámetros: {best_params}")
        
        # Construir modelo final con los mejores parámetros
        final_model = self._build_trial_model(
            X_train.shape[1:],
            best_params['lstm_units'],
            best_params['dropout_rate'],
            best_params['learning_rate']
        )
        
        self.models['optimized_lstm'] = final_model
        return final_model, best_params
    
    def _build_trial_model(self, input_shape, lstm_units, dropout_rate, learning_rate):
        """Helper para construir modelos durante la optimización"""
        inputs = Input(shape=input_shape)
        
        lstm_out = Bidirectional(LSTM(lstm_units, return_sequences=True))(inputs)
        lstm_out = Dropout(dropout_rate)(lstm_out)
        
        lstm_out = Bidirectional(LSTM(lstm_units // 2, return_sequences=True))(lstm_out)
        
        attention = Dense(1, activation='tanh')(lstm_out)
        attention = tf.squeeze(attention, axis=-1)
        attention_weights = tf.nn.softmax(attention)
        
        context = tf.reduce_sum(lstm_out * tf.expand_dims(attention_weights, axis=-1), axis=1)
        
        output_direction = Dense(1, activation='sigmoid', name='direction')(context)
        output_change = Dense(1, activation='linear', name='change_pct')(context)
        
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss={
                'direction': 'binary_crossentropy',
                'change_pct': 'mse'
            },
            metrics={
                'direction': 'accuracy',
                'change_pct': 'mae'
            }
        )
        
        return model

class ModelTrainer:
    def __init__(self, model_dir='./models'):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
    def train_model(self, model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Entrena el modelo con early stopping"""
        logger.info(f"Entrenando modelo: epochs={epochs}, batch_size={batch_size}")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_direction_loss',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_direction_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Entrenar
        start_time = time.time()
        
        history = model.fit(
            X_train,
            [y_train[:, 0], y_train[:, 1]],  # [dirección, cambio porcentual]
            validation_data=(X_val, [y_val[:, 0], y_val[:, 1]]),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        logger.info(f"Entrenamiento completado en {training_time:.2f} segundos")
        
        # Guardar gráficos de entrenamiento
        self._plot_training_history(history)
        
        return history
        
    def evaluate_model(self, model, X_test, y_test):
        """Evalúa el modelo en el conjunto de test"""
        logger.info("Evaluando modelo...")
        
        # Predecir
        y_pred = model.predict(X_test)
        y_pred_direction = (y_pred[0] > 0.5).astype(int)
        
        # Métricas de clasificación (dirección)
        f1 = f1_score(y_test[:, 0], y_pred_direction.flatten())
        precision = precision_score(y_test[:, 0], y_pred_direction.flatten())
        recall = recall_score(y_test[:, 0], y_pred_direction.flatten())
        
        # Métricas de regresión (cambio porcentual)
        mse = np.mean((y_test[:, 1] - y_pred[1].flatten())**2)
        mae = np.mean(np.abs(y_test[:, 1] - y_pred[1].flatten()))
        
        # Métricas combinadas
        results = {
            'f1_score': float(f1),
            'precision': float(precision),
            'recall': float(recall),
            'mse': float(mse),
            'mae': float(mae),
            'test_samples': len(X_test)
        }
        
        logger.info(f"Evaluación: F1-score={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
        logger.info(f"Regresión: MSE={mse:.6f}, MAE={mae:.6f}")
        
        # Guardar resultados
        with open(f"{self.model_dir}/evaluation_results.json", "w") as f:
            json.dump(results, f, indent=4)
            
        return results
        
    def save_model(self, model, model_name="modelo_btc_lstm_attention", save_format="h5"):
        """Guarda el modelo entrenado"""
        logger.info(f"Guardando modelo como {model_name}.{save_format}")
        
        # Guardar modelo
        model_path = f"{self.model_dir}/{model_name}.{save_format}"
        
        if save_format == "h5":
            model.save(model_path)
        else:  # SavedModel format
            model.save(model_path, save_format="tf")
        
        logger.info(f"Modelo guardado en {model_path}")
        
        # Guardar también arquitectura como JSON
        model_config = model.to_json()
        with open(f"{self.model_dir}/{model_name}_architecture.json", "w") as f:
            f.write(model_config)
            
        return model_path
        
    def _plot_training_history(self, history):
        """Genera gráficos de pérdida y métricas durante el entrenamiento"""
        plt.figure(figsize=(12, 8))
        
        # Gráfico de pérdida
        plt.subplot(2, 2, 1)
        plt.plot(history.history['direction_loss'])
        plt.plot(history.history['val_direction_loss'])
        plt.title('Pérdida de Dirección')
        plt.ylabel('Pérdida')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='upper right')
        
        # Gráfico de precisión
        plt.subplot(2, 2, 2)
        plt.plot(history.history['direction_accuracy'])
        plt.plot(history.history['val_direction_accuracy'])
        plt.title('Precisión de Dirección')
        plt.ylabel('Precisión')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='lower right')
        
        # Gráfico de pérdida cambio porcentual
        plt.subplot(2, 2, 3)
        plt.plot(history.history['change_pct_loss'])
        plt.plot(history.history['val_change_pct_loss'])
        plt.title('Pérdida de Cambio Porcentual')
        plt.ylabel('Pérdida')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='upper right')
        
        # Gráfico de MAE
        plt.subplot(2, 2, 4)
        plt.plot(history.history['change_pct_mae'])
        plt.plot(history.history['val_change_pct_mae'])
        plt.title('MAE de Cambio Porcentual')
        plt.ylabel('MAE')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='upper right')
        
        plt.tight_layout()
        plt.savefig(f"{self.model_dir}/training_history.png")
        plt.close()

def main():
    """Función principal para el entrenamiento del modelo"""
    logger.info("=== INICIANDO ENTRENAMIENTO DEL MODELO ===")
    
    try:
        # 1. Preparar datos
        data_processor = DataProcessor()
        
        # Descargar datos históricos
        price_data = data_processor.download_historical_data(days_back=60)
        
        # Descargar datos on-chain
        onchain_data = data_processor.fetch_onchain_data(days_back=30)
        
        # Combinar datasets
        if price_data is not None and onchain_data is not None:
            combined_data = data_processor.combine_datasets(price_data, onchain_data)
        else:
            logger.error("No se pudieron obtener los datos necesarios")
            return False
            
        # Ingeniería de características
        processed_data = data_processor.engineer_features(combined_data)
        
        # Preparar para entrenamiento
        train_data, val_data, test_data, scaler = data_processor.prepare_data_for_training(processed_data)
        
        if train_data is None:
            logger.error("Error preparando los datos para entrenamiento")
            return False
            
        X_train, y_train = train_data
        X_val, y_val = val_data
        X_test, y_test = test_data
        
        # 2. Construir modelo
        model_builder = ModelBuilder()
        model = model_builder.build_lstm_attention_model(X_train.shape[1:])
        
        # Opcional: optimizar hiperparámetros
        # optimized_model, best_params = model_builder.optimize_hyperparameters(X_train, y_train, X_val, y_val)
        # model = optimized_model
        
        # 3. Entrenar modelo
        trainer = ModelTrainer()
        history = trainer.train_model(model, X_train, y_train, X_val, y_val)
        
        # 4. Evaluar modelo
        results = trainer.evaluate_model(model, X_test, y_test)
        
        # 5. Guardar modelo
        model_path = trainer.save_model(model)
        
        # 6. Verificar si cumple objetivo de F1-score
        target_f1 = float(os.getenv("TARGET_F1_SCORE", "0.97"))
        if results['f1_score'] < target_f1:
            logger.warning(f"[ADVERTENCIA] El modelo no alcanza el F1-score objetivo de {target_f1}")
            logger.warning(f"   F1-score actual: {results['f1_score']:.4f}")
        else:
            logger.info(f"[EXITO] Modelo cumple el objetivo de F1-score > {target_f1}")
        
        # 7. Opcionalmente, crear un modelo XGBoost para comparación
        # Aplanar X_train para XGBoost
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        
        # Entrenar XGBoost
        xgb_model = model_builder.build_xgboost_model(X_train_flat, y_train[:, 0])
        
        # Evaluar XGBoost
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        xgb_preds = xgb_model.predict(X_test_flat)
        xgb_f1 = f1_score(y_test[:, 0], xgb_preds)
        
        logger.info(f"XGBoost F1-score: {xgb_f1:.4f} (vs LSTM: {results['f1_score']:.4f})")
        
        # Guardar XGBoost
        joblib.dump(xgb_model, f"./models/xgb_model.pkl")
        
        # 8. Resumen final
        if results['f1_score'] >= target_f1:
            logger.info("[EXITO] ENTRENAMIENTO EXITOSO: Modelo listo para producción")
            return True
        else:
            logger.warning("[ADVERTENCIA] ENTRENAMIENTO INCOMPLETO: El modelo no alcanzó el objetivo de precisión")
            return False
            
    except Exception as e:
        logger.error(f"Error en el proceso de entrenamiento: {str(e)}")
        return False

if __name__ == "__main__":
    main()