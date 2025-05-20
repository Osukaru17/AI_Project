# train_model.py
"""
Entrenamiento de modelo predictivo para precios de Bitcoin
Versión optimizada con mejores prácticas de desarrollo y ML
"""

# --- Librerías estándar ---
import os
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple, Optional, List

# --- Librerías de terceros ---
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
from sklearn.metrics import f1_score, precision_score, recall_score, mean_squared_error, mean_absolute_error
import optuna
from optuna.integration import TFKerasPruningCallback
import matplotlib.pyplot as plt
import yaml
import joblib
import xgboost as xgb
import ccxt
import requests

# --- Configuración inicial ---
# Cargar configuración desde archivo YAML
with open('config.yaml', 'r') as f:
    CONFIG = yaml.safe_load(f)

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(CONFIG['paths']['log_file']),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('btc_model_training')

class DataProcessor:
    """Clase para procesamiento de datos con configuración dinámica"""
    
    def __init__(self):
        """Inicializa el procesador de datos con configuración desde YAML"""
        self.data_dir = CONFIG['paths']['data_dir']
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Configuración de la API de Binance
        self.exchange = ccxt.binance({
            'apiKey': os.getenv("BINANCE_API_KEY"),
            'secret': os.getenv("BINANCE_SECRET"),
            'enableRateLimit': True
        })
        
        # Parámetros de descarga
        self.days_back = CONFIG['data']['historical_days']
        self.start_date = (datetime.now() - timedelta(days=self.days_back)).strftime('%Y-%m-%d')
        self.mempool_url = CONFIG['data'].get('mempool_url', 'https://mempool.space/api ')

    def download_historical_data(self, symbol: str = 'BTC/USDT', 
                              timeframe: str = '1m') -> Optional[pd.DataFrame]:
        """
        Descarga datos históricos OHLCV desde Binance
        
        Args:
            symbol: Símbolo de trading (default: BTC/USDT)
            timeframe: Marco temporal (default: 1m)
            
        Returns:
            DataFrame con datos históricos o None si falla
        """
        logger.info(f"Descargando datos históricos para {symbol}, {timeframe}, {self.days_back} días")
        try:
            since = int((datetime.now() - timedelta(days=self.days_back)).timestamp() * 1000)
            
            # Descargar datos OHLCV
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            
            # Convertir a DataFrame
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Guardar datos
            csv_file = f"{self.data_dir}/{symbol.replace('/','_')}_{timeframe}_{self.days_back}d.csv"
            df.to_csv(csv_file)
            logger.info(f"Datos guardados en {csv_file}: {len(df)} registros")
            return df
            
        except ccxt.NetworkError as e:
            logger.error(f"Error de red al descargar datos: {str(e)}")
            return None
        except ccxt.ExchangeError as e:
            logger.error(f"Error en la API de Binance: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Error inesperado: {str(e)}", exc_info=True)
            return None

    def fetch_onchain_data(self) -> Optional[pd.DataFrame]:
        """
        Descarga datos on-chain desde Mempool.space (simulado en este ejemplo)
        
        Returns:
            DataFrame con datos on-chain o None si falla
        """
        logger.info("Descargando datos on-chain...")
        try:
            days_back = CONFIG['data']['onchain_days']
            dates = pd.date_range(
                end=datetime.now(),
                periods=days_back * 24,  # Datos por hora
                freq='H'
            )
            
            # Simular datos onchain
            onchain_data = pd.DataFrame(index=dates)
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

    def combine_datasets(self, price_data: pd.DataFrame, 
                        onchain_data: pd.DataFrame) -> pd.DataFrame:
        """
        Combina datos de precio y on-chain con manejo adecuado de fechas
        
        Args:
            price_data: DataFrame con datos de precio
            onchain_data: DataFrame con datos on-chain
            
        Returns:
            DataFrame combinado
        """
        logger.info("Combinando datasets...")
        try:
            # Asegurar que ambos tengan el mismo índice de tiempo
            combined = price_data.copy()
            
            # Reindexar datos on-chain para que coincidan con price_data
            onchain_resampled = onchain_data.resample('1T').ffill()
            
            # Unir datasets
            combined = combined.join(onchain_resampled, how='left')
            
            # Llenar valores NaN usando forward fill
            combined.fillna(method='ffill', inplace=True)
            
            return combined
            
        except Exception as e:
            logger.error(f"Error combinando datasets: {str(e)}")
            return combined  # Devolver lo que se tenga

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica ingeniería de características técnicas y on-chain
        
        Args:
            df: DataFrame con datos básicos
            
        Returns:
            DataFrame con características adicionales
        """
        logger.info("Aplicando ingeniería de características...")
        try:
            # Configuración de ventanas
            rsi_window = CONFIG['features']['rsi_window']
            bollinger_window = CONFIG['features']['bollinger_window']
            macd_fast = CONFIG['features']['macd_fast']
            macd_slow = CONFIG['features']['macd_slow']
            momentum_window = CONFIG['features']['momentum_window']
            
            # Características técnicas
            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=rsi_window).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=rsi_window).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['ma20'] = df['close'].rolling(window=bollinger_window).mean()
            df['std20'] = df['close'].rolling(window=bollinger_window).std()
            df['bollinger_upper'] = df['ma20'] + 2 * df['std20']
            df['bollinger_lower'] = df['ma20'] - 2 * df['std20']
            df['bollinger_width'] = (df['bollinger_upper'] - df['bollinger_lower']) / df['ma20']
            
            # MACD
            df['ma12'] = df['close'].rolling(window=macd_fast).mean()
            df['ma26'] = df['close'].rolling(window=macd_slow).mean()
            df['macd'] = df['ma12'] - df['ma26']
            df['signal_line'] = df['macd'].rolling(window=9).mean()
            df['macd_hist'] = df['macd'] - df['signal_line']
            
            # Momentum
            df['momentum'] = df['close'].pct_change(periods=momentum_window)
            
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

    def prepare_data_for_training(self, df: pd.DataFrame, 
                               sequence_length: int = 72) -> Tuple[Any, ...]:
        """
        Prepara los datos para el entrenamiento del modelo con validación cruzada
        
        Args:
            df: DataFrame con características
            sequence_length: Longitud de las secuencias para LSTM
            
        Returns:
            Tupla con conjuntos de entrenamiento, validación y test
        """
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
            
            # Crear secuencias
            X, y = [], []
            for i in range(len(df_scaled) - sequence_length):
                X.append(df_scaled.iloc[i:i+sequence_length].values)
                y.append(df[target_columns].iloc[i+sequence_length].values)
                
            X = np.array(X)
            y = np.array(y)
            
            # División temporal con validación cruzada
            tscv = TimeSeriesSplit(n_splits=CONFIG['training']['cv_splits'])
            
            # Usamos la última división para entrenamiento
            splits = list(tscv.split(X))
            train_idx, val_idx = splits[-1]  # Última división para validación final
            
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]
            
            # El test set será un porcentaje fijo del final
            test_size = CONFIG['training']['test_size']
            test_split = int(len(X) * (1 - test_size))
            X_test, y_test = X[test_size:], y[test_size:]
            
            logger.info(f"Preparación completada: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")
            
            # Guardar el scaler para uso futuro
            joblib.dump(scaler, f"{self.data_dir}/feature_scaler.pkl")
            
            return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler
            
        except Exception as e:
            logger.error(f"Error preparando datos: {str(e)}")
            return (None, None), (None, None), (None, None), None

class ModelBuilder:
    """Clase para construcción y optimización de modelos"""
    
    def __init__(self):
        """Inicializa el constructor de modelos"""
        self.models = {}
        
    def build_lstm_attention_model(self, input_shape: Tuple[int, int]) -> tf.keras.Model:
        """
        Construye un modelo LSTM con mecanismo de atención
        
        Args:
            input_shape: Forma de entrada (sequence_length, num_features)
            
        Returns:
            Modelo Keras compilado
        """
        logger.info(f"Construyendo modelo LSTM con atención. Input shape={input_shape}")
        
        # Input
        inputs = Input(shape=input_shape)
        
        # Primera capa LSTM bidireccional
        lstm_out = Bidirectional(LSTM(256, return_sequences=True))(inputs)
        lstm_out = Dropout(CONFIG['model']['dropout_rate'])(lstm_out)
        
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
            optimizer=Adam(learning_rate=CONFIG['training']['learning_rate']),
            loss={
                'direction': 'binary_crossentropy',
                'change_pct': 'mse'
            },
            metrics={
                'direction': 'accuracy',
                'change_pct': 'mae'
            },
            loss_weights=CONFIG['training']['loss_weights']
        )
        
        self.models['lstm_attention'] = model
        return model

    def build_cnn_lstm_model(self, input_shape: Tuple[int, int]) -> tf.keras.Model:
        """
        Construye un modelo híbrido CNN-LSTM
        
        Args:
            input_shape: Forma de entrada (sequence_length, num_features)
            
        Returns:
            Modelo Keras compilado
        """
        logger.info(f"Construyendo modelo CNN-LSTM. Input shape={input_shape}")
        
        # Input
        inputs = Input(shape=input_shape)
        
        # Capas CNN para extracción de patrones
        conv1 = Conv1D(filters=64, kernel_size=3, padding='same', activation='relu')(inputs)
        conv1 = BatchNormalization()(conv1)
        conv2 = Conv1D(filters=128, kernel_size=3, padding='same', activation='relu')(conv1)
        conv2 = BatchNormalization()(conv2)
        
        # LSTM
        lstm_out = Bidirectional(LSTM(128, return_sequences=False))(conv2)
        lstm_out = Dropout(CONFIG['model']['dropout_rate'])(lstm_out)
        
        # Salidas
        output_direction = Dense(1, activation='sigmoid', name='direction')(lstm_out)
        output_change = Dense(1, activation='linear', name='change_pct')(lstm_out)
        
        # Crear y compilar modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=CONFIG['training']['learning_rate']),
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

    def build_xgboost_model(self, X_train_flat: np.ndarray, 
                           y_train_direction: np.ndarray) -> xgb.XGBClassifier:
        """
        Construye y entrena un modelo XGBoost
        
        Args:
            X_train_flat: Datos de entrenamiento aplanados
            y_train_direction: Etiquetas de dirección
            
        Returns:
            Modelo XGBoost entrenado
        """
        logger.info("Construyendo modelo XGBoost")
        
        # Configuración desde YAML
        params = CONFIG['xgboost']['params']
        
        # Entrenar modelo
        model = xgb.XGBClassifier(**params)
        model.fit(X_train_flat, y_train_direction)
        
        self.models['xgboost'] = model
        return model

    def optimize_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray, 
                               X_val: np.ndarray, y_val: np.ndarray) -> Tuple[tf.keras.Model, Dict]:
        """
        Optimiza hiperparámetros usando Optuna
        
        Args:
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            X_val: Datos de validación
            y_val: Etiquetas de validación
            
        Returns:
            Tupla con modelo optimizado y mejores parámetros
        """
        logger.info("Optimizando hiperparámetros con Optuna")
        
        # Definir objetivo para Optuna
        def objective(trial):
            # Sugerir hiperparámetros
            params = {
                'lstm_units': trial.suggest_int('lstm_units', 64, 256, log=True),
                'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64])
            }
            
            # Construir modelo
            model = self._build_trial_model(X_train.shape[1:], params)
            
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
                epochs=CONFIG['optuna']['epochs'],
                batch_size=params['batch_size'],
                callbacks=callbacks,
                verbose=0
            )
            
            # Retornar métrica de validación
            return history.history['val_direction_accuracy'][-1]
        
        # Crear estudio Optuna
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=CONFIG['optuna']['trials'])
        
        # Obtener mejores hiperparámetros
        best_params = study.best_params
        logger.info(f"Mejores hiperparámetros: {best_params}")
        
        # Construir modelo final con los mejores parámetros
        final_model = self._build_trial_model(X_train.shape[1:], best_params)
        self.models['optimized_lstm'] = final_model
        return final_model, best_params

    def _build_trial_model(self, input_shape: Tuple[int, int], 
                          params: Dict[str, Any]) -> tf.keras.Model:
        """
        Helper para construir modelos durante la optimización
        
        Args:
            input_shape: Forma de entrada
            params: Diccionario con hiperparámetros
            
        Returns:
            Modelo Keras compilado
        """
        inputs = Input(shape=input_shape)
        
        # Capas LSTM
        lstm_out = Bidirectional(LSTM(params['lstm_units'], return_sequences=True))(inputs)
        lstm_out = Dropout(params['dropout_rate'])(lstm_out)
        lstm_out = Bidirectional(LSTM(params['lstm_units'] // 2, return_sequences=True))(lstm_out)
        
        # Atención
        attention = Dense(1, activation='tanh')(lstm_out)
        attention = tf.squeeze(attention, axis=-1)
        attention_weights = tf.nn.softmax(attention)
        context = tf.reduce_sum(lstm_out * tf.expand_dims(attention_weights, axis=-1), axis=1)
        
        # Salidas
        output_direction = Dense(1, activation='sigmoid', name='direction')(context)
        output_change = Dense(1, activation='linear', name='change_pct')(context)
        
        # Compilar modelo
        model = Model(inputs=inputs, outputs=[output_direction, output_change])
        model.compile(
            optimizer=Adam(learning_rate=params['learning_rate']),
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
    """Clase para entrenamiento y evaluación de modelos"""
    
    def __init__(self):
        """Inicializa el entrenador con directorio de modelos"""
        self.model_dir = CONFIG['paths']['models_dir']
        os.makedirs(self.model_dir, exist_ok=True)
        
    def train_model(self, model: tf.keras.Model, X_train: np.ndarray, 
                   y_train: np.ndarray, X_val: np.ndarray, 
                   y_val: np.ndarray) -> tf.keras.callbacks.History:
        """
        Entrena el modelo con early stopping
        
        Args:
            model: Modelo Keras a entrenar
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            X_val: Datos de validación
            y_val: Etiquetas de validación
            
        Returns:
            Historial de entrenamiento
        """
        logger.info(f"Entrenando modelo: epochs={CONFIG['training']['epochs']}, "
                   f"batch_size={CONFIG['training']['batch_size']}")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_direction_loss',
                patience=CONFIG['training']['early_stopping_patience'],
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_direction_loss',
                factor=0.5,
                patience=CONFIG['training']['lr_reduce_patience'],
                min_lr=1e-6
            )
        ]
        
        # Entrenar
        start_time = time.time()
        history = model.fit(
            X_train, [y_train[:, 0], y_train[:, 1]],
            validation_data=(X_val, [y_val[:, 0], y_val[:, 1]]),
            epochs=CONFIG['training']['epochs'],
            batch_size=CONFIG['training']['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        training_time = time.time() - start_time
        logger.info(f"Entrenamiento completado en {training_time:.2f} segundos")
        
        # Guardar gráficos de entrenamiento
        self._plot_training_history(history)
        return history

    def evaluate_model(self, model: tf.keras.Model, X_test: np.ndarray, 
                      y_test: np.ndarray) -> Dict[str, float]:
        """
        Evalúa el modelo en el conjunto de test
        
        Args:
            model: Modelo Keras entrenado
            X_test: Datos de test
            y_test: Etiquetas de test
            
        Returns:
            Diccionario con métricas de evaluación
        """
        logger.info("Evaluando modelo...")
        
        # Predecir
        y_pred = model.predict(X_test)
        y_pred_direction = (y_pred[0] > 0.5).astype(int)
        
        # Métricas de clasificación (dirección)
        f1 = f1_score(y_test[:, 0], y_pred_direction.flatten())
        precision = precision_score(y_test[:, 0], y_pred_direction.flatten())
        recall = recall_score(y_test[:, 0], y_pred_direction.flatten())
        
        # Métricas de regresión (cambio porcentual)
        mse = mean_squared_error(y_test[:, 1], y_pred[1].flatten())
        mae = mean_absolute_error(y_test[:, 1], y_pred[1].flatten())
        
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

    def save_model(self, model: tf.keras.Model, model_name: str = "modelo_btc_lstm_attention") -> str:
        """
        Guarda el modelo entrenado en formato SavedModel
        
        Args:
            model: Modelo Keras a guardar
            model_name: Nombre base para el modelo
            
        Returns:
            Ruta donde se guardó el modelo
        """
        logger.info(f"Guardando modelo como {model_name}")
        
        # Guardar modelo en formato SavedModel
        model_path = f"{self.model_dir}/{model_name}"
        model.save(model_path, save_format="tf")
        logger.info(f"Modelo guardado en {model_path}")
        
        # Guardar también arquitectura como JSON
        model_config = model.to_json()
        with open(f"{self.model_dir}/{model_name}_architecture.json", "w") as f:
            f.write(model_config)
            
        return model_path

    def _plot_training_history(self, history: tf.keras.callbacks.History) -> None:
        """
        Genera gráficos de pérdida y métricas durante el entrenamiento
        
        Args:
            history: Historial de entrenamiento de Keras
        """
        plt.figure(figsize=(12, 8))
        
        # Gráfico de pérdida de dirección
        plt.subplot(2, 2, 1)
        plt.plot(history.history['direction_loss'])
        plt.plot(history.history['val_direction_loss'])
        plt.title('Pérdida de Dirección')
        plt.ylabel('Pérdida')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='upper right')
        
        # Gráfico de precisión de dirección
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

def main() -> bool:
    """
    Función principal para el entrenamiento del modelo
    
    Returns:
        True si el entrenamiento es exitoso, False en caso contrario
    """
    logger.info("=== INICIANDO ENTRENAMIENTO DEL MODELO ===")
    
    try:
        # 1. Preparar datos
        data_processor = DataProcessor()
        
        # Descargar datos históricos
        price_data = data_processor.download_historical_data()
        
        # Descargar datos on-chain
        onchain_data = data_processor.fetch_onchain_data()
        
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
        
        # 3. Entrenar modelo
        trainer = ModelTrainer()
        history = trainer.train_model(model, X_train, y_train, X_val, y_val)
        
        # 4. Evaluar modelo
        results = trainer.evaluate_model(model, X_test, y_test)
        
        # 5. Guardar modelo
        model_path = trainer.save_model(model)
        
        # 6. Verificar si cumple objetivo de F1-score
        target_f1 = CONFIG['training']['target_f1']
        if results['f1_score'] < target_f1:
            logger.warning(f"[ADVERTENCIA] El modelo no alcanza el F1-score objetivo de {target_f1}")
            logger.warning(f"  F1-score actual: {results['f1_score']:.4f}")
        else:
            logger.info(f"[ÉXITO] Modelo cumple el objetivo de F1-score > {target_f1}")
        
        # 7. Opcionalmente, crear un modelo XGBoost para comparación
        if CONFIG['xgboost']['enabled']:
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
            logger.info("[ÉXITO] ENTRENAMIENTO EXITOSO: Modelo listo para producción")
            return True
        else:
            logger.warning("[ADVERTENCIA] ENTRENAMIENTO INCOMPLETO: El modelo no alcanzó el objetivo de precisión")
            return False
            
    except Exception as e:
        logger.error(f"Error en el proceso de entrenamiento: {str(e)}", exc_info=True)
        return False

if __name__ == "__main__":
    main()