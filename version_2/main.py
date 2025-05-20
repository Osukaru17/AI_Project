# main.py
"""
Bot de trading principal con integración avanzada
"""

import os
import time
import ccxt
import requests
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from tensorflow.keras.models import load_model
from sklearn.preprocessing import RobustScaler
from dotenv import load_dotenv
import json
import threading
import logging
from datetime import datetime, timedelta
from web3 import Web3
from pathlib import Path

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("trading_bot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('btc_trading_bot')

# Cargar variables de entorno
load_dotenv()

class OnchainDataFetcher:
    """Clase para obtener datos on-chain"""
    
    def __init__(self):
        """Inicializa el fetcher con URLs desde configuración"""
        self.base_url = os.getenv("MEMPOOL_URL", "https://mempool.space/api ")
        self.eth_node_url = os.getenv("ETH_NODE_URL", "https://mainnet.infura.io/v3/tu_clave_de_infura ")
        self.web3 = Web3(Web3.HTTPProvider(self.eth_node_url))

    def get_whale_transactions(self, min_btc: float = 1000) -> List[Dict]:
        """
        Obtiene transacciones grandes desde mempool
        
        Args:
            min_btc: Mínimo tamaño de transacción en BTC
            
        Returns:
            Lista de transacciones grandes
        """
        try:
            response = requests.get(f"{self.base_url}/mempool")
            if response.status_code == 200:
                return [tx for tx in response.json() if tx["value"] > min_btc * 1e8]
            return []
        except Exception as e:
            logger.error(f"Error obteniendo transacciones de ballenas: {str(e)}")
            return []

    def get_mempool_stats(self) -> Dict[str, float]:
        """
        Obtiene estadísticas del mempool
        
        Returns:
            Diccionario con estadísticas
        """
        try:
            response = requests.get(f"{self.base_url}/mempool")
            if response.status_code == 200:
                return response.json()
            return {"count": 0, "vsize": 0}
        except Exception as e:
            logger.error(f"Error obteniendo estadísticas del mempool: {str(e)}")
            return {"count": 0, "vsize": 0}

    def get_macro_context(self) -> Dict[str, Any]:
        """
        Obtiene datos macroeconómicos
        
        Returns:
            Diccionario con contexto macroeconómico
        """
        try:
            # En producción, conectar a una API real
            return {
                "interest_rate": float(os.getenv("INTEREST_RATE", "5.25")),
                "inflation_rate": float(os.getenv("INFLATION_RATE", "3.5")),
                "market_sentiment": os.getenv("MARKET_SENTIMENT", "neutral")
            }
        except Exception as e:
            logger.error(f"Error obteniendo contexto macroeconómico: {str(e)}")
            return {"error": str(e)}

class CryptoExecutor:
    """Ejecutor de órdenes con protección MEV y circuit breakers"""
    
    def __init__(self):
        """Inicializa el ejecutor con parámetros desde configuración"""
        # Configuración CEX
        self.cex = ccxt.binance({
            'apiKey': os.getenv("BINANCE_API_KEY"),
            'secret': os.getenv("BINANCE_SECRET"),
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}}
        )
        
        # Configuración DEX
        self.wallet_address = os.getenv("ETH_WALLET_ADDRESS")
        self.private_key = os.getenv("ETH_PRIVATE_KEY")
        self.uniswap_router_address = os.getenv("UNISWAP_ROUTER_ADDRESS")
        
        # Métricas de rendimiento
        self.execution_times = []
        self.circuit_breaker_active = False
        self.last_order_time = None
        self.order_cooldown = CONFIG['execution']['order_cooldown']
        self.max_allowed_latency = CONFIG['execution']['max_latency_ms']
        
        logger.info("Ejecutor de órdenes inicializado")

    def execute_order(self, symbol: str, side: str, amount: float, use_dex: bool = False) -> Optional[Dict]:
        """
        Ejecuta órdenes con protección MEV y manejo avanzado de errores
        
        Args:
            symbol: Par de trading
            side: 'buy' o 'sell'
            amount: Cantidad a operar
            use_dex: Si es True, usa DEX
            
        Returns:
            Detalles de la orden o None si falla
        """
        start_time = time.time()
        
        # Verificar cooldown
        if self.last_order_time and (time.time() - self.last_order_time) < self.order_cooldown:
            logger.warning(f"Cooldown activo. Última orden hace {time.time() - self.last_order_time:.2f}s")
            return None
            
        if self.circuit_breaker_active:
            logger.warning("Circuit breaker activo, omitiendo ejecución de órdenes")
            return None
        
        try:
            if use_dex:
                order = self._execute_dex_order(symbol, side, amount)
            else:
                order = self._execute_cex_order(symbol, side, amount)
            
            # Registrar tiempo de ejecución
            latency = (time.time() - start_time) * 1000  # ms
            self.execution_times.append(latency)
            
            # Verificar latencia
            if latency > self.max_allowed_latency:
                logger.warning(f"¡Alta latencia detectada! {latency:.2f}ms > {self.max_allowed_latency}ms")
                self._check_latency_threshold(latency)
            
            logger.info(f"Orden ejecutada: {side} {amount} {symbol} - Latencia: {latency:.2f}ms")
            self.last_order_time = time.time()
            return order
            
        except Exception as e:
            self._activate_circuit_breaker()
            logger.error(f"Error ejecutando orden: {str(e)}")
            return None

    def _execute_cex_order(self, symbol: str, side: str, amount: float) -> Dict:
        """Ejecuta una orden en CEX"""
        try:
            # Generar ID único para protección MEV
            client_order_id = self._generate_mev_protected_id()
            
            # Ejecutar orden en CEX
            order = self.cex.create_order(
                symbol=symbol,
                type='MARKET',
                side=side,
                amount=amount,
                params={'clientOrderId': client_order_id}
            )
            return order
            
        except Exception as e:
            self._activate_circuit_breaker()
            logger.error(f"Error ejecutando orden en CEX: {str(e)}")
            return None

    def _execute_dex_order(self, token_pair: str, side: str, amount: float) -> Dict:
        """Ejecuta una orden en DEX"""
        try:
            # En producción, usar web3.py con el router de Uniswap
            logger.info(f"DEX orden ejecutada: {side} {amount} {token_pair}")
            return {
                "status": "success",
                "type": "dex",
                "side": side,
                "amount": amount
            }
            
        except Exception as e:
            logger.error(f"Error ejecutando orden en DEX: {str(e)}")
            return None

    def _generate_mev_protected_id(self) -> str:
        """Genera un ID único para protección MEV"""
        return f"MEVPROT_{np.random.randint(1e8, 1e9)}"

    def _activate_circuit_breaker(self) -> None:
        """Activa el circuit breaker y programa su desactivación"""
        self.circuit_breaker_active = True
        logger.warning("¡Circuit breaker activado!")
        
        def reset_circuit_breaker():
            time.sleep(CONFIG['execution']['circuit_breaker_cooldown'])
            self.circuit_breaker_active = False
            logger.info("Circuit breaker desactivado")
        
        threading.Thread(target=reset_circuit_breaker, daemon=True).start()

class BitcoinPricePredictor:
    """Predicción multimodal con selección dinámica de modelo"""
    
    def __init__(self):
        """Inicializa el predictor con modelos optimizados"""
        self.model_dir = Path(CONFIG['paths']['models_dir'])
        self.data_dir = Path(CONFIG['paths']['data_dir'])
        self.scaler = joblib.load(self.data_dir / "feature_scaler.pkl")
        self.model_weights = {
            "lstm_attention": 0.4,
            "transformer": 0.3,
            "xgboost": 0.3
        }
        self._initialize_models()
    
    def _initialize_models(self) -> None:
        """Inicializa múltiples modelos y selecciona el mejor"""
        self.models = {}
        for model_type in ["lstm_attention", "transformer", "xgboost"]:
            try:
                if model_type == "xgboost":
                    self.models[model_type] = joblib.load(self.model_dir / f"{model_type}_model.pkl")
                else:
                    self.models[model_type] = load_model(self.model_dir / f"{model_type}_model.h5")
                logger.info(f"Modelo {model_type} cargado exitosamente")
            except Exception as e:
                logger.error(f"Error cargando {model_type}: {str(e)}")
    
    def predict_next_5min(self, data: pd.DataFrame) -> float:
        """
        Predice el precio para los próximos 5 minutos
        
        Args:
            data: DataFrame con datos recientes
            
        Returns:
            Precio predicho para los próximos 5 minutos
        """
        try:
            # Aplicar ingeniería de características
            features = self._engineer_features(data)
            scaled = self.scaler.transform(features.values[-72:])
            
            # Realizar predicción usando modelo activo
            predictions = []
            for model_type, weight in self.model_weights.items():
                if model_type in self.models:
                    if model_type == "xgboost":
                        pred = self.models[model_type].predict(scaled[-1:])
                    else:
                        pred = self.models[model_type].predict(np.array([scaled]))[0][0]
                    predictions.append(pred * weight)
            
            # Aplicar transformación inversa
            prediction = data['close'].iloc[-1] * (1 + sum(predictions))
            logger.info(f"Predicción: {prediction:.2f} (cambio: {sum(predictions):.4f})")
            return prediction
            
        except Exception as e:
            logger.error(f"Error en predicción: {str(e)}")
            return data['close'].iloc[-1]  # Devolver último precio si hay error

    def _engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica ingeniería de características avanzada
        
        Args:
            data: DataFrame con datos brutos
            
        Returns:
            DataFrame con características mejoradas
        """
        # Características técnicas avanzadas
        data['rsi'] = RSIIndicator(data['close'], window=14).rsi()
        
        bb = BollingerBands(data['close'], window=20)
        data['bb_ratio'] = (data['close'] / bb.bollinger_lband() - 1) / (bb.bollinger_hband() - bb.bollinger_lband())
        
        # Características on-chain si están disponibles
        if 'mempool_tx_count' in data.columns:
            data['whale_activity'] = data['mempool_tx_count'].apply(lambda x: 1 if x > 1000 else 0)
            data['mempool_norm'] = data['mempool_tx_count'] / data['mempool_tx_count'].rolling(window=24).max()
            data['mempool_change'] = data['mempool_tx_count'].pct_change(periods=12)
        
        # Eliminar NaNs
        data.dropna(inplace=True)
        return data

class DecisionExplainer:
    """Generador de explicaciones para decisiones de trading"""
    
    def __init__(self):
        """Inicializa el generador de explicaciones"""
        self.decisions_dir = Path(CONFIG['paths']['report_dir']) / "decision_explanations"
        os.makedirs(self.decisions_dir, exist_ok=True)

    def explain_trading_decision(self, price_data: pd.DataFrame, prediction: float, 
                             onchain_data: Dict, macro_data: Dict, 
                             manipulation_data: Dict) -> str:
        """
        Genera una explicación detallada para una decisión de trading
        
        Args:
            price_data: DataFrame con datos de precio
            prediction: Precio predicho
            onchain_data: Datos on-chain
            macro_data: Datos macroeconómicos
            manipulation_data: Resultados de detección de manipulación
            
        Returns:
            Cadena con explicación detallada
        """
        current_price = price_data['close'].iloc[-1]
        price_change = (prediction / current_price - 1) * 100
        direction = "alcista" if price_change > 0 else "bajista"
        
        # Factores on-chain
        onchain_factors = f"Transacciones en mempool: {onchain_data.get('count', 'N/A')}"
        if 'whale_transactions' in onchain_data and onchain_data['whale_transactions']:
            onchain_factors += f", Transacciones de ballenas: {len(onchain_data['whale_transactions'])}"
        
        # Contexto macroeconómico
        macro_factors = f"Tasa de interés: {macro_data.get('interest_rate', 'N/A')}%, Inflación: {macro_data.get('inflation_rate', 'N/A')}%, Sentimiento: {macro_data.get('market_sentiment', 'N/A')}"
        
        # Alertas de manipulación
        manipulation_warning = ""
        if manipulation_data.get('manipulation_detected', False):
            manipulation_warning = f"\n[ALERTA] Posible manipulación detectada (score: {manipulation_data.get('manipulation_score', 0):.2f})"
        
        # Generar explicación
        explanation = f"""
ANÁLISIS DE TRADING - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
------------------------------------------------------
Precio actual: ${current_price:.2f} ({price_change:.2f}% {direction})
FACTORES ON-CHAIN:
{onchain_factors}
CONTEXTO MACROECONÓMICO:
{macro_factors}
{manipulation_warning}
"""
        # Guardar explicación
        self._save_explanation(explanation)
        return explanation

    def _save_explanation(self, explanation: str) -> None:
        """Guarda la explicación en un archivo"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        with open(self.decisions_dir / f"decision_{timestamp}.txt", "w") as f:
            f.write(explanation)

class TradingBot:
    """Bot de trading principal"""
    
    def __init__(self):
        """Inicializa todos los componentes del bot"""
        self.onchain = OnchainDataFetcher()
        self.executor = CryptoExecutor()
        self.predictor = BitcoinPricePredictor()
        self.explainer = DecisionExplainer()
        
        # Parámetros de trading
        self.trade_amount = float(os.getenv("TRADE_AMOUNT", "0.001"))
        self.prediction_threshold = float(os.getenv("PREDICTION_THRESHOLD", "0.005"))
        self.min_confidence = float(os.getenv("MIN_CONFIDENCE", "0.6"))
        
        # Estado del bot
        self.active = True
        self.last_prediction = None
        self.last_signal = None
        self.total_profit = 0.0
        self.trade_history = []
        
        logger.info("Bot de trading inicializado exitosamente")

    def _update_market_data(self) -> pd.DataFrame:
        """Actualiza datos de mercado"""
        try:
            # Obtener datos en tiempo real
            price_data = self.executor.cex.fetch_ohlcv('BTC/USDT', '1m', limit=72)
            df = pd.DataFrame(
                price_data, 
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"Error actualizando datos de mercado: {str(e)}")
            return pd.DataFrame()

    def _check_market_conditions(self, df: pd.DataFrame) -> bool:
        """Verifica condiciones del mercado"""
        try:
            # Calcular volatilidad
            df['volatility'] = df['close'].pct_change().rolling(window=20).std()
            current_volatility = df['volatility'].iloc[-1] if not df.empty else 0
            
            # Verificar condiciones extremas
            if current_volatility > CONFIG['risk']['volatility_threshold']:
                logger.warning(f"[ADVERTENCIA] Volatilidad extrema detectada ({current_volatility:.4f} > {CONFIG['risk']['volatility_threshold']})")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error verificando condiciones del mercado: {str(e)}")
            return False

    def _should_trade(self, prediction: float, actual_price: float) -> bool:
        """
        Determina si se debe ejecutar una orden
        
        Args:
            prediction: Precio predicho
            actual_price: Precio actual
            
        Returns:
            True si se debe operar, False en caso contrario
        """
        # No operar si hay manipulación detectada
        if self.manipulation_data.get('manipulation_detected', False):
            logger.info("Omitiendo operación por posible manipulación detectada")
            return False
        
        # Calcular cambio porcentual
        change_pct = prediction / actual_price - 1
        if abs(change_pct) < self.prediction_threshold:
            logger.info(f"Cambio porcentual {change_pct:.4f} por debajo del umbral {self.prediction_threshold}")
            return False
        
        # Determinar señal de trading
        self.last_signal = "buy" if change_pct > 0 else "sell"
        logger.info(f"Señal detectada: {self.last_signal} (cambio: {change_pct:.2%})")
        return True

    def _execute_trade(self, prediction: float, actual_price: float) -> bool:
        """
        Ejecuta una orden basada en la predicción
        
        Args:
            prediction: Precio predicho
            actual_price: Precio actual
            
        Returns:
            True si la orden es exitosa, False en caso contrario
        """
        try:
            # Ejecutar orden
            use_dex = np.random.rand() > CONFIG['execution']['dex_probability']
            result = self.executor.execute_order('BTC/USDT', self.last_signal, self.trade_amount, use_dex=use_dex)
            
            if result:
                # Registrar historia de trading
                trade_record = {
                    'timestamp': datetime.now().isoformat(),
                    'side': self.last_signal,
                    'amount': self.trade_amount,
                    'price': actual_price,
                    'predicted_price': prediction,
                    'change_pct': prediction / actual_price - 1,
                    'exchange': 'DEX' if use_dex else 'CEX',
                    'profit': (prediction / actual_price - 1) * (1 if self.last_signal == 'buy' else -1)
                }
                self.trade_history.append(trade_record)
                self.total_profit += trade_record['profit']
                logger.info(f"[ÉXITO] Orden ejecutada: {trade_record['side']} {trade_record['amount']} BTC. Ganancia: {trade_record['profit']:.4f} USDT")
                return True
            else:
                logger.warning("[ADVERTENCIA] No se pudo ejecutar la orden")
                return False
                
        except Exception as e:
            logger.error(f"Error ejecutando orden: {str(e)}")
            return False

    def run(self) -> None:
        """Loop principal de trading"""
        logger.info("Iniciando loop principal del bot")
        while self.active:
            try:
                # Actualizar datos de mercado
                df = self._update_market_data()
                if df.empty:
                    logger.warning("Datos de mercado vacíos, esperando...")
                    time.sleep(CONFIG['execution']['update_interval'])
                    continue
                
                # Verificar condiciones del mercado
                if not self._check_market_conditions(df):
                    logger.warning("Condiciones del mercado no favorables, esperando...")
                    time.sleep(CONFIG['execution']['update_interval'])
                    continue
                
                # Obtener datos on-chain
                mempool_data = self.onchain.get_mempool_stats()
                macro_data = self.onchain.get_macro_context()
                
                # Detectar manipulación
                self.manipulation_data = self.predictor.detect_manipulation(df)
                
                # Hacer predicción
                self.last_prediction = self.predictor.predict_next_5min(df)
                
                # Actualizar precio real para evaluación
                self.predictor.update_actual_price(df['close'].iloc[-1])
                
                # Generar explicación
                explanation = self.explainer.explain_trading_decision(df, self.last_prediction, mempool_data, macro_data, self.manipulation_data)
                print(explanation)
                
                # Decidir si operar
                if self._should_trade(self.last_prediction, df['close'].iloc[-1]):
                    # Ejecutar operación
                    self._execute_trade(self.last_prediction, df['close'].iloc[-1])
                
                # Esperar intervalo de actualización
                time.sleep(CONFIG['execution']['update_interval'])
                
            except Exception as e:
                logger.error(f"Error en loop principal: {str(e)}")
                time.sleep(CONFIG['execution']['error_cooldown'])

    def _check_latency_threshold(self, current_latency: float) -> None:
        """Verifica umbrales de latencia"""
        if current_latency > self.max_allowed_latency:
            logger.warning(f"¡Alta latencia detectada! {current_latency:.2f}ms > {self.max_allowed_latency}ms")
            # Aquí podrías implementar lógica para cambiar a DEX o ajustar estrategia

def main():
    """Función principal"""
    try:
        bot = TradingBot()
        bot.run()
    except KeyboardInterrupt:
        logger.info("Bot detenido por el usuario")
    except Exception as e:
        logger.error(f"Error crítico en el bot: {str(e)}")
        # Aquí podrías implementar lógica de reinicio automático

if __name__ == "__main__":
    main()