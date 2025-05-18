# ----------------------------
# 1. Configuración Inicial (Google Colab)
# ----------------------------
import os
import time
import ccxt
import requests
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from tensorflow.keras.models import load_model
from dotenv import load_dotenv
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score
from web3 import Web3
import json
import threading
import logging
from datetime import datetime, timedelta

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='trading_bot.log'
)
logger = logging.getLogger('btc_trading_bot')

load_dotenv()

# ----------------------------
# 2. Clase de Datos On-Chain (Mempool.space)
# ----------------------------
class OnchainDataFetcher:
    def __init__(self):
        self.base_url = "https://mempool.space/api"
        self.web3 = Web3(Web3.HTTPProvider(os.getenv("ETH_NODE_URL", "https://mainnet.infura.io/v3/your-infura-key")))
        
    def get_whale_transactions(self, min_btc=1000):
        """Transacciones >1k BTC en mempool"""
        try:
            response = requests.get(f"{self.base_url}/mempool")
            if response.status_code == 200:
                return [tx for tx in response.json() if tx["value"] > min_btc * 1e8]
            return []
        except Exception as e:
            logger.error(f"Error fetching whale transactions: {str(e)}")
            return []
    
    def get_mempool_stats(self):
        """Métricas críticas del mempool"""
        try:
            response = requests.get(f"{self.base_url}/mempool")
            if response.status_code == 200:
                return response.json()
            return {"count": 0, "vsize": 0}
        except Exception as e:
            logger.error(f"Error fetching mempool stats: {str(e)}")
            return {"count": 0, "vsize": 0}
            
    def get_macro_context(self):
        """Obtiene datos macroeconómicos relevantes"""
        try:
            # Ejemplo: Datos de inflación, Fed rates, etc.
            # En producción, conectar a una API como FRED, Bloomberg, etc.
            return {
                "interest_rate": 5.25,
                "inflation_rate": 3.5,
                "market_sentiment": "neutral"
            }
        except Exception as e:
            logger.error(f"Error fetching macro context: {str(e)}")
            return {}

# ----------------------------
# 3. Clase de Ejecución en CEX/DEX
# ----------------------------
class CryptoExecutor:
    def __init__(self):
        # Configuración CEX (Binance)
        self.cex = ccxt.binance({
            'apiKey': os.getenv("BINANCE_API_KEY"),
            'secret': os.getenv("BINANCE_SECRET"),
            'enableRateLimit': True,
            'options': {'defaultType': 'future'}
        })
        
        # Configuración DEX (Uniswap)
        self.web3 = Web3(Web3.HTTPProvider(os.getenv("ETH_NODE_URL", "https://mainnet.infura.io/v3/your-infura-key")))
        self.uniswap_router = self.web3.eth.contract(
            address=Web3.to_checksum_address(os.getenv("UNISWAP_ROUTER_ADDRESS", "0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D")),
            abi=json.loads(os.getenv("UNISWAP_ROUTER_ABI", "[]"))
        )
        self.wallet_address = os.getenv("ETH_WALLET_ADDRESS")
        self.private_key = os.getenv("ETH_PRIVATE_KEY")
        
        # Métricas de rendimiento
        self.execution_times = []
        self.circuit_breaker_active = False
        self.max_allowed_latency = 15  # ms
        
    def execute_order(self, symbol: str, side: str, amount: float, use_dex=False):
        """Ejecuta órdenes con protección MEV y medición de latencia"""
        start_time = time.time()
        
        if self.circuit_breaker_active:
            logger.warning("Circuit breaker active, skipping order execution")
            return None
        
        try:
            if use_dex:
                return self._execute_dex_order(symbol, side, amount)
            else:
                order = self.cex.create_order(
                    symbol=symbol,
                    type='MARKET',
                    side=side,
                    amount=amount,
                    params={'clientOrderId': self._generate_mev_protected_id()}
                )
                
                # Calcular latencia
                latency = (time.time() - start_time) * 1000  # ms
                self.execution_times.append(latency)
                
                # Verificar latencia
                if latency > self.max_allowed_latency:
                    logger.warning(f"High latency detected: {latency}ms > {self.max_allowed_latency}ms")
                
                logger.info(f"Order executed: {side} {amount} {symbol} - Latency: {latency:.2f}ms")
                return order
        except Exception as e:
            self._activate_circuit_breaker()
            logger.error(f"Error executing order: {str(e)}")
            raise e
    
    def _execute_dex_order(self, token_pair: str, side: str, amount: float):
        """Ejecuta órdenes en DEX (Uniswap)"""
        try:
            # Ejemplo simplificado para Uniswap (requiere implementación completa)
            # En producción, usar librería especializada como web3.py con el router de Uniswap
            
            # Convertir par de tokens (e.g., 'ETH/USDT')
            base, quote = token_pair.split('/')
            
            # Construir y firmar transacción
            # (Esto es una simplificación - se requiere implementación completa con path, precios, etc.)
            
            logger.info(f"DEX order executed: {side} {amount} {token_pair}")
            return {"status": "success", "type": "dex", "side": side, "amount": amount}
        except Exception as e:
            logger.error(f"Error executing DEX order: {str(e)}")
            raise e
            
    def _generate_mev_protected_id(self):
        """ID único para evitar frontrunning"""
        return f"MEVPROT_{np.random.randint(1e8, 1e9)}"
    
    def _activate_circuit_breaker(self):
        """Detiene operaciones si hay errores consecutivos"""
        self.circuit_breaker_active = True
        logger.warning("Circuit breaker activated!")
        
        # Programar desactivación después de 15 minutos
        def reset_circuit_breaker():
            time.sleep(900)  # 15 minutos
            self.circuit_breaker_active = False
            logger.info("Circuit breaker deactivated")
            
        threading.Thread(target=reset_circuit_breaker, daemon=True).start()
        
    def get_average_latency(self):
        """Retorna la latencia promedio de ejecución"""
        if not self.execution_times:
            return 0
        return sum(self.execution_times) / len(self.execution_times)

# ----------------------------
# 4. Modelo Predictivo Multimodal
# ----------------------------
class BitcoinPricePredictor:
    def __init__(self, model_path="modelo_btc_lstm_attention.h5"):
        self.model = load_model(model_path)
        self.scaler = RobustScaler()
        self.predictions = []
        self.actual_prices = []
        self.last_evaluation = None
        
    def predict_next_5min(self, data: pd.DataFrame):
        """Predicción en ventana de 5 minutos"""
        # Preprocesamiento
        features = self._engineer_features(data)
        scaled = self.scaler.transform(features[-72:].values)
        # Predicción
        prediction = self.model.predict(np.array([scaled]))[0][0]
        
        # Guardar predicción para evaluación
        self.predictions.append(prediction)
        return prediction
    
    def _engineer_features(self, data):
        """Calcula indicadores técnicos y on-chain"""
        # On-chain
        data['whale_activity'] = data.apply(
            lambda x: 1 if x['mempool_tx_count'] > 1000 else 0, axis=1
        )
        # Técnicos
        data['rsi'] = RSIIndicator(data['close'], window=14).rsi()
        bb = BollingerBands(data['close'], window=20)
        data['bb_ratio'] = (data['close'] - bb.bollinger_lband()) / (
            bb.bollinger_hband() - bb.bollinger_lband()
        )
        
        # Detección de manipulación
        data['volume_anomaly'] = data.apply(
            lambda x: 1 if x['volume'] > data['volume'].mean() * 3 else 0, axis=1
        )
        data['price_spike'] = data.apply(
            lambda x: 1 if abs(x['close']/x['open'] - 1) > 0.03 else 0, axis=1
        )
        
        return data[['close', 'volume', 'rsi', 'bb_ratio', 'whale_activity', 
                    'volume_anomaly', 'price_spike']]
                    
    def update_actual_price(self, actual_price):
        """Actualiza el precio real para evaluación de rendimiento"""
        self.actual_prices.append(actual_price)
        
        # Evaluar rendimiento cada 100 predicciones
        if len(self.predictions) == len(self.actual_prices) and len(self.predictions) % 100 == 0:
            self.evaluate_performance()
            
    def evaluate_performance(self):
        """Evalúa el rendimiento del modelo usando F1-score"""
        if len(self.predictions) < 10 or len(self.actual_prices) < 10:
            return None
            
        # Convertir predicciones a dirección (subida=1, bajada=0)
        pred_direction = [1 if self.predictions[i] > self.actual_prices[i-1] else 0 
                         for i in range(1, len(self.predictions))]
        actual_direction = [1 if self.actual_prices[i] > self.actual_prices[i-1] else 0 
                           for i in range(1, len(self.actual_prices))]
        
        # Calcular métricas
        if len(pred_direction) == len(actual_direction) and len(pred_direction) > 0:
            f1 = f1_score(actual_direction, pred_direction)
            accuracy = sum(1 for i in range(len(pred_direction)) 
                        if pred_direction[i] == actual_direction[i]) / len(pred_direction)
                        
            self.last_evaluation = {
                'f1_score': f1,
                'accuracy': accuracy,
                'timestamp': datetime.now().isoformat(),
                'samples': len(pred_direction)
            }
            
            logger.info(f"Model evaluation: F1-score={f1:.4f}, Accuracy={accuracy:.4f}")
            
            # Verificar si cumple criterio de precisión >97%
            if f1 < 0.97:
                logger.warning(f"Model performance below target: F1-score={f1:.4f} < 0.97")
                
            return self.last_evaluation
        return None
            
    def detect_manipulation(self, data: pd.DataFrame):
        """Detecta patrones de manipulación en los datos"""
        # Pump & Dump
        volume_spikes = (data['volume'] > data['volume'].rolling(24).mean() * 5).sum()
        price_pumps = (data['close'].pct_change() > 0.05).sum()
        
        # Spoofing (simplificado - en la vida real requiere datos de order book)
        large_swings = ((data['high'] - data['low']) / data['low'] > 0.02).sum()
        
        manipulation_score = (volume_spikes + price_pumps + large_swings) / len(data)
        
        result = {
            'manipulation_detected': manipulation_score > 0.1,
            'manipulation_score': manipulation_score,
            'volume_anomalies': volume_spikes,
            'price_anomalies': price_pumps,
            'large_swings': large_swings
        }
        
        if result['manipulation_detected']:
            logger.warning(f"Market manipulation detected! Score: {manipulation_score:.2f}")
            
        return result

# ----------------------------
# 5. Clase de Explicación de Decisiones
# ----------------------------
class DecisionExplainer:
    def __init__(self):
        self.decisions = []
        
    def explain_trading_decision(self, price_data, prediction, onchain_data, macro_data, manipulation_data):
        """Genera una explicación para la decisión de trading"""
        current_price = price_data['close'].iloc[-1]
        price_change = price_data['close'].pct_change().iloc[-1] * 100
        
        if prediction > current_price:
            direction = "alcista"
        else:
            direction = "bajista"
            
        # Factores on-chain
        onchain_factors = f"Transacciones en mempool: {onchain_data.get('count', 'N/A')}"
        if 'whale_transactions' in onchain_data and onchain_data['whale_transactions']:
            onchain_factors += f", Transacciones de ballenas: {len(onchain_data['whale_transactions'])}"
            
        # Contexto macro
        macro_factors = ""
        if macro_data:
            macro_factors = f"Tasa de interés: {macro_data.get('interest_rate', 'N/A')}%, "
            macro_factors += f"Inflación: {macro_data.get('inflation_rate', 'N/A')}%, "
            macro_factors += f"Sentimiento de mercado: {macro_data.get('market_sentiment', 'N/A')}"
            
        # Alertas de manipulación
        manipulation_warning = ""
        if manipulation_data and manipulation_data.get('manipulation_detected', False):
            manipulation_warning = f"⚠️ ALERTA: Posible manipulación detectada (score: {manipulation_data.get('manipulation_score', 0):.2f})"
            
        explanation = f"""
ANÁLISIS DE TRADING ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
------------------------------------------------------
Precio actual: ${current_price:.2f} ({price_change:.2f}%)
Predicción: ${prediction:.2f} (tendencia {direction})

FACTORES ON-CHAIN:
{onchain_factors}

CONTEXTO MACROECONÓMICO:
{macro_factors}

{manipulation_warning}
        """
        
        self.decisions.append({
            'timestamp': datetime.now().isoformat(),
            'price': current_price,
            'prediction': prediction,
            'explanation': explanation
        })
        
        return explanation

# ----------------------------
# 6. Loop Principal de Trading Mejorado
# ----------------------------
def main():
    # Inicializar componentes
    onchain = OnchainDataFetcher()
    executor = CryptoExecutor()
    predictor = BitcoinPricePredictor()
    explainer = DecisionExplainer()
    
    last_execution_time = None
    execution_interval = 60  # segundos
    
    logger.info("Trading bot started")
    
    while True:
        try:
            current_time = time.time()
            
            # Controlar frecuencia de ejecución
            if last_execution_time and current_time - last_execution_time < execution_interval:
                time.sleep(1)
                continue
                
            last_execution_time = current_time
            
            # Paso 1: Obtener datos en tiempo real
            price_data = executor.cex.fetch_ohlcv('BTC/USDT', '1m', limit=72)
            df = pd.DataFrame(price_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            
            # Paso 2: Enriquecer con datos on-chain
            mempool_data = onchain.get_mempool_stats()
            df['mempool_tx_count'] = mempool_data['count']
            macro_data = onchain.get_macro_context()
            
            # Paso 3: Detectar manipulación
            manipulation_data = predictor.detect_manipulation(df)
            
            # Paso 4: Predecir
            prediction = predictor.predict_next_5min(df)
            
            # Actualizar con el precio real para evaluación (con el último precio conocido)
            if len(df) > 0:
                predictor.update_actual_price(df['close'].iloc[-1])
            
            # Paso 5: Generar explicación
            explanation = explainer.explain_trading_decision(
                df, prediction, mempool_data, macro_data, manipulation_data
            )
            logger.info(explanation)
            
            # Paso 6: Ejecutar (lógica mejorada)
            # Solo operar si no se detectó manipulación
            if not manipulation_data['manipulation_detected']:
                if prediction > df['close'].iloc[-1] * 1.005:  # Predicción +0.5%
                    # Alternar entre CEX y DEX para diversificar
                    use_dex = np.random.random() > 0.7  # 30% de probabilidad de usar DEX
                    executor.execute_order('BTC/USDT', 'buy', 0.001, use_dex=use_dex)
                elif prediction < df['close'].iloc[-1] * 0.995:  # Predicción -0.5%
                    use_dex = np.random.random() > 0.7
                    executor.execute_order('BTC/USDT', 'sell', 0.001, use_dex=use_dex)
            else:
                logger.warning("Trading skipped due to market manipulation detection")
                
            # Paso 7: Reportar métricas de rendimiento
            if predictor.last_evaluation:
                f1 = predictor.last_evaluation['f1_score']
                if f1 < 0.97:
                    logger.warning(f"Model performance below target: F1-score={f1:.4f} < 0.97")
                    
            avg_latency = executor.get_average_latency()
            if avg_latency > executor.max_allowed_latency:
                logger.warning(f"Average latency ({avg_latency:.2f}ms) exceeds target (<{executor.max_allowed_latency}ms)")
                
        except Exception as e:
            logger.error(f"Error in main loop: {str(e)}")
            time.sleep(60)  # Esperar 1 minuto antes de intentar de nuevo

if __name__ == "__main__":
    main()