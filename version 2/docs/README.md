# Bitcoin Trading Bot v2.0

## 🎯 Descripción

Sistema avanzado de trading automatizado para Bitcoin que utiliza Machine Learning, análisis técnico y datos on-chain para generar predicciones y ejecutar operaciones.

## 🏗️ Arquitectura

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  ML Predictor   │    │   Executor      │
│                 │    │                 │    │                 │
│ • Market Data   │───▶│ • LSTM+Attention│───▶│ • CEX/DEX       │
│ • On-chain Data │    │ • Technical     │    │ • Risk Mgmt     │
│ • Mempool       │    │ • Sentiment     │    │ • MEV Protection│
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Instalación

### Requisitos Previos
- Python 3.8+
- Git
- 8GB+ RAM (recomendado)
- GPU (opcional, mejora rendimiento)

### Pasos de Instalación

1. **Clonar repositorio:**
```bash
git clone <repository-url>
cd Project/version_2
```

2. **Crear entorno virtual:**
```bash
python -m venv trading_env
source trading_env/bin/activate  # Linux/Mac
# o
trading_env\Scripts\activate     # Windows
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

4. **Configurar variables de entorno:**
```bash
cp .env.example .env
# Editar .env con tus API keys
```

## ⚙️ Configuración

### Variables de Entorno (.env)
```env
# Trading APIs
BINANCE_API_KEY=your_api_key
BINANCE_SECRET=your_secret_key

# Blockchain
ETH_NODE_URL=https://mainnet.infura.io/v3/your_key
ETH_WALLET_ADDRESS=your_wallet_address
ETH_PRIVATE_KEY=your_private_key

# Trading Parameters
TRADE_AMOUNT=0.001
MIN_CONFIDENCE=0.65
```

### Configuración Principal (config.yaml)
```yaml
trading:
  trade_amount: 0.001
  min_confidence: 0.65
  max_daily_trades: 50

model:
  sequence_length: 72
  feature_columns: [close, volume, rsi, bollinger_width]
```

## 🎮 Uso

### Inicio Rápido
```bash
# Entrenar modelo
python train_model.py

# Ejecutar bot
python main.py

# Gestión del sistema
python manage.py --evaluate-model
```

### Modos de Operación

1. **Modo Demo (Recomendado para inicio):**
```bash
python main.py --demo-mode
```

2. **Modo Live Trading:**
```bash
python main.py --live-trading
```

3. **Modo Backtesting:**
```bash
python main.py --backtest --start-date 2024-01-01 --end-date 2024-12-31
```

## 📊 Características Principales

### 🤖 Machine Learning
- **Arquitectura:** LSTM + Attention Mechanism
- **Características:** 50+ indicadores técnicos
- **Optimización:** Optuna para hiperparámetros
- **Validación:** Cross-validation temporal

### 📈 Análisis Técnico
- RSI, MACD, Bollinger Bands
- Momentum indicators
- Volume analysis
- Volatility measures

### ⛓️ Datos On-chain
- Transacciones de ballenas
- Estadísticas de mempool
- Actividad de exchanges
- Métricas de red

### 🛡️ Gestión de Riesgos
- Stop-loss automático
- Position sizing dinámico
- Detección de manipulación
- Circuit breakers

## 📚 API Reference

### ConfigManager
```python
from config_manager import ConfigManager

config = ConfigManager('config.yaml')
print(config.trading.trade_amount)  # 0.001
```

### TradingBot
```python
from main import TradingBot

bot = TradingBot()
await bot.run()
```

### ModelEvaluator
```python
from model_evaluator import ModelEvaluator

evaluator = ModelEvaluator(config)
results = evaluator.evaluate_on_historical_data(data)
```

## 🧪 Testing

```bash
# Ejecutar todos los tests
pytest

# Tests con coverage
pytest --cov=. --cov-report=html

# Tests específicos
pytest tests/test_config_manager.py
```

## 📝 Logging

Los logs se guardan en:
- `log/trading_bot.log` - Logs generales
- `log/trades.log` - Operaciones ejecutadas
- `log/errors.log` - Errores del sistema

## 🔧 Troubleshooting

### Problemas Comunes

1. **Error de conexión a Binance:**
```bash
# Verificar API keys
python -c "import ccxt; print(ccxt.binance().check_required_credentials())"
```

2. **Modelo no encontrado:**
```bash
# Entrenar nuevo modelo
python train_model.py
```

3. **Datos insuficientes:**
```bash
# Descargar datos históricos
python manage.py --download-data --days 365
```

## 🤝 Contribución

1. Fork el proyecto
2. Crea una rama (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia

Distribuido bajo la licencia MIT. Ver `LICENSE` para más información.

## ⚠️ Disclaimer

Este software es solo para fines educativos. El trading automatizado conlleva riesgos significativos. Nunca inviertas más de lo que puedes permitirte perder.