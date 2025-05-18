# Sistema Autónomo de Trading de Bitcoin

Sistema de predicción y ejecución para operaciones en Bitcoin con alta precisión y baja latencia.

## Objetivos del Sistema

1. Predecir movimientos de BTC en ventanas de 1-5 minutos con **precisión >97%** (F1-score)
2. Ejecutar operaciones en **exchanges descentralizados (DEX) y centralizados (CEX)** con latencia <15ms
3. Detectar **patrones de manipulación** (pump & dump, spoofing) en tiempo real
4. Explicar decisiones usando **datos on-chain + contexto macroeconómico**

## Configuración del Sistema

### Requisitos Previos

```bash
# Instalar dependencias
pip install ccxt numpy pandas ta tensorflow-gpu requests python-dotenv transformers sklearn web3 python-binance matplotlib optuna
```

### Configuración de Variables de Entorno

Edita el archivo `.env` con tus credenciales:

```
# Credenciales de Exchange Centralizado (Binance)
BINANCE_API_KEY=tu_api_key_de_binance
BINANCE_SECRET=tu_api_secret_de_binance

# Configuración para Exchange Descentralizado (Uniswap/Ethereum)
ETH_NODE_URL=https://mainnet.infura.io/v3/tu_clave_de_infura
ETH_WALLET_ADDRESS=0xTuDireccionDeWalletEthereum
ETH_PRIVATE_KEY=tu_clave_privada_ethereum
```

### Estructura de Directorios

```
├── main.py                 # Script principal del bot
├── train_model.py          # Entrenamiento del modelo
├── manage.py               # Script de administración del sistema
├── .env                    # Variables de entorno (credenciales)
├── data/                   # Datos históricos
├── models/                 # Modelos entrenados
├── logs/                   # Registros del sistema
└── reports/                # Informes y evaluaciones
```

## Entrenamiento del Modelo

Para alcanzar la precisión objetivo del 97% o superior:

```bash
# Entrenar nuevo modelo con optimización de hiperparámetros
python manage.py train
```

El proceso incluye:
1. Descarga de datos históricos de OHLCV de Binance
2. Obtención de datos on-chain (mempool, transacciones de ballenas)
3. Ingeniería avanzada de características (>50 indicadores)
4. Optimización de hiperparámetros con Optuna
5. Evaluación con validación cruzada de series temporales

## Evaluación del Modelo

Para verificar la precisión y rendimiento del modelo:

```bash
# Evaluar modelo actual
python manage.py evaluate

# Evaluar modelo específico
python manage.py evaluate --model ./models/mi_modelo_especifico.h5
```

## Ejecución del Sistema

Para iniciar el sistema:

```bash
# Modo producción
python manage.py start

# Modo simulación/test
python manage.py start --test
```

## Optimización para Precisión Máxima

Para alcanzar una precisión cercana al 100%:

```bash
# Optimización avanzada
python manage.py optimize

# Generar configuración óptima
python manage.py generate_config
```

La optimización incluye:
1. Ensamble de múltiples modelos (LSTM+Atención, Transformer, XGBoost)
2. Ingeniería de características extendida (120+ indicadores)
3. Modelos especializados por régimen de mercado
4. Fine-tuning con transfer learning
5. Técnicas avanzadas de regularización

## Simulación y Backtesting

Para evaluar el rendimiento en datos históricos:

```bash
python manage.py simulate
```

## Características Avanzadas

- **Protección contra MEV**: Evita el frontrunning en DEX
- **Circuit Breakers**: Detienen operaciones en condiciones adversas
- **Detección de Manipulación**: Identifica pump & dumps y spoofing
- **Explicabilidad**: Justificación de decisiones con datos on-chain y macro
- **Optimización de Latencia**: Ejecución de órdenes en <15ms

## Métricas de Rendimiento

El sistema monitorea continuamente:
- F1-score (objetivo: >97%)
- Latencia de ejecución (objetivo: <15ms)
- Detección de patrones de manipulación
- Rentabilidad y ratio de aciertos

## Mejores Prácticas

- **Seguridad**: Guarda tus claves API y claves privadas de forma segura
- **Monitoreo**: Revisa los logs regularmente
- **Calibración**: Actualiza el modelo periódicamente (~7-14 días)
- **Límites**: Establece límites de pérdidas y exposición máxima

## Resolución de Problemas

| Problema | Solución |
|----------|----------|
| Baja precisión | Reentrenar con más datos, ajustar hiperparámetros |
| Alta latencia | Verificar conectividad, reducir complejidad del modelo |
| Errores de API | Comprobar credenciales y límites de ratio |
| Detección de manipulación | Ajustar umbral de sensibilidad |

---

**Nota**: Este sistema está diseñado para fines de investigación. Opera bajo tu propia responsabilidad y consideración de los riesgos asociados.