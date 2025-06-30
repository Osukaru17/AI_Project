# 🚀 Sistema Híbrido de Machine Learning para Análisis de Bitcoin

## 📋 Descripción General

Este proyecto implementa un **sistema híbrido de machine learning** para el análisis y predicción de precios de Bitcoin, desarrollado como parte del curso de Inteligencia Artificial de la Universidad Nacional de Asunción - Facultad de Ingeniería.

El sistema combina técnicas de regresión y clasificación para:
- 📈 Predecir retornos futuros de Bitcoin (regresión)
- 🧭 Predecir dirección del precio (UP/DOWN) (clasificación)
- 📊 Generar visualizaciones avanzadas y métricas de rendimiento

## 🗂️ Estructura del Proyecto

```
simple_model/
├── 📂 data/
│   ├── 📂 raw/                              # Datasets originales
│   │   ├── btc_15m_data_2018_to_2025.csv    # Dataset principal (261K+ muestras)
│   │   ├── btc_1h_data_2018_to_2025.csv     # Dataset 1 hora
│   │   ├── btc_4h_data_2018_to_2025.csv     # Dataset 4 horas
│   │   ├── btc_1d_data_2018_to_2025.csv     # Dataset diario
│   │   └── ...                              # Otros datasets
│   └── 📂 processed/                        # Datos procesados
├── 🐍 DIRECT_TRAINING_SYSTEM.py             # Sistema de entrenamiento principal
├── 🔗 INTEGRATED_REAL_SYSTEM.py             # Sistema integrado completo
├── 📊 VISUALIZATION_DASHBOARD.py            # Dashboard de visualización
├── 🌐 ML_Analysis_Dashboard.html            # Dashboard web interactivo
├── 💾 real_training_results.npz             # Resultados del entrenamiento
├── 🖼️ plot_*.png                           # Visualizaciones generadas (13 tipos)
└── 📖 README.md                             # Este archivo
```

## 📊 Especificaciones de Datos

### Dataset Principal (`btc_15m_data_2018_to_2025.csv`)
- **Muestras totales**: 261,337 registros
- **Periodo**: Enero 2018 - Junio 2025 (7+ años)
- **Frecuencia**: 15 minutos
- **Tamaño**: ~50 MB

### Características de Entrada (Features)
| Característica | Descripción | Tipo |
|----------------|-------------|------|
| `timestamp` | Fecha y hora del registro | datetime |
| `open` | Precio de apertura | float |
| `high` | Precio máximo | float |
| `low` | Precio mínimo | float |
| `close` | Precio de cierre | float |
| `volume` | Volumen de transacciones | float |
| `rsi` | Relative Strength Index (14 periodos) | float |
| `sma_20` | Media móvil simple (20 periodos) | float |
| `ema_12` | Media móvil exponencial (12 periodos) | float |
| `volatility` | Volatilidad rolling (20 periodos) | float |

**Total de características**: 9 variables numéricas + timestamp

### Variables de Salida (Targets)
| Variable | Descripción | Tipo | Rango |
|----------|-------------|------|-------|
| `return` | Retorno porcentual del precio | float | [-∞, +∞] |
| `direction` | Dirección del precio (0=DOWN, 1=UP) | int | {0, 1} |

## 🔧 Modelos Implementados

### 1. Modelo de Regresión
- **Algoritmo**: RandomForestRegressor
- **Objetivo**: Predecir retornos continuos
- **Parámetros**: 100 estimadores, profundidad máxima 10
- **Métrica principal**: R² Score

### 2. Modelo de Clasificación
- **Algoritmo**: RandomForestClassifier
- **Objetivo**: Predecir dirección binaria (UP/DOWN)
- **Parámetros**: 100 estimadores, profundidad máxima 10
- **Métrica principal**: Accuracy

## 📈 Resultados Actuales

### Métricas de Rendimiento (Datos Reales)
| Métrica | Valor | Interpretación |
|---------|-------|----------------|
| **R² Score** | 0.1040 | Explica 10.4% de la varianza - típico para predicción financiera |
| **Accuracy** | 57.7% | Ligeramente mejor que aleatoria (50%) |
| **Muestras de entrenamiento** | 209,069 | 80% del dataset |
| **Muestras de test** | 52,268 | 20% del dataset |

### Matriz de Confusión (Test Set)
```
           Predicción
Real       DOWN    UP
DOWN     15,150  10,805
UP       11,294  15,019
```

## 🚀 Instalación y Uso

### Requisitos del Sistema
- Python 3.8+
- 8 GB RAM mínimo (recomendado 16 GB)
- 2 GB espacio en disco

### Dependencias
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

### Ejecución del Sistema

#### 1. Sistema Completo (Recomendado)
```bash
python INTEGRATED_REAL_SYSTEM.py
```
**Salidas**:
- Dashboard HTML interactivo
- 13+ visualizaciones PNG
- Métricas reales guardadas en NPZ

#### 2. Solo Entrenamiento
```bash
python DIRECT_TRAINING_SYSTEM.py
```
**Salidas**:
- `real_training_results.npz` con métricas
- Métricas impresas en consola

#### 3. Solo Dashboard
```bash
python VISUALIZATION_DASHBOARD.py
```
**Salidas**:
- Dashboard HTML actualizado
- Gráficos regenerados

## 📊 Visualizaciones Generadas

El sistema genera 13 tipos de análisis visuales:

| # | Visualización | Descripción |
|---|---------------|-------------|
| 01 | Performance Summary | Resumen general de rendimiento |
| 02 | Confusion Matrices | Matrices de confusión de modelos |
| 03 | Feature Importance | Importancia de características |
| 04 | Prediction Analysis | Análisis de predicciones vs reales |
| 05 | Model Comparison | Comparación entre modelos |
| 06 | Bias-Variance Analysis | Análisis de sesgo-varianza |
| 07 | Directional Accuracy | Precisión direccional |
| 08 | Residual Analysis | Análisis de residuales |
| 09 | Learning Curves | Curvas de aprendizaje |
| 10 | Correlation Heatmap | Mapa de correlaciones |
| 11 | Distribution Analysis | Análisis de distribuciones |
| 12 | Advanced Metrics | Métricas financieras avanzadas |
| 13 | Time Series Analysis | Análisis de series temporales |

## 🔍 Flujo de Trabajo

```mermaid
graph TD
    A[Datos Raw CSV] --> B[Carga y Preprocesamiento]
    B --> C[Feature Engineering]
    C --> D[División Train/Test 80/20]
    D --> E[Entrenamiento RandomForest]
    E --> F[Evaluación y Métricas]
    F --> G[Guardado de Resultados]
    G --> H[Generación de Dashboard]
    H --> I[Visualizaciones HTML + PNG]
```

## 🎯 Características Técnicas

### Preprocesamiento
- ✅ Limpieza de valores NaN
- ✅ Normalización con RobustScaler
- ✅ Cálculo de indicadores técnicos
- ✅ Generación de variables objetivo

### Validación
- ✅ División temporal train/test (80/20)
- ✅ Estratificación para clasificación
- ✅ Validación cruzada implícita en RandomForest

### Optimización
- ✅ Paralelización (`n_jobs=-1`)
- ✅ Gestión eficiente de memoria
- ✅ Procesamiento por lotes

## 📈 Interpretación de Resultados

### ¿Son Buenos Estos Resultados?

**R² = 0.1040 (10.4%)**:
- ✅ **Realista** para predicción de precios financieros
- ✅ Mejor que modelos aleatorios (R² ≈ 0)
- ✅ Típico en mercados eficientes como Bitcoin

**Accuracy = 57.7%**:
- ✅ **Mejor que aleatoria** (50%)
- ✅ Indica capacidad predictiva real
- ✅ Suficiente para estrategias de trading con gestión de riesgo

### Contexto Financiero
Los mercados financieros son inherentemente difíciles de predecir debido a:
- 📊 Eficiencia del mercado
- 🌊 Volatilidad alta
- 📈 Factores externos impredecibles
- 🔄 Cambios de régimen

Por tanto, **cualquier capacidad predictiva es valiosa**.

## ⚠️ Limitaciones y Consideraciones

### Limitaciones del Modelo
- 📊 R² bajo es típico en finanzas
- 🎯 Predicción a corto plazo solamente
- 📈 No considera factores macro/fundamentales
- 🔄 Rendimiento puede degradarse con tiempo

### Uso Responsable
- ⚠️ **NO es consejo financiero**
- 📚 Solo para fines educativos/investigación
- 🎓 Demostración de técnicas ML
- 💡 Requiere validación adicional para uso real

## 🔬 Trabajos Futuros

### Mejoras Propuestas
- 🧠 Implementar redes neuronales (LSTM, GRU)
- 📰 Integrar análisis de sentimientos
- 🔄 Implementar reentrenamiento automático
- 📊 Añadir más indicadores técnicos
- 🎯 Optimización de hiperparámetros

### Extensiones
- 📈 Múltiples criptomonedas
- ⏰ Diferentes horizontes temporales
- 💼 Estrategias de trading completas
- 📱 API en tiempo real

## 👥 Autoría y Créditos

**Proyecto desarrollado para**:
- 🎓 Universidad Nacional de Asunción
- 🏫 Facultad de Ingeniería
- 📚 Curso: Inteligencia Artificial
- 📅 Año: 2025

**Tecnologías utilizadas**:
- 🐍 Python 3.8+
- 🤖 scikit-learn
- 📊 pandas, numpy
- 📈 matplotlib, seaborn
- 🌐 HTML/CSS

## 📞 Soporte

Para consultas o problemas:
1. 📧 Revisar documentación en código
2. 🔍 Verificar logs del sistema
3. 🐛 Consultar `FINAL_SYSTEM_STATUS.md`

---

## 🎉 Estado del Proyecto

**✅ COMPLETADO Y FUNCIONAL**

- ✅ Sistema de entrenamiento operativo
- ✅ Dashboard interactivo funcional
- ✅ Métricas reales (sin simulaciones)
- ✅ Documentación completa
- ✅ Resultados reproducibles

**Última actualización**: Junio 29, 2025

---

*Este README fue generado automáticamente basado en el estado actual del sistema.*
