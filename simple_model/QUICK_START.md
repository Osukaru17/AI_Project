# ⚡ Guía Rápida de Uso

## 🚀 Inicio Rápido (30 segundos)

### 1. Ejecutar Sistema Completo
```bash
python INTEGRATED_REAL_SYSTEM.py
```
**Resultado**: Dashboard completo con métricas reales

### 2. Abrir Dashboard
```bash
# Abrir en navegador
ML_Analysis_Dashboard.html
```

## 📋 Comandos Principales

### Entrenamiento Completo
```bash
python DIRECT_TRAINING_SYSTEM.py
```
- ✅ Entrena con 261K+ muestras
- ✅ Guarda métricas reales
- ⏱️ Tiempo: ~1 minuto

### Dashboard Solo
```bash
python VISUALIZATION_DASHBOARD.py
```
- ✅ Genera 13 visualizaciones
- ✅ Crea dashboard HTML
- ⏱️ Tiempo: ~30 segundos

### Sistema Integrado
```bash
python INTEGRATED_REAL_SYSTEM.py
```
- ✅ Sistema completo end-to-end
- ✅ Métricas + Dashboard
- ⏱️ Tiempo: ~1.5 minutos

## 📁 Archivos Generados

| Archivo | Descripción | Tamaño |
|---------|-------------|---------|
| `ML_Analysis_Dashboard.html` | Dashboard interactivo | ~20 KB |
| `real_training_results.npz` | Métricas del entrenamiento | ~50 KB |
| `plot_*.png` | Visualizaciones (13 tipos) | ~500 KB total |

## 🔍 Verificación Rápida

### Comprobar que Todo Funciona
```bash
# 1. Verificar datasets
dir data\raw\*.csv

# 2. Verificar resultados
python -c "import numpy as np; print('✅ Métricas:', np.load('real_training_results.npz').files)"

# 3. Verificar dashboard
start ML_Analysis_Dashboard.html
```

## 📊 Métricas Esperadas

```
✅ MÉTRICAS REALES TÍPICAS:
   📊 R² Score: ~0.10 (10% varianza explicada)
   📊 Accuracy: ~57% (mejor que 50% aleatorio)
   📊 Muestras: 261,337 totales
   📊 Test: 52,268 muestras (20%)
```

## ⚠️ Solución de Problemas

### Problema: "No module named 'sklearn'"
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
```

### Problema: "FileNotFoundError: data/raw/"
```bash
# Verificar que existe el directorio data/raw/
# y contiene btc_15m_data_2018_to_2025.csv
```

### Problema: "Memory Error"
```bash
# Cerrar aplicaciones innecesarias
# Requiere mínimo 8 GB RAM
```

### Problema: Dashboard no abre
```bash
# Abrir manualmente:
# 1. Abrir navegador
# 2. Arrastrar ML_Analysis_Dashboard.html
# 3. O usar file:// path
```

## 🎯 Casos de Uso Rápidos

### Solo Ver Resultados
```bash
start ML_Analysis_Dashboard.html
```

### Reentrenar Modelos
```bash
python DIRECT_TRAINING_SYSTEM.py
python VISUALIZATION_DASHBOARD.py
```

### Presentación/Demo
```bash
python INTEGRATED_REAL_SYSTEM.py
start ML_Analysis_Dashboard.html
```

---

**⏱️ Tiempo total de ejecución**: 1-2 minutos
**💾 Espacio requerido**: ~1 GB total
**🔧 Dependencias**: Python 3.8+ con librerías ML estándar
