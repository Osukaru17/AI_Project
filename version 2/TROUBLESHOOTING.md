# Este archivo contiene información sobre problemas conocidos y sus soluciones

## Error de compatibilidad entre NumPy 2.x y TensorFlow

**Problema detectado**: 
```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.1.3 as it may crash.
```

**Solución**:
Downgrade NumPy a una versión compatible con TensorFlow:
```bash
pip install numpy==1.23.5
```

## Problemas de dependencias incompatibles

Si encuentra problemas con la compatibilidad entre bibliotecas, considere crear un entorno virtual dedicado:

```bash
# Usando venv
python -m venv trading_env
source trading_env/bin/activate  # Linux/Mac
trading_env\Scripts\activate.bat  # Windows

# Instalación de dependencias específicas
pip install -r requirements_locked.txt
```

## TensorFlow y GPU

Si TensorFlow no reconoce su GPU, asegúrese de:

1. Tener instalados los drivers NVIDIA actualizados
2. Tener la versión correcta de CUDA Toolkit instalada
3. Tener cuDNN instalado
4. Usar la versión de TensorFlow compatible con su versión de CUDA

Para verificar la compatibilidad, use:
```bash
python check_tf_gpu.py
```

## Errores de data leakage

Si encuentra advertencias sobre "data leakage" durante el entrenamiento:

1. Asegúrese de que el escalado de características se realice solo con datos de entrenamiento
2. Verifique que la división de datos respete el orden temporal (no aleatorio)
3. Asegúrese de que las características futuras no se incluyan en los datos de entrenamiento
