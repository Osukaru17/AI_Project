import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print("GPUs disponibles:", tf.config.list_physical_devices("GPU"))
print("Número de GPUs:", len(tf.config.list_physical_devices("GPU")))

if len(tf.config.list_physical_devices("GPU")) > 0:
    print("¡GPU disponible para acelerar el entrenamiento!")
    
    # Prueba básica de operaciones en GPU
    with tf.device('/GPU:0'):
        a = tf.random.normal([1000, 1000])
        b = tf.random.normal([1000, 1000])
        c = tf.matmul(a, b)
    print("Operación de multiplicación de matrices completada en GPU")
    
else:
    print("No se detectó GPU para TensorFlow.")
    print("\nRevisando posibles causas:")
    
    # Verificar variables de entorno CUDA
    import os
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        print(f"- Variable CUDA_VISIBLE_DEVICES está configurada como: {os.environ['CUDA_VISIBLE_DEVICES']}")
    else:
        print("- Variable CUDA_VISIBLE_DEVICES no está configurada")
        
    # Intentar obtener información sobre la versión de CUDA
    try:
        print(f"- Versión de CUDA disponible para TensorFlow: {tf.sysconfig.get_build_info()['cuda_version']}")
    except Exception as e:
        print(f"- Error al verificar la versión de CUDA: {e}")
        
    # Verificar si hay GPU disponible a través de otros medios
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        print("\nSalida de nvidia-smi:")
        print(result.stdout)
    except:
        print("\nNo se pudo ejecutar nvidia-smi")