import tensorflow as tf
import torch
print("GPU disponible:", tf.config.list_physical_devices('GPU'))
print("GPU disponible:", torch.cuda.is_available())
print("Número de GPUs disponibles:", len(tf.config.list_physical_devices('GPU')))
print("Número de CPUs disponibles:", len(tf.config.list_physical_devices('CPU')))
print("Versión de TensorFlow:", tf.__version__)
print("Versión de CUDA:", tf.sysconfig.get_build_info()['cuda_version'])
print("Versión de cuDNN:", tf.sysconfig.get_build_info()['cudnn_version'])
tf.config.list_physical_devices('GPU')