# Ejecutar esto para corregir automáticamente todos los imports:
import re

def fix_keras_imports():
    """Corrige imports de keras en train_model.py"""
    
    with open('train_model.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Correcciones de imports
    replacements = {
        r'from tensorflow\.keras import \([^)]+\)': '',
        r'from tensorflow\.keras\.layers import[^\n]+': '',
        r'from tensorflow\.keras\.utils import[^\n]+': '',
        r'from tensorflow\.keras\.models import[^\n]+': '',
        r'from tensorflow\.keras\.callbacks import[^\n]+': '',
        r'from tensorflow\.keras\.optimizers import[^\n]+': '',
        r'from tensorflow\.keras\.regularizers import[^\n]+': '',
        
        # Reemplazos específicos en código
        r'tf\.keras\.models\.Sequential': 'Sequential',
        r'tf\.keras\.models\.Model': 'Model',
        r'tf\.keras\.layers\.': '',
        r'tf\.keras\.optimizers\.Adam': 'Adam',
        r'tf\.keras\.callbacks\.': '',
        r'tf\.keras\.regularizers\.': '',
        r'tf\.keras\.Model': 'Model',
        r'tf\.keras\.Input': 'Input'
    }
    
    # Aplicar reemplazos
    for pattern, replacement in replacements.items():
        content = re.sub(pattern, replacement, content, flags=re.MULTILINE)
    
    # Agregar imports correctos después de tensorflow
    import_section = '''
# Deep Learning - CORRECTO
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential, Model, load_model
from keras.layers import (
    Dense, LSTM, Dropout, Bidirectional, TimeDistributed, 
    BatchNormalization, Conv1D, MultiHeadAttention, 
    GlobalAveragePooling1D, Input, Add, Multiply, Attention
)
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.regularizers import l1, l2, L1L2
from keras.utils import plot_model
from keras import regularizers, losses, metrics
'''
    
    # Insertar después de import tensorflow as tf
    tf_import_pos = content.find('import tensorflow as tf')
    if tf_import_pos != -1:
        # Encontrar el final de la línea
        line_end = content.find('\n', tf_import_pos)
        # Insertar imports
        content = content[:line_end+1] + import_section + content[line_end+1:]
    
    # Escribir archivo corregido
    with open('train_model.py', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ Imports de Keras corregidos")

# Ejecutar corrección
fix_keras_imports()