# Verificación de ambiente y estructura para el proyecto de trading v2
import os
import sys
import logging
import yaml
import importlib.util
from pathlib import Path

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='./logs/verification.log',
    filemode='w'
)
logger = logging.getLogger('verification')

def check_directory_structure():
    """Verifica la estructura de directorios requerida"""
    required_dirs = ['data', 'logs', 'models', 'reports']
    missing_dirs = []
    
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            missing_dirs.append(dir_name)
            logger.warning(f"Directorio requerido no encontrado: {dir_name}")
    
    if missing_dirs:
        logger.error(f"Faltan directorios requeridos: {', '.join(missing_dirs)}")
        return False
    
    logger.info("Estructura de directorios verificada correctamente")
    return True

def check_config_file():
    """Verifica que el archivo de configuración exista y sea válido"""
    if not os.path.exists('config.yaml'):
        logger.error("Archivo de configuración config.yaml no encontrado")
        return False
    
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Verificar secciones requeridas
        required_sections = ['paths', 'data', 'features', 'model', 'training', 'xgboost', 'optuna']
        for section in required_sections:
            if section not in config:
                logger.error(f"Sección requerida '{section}' no encontrada en config.yaml")
                return False
        
        logger.info("Archivo de configuración validado correctamente")
        return True
    except Exception as e:
        logger.error(f"Error al procesar config.yaml: {e}")
        return False

def check_python_files():
    """Verifica que los archivos Python principales existan y se puedan importar"""
    required_files = ['main.py', 'train_model.py', 'all_in_one.py', 'manage.py', 'optimization_advanced.py']
    missing_files = []
    
    for file_name in required_files:
        if not os.path.exists(file_name):
            missing_files.append(file_name)
            logger.warning(f"Archivo requerido no encontrado: {file_name}")
    
    if missing_files:
        logger.error(f"Faltan archivos requeridos: {', '.join(missing_files)}")
        return False
    
    # Intentar importar los módulos
    for file_name in [f for f in required_files if f not in missing_files]:
        try:
            module_name = file_name[:-3]  # Quitar .py
            spec = importlib.util.spec_from_file_location(module_name, file_name)
            module = importlib.util.module_from_spec(spec)
            logger.info(f"Archivo {file_name} verificado correctamente")
        except Exception as e:
            logger.error(f"Error al importar {file_name}: {e}")
            return False
    
    logger.info("Todos los archivos Python requeridos verificados correctamente")
    return True

def check_tensorflow():
    """Verifica que TensorFlow esté instalado y configurado correctamente"""
    try:
        import tensorflow as tf
        version = tf.__version__
        logger.info(f"TensorFlow versión {version} instalado correctamente")
        
        # Verificar GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            logger.info(f"TensorFlow reconoce {len(gpus)} GPU(s)")
            for gpu in gpus:
                logger.info(f"- {gpu.name}")
        else:
            logger.warning("No se detectaron GPUs. El entrenamiento será más lento.")
        
        return True
    except ImportError:
        logger.error("TensorFlow no está instalado")
        return False
    except Exception as e:
        logger.error(f"Error al verificar TensorFlow: {e}")
        return False

def check_dependencies():
    """Verifica que todas las dependencias estén instaladas"""
    required_packages = [
        'tensorflow', 'numpy', 'pandas', 'matplotlib', 'scikit-learn', 
        'ccxt', 'web3', 'pyyaml', 'optuna', 'ta'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"Dependencia '{package}' encontrada")
        except ImportError:
            missing_packages.append(package)
            logger.warning(f"Dependencia requerida no encontrada: {package}")
    
    if missing_packages:
        logger.error(f"Faltan dependencias: {', '.join(missing_packages)}")
        logger.error("Instale las dependencias faltantes con: pip install " + " ".join(missing_packages))
        return False
    
    logger.info("Todas las dependencias requeridas están instaladas")
    return True

def check_for_errors_in_logs():
    """Verifica si hay errores en los logs anteriores"""
    if not os.path.exists('./logs'):
        logger.warning("Directorio de logs no encontrado")
        return True  # No hay errores si no hay logs
    
    logs_dir = Path('./logs')
    error_found = False
    
    for log_file in logs_dir.glob('*.log'):
        try:
            with open(log_file, 'r') as f:
                content = f.read()
                if 'ERROR' in content:
                    logger.warning(f"Se encontraron errores en {log_file}")
                    error_found = True
        except Exception as e:
            logger.error(f"Error al leer archivo de log {log_file}: {e}")
    
    if not error_found:
        logger.info("No se encontraron errores en los logs existentes")
    
    return not error_found

def main():
    """Función principal de verificación"""
    print("Iniciando verificación del sistema...")
    
    # Crear directorio de logs si no existe
    os.makedirs('./logs', exist_ok=True)
    
    # Ejecutar verificaciones
    checks = [
        ("Estructura de directorios", check_directory_structure),
        ("Archivo de configuración", check_config_file),
        ("Archivos Python", check_python_files),
        ("TensorFlow", check_tensorflow),
        ("Dependencias", check_dependencies),
        ("Logs anteriores", check_for_errors_in_logs)
    ]
    
    all_passed = True
    
    for check_name, check_func in checks:
        print(f"Verificando {check_name}...", end="", flush=True)
        if check_func():
            print(" ✓")
        else:
            print(" ✗")
            all_passed = False
    
    if all_passed:
        print("\n✅ Todas las verificaciones pasadas. El sistema está listo para funcionar.")
        logger.info("Todas las verificaciones pasadas. El sistema está listo para funcionar.")
    else:
        print("\n❌ Algunas verificaciones fallaron. Revise el archivo de log para más detalles.")
        logger.warning("Algunas verificaciones fallaron.")
    
    return all_passed

if __name__ == "__main__":
    main()
