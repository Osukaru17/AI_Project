# all_in_one.py
"""
Script All-in-One para el sistema de trading
"""

import os
import sys
import time
import argparse
import subprocess
import json
import logging
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Cargar configuración desde archivo YAML
with open('config.yaml', 'r') as f:
    CONFIG = yaml.safe_load(f)

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(CONFIG['paths']['log_file']),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('all_in_one')

# Cargar variables de entorno
load_dotenv()

class AllInOneManager:
    """Gestor de todo el proceso"""
    
    def __init__(self):
        """Inicializa el gestor con directorio de modelos"""
        self.start_time = datetime.now()
        self.model_dir = Path(CONFIG['paths']['models_dir'])
        self.data_dir = Path(CONFIG['paths']['data_dir'])
        self.log_dir = Path(CONFIG['paths']['log_dir'])
        self.report_dir = Path(CONFIG['paths']['report_dir'])
        
        # Crear directorios necesarios
        for directory in [self.model_dir, self.data_dir, self.log_dir, self.report_dir]:
            directory.mkdir(exist_ok=True)
            
    def check_environment(self) -> bool:
        """
        Verifica que el entorno esté correctamente configurado
        
        Returns:
            True si el entorno está listo, False en caso contrario
        """
        logger.info("Verificando entorno...")
        
        # Verificar archivos necesarios
        required_files = [
            "main.py",
            "manage.py",
            "train_model.py",
            "optimization_advanced.py"
        ]
        missing_files = [f for f in required_files if not os.path.exists(f)]
        if missing_files:
            logger.error(f"Faltan archivos necesarios: {missing_files}")
            return False
        
        # Verificar .env
        if not os.path.exists(".env"):
            logger.warning("No se encontró archivo .env. Creando uno básico...")
            self._create_basic_env()
        
        # Verificar dependencias
        try:
            import tensorflow as tf
            import numpy as np
            import pandas as pd
            logger.info(f"TensorFlow versión: {tf.__version__}")
            
            # Verificar GPU
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                logger.info(f"GPUs disponibles: {len(gpus)}")
                for gpu in gpus:
                    logger.info(f" - {gpu.name}")
            else:
                logger.warning("No se detectaron GPUs. El entrenamiento será más lento.")
            
            return True
            
        except ImportError as e:
            logger.error(f"Error al importar dependencias: {str(e)}")
            logger.error("Por favor, instala las dependencias necesarias:")
            logger.error("pip install ccxt numpy pandas ta tensorflow-gpu requests python-dotenv transformers scikit-learn web3 python-binance matplotlib optuna pyyaml")
            return False

    def _create_basic_env(self) -> None:
        """Crea un archivo .env básico"""
        env_content = []
        for section, vars_dict in CONFIG['environment'].items():
            for var, value in vars_dict.items():
                env_content.append(f"{var.upper()}={value}")
        
        with open(".env", "w") as f:
            f.write("\n".join(env_content))
        
        logger.info("Archivo .env básico creado. Por favor edítalo con tus credenciales.")

    def backup_existing_models(self) -> None:
        """Respaldar modelos existentes antes de iniciar el proceso"""
        if os.path.exists(self.model_dir) and os.listdir(self.model_dir):
            backup_dir = f"{self.model_dir}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            logger.info(f"Respaldando modelos existentes en: {backup_dir}")
            try:
                shutil.copytree(self.model_dir, backup_dir)
                logger.info(f"Modelos respaldados exitosamente en {backup_dir}")
            except Exception as e:
                logger.error(f"Error respaldando modelos: {str(e)}")

    def run_with_status(self, cmd: List[str], description: str, 
                     check: bool = True) -> Tuple[bool, Optional[subprocess.CompletedProcess]]:
        """
        Ejecuta un comando y muestra una barra de progreso
        
        Args:
            cmd: Comando a ejecutar
            description: Descripción de la acción
            check: Verificar si el comando tiene éxito
            
        Returns:
            Tupla con resultado y objeto CompletedProcess o None
        """
        logger.info(f"Iniciando: {description}")
        print(f"\n[{datetime.now().strftime('%H:%M:%S')} {description}...")
        
        try:
            # Ejecutar comando
            process = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                check=False
            )
            
            # Mostrar progreso
            print("Progreso:", end="", flush=True)
            progress_bar_chars = ["-", "\\", "|", "/"]
            for i in range(20):  # Simular progreso
                print(f"\b{progress_bar_chars[i % 4]}", end="", flush=True)
                time.sleep(0.2)
            
            # Mostrar resultado
            if process.returncode == 0:
                print("\b OK")
                logger.info(f"Completado: {description}")
                return True, process
            else:
                print("\b ERROR")
                logger.error(f"Error en {description}: {process.stderr}")
                if check:
                    return False, process
                return True, process  # Devolver True si no es crítico
            
        except Exception as e:
            print("\b ERROR")
            logger.error(f"Excepción al ejecutar {description}: {str(e)}")
            return False, None

    def run_full_setup(self, skip_simulation: bool = False) -> bool:
        """
        Ejecuta todo el proceso de configuración y optimización
        
        Args:
            skip_simulation: Omitir simulación si es True
            
        Returns:
            True si el proceso es exitoso, False en caso contrario
        """
        logger.info("=== INICIANDO PROCESO COMPLETO DE CONFIGURACIÓN Y OPTIMIZACIÓN ===")
        
        # Verificar entorno
        if not self.check_environment():
            logger.error("Verificación de entorno fallida. Abortando proceso.")
            return False
        
        # Respaldar modelos existentes
        self.backup_existing_models()
        
        # Definir pasos
        steps = [
            ("Entrenamiento del modelo base", self.train_base_model),
            ("Aplicación de optimizaciones avanzadas", self.apply_advanced_optimization),
            ("Evaluación del modelo", self.evaluate_model),
            ("Generación de configuración óptima", self.generate_optimal_config)
        ]
        
        if not skip_simulation:
            steps.append(("Simulación del sistema", self.run_simulation))
        
        # Ejecutar pasos
        success = True
        for step_name, step_func in steps:
            logger.info(f"=== PASO: {step_name} ===")
            step_success = step_func()
            
            if not step_success:
                logger.warning(f"El paso '{step_name}' falló. Continuando con el siguiente paso...")
                success = False
        
        # Calcular tiempo total
        elapsed_time = datetime.now() - self.start_time
        hours, remainder = divmod(elapsed_time.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        logger.info(f"=== PROCESO COMPLETO FINALIZADO {'EXITOSAMENTE' if success else 'CON ADVERTENCIAS'} ===")
        logger.info(f"Tiempo total: {int(hours)}h{int(minutes)}m{int(seconds)}s")
        return success

    def train_base_model(self) -> bool:
        """Entrena el modelo base"""
        success, result = self.run_with_status(
            ["python", "manage.py", "train"],
            "Entrenamiento del modelo base"
        )
        return success

    def apply_advanced_optimization(self) -> bool:
        """Aplica optimizaciones avanzadas"""
        success, result = self.run_with_status(
            ["python", "optimization_advanced.py"],
            "Aplicación de optimizaciones avanzadas"
        )
        return success

    def evaluate_model(self) -> bool:
        """Evalúa el modelo resultante"""
        success, result = self.run_with_status(
            ["python", "manage.py", "evaluate"],
            "Evaluación del modelo optimizado"
        )
        return success

    def run_simulation(self) -> bool:
        """Ejecuta simulación del sistema"""
        success, result = self.run_with_status(
            ["python", "manage.py", "simulate"],
            "Simulación del sistema de trading"
        )
        return success

    def generate_optimal_config(self) -> bool:
        """Genera configuración óptima"""
        success, result = self.run_with_status(
            ["python", "manage.py", "generate_config"],
            "Generación de configuración óptima"
        )
        return success

def main():
    """Función principal"""
    parser = argparse.ArgumentParser(description="Sistema All-in-One de Trading BTC")
    parser.add_argument('action', 
                      choices=['setup', 'start', 'full'], 
                      help='Acción a ejecutar')
    parser.add_argument('--skip-simulation', action='store_true', help='Omitir el paso de simulación')
    parser.add_argument('--test', action='store_true', help='Ejecutar en modo test')
    args = parser.parse_args()
    
    manager = AllInOneManager()
    
    try:
        if args.action == 'setup':
            success = manager.run_full_setup(skip_simulation=args.skip_simulation)
            if success:
                print("\n[ÉXITO] Configuración completada exitosamente")
            else:
                print("\n[ADVERTENCIA] Configuración completada con advertencias o errores")
                
        elif args.action == 'start':
            success = manager.start_trading_system(test_mode=args.test)
            if success:
                print("\n[ÉXITO] Sistema de trading iniciado exitosamente")
            else:
                print("\n[ERROR] Error al iniciar el sistema de trading")
                
        elif args.action == 'full':
            # Configurar y luego iniciar
            setup_success = manager.run_full_setup(skip_simulation=args.skip_simulation)
            if setup_success:
                print("\n[ÉXITO] Configuración completada exitosamente")
            else:
                print("\n[ADVERTENCIA] Configuración completada con advertencias o errores")
            
            print("\nIniciando el sistema de trading...")
            trading_success = manager.start_trading_system(test_mode=args.test)
            if trading_success:
                print("\n[ÉXITO] Sistema de trading iniciado exitosamente")
            else:
                print("\n[ERROR] Error al iniciar el sistema de trading")
                
    except KeyboardInterrupt:
        print("\n\nProceso interrumpido por el usuario")
        logger.info("Proceso interrumpido por el usuario")
    except Exception as e:
        logger.error(f"Error crítico en el proceso: {str(e)}")
        print(f"\n[ERROR] Error crítico en el proceso: {str(e)}")

if __name__ == "__main__":
    main()