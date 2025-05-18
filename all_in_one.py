#!/usr/bin/env python
# ----------------------------
# Script All-in-One para el Sistema de Trading
# ----------------------------
# Este script ejecuta todos los pasos necesarios para configurar,
# optimizar y ejecutar el sistema de trading con máxima precisión

import os
import sys
import time
import argparse
import subprocess
import json
import logging
from datetime import datetime
import shutil
from pathlib import Path
from dotenv import load_dotenv

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='all_in_one.log',
    filemode='a'
)

console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console.setFormatter(formatter)
logging.getLogger('').addHandler(console)

logger = logging.getLogger('all_in_one')

# Cargar variables de entorno
load_dotenv()

class AllInOneManager:
    """Gestor de todo el proceso de configuración y ejecución del sistema"""
    
    def __init__(self):
        self.start_time = datetime.now()
        self.model_dir = "./models"
        self.data_dir = "./data"
        self.log_dir = "./logs"
        self.report_dir = "./reports"
        
        # Crear directorios necesarios
        for directory in [self.model_dir, self.data_dir, self.log_dir, self.report_dir]:
            os.makedirs(directory, exist_ok=True)
        
    def check_environment(self):
        """Verifica que el entorno esté correctamente configurado"""
        logger.info("Verificando entorno...")
        
        # Verificar archivos necesarios
        required_files = ["main.py", "manage.py", "train_model.py", "optimization_advanced.py"]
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
                    logger.info(f"  - {gpu}")
            else:
                logger.warning("No se detectaron GPUs. El entrenamiento será más lento.")
                
            return True
        except ImportError as e:
            logger.error(f"Error al importar dependencias: {str(e)}")
            logger.error("Por favor, instala las dependencias necesarias:")
            logger.error("pip install ccxt numpy pandas ta tensorflow-gpu requests python-dotenv transformers sklearn web3 python-binance matplotlib optuna")
            return False
    
    def _create_basic_env(self):
        """Crea un archivo .env básico"""
        with open(".env", "w") as f:
            f.write("""# Credenciales de Exchange Centralizado (Binance)
BINANCE_API_KEY=tu_api_key_de_binance
BINANCE_SECRET=tu_api_secret_de_binance

# Configuración para Exchange Descentralizado (Uniswap/Ethereum)
ETH_NODE_URL=https://mainnet.infura.io/v3/tu_clave_de_infura
ETH_WALLET_ADDRESS=0xTuDireccionDeWalletEthereum
ETH_PRIVATE_KEY=tu_clave_privada_ethereum
UNISWAP_ROUTER_ADDRESS=0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D

# Rutas de modelo y datos
MODEL_PATH=./models/modelo_btc_lstm_attention.h5
DATA_DIR=./data

# Configuración de rendimiento
TARGET_F1_SCORE=0.97
MAX_LATENCY_MS=15
LOG_LEVEL=INFO

# Parámetros del trading
TRADE_AMOUNT=0.001
PREDICTION_THRESHOLD=0.005
MANIPULATION_THRESHOLD=0.1
""")
        logger.info("Archivo .env básico creado. Por favor edítalo con tus credenciales.")
    
    def backup_existing_models(self):
        """Respalda los modelos existentes antes de iniciar el proceso"""
        if os.path.exists(self.model_dir) and os.listdir(self.model_dir):
            backup_dir = f"{self.model_dir}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            logger.info(f"Respaldando modelos existentes en: {backup_dir}")
            shutil.copytree(self.model_dir, backup_dir)
    
    def run_with_status(self, cmd, description):
        """Ejecuta un comando y muestra una barra de progreso"""
        logger.info(f"Iniciando: {description}")
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {description}...")
        
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                bufsize=1
            )
            
            # Simulación simple de barra de progreso
            print("Progreso: ", end="", flush=True)
            while process.poll() is None:
                print("#", end="", flush=True)  # Cambiado de "▓" a "#"
                time.sleep(1)
            
            stdout, stderr = process.communicate()
            
            if process.returncode == 0:
                print(" OK")  # Cambiado de "✓" a "OK"
                logger.info(f"Completado: {description}")
                return True
            else:
                print(" ERROR")  # Cambiado de "✗" a "ERROR"
                logger.error(f"Error en {description}: {stderr}")
                return False
                
        except Exception as e:
            print(" ERROR")  # Cambiado de "✗" a "ERROR"
            logger.error(f"Excepción al ejecutar {description}: {str(e)}")
            return False
    
    def train_base_model(self):
        """Paso 1: Entrenar modelo base"""
        return self.run_with_status(
            ["python", "manage.py", "train"],
            "Entrenamiento del modelo base"
        )
    
    def apply_advanced_optimization(self):
        """Paso 2: Aplicar optimizaciones avanzadas"""
        return self.run_with_status(
            ["python", "optimization_advanced.py"],
            "Aplicación de optimizaciones avanzadas"
        )
    
    def evaluate_model(self):
        """Paso 3: Evaluar el modelo resultante"""
        return self.run_with_status(
            ["python", "manage.py", "evaluate"],
            "Evaluación del modelo optimizado"
        )
    
    def run_simulation(self):
        """Paso 4: Ejecutar simulación"""
        return self.run_with_status(
            ["python", "manage.py", "simulate"],
            "Simulación del sistema de trading"
        )
    
    def generate_optimal_config(self):
        """Paso 5: Generar la configuración óptima para máxima precisión"""
        return self.run_with_status(
            ["python", "manage.py", "generate_config"],
            "Generación de configuración óptima"
        )
    
    def run_full_setup(self, skip_simulation=False):
        """Ejecuta todo el proceso de configuración y optimización"""
        logger.info("=== INICIANDO PROCESO COMPLETO DE CONFIGURACIÓN Y OPTIMIZACIÓN ===")
        
        # Verificar entorno
        if not self.check_environment():
            logger.error("Verificación de entorno fallida. Abortando proceso.")
            return False
        
        # Respaldar modelos existentes
        self.backup_existing_models()
        
        # Ejecutar pasos en secuencia
        steps = [
            ("Entrenamiento del modelo base", self.train_base_model),
            ("Optimización avanzada", self.apply_advanced_optimization),
            ("Evaluación del modelo", self.evaluate_model),
            ("Generación de configuración óptima", self.generate_optimal_config),
        ]
        
        if not skip_simulation:
            steps.append(("Simulación del sistema", self.run_simulation))
        
        success = True
        for step_name, step_func in steps:
            logger.info(f"=== PASO: {step_name} ===")
            step_success = step_func()
            if not step_success:
                logger.error(f"El paso '{step_name}' falló. Continuando con el siguiente paso...")
                success = False
        
        # Calcular tiempo total
        elapsed_time = datetime.now() - self.start_time
        hours, remainder = divmod(elapsed_time.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        
        if success:
            logger.info("=== PROCESO COMPLETO FINALIZADO EXITOSAMENTE ===")
        else:
            logger.warning("=== PROCESO COMPLETO FINALIZADO CON ERRORES ===")
            
        logger.info(f"Tiempo total de ejecución: {int(hours)}h {int(minutes)}m {int(seconds)}s")
        
        return success
    
    def start_trading_system(self, test_mode=False):
        """Inicia el sistema de trading"""
        cmd = ["python", "manage.py", "start"]
        if test_mode:
            cmd.append("--test")
            
        return self.run_with_status(
            cmd,
            "Inicio del sistema de trading" + (" (modo test)" if test_mode else "")
        )

def main():
    """Función principal"""
    parser = argparse.ArgumentParser(description="Sistema All-in-One de Trading BTC")
    
    parser.add_argument('action', choices=['setup', 'start', 'full'],
                        help='Acción a ejecutar: setup (solo configuración), '
                             'start (iniciar trading), full (configurar e iniciar)')
    
    parser.add_argument('--skip-simulation', action='store_true',
                        help='Omitir el paso de simulación')
    
    parser.add_argument('--test', action='store_true',
                        help='Ejecutar en modo test/simulación')
    
    args = parser.parse_args()
    
    manager = AllInOneManager()
    
    try:
        if args.action == 'setup':
            success = manager.run_full_setup(skip_simulation=args.skip_simulation)
            if success:
                print("\n[EXITO] Configuración completada exitosamente")  # Cambiado de "✅" a "[EXITO]"
            else:
                print("\n[ADVERTENCIA] Configuración completada con advertencias o errores")  # Cambiado de "⚠️" a "[ADVERTENCIA]"
                
        elif args.action == 'start':
            success = manager.start_trading_system(test_mode=args.test)
            if success:
                print("\n[EXITO] Sistema de trading iniciado exitosamente")  # Cambiado de "✅" a "[EXITO]"
            else:
                print("\n[ERROR] Error al iniciar el sistema de trading")  # Cambiado de "❌" a "[ERROR]"
                
        elif args.action == 'full':
            # Configurar y luego iniciar
            setup_success = manager.run_full_setup(skip_simulation=args.skip_simulation)
            if setup_success:
                print("\n[EXITO] Configuración completada exitosamente")  # Cambiado de "✅" a "[EXITO]"
            else:
                print("\n[ADVERTENCIA] Configuración completada con advertencias o errores")  # Cambiado de "⚠️" a "[ADVERTENCIA]"
                
            print("\nIniciando el sistema de trading...")
            trading_success = manager.start_trading_system(test_mode=args.test)
            if trading_success:
                print("\n[EXITO] Sistema de trading iniciado exitosamente")  # Cambiado de "✅" a "[EXITO]"
            else:
                print("\n[ERROR] Error al iniciar el sistema de trading")  # Cambiado de "❌" a "[ERROR]"
    
    except KeyboardInterrupt:
        print("\n\nProceso interrumpido por el usuario")
        logger.info("Proceso interrumpido por el usuario")
    except Exception as e:
        print(f"\n[ERROR] Error inesperado: {str(e)}")  # Cambiado de "❌" a "[ERROR]"
        logger.exception("Error inesperado")

if __name__ == "__main__":
    main()