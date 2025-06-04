# all_in_one_optimized.py
"""
Sistema Todo-en-Uno para Bot de Trading Bitcoin v2.0
Integrado con arquitectura mejorada y nuevos módulos
"""

import os
import sys
import time
import logging
import traceback
import subprocess
import asyncio
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple, List
import json
import yaml

# Agregar el directorio actual al path para imports
sys.path.append(str(Path(__file__).parent))

# NUEVAS INTEGRACIONES - Imports con manejo de errores
try:
    from config_manager import ConfigManager
    from logging_config import setup_logging, TradingLogger
    from metrics_collector import MetricsCollector
    CONFIG_MANAGER_AVAILABLE = True
except ImportError:
    CONFIG_MANAGER_AVAILABLE = False
    print("⚠️ ConfigManager no disponible, usando configuración básica")

try:
    from model_evaluator import ModelEvaluator
    MODEL_EVALUATOR_AVAILABLE = True
except ImportError:
    MODEL_EVALUATOR_AVAILABLE = False
    print("⚠️ ModelEvaluator no disponible")

try:
    from predictor_factory import PredictorFactory
    PREDICTOR_FACTORY_AVAILABLE = True
except ImportError:
    PREDICTOR_FACTORY_AVAILABLE = False
    print("⚠️ PredictorFactory no disponible")

try:
    from data_validator import DataValidator
    DATA_VALIDATOR_AVAILABLE = True
except ImportError:
    DATA_VALIDATOR_AVAILABLE = False
    print("⚠️ DataValidator no disponible")

# Configuración básica de logging
def setup_basic_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('log/trading_bot.log', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('all_in_one')

# Configurar Unicode para Windows
try:
    import os
    import sys
    # Configuración Unicode básica integrada
    if sys.platform.startswith('win'):
        os.environ['PYTHONIOENCODING'] = 'utf-8'
        # Configurar codificación de salida para Windows
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.detach())
except Exception:
    # Configuración básica de Unicode como fallback
    import os
    os.environ['PYTHONIOENCODING'] = 'utf-8'

def setup_tensorflow_compatibility():
    """Configura TensorFlow para compatibilidad con carga de modelos"""
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        # Asegurar que solo usamos métricas estándar
        tf.keras.utils.get_custom_objects().clear()
        
        # Configurar métricas estándar globalmente
        keras.utils.get_custom_objects()['mse'] = 'mean_squared_error'
        keras.utils.get_custom_objects()['mae'] = 'mean_absolute_error'
        
        print("✅ TensorFlow configurado para compatibilidad")
        return True
    except Exception as e:
        print(f"⚠️ Error configurando TensorFlow: {e}")
        return False

# Agregar imports
from optimization_advanced import run_deep_optimization

class EnhancedAllInOneSystem:
    """Sistema Todo-en-Uno mejorado con nuevas integraciones"""
    
    def __init__(self):
        # Estado del sistema (MOVER ANTES de _initialize_advanced_components)
        self.system_status = {
            'config_loaded': CONFIG_MANAGER_AVAILABLE,
            'advanced_components': False,
            'models_trained': False,
            'system_ready': False
        }
        
        # Inicializar configuración centralizada
        if CONFIG_MANAGER_AVAILABLE:
            self.config = ConfigManager()
            self.logger = setup_logging(self.config)
            self.metrics = MetricsCollector(self.config)
            self.trading_logger = TradingLogger()
            self.logger.info("🚀 Sistema iniciado con configuración centralizada")
        else:
            self.config = self._create_fallback_config()
            self.logger = setup_basic_logging()
            self.metrics = None
            self.trading_logger = None
            self.logger.warning("⚠️ Sistema iniciado con configuración básica")
        
        # Inicializar componentes avanzados
        self.model_evaluator = None
        self.predictor_factory = None
        self.data_validator = None
        self._initialize_advanced_components()
        
        # Configurar TensorFlow
        setup_tensorflow_compatibility()
        
    def _initialize_advanced_components(self):
        """Inicializa componentes avanzados si están disponibles"""
        try:
            if MODEL_EVALUATOR_AVAILABLE:
                self.model_evaluator = ModelEvaluator(self.config)
                self.logger.info("✅ ModelEvaluator inicializado")
            
            if PREDICTOR_FACTORY_AVAILABLE:
                self.predictor_factory = PredictorFactory
                self.logger.info("✅ PredictorFactory disponible")
            
            if DATA_VALIDATOR_AVAILABLE:
                self.data_validator = DataValidator
                self.logger.info("✅ DataValidator disponible")
            
            self.system_status['advanced_components'] = any([
                self.model_evaluator, self.predictor_factory, self.data_validator
            ])
            
        except Exception as e:
            self.logger.error(f"Error inicializando componentes avanzados: {e}")
    
    def _create_fallback_config(self):
        """Crea configuración de fallback"""
        class FallbackConfig:
            def __init__(self):
                self.paths = type('Paths', (), {
                    'data_dir': 'data',
                    'models_dir': 'models_advanced',
                    'reports_dir': 'reports',
                    'log_file': 'log/trading_bot.log'
                })()
                self.trading = type('Trading', (), {
                    'trade_amount': 0.001,
                    'min_confidence': 0.65,
                    'max_daily_trades': 50
                })()
        return FallbackConfig()
    
    def _check_python_version(self):
        """Verifica la versión de Python"""
        import sys
        try:
            version = sys.version_info
            required_major = 3
            required_minor = 8
            
            current_version = f"{version.major}.{version.minor}.{version.micro}"
            self.logger.info(f"🐍 Python {current_version}")
            
            if version.major >= required_major and version.minor >= required_minor:
                return True
            else:
                self.logger.warning(f"⚠️ Se recomienda Python {required_major}.{required_minor}+")
                return False
                
        except Exception as e:
            self.logger.error(f"Error verificando Python: {e}")
            return False
    
    def _check_dependencies_enhanced(self):
        """Verifica dependencias mejoradas"""
        required_packages = [
            'numpy', 'pandas', 'tensorflow', 'scikit-learn',
            'requests', 'pyyaml', 'joblib'
        ]
        
        optional_packages = [
            'optuna', 'matplotlib', 'seaborn', 'plotly'
        ]
        
        missing_required = []
        missing_optional = []
        
        # Verificar paquetes requeridos
        for package in required_packages:
            try:
                __import__(package)
                self.logger.debug(f"✅ {package}")
            except ImportError:
                missing_required.append(package)
                self.logger.warning(f"❌ {package} (requerido)")
        
        # Verificar paquetes opcionales
        for package in optional_packages:
            try:
                __import__(package)
                self.logger.debug(f"✅ {package} (opcional)")
            except ImportError:
                missing_optional.append(package)
                self.logger.debug(f"⚠️ {package} (opcional)")
        
        # Log resumen
        total_required = len(required_packages)
        available_required = total_required - len(missing_required)
        
        self.logger.info(f"📦 Dependencias: {available_required}/{total_required} requeridas disponibles")
        
        if missing_required:
            self.logger.warning(f"❌ Faltan paquetes requeridos: {', '.join(missing_required)}")
        
        return len(missing_required) == 0
    
    def _check_directories(self):
        """Verifica directorios necesarios"""
        required_dirs = [
            self.config.paths.data_dir,
            self.config.paths.models_dir,
            self.config.paths.reports_dir,
            'log'
        ]
        
        missing_dirs = []
        
        for directory in required_dirs:
            dir_path = Path(directory)
            if dir_path.exists():
                self.logger.debug(f"✅ Directorio: {directory}")
            else:
                missing_dirs.append(directory)
                self.logger.info(f"📁 Directorio faltante: {directory} (se creará)")
        
        # Crear directorios faltantes
        for directory in missing_dirs:
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
                self.logger.info(f"📁 Directorio creado: {directory}")
            except Exception as e:
                self.logger.error(f"Error creando directorio {directory}: {e}")
                return False
        
        return True
    
    def _check_config_files(self):
        """Verifica archivos de configuración"""
        config_files = {
            'config.yaml': 'Configuración principal',
            'requirements.txt': 'Lista de dependencias'
        }
        
        missing_files = []
        
        for filename, description in config_files.items():
            file_path = Path(filename)
            if file_path.exists():
                self.logger.debug(f"✅ {description}: {filename}")
            else:
                missing_files.append(filename)
                self.logger.info(f"📄 Archivo faltante: {filename} ({description})")
        
        # Los archivos faltantes se crearán en create_missing_files()
        return len(missing_files) <= 1  # Permitir hasta 1 archivo faltante
    
    def _create_requirements_txt(self):
        """Crea archivo requirements.txt"""
        return """# Dependencias del Bot de Trading Bitcoin v2.0
# Generado automáticamente

# Core dependencies
numpy>=1.21.0
pandas>=1.3.0
tensorflow>=2.8.0
scikit-learn>=1.0.0
requests>=2.25.0
pyyaml>=6.0
joblib>=1.1.0

# Optional dependencies para análisis avanzado
optuna>=3.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.0.0

# Utilidades
tqdm>=4.62.0
python-dateutil>=2.8.0

# Trading específico
ccxt>=2.0.0  # Para exchanges de criptomonedas
websocket-client>=1.0.0  # Para conexiones en tiempo real

# Logging y monitoreo
colorama>=0.4.0  # Para colores en terminal
"""

    def _create_simple_predictor(self):
        """Crea archivo simple_predictor.py"""
        return '''import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Tuple, Optional, Dict, Any

logger = logging.getLogger(__name__)

class SimplePricePredictor:
    """Predictor de precios simple basado en análisis técnico básico"""
    
    def __init__(self, config_manager=None):
        self.config = config_manager
        self.logger = logging.getLogger('simple_predictor')
        self.prediction_history = []
        
        self.logger.info("SimplePricePredictor inicializado exitosamente")
    
    def predict_next_5min(self, data: pd.DataFrame) -> Tuple[float, float]:
        """
        Predice el precio para los próximos 5 minutos
        
        Args:
            data: DataFrame con datos de mercado (obligatorio)
            
        Returns:
            Tuple[float, float]: (precio_predicho, confianza)
        """
        try:
            if data is None or data.empty:
                self.logger.warning("Datos vacíos proporcionados")
                return self._fallback_prediction()
            
            # Asegurar que tenemos las columnas necesarias
            if 'close' not in data.columns:
                self.logger.warning("Columna 'close' faltante en datos")
                return self._fallback_prediction()
            
            # Calcular predicción simple basada en tendencia
            current_price = data['close'].iloc[-1]
            
            # Tendencia simple (últimos 5 períodos si están disponibles)
            if len(data) >= 5:
                recent_prices = data['close'].tail(5)
                trend = (recent_prices.iloc[-1] - recent_prices.iloc[0]) / recent_prices.iloc[0]
                
                # Proyectar tendencia (suavizada)
                predicted_price = current_price * (1 + trend * 0.5)
                
                # Confianza basada en consistencia
                price_changes = recent_prices.pct_change().dropna()
                if len(price_changes) > 0:
                    volatility = price_changes.std()
                    confidence = max(0.4, min(0.8, 0.7 - volatility * 10))
                else:
                    confidence = 0.6
            else:
                # Predicción conservadora si hay pocos datos
                predicted_price = current_price * 1.001  # Pequeño incremento
                confidence = 0.5
            
            # Registrar predicción
            self.prediction_history.append({
                'timestamp': datetime.now(),
                'prediction': predicted_price,
                'confidence': confidence,
                'current_price': current_price
            })
            
            # Mantener solo las últimas 100 predicciones
            if len(self.prediction_history) > 100:
                self.prediction_history = self.prediction_history[-100:]
            
            self.logger.debug(f"Predicción: ${predicted_price:,.2f} (Confianza: {confidence:.2%})");
            
            return predicted_price, confidence
            
        except Exception as e:
            self.logger.error(f"Error en predicción: {e}")
            return self._fallback_prediction()
    
    def _fallback_prediction(self) -> Tuple[float, float]:
        """Predicción de fallback cuando hay errores"""
        fallback_price = 50000.0
        fallback_confidence = 0.5
        
        self.logger.warning(f"Usando predicción de fallback: ${fallback_price:,.2f}")
        
        return fallback_price, fallback_confidence
    
    def get_predictor_info(self) -> Dict[str, Any]:
        """Información sobre el predictor"""
        return {
            'type': 'SimplePricePredictor',
            'version': '2.0',
            'capabilities': ['trend_analysis', 'confidence_calculation'],
            'prediction_count': len(self.prediction_history),
            'model_complexity': 'low',
            'real_time_capable': True
        }
'''
    
    def check_environment(self):
        """Verificación completa del entorno con nuevas integraciones"""
        self.logger.info("🔍 Verificando entorno del sistema...")
        
        if self.metrics:
            self.metrics.start_collection()
        
        checks = {
            'python_version': self._check_python_version(),
            'dependencies': self._check_dependencies_enhanced(),
            'directories': self._check_directories(),
            'config_files': self._check_config_files(),
            'advanced_modules': self._check_advanced_modules()
        }
        
        # Registrar métricas
        if self.metrics:
            passed_checks = sum(checks.values())
            self.metrics.record_metric('environment_checks_passed', passed_checks)
            self.metrics.record_metric('environment_score', passed_checks / len(checks))
        
        return checks
    
    def _check_advanced_modules(self):
        """Verifica disponibilidad de módulos avanzados"""
        modules_status = {
            'ConfigManager': CONFIG_MANAGER_AVAILABLE,
            'ModelEvaluator': MODEL_EVALUATOR_AVAILABLE,
            'PredictorFactory': PREDICTOR_FACTORY_AVAILABLE,
            'DataValidator': DATA_VALIDATOR_AVAILABLE
        }
        
        available_count = sum(modules_status.values())
        total_count = len(modules_status)
        
        self.logger.info(f"📊 Módulos avanzados: {available_count}/{total_count} disponibles")
        
        for module, status in modules_status.items():
            status_icon = "✅" if status else "❌"
            self.logger.info(f"  {status_icon} {module}")
        
        return available_count >= total_count * 0.75  # 75% de módulos disponibles
    
    def create_missing_files(self):
        """Crea archivos faltantes con validación mejorada"""
        self.logger.info("📁 Creando archivos faltantes...")
        
        created_files = []
        
        try:
            # Crear estructura de directorios
            directories = [
                self.config.paths.data_dir,
                self.config.paths.models_dir,
                self.config.paths.reports_dir,
                'log'
            ]
            
            for directory in directories:
                Path(directory).mkdir(parents=True, exist_ok=True)
                self.logger.info(f"📁 Directorio asegurado: {directory}")
            
            # Crear archivos de configuración
            config_files = {
                'config.yaml': self._create_enhanced_config_yaml(),
                'requirements.txt': self._create_requirements_txt(),
                'simple_predictor.py': self._create_simple_predictor()
            }
            
            for filename, content in config_files.items():
                filepath = Path(filename)
                if not filepath.exists():
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(content)
                    created_files.append(filename)
                    self.logger.info(f"📄 Archivo creado: {filename}")
            
            # Registrar métricas
            if self.metrics:
                self.metrics.record_metric('files_created', len(created_files))
            
            return created_files
            
        except Exception as e:
            self.logger.error(f"Error creando archivos: {e}")
            return []
    
    def _create_enhanced_config_yaml(self):
        """Crea config.yaml mejorado"""
        return """# Configuración del Sistema de Trading Bitcoin v2.0
# Generado automáticamente por all_in_one.py

paths:
  data_dir: "data"
  models_dir: "models_advanced"
  reports_dir: "reports"
  log_file: "log/trading_bot.log"

trading:
  trade_amount: 0.001
  prediction_threshold: 0.005
  min_confidence: 0.65
  max_daily_trades: 50
  
model:
  sequence_length: 72
  feature_columns: ['close', 'volume', 'rsi', 'bollinger_width', 'volatility']
  model_name: "btc_price_predictor_multitask_lstm.h5"
  scaler_name: "feature_scaler.pkl"

data:
  historical_days: 30
  update_interval: 300
  sources: ['binance', 'coinbase']

risk:
  max_position_size: 0.1
  stop_loss_percentage: 0.02
  volatility_threshold: 0.05

logging:
  level: "INFO"
  max_file_size: "10MB"
  backup_count: 5

metrics:
  collection_interval: 60
  max_history: 1000
  export_interval: 3600
"""
    
    def run_enhanced_training(self):
        """Ejecuta entrenamiento mejorado con nuevas integraciones"""
        self.logger.info("🧠 Iniciando entrenamiento mejorado del modelo...")
        
        if self.metrics:
            self.metrics.record_metric('training_started', 1)
        
        try:
            # Validar datos antes del entrenamiento
            if self.data_validator:
                self.logger.info("🔍 Validando datos de entrenamiento...")
                # Implementar validación de datos aquí
            
            # Ejecutar train_model.py con configuración centralizada
            cmd = [sys.executable, "train_model.py"]
            if CONFIG_MANAGER_AVAILABLE:
                cmd.extend(["--config", "enhanced"])
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
            
            if result.returncode == 0:
                self.logger.info("✅ Entrenamiento completado exitosamente")
                self.system_status['models_trained'] = True
                
                if self.metrics:
                    self.metrics.record_metric('training_success', 1)
                
                # Evaluar modelo entrenado
                if self.model_evaluator:
                    self._evaluate_trained_model()
                
                return True
            else:
                self.logger.error(f"❌ Error en entrenamiento: {result.stderr}")
                if self.metrics:
                    self.metrics.record_metric('training_failed', 1)
                return False
                
        except Exception as e:
            self.logger.error(f"Error en entrenamiento mejorado: {e}")
            return False
    
    def _evaluate_trained_model(self):
        """Evalúa el modelo entrenado"""
        try:
            self.logger.info("📊 Evaluando modelo entrenado...")
            
            if self.model_evaluator.load_model_and_scaler():
                # Generar datos de prueba para evaluación
                test_data = self._generate_evaluation_data()
                results = self.model_evaluator.evaluate_on_historical_data(test_data)
                
                if 'error' not in results:
                    self.logger.info(f"📈 Evaluación completada:")
                    for metric, value in results.items():
                        if isinstance(value, (int, float)):
                            self.logger.info(f"  {metric}: {value:.4f}")
                            
                            # Registrar métricas
                            if self.metrics:
                                self.metrics.record_metric(f'model_{metric}', value)
                else:
                    self.logger.error(f"Error en evaluación: {results['error']}")
            else:
                self.logger.warning("No se pudo cargar el modelo para evaluación")
                
        except Exception as e:
            self.logger.error(f"Error evaluando modelo: {e}")
    
    def run_advanced_optimization(self):
        """Ejecuta optimización avanzada"""
        self.logger.info("⚡ Ejecutando optimización avanzada...")
        
        try:
            cmd = [sys.executable, "optimization_advanced.py"]
            if CONFIG_MANAGER_AVAILABLE:
                cmd.extend(["--enhanced"])
                
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
            
            if result.returncode == 0:
                self.logger.info("✅ Optimización completada")
                return True
            else:
                self.logger.error(f"❌ Error en optimización: {result.stderr}")
                return False
                
        except Exception as e:
            self.logger.error(f"Error en optimización: {e}")
            return False
    
    def deep_optimize(self):
        """Ejecuta optimización profunda del modelo"""
        self.logger.info("🚀 Iniciando optimización profunda del modelo...")
        
        try:
            # Ejecutar optimización avanzada
            results = run_deep_optimization(self.config)
            
            if results:
                self.logger.info("✅ Optimización profunda completada exitosamente")
                
                # Mostrar resultados clave
                r2 = results['model_performance']['r2_score']
                mae = results['model_performance']['mae_usd']
                mse = results['model_performance']['mse']
                
                print(f"\n🎯 RESULTADOS DE OPTIMIZACIÓN PROFUNDA:")
                print(f"   📈 R² Score: {r2:.6f}")
                print(f"   💰 MAE: ${mae:,.2f}")
                print(f"   📊 MSE: {mse:,.0f}")
                
                if r2 > 0.7 and mae < 5000:
                    print("   🎉 ¡Objetivos alcanzados!")
                else:
                    print("   ⚠️ Necesita más optimización")
                    
            else:
                self.logger.error("❌ Error en optimización profunda")
                
        except Exception as e:
            self.logger.error(f"Error en optimización profunda: {e}")
    
    def evaluate_system_with_new_tools(self):
        """Evaluación completa del sistema con nuevas herramientas"""
        self.logger.info("🔬 Evaluando sistema con herramientas avanzadas...")
        
        evaluation_results = {
            'component_health': self._evaluate_component_health(),
            'integration_status': self._evaluate_integration_status(),
            'performance_metrics': self._evaluate_performance_metrics(),
            'system_readiness': False
        }
        
        # Calcular score general
        health_score = sum([
            evaluation_results['component_health'].get('score', 0),
            evaluation_results['integration_status'].get('score', 0),
            evaluation_results['performance_metrics'].get('score', 0)
        ]) / 3
        
        evaluation_results['system_readiness'] = health_score >= 0.75
        self.system_status['system_ready'] = evaluation_results['system_readiness']
        
        # Registrar métricas finales
        if self.metrics:
            self.metrics.record_metric('system_health_score', health_score)
            self.metrics.record_metric('system_ready', 1 if evaluation_results['system_readiness'] else 0)
        
        return evaluation_results
    
    def _evaluate_component_health(self):
        """Evalúa la salud de los componentes"""
        components = {
            'config_manager': CONFIG_MANAGER_AVAILABLE,
            'model_evaluator': MODEL_EVALUATOR_AVAILABLE and self.model_evaluator is not None,
            'predictor_factory': PREDICTOR_FACTORY_AVAILABLE,
            'data_validator': DATA_VALIDATOR_AVAILABLE,
            'metrics_collector': self.metrics is not None,
            'logging_system': self.logger is not None
        }
        
        healthy_components = sum(components.values())
        total_components = len(components)
        score = healthy_components / total_components
        
        return {
            'healthy_components': healthy_components,
            'total_components': total_components,
            'score': score,
            'details': components
        }
    
    def _evaluate_integration_status(self):
        """Evalúa el estado de integración"""
        integration_checks = []
        
        # Test ConfigManager
        if CONFIG_MANAGER_AVAILABLE:
            try:
                config_valid = self.config.validate_config()
                integration_checks.append(config_valid)
            except:
                integration_checks.append(False)
        else:
            integration_checks.append(False)
        
        # Test PredictorFactory
        if PREDICTOR_FACTORY_AVAILABLE:
            try:
                predictor = self.predictor_factory.create_predictor(self.config)
                is_valid = self.predictor_factory.validate_predictor(predictor)
                integration_checks.append(is_valid)
            except:
                integration_checks.append(False)
        else:
            integration_checks.append(False)
        
        # Test DataValidator
        if DATA_VALIDATOR_AVAILABLE:
            try:
                test_data = self._generate_evaluation_data()
                is_valid, _ = self.data_validator.validate_market_data(test_data)
                integration_checks.append(is_valid)
            except:
                integration_checks.append(False)
        else:
            integration_checks.append(False)
        
        passed_checks = sum(integration_checks)
        total_checks = len(integration_checks)
        score = passed_checks / total_checks if total_checks > 0 else 0
        
        return {
            'passed_checks': passed_checks,
            'total_checks': total_checks,
            'score': score
        }
    
    def _evaluate_performance_metrics(self):
        """Evalúa métricas de rendimiento"""
        if not self.metrics:
            return {'score': 0, 'message': 'Metrics collector no disponible'}
        
        try:
            status = self.metrics.get_system_status()
            
            # Criterios de rendimiento
            performance_score = 0
            criteria_met = 0
            total_criteria = 4
            
            # Criterio 1: Uptime > 0.1 horas (6 minutos)
            if status['uptime_hours'] > 0.1:
                criteria_met += 1
            
            # Criterio 2: Al menos 1 predicción hecha
            if status['predictions_made'] > 0:
                criteria_met += 1
            
            # Criterio 3: Sistema recolectando métricas
            if status['is_collecting']:
                criteria_met += 1
            
            # Criterio 4: Métricas registradas
            if status['metrics_count'] > 0:
                criteria_met += 1
            
            performance_score = criteria_met / total_criteria
            
            return {
                'score': performance_score,
                'criteria_met': criteria_met,
                'total_criteria': total_criteria,
                'status': status
            }
            
        except Exception as e:
            self.logger.error(f"Error evaluando métricas de rendimiento: {e}")
            return {'score': 0, 'error': str(e)}
    
    def _generate_evaluation_data(self):
        """Genera datos para evaluación"""
        import pandas as pd
        import numpy as np
        
        dates = pd.date_range(start='2024-01-01', periods=100, freq='h')  # 'h' en lugar de 'H'
        np.random.seed(42)
        
        data = {
            'open': 50000 + np.random.randn(100).cumsum() * 100,
            'high': 50000 + np.random.randn(100).cumsum() * 100 + 100,
            'low': 50000 + np.random.randn(100).cumsum() * 100 - 100,
            'close': 50000 + np.random.randn(100).cumsum() * 100,
            'volume': np.random.uniform(1000, 10000, 100),
            'rsi': np.random.uniform(20, 80, 100),
            'bollinger_width': np.random.uniform(0.01, 0.05, 100),
            'volatility': np.random.uniform(0.001, 0.02, 100)
        }
        
        df = pd.DataFrame(data, index=dates)
        df['high'] = df[['open', 'close', 'high']].max(axis=1)
        df['low'] = df[['open', 'close', 'low']].min(axis=1)
        
        return df
    
    def start_trading_system(self, test_mode=False):
        """Inicia el sistema de trading con nuevas integraciones"""
        mode_text = "TEST" if test_mode else "PRODUCCIÓN"
        self.logger.info(f"🚀 Iniciando sistema de trading en modo {mode_text}")
        
        if not self.system_status['system_ready']:
            self.logger.error("❌ Sistema no está listo. Ejecute configuración completa primero.")
            return False
        
        try:
            # Crear predictor usando factory
            if self.predictor_factory:
                predictor = self.predictor_factory.create_predictor(self.config)
                predictor_info = self.predictor_factory.get_predictor_info(predictor)
                self.logger.info(f"🧠 Predictor creado: {predictor_info['type']}")
                
                if self.trading_logger:
                    self.trading_logger.log_prediction(50000, 0.75, predictor_info.get('capabilities', []))
            
            # Iniciar el bot de trading real
            if test_mode:
                return self._run_test_trading()
            else:
                return self._run_production_trading()
                
        except Exception as e:
            self.logger.error(f"Error iniciando sistema de trading: {e}")
            return False
    
    def _run_test_trading(self):
        """Ejecuta trading en modo test"""
        self.logger.info("🧪 Ejecutando en modo TEST...")
        
        try:
            cmd = [sys.executable, "test_bot.py"]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
            
            if result.returncode == 0:
                self.logger.info("✅ Test trading completado")
                return True
            else:
                self.logger.error(f"❌ Error en test trading: {result.stderr}")
                return False
                
        except Exception as e:
            self.logger.error(f"Error en test trading: {e}")
            return False
    
    def _run_production_trading(self):
        """Ejecuta trading en modo producción"""
        self.logger.info("🔥 Ejecutando en modo PRODUCCIÓN...")
        
        try:
            cmd = [sys.executable, "main.py"]
            if CONFIG_MANAGER_AVAILABLE:
                cmd.extend(["--enhanced"])
                
            # Ejecutar main.py en modo producción
            subprocess.Popen(cmd, cwd=".")
            self.logger.info("✅ Sistema de producción iniciado")
            return True
            
        except Exception as e:
            self.logger.error(f"Error iniciando producción: {e}")
            return False
    
    def generate_comprehensive_report(self):
        """Genera reporte completo del sistema"""
        self.logger.info("📊 Generando reporte completo del sistema...")
        
        try:
            report_data = {
                'timestamp': datetime.now().isoformat(),
                'system_status': self.system_status,
                'component_health': self._evaluate_component_health(),
                'integration_status': self._evaluate_integration_status(),
                'performance_metrics': self._evaluate_performance_metrics() if self.metrics else None,
                'environment_info': {
                    'config_manager_available': CONFIG_MANAGER_AVAILABLE,
                    'model_evaluator_available': MODEL_EVALUATOR_AVAILABLE,
                    'predictor_factory_available': PREDICTOR_FACTORY_AVAILABLE,
                    'data_validator_available': DATA_VALIDATOR_AVAILABLE
                }
            }
            
            # Exportar métricas si están disponibles
            if self.metrics:
                try:
                    metrics_file = self.metrics.export_metrics()
                    report_data['metrics_export'] = metrics_file
                except Exception as e:
                    self.logger.error(f"Error exportando métricas: {e}")
            
            # Guardar reporte
            reports_dir = Path(self.config.paths.reports_dir)
            reports_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_file = reports_dir / f'system_report_{timestamp}.json'
            
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"📋 Reporte guardado: {report_file}")
            return str(report_file)
            
        except Exception as e:
            self.logger.error(f"Error generando reporte: {e}")
            return None

def run_nas():
    """Ejecuta Neural Architecture Search"""
    logger = logging.getLogger('nas_optimizer')
    logger.info("🧠 Iniciando Neural Architecture Search...")
    
    try:
        # Verificar si existe nas_optimizer.py
        if not Path("nas_optimizer.py").exists():
            logger.error("❌ nas_optimizer.py no encontrado")
            return
        
        # Ejecutar NAS
        result = subprocess.run([
            sys.executable, "nas_optimizer.py"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ NAS completado exitosamente")
            print("🎯 Arquitectura optimizada disponible")
            print("🔧 Use: python all_in_one.py train --use-nas")
        else:
            logger.error("❌ Error en NAS")
            print(result.stderr)
            
    except Exception as e:
        logger.error(f"Error ejecutando NAS: {e}")

# Modificar función main() para incluir comando nas
def main():
    """Función principal mejorada"""
    if len(sys.argv) < 2:
        print_usage()
        return
    
    command = sys.argv[1].lower()
    
    # Inicializar sistema mejorado
    system = EnhancedAllInOneSystem()
    
    try:
        if command == "check":
            print("🔍 Verificando entorno del sistema...")
            checks = system.check_environment()
            
            print("\n📊 Resultados de verificación:")
            for check, status in checks.items():
                status_icon = "✅" if status else "❌"
                print(f"  {status_icon} {check}")
            
            passed = sum(checks.values())
            total = len(checks)
            print(f"\n📈 Score general: {passed}/{total} ({(passed/total)*100:.1f}%)")
            
        elif command == "setup":
            print("🛠️ Configurando sistema...")
            files_created = system.create_missing_files()
            
            if files_created:
                print(f"✅ Creados {len(files_created)} archivos:")
                for file in files_created:
                    print(f"  📄 {file}")
            else:
                print("ℹ️ No se necesitaron crear archivos")
                
        elif command == "train":
            print("🧠 Iniciando entrenamiento...")
            success = system.run_enhanced_training()
            
            if success:
                print("✅ Entrenamiento completado exitosamente")
            else:
                print("❌ Error en entrenamiento")
                
        elif command == "optimize":
            print("⚡ Ejecutando optimización...")
            success = system.run_advanced_optimization()
            
            if success:
                print("✅ Optimización completada")
            else:
                print("❌ Error en optimización")
                
        elif command == "evaluate":
            print("🔬 Evaluando sistema...")
            results = system.evaluate_system_with_new_tools()
            
            print(f"\n📊 Resultados de evaluación:")
            print(f"  🏥 Salud de componentes: {results['component_health']['score']*100:.1f}%")
            print(f"  🔗 Estado de integración: {results['integration_status']['score']*100:.1f}%")
            
            if results['performance_metrics'].get('score'):
                print(f"  ⚡ Métricas de rendimiento: {results['performance_metrics']['score']*100:.1f}%")
            
            if results['system_readiness']:
                print("🎉 ¡Sistema listo para producción!")
            else:
                print("⚠️ Sistema necesita atención antes de producción")
                
        elif command == "start":
            test_mode = "--test" in sys.argv
            success = system.start_trading_system(test_mode=test_mode)
            
            if success:
                mode = "test" if test_mode else "producción"
                print(f"🚀 Sistema iniciado en modo {mode}")
            else:
                print("❌ Error iniciando sistema")
                
        elif command == "report":
            print("📊 Generando reporte completo...")
            report_file = system.generate_comprehensive_report()
            
            if report_file:
                print(f"✅ Reporte generado: {report_file}")
            else:
                print("❌ Error generando reporte")
                
        elif command == "full":
            print("🎯 Ejecutando configuración completa del sistema...")
            print("=" * 60)
            
            # Paso 1: Verificar entorno
            print("\n🔍 PASO 1: Verificando entorno...")
            checks = system.check_environment()
            passed = sum(checks.values())
            total = len(checks)
            print(f"   📈 Score: {passed}/{total} ({(passed/total)*100:.1f}%)")
            
            # Paso 2: Crear archivos
            print("\n🛠️ PASO 2: Configurando archivos...")
            files_created = system.create_missing_files()
            print(f"   📄 Archivos procesados: {len(files_created)}")
            
            # Paso 3: Entrenamiento
            print("\n🧠 PASO 3: Entrenamiento del modelo...")
            train_success = system.run_enhanced_training()
            print(f"   🎯 Entrenamiento: {'✅ Exitoso' if train_success else '❌ Falló'}")
            
            # Paso 4: Optimización
            print("\n⚡ PASO 4: Optimización avanzada...")
            opt_success = system.run_advanced_optimization()
            print(f"   🎯 Optimización: {'✅ Exitoso' if opt_success else '❌ Falló'}")
            
            # Paso 5: Evaluación
            print("\n🔬 PASO 5: Evaluación del sistema...")
            eval_results = system.evaluate_system_with_new_tools()
            ready = eval_results['system_readiness']
            print(f"   🎯 Sistema: {'✅ Listo' if ready else '⚠️ Necesita atención'}")
            
            # Paso 6: Reporte
            print("\n📊 PASO 6: Generando reporte...")
            report_file = system.generate_comprehensive_report()
            print(f"   📋 Reporte: {'✅ Generado' if report_file else '❌ Error'}")
            
            # Resumen final
            print("\n" + "=" * 60)
            print("🎉 CONFIGURACIÓN COMPLETA FINALIZADA")
            print("=" * 60)
            
            if ready:
                print("✅ ¡Sistema listo para trading!")
                print("\n🚀 Para iniciar trading:")
                print("   • Modo test: python all_in_one.py start --test")
                print("   • Modo producción: python all_in_one.py start")
            else:
                print("⚠️ Sistema necesita atención antes de trading")
                print(f"📋 Ver detalles en: {report_file}")
        elif command == 'deep-optimize':
            system.deep_optimize()
        elif command == 'predict':
            print("🔮 Generando predicción de precio Bitcoin...")
            # TODO: Implementar función de predicción
            print("⚠️ Función de predicción en desarrollo")
        elif command == 'nas':
            run_nas()
        else:
            print(f"❌ Comando desconocido: {command}")
            print_usage()
            
    except KeyboardInterrupt:
        print("\n⏹️ Operación cancelada por el usuario")
    except Exception as e:
        system.logger.error(f"Error ejecutando comando {command}: {e}")
        print(f"❌ Error: {e}")
    finally:
        # Cleanup
        if system.metrics:
            system.metrics.stop_collection()

def print_usage():
    """Muestra información de uso mejorada"""
    print("""
🚀 Sistema Todo-en-Uno para Bot de Trading Bitcoin v2.0

Uso: python all_in_one.py <comando>

Comandos disponibles:
  check      🔍 Verificar entorno y dependencias
  setup      🛠️ Crear archivos y directorios necesarios
  train      🧠 Entrenar modelo con configuración mejorada
  optimize   ⚡ Ejecutar optimización avanzada
  evaluate   🔬 Evaluar sistema con herramientas avanzadas
  start      🚀 Iniciar sistema de trading
             --test para modo de prueba
  report     📊 Generar reporte completo del sistema
  full       🎯 Configuración completa automatizada
  deep-optimize  🚀 Ejecutar optimización profunda del modelo
  predict     🔮 Generar predicciones de precio Bitcoin
  nas         🧠 Ejecutar Neural Architecture Search

Ejemplos:
  python all_in_one.py full           # Configuración completa
  python all_in_one.py start --test   # Iniciar en modo test
  python all_in_one.py start          # Iniciar en producción

Características v2.0:
  ✅ Configuración centralizada (ConfigManager)
  ✅ Sistema de logging avanzado
  ✅ Recolección de métricas automática
  ✅ Validación de datos integrada
  ✅ Factory pattern para predictores
  ✅ Evaluación automática de modelos
  ✅ Reportes comprensivos del sistema
""")

if __name__ == "__main__":
    main()