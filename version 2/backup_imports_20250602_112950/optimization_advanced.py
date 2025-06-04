#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Sistema de Optimización Avanzada para Bot de Trading Bitcoin v2.0
Integrado con ConfigManager y nuevos módulos
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json
from itertools import product
import warnings
warnings.filterwarnings('ignore')

# NUEVAS INTEGRACIONES
try:
    from config_manager import ConfigManager
    from logging_config import setup_logging, TradingLogger
    from metrics_collector import MetricsCollector
    from data_validator import DataValidator
    from model_evaluator import ModelEvaluator
    ENHANCED_OPTIMIZATION_AVAILABLE = True
    print("[OK] Sistema de optimización mejorado disponible")
except ImportError as e:
    ENHANCED_OPTIMIZATION_AVAILABLE = False
    print(f"[WARNING] Optimización básica - Módulos avanzados no disponibles: {e}")

# Imports tradicionales
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("[WARNING] Optuna no disponible - Optimización básica")

try:
    from sklearn.model_selection import ParameterGrid, cross_val_score
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

class EnhancedOptimizer:
    """Optimizador avanzado con integración completa"""
    
    def __init__(self):
        # Configuración centralizada
        if ENHANCED_OPTIMIZATION_AVAILABLE:
            self.config = ConfigManager()
            self.logger = setup_logging(self.config).getChild('optimizer')
            self.metrics = MetricsCollector(self.config)
            self.trading_logger = TradingLogger('optimizer')
            self.model_evaluator = ModelEvaluator(self.config)
            
            self.logger.info("🎯 Optimizador avanzado inicializado")
            self.metrics.start_collection()
        else:
            self.config = self._create_fallback_config()
            self.logger = self._setup_basic_logging()
            self.metrics = None
            self.trading_logger = None
            self.model_evaluator = None
            
            self.logger.warning("[WARNING] Optimizador básico inicializado")
        
        # Estado del optimizador
        self.optimization_history = []
        self.best_params = None
        self.best_score = -np.inf
        
        # Espacios de búsqueda
        self.parameter_spaces = self._define_parameter_spaces()
    
    def _create_fallback_config(self):
        """Configuración de fallback"""
        class FallbackConfig:
            def __init__(self):
                self.trading = type('Trading', (), {
                    'min_confidence': 0.65,
                    'max_daily_trades': 50
                })()
                self.model = type('Model', (), {
                    'sequence_length': 72,
                    'batch_size': 32
                })()
                self.paths = type('Paths', (), {
                    'reports_dir': 'reports'
                })()
        return FallbackConfig()
    
    def _setup_basic_logging(self):
        """Setup logging básico"""
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger('optimizer')
    
    def _define_parameter_spaces(self) -> Dict:
        """Define espacios de parámetros para optimización"""
        return {
            'trading_params': {
                'min_confidence': [0.5, 0.6, 0.65, 0.7, 0.75, 0.8],
                'trade_amount': [0.001, 0.005, 0.01, 0.02],
                'max_daily_trades': [10, 20, 30, 50, 100],
                'stop_loss': [0.01, 0.02, 0.03, 0.05],
                'take_profit': [0.01, 0.015, 0.02, 0.03, 0.05]
            },
            'model_params': {
                'sequence_length': [48, 72, 96, 120, 144],
                'batch_size': [16, 32, 64, 128],
                'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
                'dropout_rate': [0.2, 0.3, 0.4, 0.5],
                'lstm_units': [[64, 32], [128, 64], [256, 128], [128, 64, 32]]
            },
            'feature_params': {
                'rsi_periods': [[14], [7, 14], [14, 21], [7, 14, 21]],
                'ma_periods': [[20, 50], [12, 26, 50], [20, 50, 100, 200]],
                'volatility_windows': [[5, 20], [10, 20, 60], [5, 10, 20, 60]],
                'use_volume_features': [True, False],
                'use_technical_indicators': [True, False]
            }
        }
    
    def optimize_trading_strategy(self, optimization_type: str = "comprehensive") -> Dict:
        """Optimización principal de estrategia de trading"""
        self.logger.info(f"🎯 Iniciando optimización: {optimization_type}")
        
        if optimization_type == "comprehensive":
            return self._comprehensive_optimization()
        elif optimization_type == "trading_only":
            return self._optimize_trading_parameters()
        elif optimization_type == "model_only":
            return self._optimize_model_parameters()
        elif optimization_type == "features_only":
            return self._optimize_feature_engineering()
        else:
            self.logger.error(f"Tipo de optimización desconocido: {optimization_type}")
            return {}
    
    def _comprehensive_optimization(self) -> Dict:
        """Optimización comprensiva de todos los parámetros"""
        self.logger.info(" Ejecutando optimización comprensiva...")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'optimization_type': 'comprehensive',
            'results': {}
        }
        
        try:
            # 1. Optimizar parámetros de trading
            self.logger.info(" Paso 1: Optimizando parámetros de trading...")
            trading_results = self._optimize_trading_parameters()
            results['results']['trading'] = trading_results
            
            if self.metrics:
                self.metrics.record_metric('trading_optimization_score', trading_results.get('best_score', 0))
            
            # 2. Optimizar modelo si está disponible
            if self.model_evaluator:
                self.logger.info(" Paso 2: Optimizando parámetros del modelo...")
                model_results = self._optimize_model_parameters()
                results['results']['model'] = model_results
                
                if self.metrics:
                    self.metrics.record_metric('model_optimization_score', model_results.get('best_score', 0))
            
            # 3. Optimizar ingeniería de características
            self.logger.info(" Paso 3: Optimizando ingeniería de características...")
            feature_results = self._optimize_feature_engineering()
            results['results']['features'] = feature_results
            
            if self.metrics:
                self.metrics.record_metric('feature_optimization_score', feature_results.get('best_score', 0))
            
            # 4. Optimización integrada con Optuna si está disponible
            if OPTUNA_AVAILABLE:
                self.logger.info(" Paso 4: Optimización integrada con Optuna...")
                optuna_results = self._optuna_optimization()
                results['results']['optuna'] = optuna_results
                
                if self.metrics:
                    self.metrics.record_metric('optuna_optimization_score', optuna_results.get('best_score', 0))
            
            # 5. Calcular score combinado
            combined_score = self._calculate_combined_score(results['results'])
            results['combined_score'] = combined_score
            results['best_configuration'] = self._extract_best_configuration(results['results'])
            
            # 6. Guardar resultados
            self._save_optimization_results(results)
            
            # 7. Log final
            self.logger.info(f"[OK] Optimización completada - Score: {combined_score:.4f}")
            
            if self.trading_logger:
                self.trading_logger.log_performance('optimization_completion', combined_score, 'comprehensive')
            
            return results
            
        except Exception as e:
            self.logger.error(f"[ERROR] Error en optimización comprensiva: {e}")
            return {'error': str(e)}
        finally:
            if self.metrics:
                self.metrics.stop_collection()
    
    def _optimize_trading_parameters(self) -> Dict:
        """Optimiza parámetros específicos de trading"""
        self.logger.info("[INFO] Optimizando parámetros de trading...")

        best_score = -np.inf
        best_params = None
        results_history = []
        
        try:
            # Grid search sobre parámetros de trading
            param_grid = self.parameter_spaces['trading_params']
            
            # Generar combinaciones
            param_combinations = []
            keys = list(param_grid.keys())
            values = list(param_grid.values())
            
            for combination in product(*values):
                param_dict = dict(zip(keys, combination))
                param_combinations.append(param_dict)
            
            self.logger.info(f"Evaluando {len(param_combinations)} combinaciones...")
            
            # Evaluar cada combinación
            for i, params in enumerate(param_combinations):
                try:
                    score = self._evaluate_trading_strategy(params)
                    
                    result = {
                        'params': params,
                        'score': score,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    results_history.append(result)
                    
                    if score > best_score:
                        best_score = score
                        best_params = params.copy()
                        self.logger.info(f" Nuevo mejor resultado: {score:.4f} con {params}")
                    
                    # Log progreso cada 10 evaluaciones
                    if (i + 1) % 10 == 0:
                        self.logger.info(f"Progreso: {i + 1}/{len(param_combinations)} - Mejor: {best_score:.4f}")
                
                except Exception as e:
                    self.logger.warning(f"Error evaluando parámetros {params}: {e}")
                    continue
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'total_evaluations': len(results_history),
                'history': results_history[-10:]  # Guardar solo los últimos 10
            }
            
        except Exception as e:
            self.logger.error(f"Error en optimización de trading: {e}")
            return {'error': str(e)}
    
    def _optimize_model_parameters(self) -> Dict:
        """Optimiza parámetros del modelo"""
        if not self.model_evaluator:
            self.logger.warning("ModelEvaluator no disponible")
            return {'error': 'ModelEvaluator not available'}
        
        self.logger.info(" Optimizando parámetros del modelo...")
        
        best_score = -np.inf
        best_params = None
        results_history = []
        
        try:
            param_grid = self.parameter_spaces['model_params']
            
            # Generar combinaciones (limitadas para evitar explotar memoria)
            limited_combinations = []
            for seq_len in param_grid['sequence_length'][:3]:  # Limitar a 3 valores
                for batch_size in param_grid['batch_size'][:2]:  # Limitar a 2 valores
                    for lr in param_grid['learning_rate'][:3]:  # Limitar a 3 valores
                        for dropout in param_grid['dropout_rate'][:2]:  # Limitar a 2 valores
                            limited_combinations.append({
                                'sequence_length': seq_len,
                                'batch_size': batch_size,
                                'learning_rate': lr,
                                'dropout_rate': dropout
                            })
            
            self.logger.info(f"Evaluando {len(limited_combinations)} combinaciones de modelo...")
            
            for i, params in enumerate(limited_combinations):
                try:
                    score = self._evaluate_model_performance(params)
                    
                    result = {
                        'params': params,
                        'score': score,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    results_history.append(result)
                    
                    if score > best_score:
                        best_score = score
                        best_params = params.copy()
                        self.logger.info(f" Nuevo mejor modelo: {score:.4f}")
                    
                    if (i + 1) % 5 == 0:
                        self.logger.info(f"Progreso modelo: {i + 1}/{len(limited_combinations)}")
                
                except Exception as e:
                    self.logger.warning(f"Error evaluando modelo {params}: {e}")
                    continue
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'total_evaluations': len(results_history),
                'history': results_history[-5:]  # Guardar solo los últimos 5
            }
            
        except Exception as e:
            self.logger.error(f"Error en optimización de modelo: {e}")
            return {'error': str(e)}
    
    def _optimize_feature_engineering(self) -> Dict:
        """Optimiza parámetros de ingeniería de características"""
        self.logger.info(" Optimizando ingeniería de características...")
        
        best_score = -np.inf
        best_params = None
        results_history = []
        
        try:
            param_grid = self.parameter_spaces['feature_params']
            
            # Generar combinaciones de características
            combinations = []
            for rsi_periods in param_grid['rsi_periods']:
                for ma_periods in param_grid['ma_periods']:
                    for vol_windows in param_grid['volatility_windows']:
                        for use_volume in param_grid['use_volume_features']:
                            for use_technical in param_grid['use_technical_indicators']:
                                combinations.append({
                                    'rsi_periods': rsi_periods,
                                    'ma_periods': ma_periods,
                                    'volatility_windows': vol_windows,
                                    'use_volume_features': use_volume,
                                    'use_technical_indicators': use_technical
                                })
            
            self.logger.info(f"Evaluando {len(combinations)} combinaciones de características...")
            
            for i, params in enumerate(combinations):
                try:
                    score = self._evaluate_feature_combination(params)
                    
                    result = {
                        'params': params,
                        'score': score,
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    results_history.append(result)
                    
                    if score > best_score:
                        best_score = score
                        best_params = params.copy()
                        self.logger.info(f" Mejores características: {score:.4f}")
                    
                    if (i + 1) % 10 == 0:
                        self.logger.info(f"Progreso características: {i + 1}/{len(combinations)}")
                
                except Exception as e:
                    self.logger.warning(f"Error evaluando características {params}: {e}")
                    continue
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'total_evaluations': len(results_history),
                'history': results_history[-10:]
            }
            
        except Exception as e:
            self.logger.error(f"Error en optimización de características: {e}")
            return {'error': str(e)}
    
    def _optuna_optimization(self) -> Dict:
        """Optimización avanzada con Optuna"""
        if not OPTUNA_AVAILABLE:
            return {'error': 'Optuna not available'}
        
        self.logger.info(" Iniciando optimización con Optuna...")
        
        try:
            def objective(trial):
                # Definir parámetros a optimizar
                params = {
                    'min_confidence': trial.suggest_float('min_confidence', 0.5, 0.8),
                    'trade_amount': trial.suggest_float('trade_amount', 0.001, 0.02),
                    'max_daily_trades': trial.suggest_int('max_daily_trades', 10, 100),
                    'sequence_length': trial.suggest_categorical('sequence_length', [48, 72, 96, 120]),
                    'learning_rate': trial.suggest_loguniform('learning_rate', 1e-4, 1e-2),
                    'dropout_rate': trial.suggest_float('dropout_rate', 0.2, 0.5)
                }
                
                # Evaluar configuración
                return self._evaluate_combined_strategy(params)
            
            # Crear estudio
            study = optuna.create_study(
                direction='maximize',
                sampler=TPESampler(seed=42),
                pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
            )
            
            # Optimizar
            study.optimize(objective, n_trials=50, timeout=1800)  # 30 minutos máximo
            
            return {
                'best_params': study.best_params,
                'best_score': study.best_value,
                'n_trials': len(study.trials),
                'optimization_history': [
                    {'trial': t.number, 'value': t.value, 'params': t.params}
                    for t in study.trials[-10:]  # Últimos 10 trials
                ]
            }
            
        except Exception as e:
            self.logger.error(f"Error en optimización Optuna: {e}")
            return {'error': str(e)}
    
    def _evaluate_trading_strategy(self, params: Dict) -> float:
        """Evalúa una estrategia de trading específica"""
        try:
            # Simulación simplificada de trading
            np.random.seed(42)
            
            # Generar datos sintéticos para evaluación
            n_trades = 100
            confidence_threshold = params['min_confidence']
            
            # Simular trades basados en parámetros
            confidences = np.random.uniform(0.4, 0.9, n_trades)
            valid_trades = confidences >= confidence_threshold
            
            if valid_trades.sum() == 0:
                return 0.0
            
            # Simular resultados de trades
            success_rate = 0.6  # Base success rate
            trade_results = np.random.binomial(1, success_rate, valid_trades.sum())
            
            # Calcular métricas
            total_trades = valid_trades.sum()
            successful_trades = trade_results.sum()
            accuracy = successful_trades / total_trades if total_trades > 0 else 0
            
            # Penalizar por exceso de trades
            max_trades = params.get('max_daily_trades', 50)
            trade_penalty = max(0, total_trades - max_trades) * 0.01
            
            score = accuracy - trade_penalty
            
            return max(0, score)
            
        except Exception as e:
            self.logger.error(f"Error evaluando estrategia: {e}")
            return 0.0
    
    def _evaluate_model_performance(self, params: Dict) -> float:
        """Evalúa rendimiento del modelo con parámetros específicos"""
        try:
            # Simulación de entrenamiento y evaluación de modelo
            if not self.model_evaluator:
                # Simulación básica
                complexity_penalty = params.get('sequence_length', 72) / 200.0
                lr_factor = 1.0 - abs(np.log10(params.get('learning_rate', 0.001)) + 3) / 2
                dropout_factor = 1.0 - abs(params.get('dropout_rate', 0.3) - 0.3)
                
                score = 0.7 + 0.1 * lr_factor + 0.1 * dropout_factor - 0.1 * complexity_penalty
                return max(0, min(1, score))
            
            # Evaluación real si ModelEvaluator está disponible
            # (Implementar cuando sea necesario)
            return 0.75  # Placeholder
            
        except Exception as e:
            self.logger.error(f"Error evaluando modelo: {e}")
            return 0.0
    
    def _evaluate_feature_combination(self, params: Dict) -> float:
        """Evalúa combinación de características"""
        try:
            # Simulación de evaluación de características
            base_score = 0.6
            
            # Bonus por usar características técnicas
            if params.get('use_technical_indicators', False):
                base_score += 0.1
            
            # Bonus por usar características de volumen
            if params.get('use_volume_features', False):
                base_score += 0.05
            
            # Penalidad por complejidad excesiva
            complexity = (
                len(params.get('rsi_periods', [])) +
                len(params.get('ma_periods', [])) +
                len(params.get('volatility_windows', []))
            )
            
            complexity_penalty = max(0, complexity - 10) * 0.01
            
            score = base_score - complexity_penalty
            
            return max(0, min(1, score))
            
        except Exception as e:
            self.logger.error(f"Error evaluando características: {e}")
            return 0.0
    
    def _evaluate_combined_strategy(self, params: Dict) -> float:
        """Evalúa estrategia combinada para Optuna"""
        try:
            # Dividir parámetros por categoría
            trading_params = {k: v for k, v in params.items() 
                            if k in ['min_confidence', 'trade_amount', 'max_daily_trades']}
            model_params = {k: v for k, v in params.items() 
                          if k in ['sequence_length', 'learning_rate', 'dropout_rate']}
            
            # Evaluar cada componente
            trading_score = self._evaluate_trading_strategy(trading_params)
            model_score = self._evaluate_model_performance(model_params)
            
            # Combinar scores con pesos
            combined_score = 0.6 * trading_score + 0.4 * model_score
            
            return combined_score
            
        except Exception as e:
            self.logger.error(f"Error evaluando estrategia combinada: {e}")
            return 0.0
    
    def _calculate_combined_score(self, results: Dict) -> float:
        """Calcula score combinado de todos los resultados"""
        try:
            scores = []
            weights = []
            
            if 'trading' in results and 'best_score' in results['trading']:
                scores.append(results['trading']['best_score'])
                weights.append(0.4)
            
            if 'model' in results and 'best_score' in results['model']:
                scores.append(results['model']['best_score'])
                weights.append(0.3)
            
            if 'features' in results and 'best_score' in results['features']:
                scores.append(results['features']['best_score'])
                weights.append(0.2)
            
            if 'optuna' in results and 'best_score' in results['optuna']:
                scores.append(results['optuna']['best_score'])
                weights.append(0.1)
            
            if not scores:
                return 0.0
            
            # Normalizar pesos
            total_weight = sum(weights)
            normalized_weights = [w / total_weight for w in weights]
            
            # Calcular score ponderado
            combined_score = sum(s * w for s, w in zip(scores, normalized_weights))
            
            return combined_score
            
        except Exception as e:
            self.logger.error(f"Error calculando score combinado: {e}")
            return 0.0
    
    def _extract_best_configuration(self, results: Dict) -> Dict:
        """Extrae la mejor configuración de todos los resultados"""
        try:
            best_config = {}
            
            # Extraer mejores parámetros de cada categoría
            if 'trading' in results and 'best_params' in results['trading']:
                best_config.update(results['trading']['best_params'])
            
            if 'model' in results and 'best_params' in results['model']:
                best_config.update(results['model']['best_params'])
            
            if 'features' in results and 'best_params' in results['features']:
                best_config.update(results['features']['best_params'])
            
            if 'optuna' in results and 'best_params' in results['optuna']:
                # Optuna puede sobrescribir parámetros con mejores valores
                best_config.update(results['optuna']['best_params'])
            
            return best_config
            
        except Exception as e:
            self.logger.error(f"Error extrayendo mejor configuración: {e}")
            return {}
    
    def _save_optimization_results(self, results: Dict):
        """Guarda resultados de optimización"""
        try:
            reports_dir = Path(self.config.paths.reports_dir)
            reports_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'optimization_results_{timestamp}.json'
            filepath = reports_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            self.logger.info(f"[OK] Resultados guardados: {filepath}")

        except Exception as e:
            self.logger.error(f"Error guardando resultados: {e}")

class DeepModelOptimizer:
    """Optimizador profundo para mejora radical del modelo"""
    
    def __init__(self, config):
        self.config = config
        self.models_dir = Path("models_advanced")
        self.reports_dir = Path("reports")
        self.reports_dir.mkdir(exist_ok=True)
        
        # Setup logger
        if hasattr(config, 'logger'):
            self.logger = config.logger
        else:
            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger('deep_optimizer')
        
    def optimize_model_deeply(self):
        """Ejecuta optimización profunda del modelo"""
        self.logger.info("🚀 Iniciando optimización profunda...")
    
    def optimize_model_deeply(self):
        """Ejecuta optimización profunda del modelo"""
        self.logger.info("🚀 Iniciando optimización profunda...")
        
        try:
            # 1. Generar datos realistas
            df = self._create_realistic_bitcoin_data(n_samples=8000)
            
            # 2. Preparar features avanzadas
            X, y, feature_columns = self._prepare_advanced_features(df)
            
            # 3. Entrenar modelo optimizado
        except Exception as e:
            self.logger.error(f"Error en optimización profunda: {e}")
            return None
            final_results = self._comprehensive_evaluation(model, *test_data)
            
            return final_results
            
        except Exception as e:
            self.logger.error(f"Error en optimización profunda: {e}")
            return None
    
    # ... resto de métodos de optimize_model_deep.py ...

def run_deep_optimization(config):
    """Función pública para ejecutar optimización profunda"""
    optimizer = DeepModelOptimizer(config)
    return optimizer.optimize_model_deeply()

def main():
    """Función principal de optimización"""
    print("⚡ Sistema de Optimización Avanzada v2.0")
    print("=" * 50)
    
    # Verificar argumentos
    enhanced_mode = "--enhanced" in sys.argv
    
    if enhanced_mode and not ENHANCED_OPTIMIZATION_AVAILABLE:
        print("[ERROR] Modo mejorado solicitado pero módulos no disponibles")
        print("[INFO] Ejecutando optimización básica...")

    try:
        # Crear optimizador
        optimizer = EnhancedOptimizer()
        
        # Determinar tipo de optimización
        if len(sys.argv) > 1 and sys.argv[1] not in ['--enhanced']:
            optimization_type = sys.argv[1]
        else:
            optimization_type = "comprehensive"
        
        print(f"🎯 Tipo de optimización: {optimization_type}")
        
        # Ejecutar optimización
        results = optimizer.optimize_trading_strategy(optimization_type)
        
        if 'error' in results:
            print(f"[ERROR] Error en optimización: {results['error']}")
            return
        
        # Mostrar resultados
        print("\n Resultados de Optimización:")
        print(f"   Score combinado: {results.get('combined_score', 0):.4f}")
        
        if 'best_configuration' in results:
            print("   Mejor configuración:")
            for key, value in results['best_configuration'].items():
                print(f"    {key}: {value}")

        print("[OK] Optimización completada exitosamente")

    except Exception as e:
        print(f"[ERROR] Error crítico en optimización: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()