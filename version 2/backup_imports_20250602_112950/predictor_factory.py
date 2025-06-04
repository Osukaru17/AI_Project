import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

class PredictorFactory:
    """Factory para crear predictores según disponibilidad de recursos"""
    
    @staticmethod
    def create_predictor(config_manager=None):
        """
        Crea el predictor más apropiado según los recursos disponibles
        
        Args:
            config_manager: ConfigManager instance
            
        Returns:
            Instancia del predictor
        """
        try:
            # Verificar si el modelo avanzado está disponible
            if config_manager and hasattr(config_manager, 'paths'):
                model_path = Path(config_manager.paths.models_dir) / config_manager.model.model_name
                
                if model_path.exists():
                    logger.info("✅ Modelo avanzado encontrado, creando BitcoinPricePredictor")
                    try:
                        # Intentar importar el predictor avanzado
                        from main import EnhancedBitcoinPricePredictor
                        return EnhancedBitcoinPricePredictor(config_manager)
                    except ImportError as e:
                        logger.warning(f"Error importando predictor avanzado: {e}")
                else:
                    logger.warning(f"Modelo no encontrado: {model_path}")
            
            # Fallback a predictor simple
            logger.warning("⚠️ Requisitos avanzados no disponibles, usando predictor simple")
            
            try:
                from simple_predictor import SimplePricePredictor
                return SimplePricePredictor(config_manager)
            except ImportError:
                logger.error("SimplePricePredictor no disponible")
                return PredictorFactory._create_mock_predictor()
                
        except Exception as e:
            logger.error(f"Error creando predictor: {e}")
            return PredictorFactory._create_mock_predictor()
    
    @staticmethod
    def _create_mock_predictor():
        """Crea un predictor mock para testing"""
        class MockPredictor:
            def __init__(self, *args, **kwargs):
                self.logger = logging.getLogger('mock_predictor')
                self.logger.info("MockPredictor inicializado")
            
            def predict_next_5min(self, data=None):
                if data is not None and hasattr(data, 'iloc') and len(data) > 0:
                    base_price = data['close'].iloc[-1] if 'close' in data.columns else 50000
                else:
                    base_price = 50000
                return base_price * 1.001, 0.5
            
            def get_predictor_info(self):
                return {
                    'type': 'MockPredictor',
                    'capabilities': ['basic_prediction'],
                    'version': '1.0'
                }
        
        return MockPredictor()
    
    @staticmethod
    def validate_predictor(predictor) -> bool:
        """
        Valida que un predictor tenga la interfaz correcta
        
        Args:
            predictor: Instancia del predictor a validar
            
        Returns:
            bool: True si es válido
        """
        try:
            # Verificar que tenga el método predict_next_5min
            if not hasattr(predictor, 'predict_next_5min'):
                logger.error("Predictor no tiene método predict_next_5min")
                return False
            
            # Verificar que el método sea callable
            if not callable(getattr(predictor, 'predict_next_5min')):
                logger.error("predict_next_5min no es callable")
                return False
            
            # Test básico de predicción
            import pandas as pd
            
            # Crear datos de prueba
            test_data = pd.DataFrame({
                'close': [50000, 50100, 50050, 50200],
                'volume': [100, 150, 120, 180]
            })
            
            result = predictor.predict_next_5min(test_data)
            
            # Verificar que retorne una tupla con dos valores
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                logger.error(f"predict_next_5min debe retornar tupla de 2 elementos, retornó: {type(result)}")
                return False
            
            price, confidence = result
            
            # Verificar tipos
            if not isinstance(price, (int, float)):
                logger.error(f"Precio debe ser numérico, es: {type(price)}")
                return False
            
            if not isinstance(confidence, (int, float)):
                logger.error(f"Confianza debe ser numérica, es: {type(confidence)}")
                return False
            
            # Verificar rangos razonables
            if price <= 0:
                logger.error(f"Precio debe ser positivo: {price}")
                return False
            
            if not (0 <= confidence <= 1):
                logger.error(f"Confianza debe estar entre 0 y 1: {confidence}")
                return False
            
            logger.info("✅ Predictor validado exitosamente")
            return True
            
        except Exception as e:
            logger.error(f"Error validando predictor: {e}")
            return False
    
    @staticmethod
    def get_predictor_info(predictor) -> Dict[str, Any]:
        """
        Obtiene información sobre un predictor
        
        Args:
            predictor: Instancia del predictor
            
        Returns:
            Dict con información del predictor
        """
        try:
            # Intentar obtener info del predictor si tiene el método
            if hasattr(predictor, 'get_predictor_info'):
                return predictor.get_predictor_info()
            
            # Info genérica
            predictor_type = type(predictor).__name__
            
            return {
                'type': predictor_type,
                'capabilities': ['basic_prediction'],
                'version': 'unknown'
            }
            
        except Exception as e:
            logger.error(f"Error obteniendo info del predictor: {e}")
            return {
                'type': 'unknown',
                'capabilities': [],
                'version': 'unknown',
                'error': str(e)
            }
    
    @staticmethod
    def list_available_predictors() -> dict:
        """Lista predictores disponibles"""
        available = {
            'EnhancedBitcoinPricePredictor': False,
            'SimplePricePredictor': False,
            'MockPredictor': True
        }
        
        try:
            from main import EnhancedBitcoinPricePredictor
            available['EnhancedBitcoinPricePredictor'] = True
        except ImportError:
            pass
        
        try:
            from simple_predictor import SimplePricePredictor
            available['SimplePricePredictor'] = True
        except ImportError:
            pass
        
        return available