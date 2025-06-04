import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

def setup_logging(config_manager=None, log_level: str = "INFO") -> logging.Logger:
    """
    Configura el sistema de logging mejorado
    
    Args:
        config_manager: ConfigManager instance (opcional)
        log_level: Nivel de logging (INFO, DEBUG, WARNING, ERROR)
    
    Returns:
        Logger configurado
    """
    try:
        # Determinar archivo de log
        if config_manager and hasattr(config_manager.paths, 'log_file'):
            log_file = Path(config_manager.paths.log_file)
        else:
            log_file = Path("log/trading_bot.log")
        
        # Crear directorio de logs
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Configurar formato
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Configurar logger principal
        logger = logging.getLogger('trading_system')
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # Limpiar handlers existentes
        logger.handlers.clear()
        
        # Handler para archivo
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        logger.addHandler(file_handler)
        
        # Handler para consola
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)
        logger.addHandler(console_handler)
        
        logger.info(f"Logging configurado: {log_file}")
        return logger
        
    except Exception as e:
        # Fallback a logging básico
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        logger = logging.getLogger('trading_system')
        logger.warning(f"Logging básico activado debido a error: {e}")
        return logger

class TradingLogger:
    """Logger especializado para operaciones de trading"""
    
    def __init__(self, logger_name: str = "trading_operations"):
        self.logger = logging.getLogger(logger_name)
        self.trade_count = 0
        
    def log_prediction(self, prediction: float, confidence: float, features_used: list):
        """Log de predicciones del modelo"""
        self.logger.info(
            f"PREDICTION | Price: ${prediction:,.2f} | "
            f"Confidence: {confidence:.2%} | "
            f"Features: {', '.join(features_used)}"
        )
    
    def log_trade_signal(self, signal: str, price: float, reason: str):
        """Log de señales de trading"""
        self.trade_count += 1
        self.logger.info(
            f"TRADE_SIGNAL #{self.trade_count} | "
            f"Signal: {signal} | Price: ${price:,.2f} | "
            f"Reason: {reason}"
        )
    
    def log_trade_execution(self, side: str, amount: float, price: float, success: bool):
        """Log de ejecución de trades"""
        status = "SUCCESS" if success else "FAILED"
        self.logger.info(
            f"TRADE_EXEC | {side.upper()} {amount:.6f} BTC @ ${price:,.2f} | "
            f"Status: {status}"
        )
    
    def log_error(self, error: str, context: str = ""):
        """Log de errores"""
        self.logger.error(f"ERROR | {context} | {error}")
    
    def log_performance(self, metric: str, value: float, period: str = ""):
        """Log de métricas de rendimiento"""
        self.logger.info(
            f"PERFORMANCE | {metric}: {value:.4f} | Period: {period}"
        )