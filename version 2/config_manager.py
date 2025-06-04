import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import json
from dataclasses import dataclass, asdict

@dataclass
class PathsConfig:
    data_dir: str = "data"
    models_dir: str = "models_advanced"
    reports_dir: str = "reports"
    log_file: str = "log/trading_bot.log"

@dataclass
class TradingConfig:
    trade_amount: float = 0.001
    prediction_threshold: float = 0.005
    min_confidence: float = 0.6
    max_daily_trades: int = 50

@dataclass
class ModelConfig:
    sequence_length: int = 72
    feature_columns: list = None
    model_name: str = "btc_price_predictor_multitask_lstm.h5"
    scaler_name: str = "feature_scaler.pkl"

    def __post_init__(self):
        if self.feature_columns is None:
            self.feature_columns = ['close', 'volume', 'rsi', 'bollinger_width', 'volatility']

class ConfigManager:
    """Centralized configuration management system"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else Path("config.yaml")
        self.paths = PathsConfig()
        self.trading = TradingConfig()
        self.model = ModelConfig()
        
        self._load_config()
    
    def _load_config(self):
        """Load configuration from YAML file"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config_data = yaml.safe_load(f)
                    
                self._update_from_dict(config_data)
                logging.info(f"Configuration loaded from {self.config_path}")
            else:
                logging.warning(f"Config file {self.config_path} not found. Using defaults.")
                
        except Exception as e:
            logging.error(f"Error loading config: {e}. Using defaults.")
    
    def _update_from_dict(self, config_dict: Dict[str, Any]):
        """Update configuration from dictionary"""
        for section_name, section_data in config_dict.items():
            if hasattr(self, section_name) and isinstance(section_data, dict):
                section_obj = getattr(self, section_name)
                for key, value in section_data.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
    
    def get_model_path(self) -> Path:
        """Get full path to model file"""
        return Path(self.paths.models_dir) / self.model.model_name
    
    def get_scaler_path(self) -> Path:
        """Get full path to scaler file"""
        return Path(self.paths.models_dir) / self.model.scaler_name
    
    def get_data_path(self) -> Path:
        """Get full path to data directory"""
        return Path(self.paths.data_dir)
    
    def get_reports_path(self) -> Path:
        """Get full path to reports directory"""
        return Path(self.paths.reports_dir)
    
    def validate_config(self) -> bool:
        """Validate configuration values"""
        try:
            # Validate trading parameters
            assert 0 < self.trading.trade_amount <= 1, "Trade amount must be between 0 and 1"
            assert 0 < self.trading.prediction_threshold <= 0.1, "Prediction threshold must be between 0 and 0.1"
            assert 0 < self.trading.min_confidence <= 1, "Min confidence must be between 0 and 1"
            
            # Validate model parameters
            assert self.model.sequence_length > 0, "Sequence length must be positive"
            assert len(self.model.feature_columns) > 0, "Feature columns cannot be empty"
            
            return True
            
        except AssertionError as e:
            logging.error(f"Configuration validation failed: {e}")
            return False
    
    def save_config(self):
        """Save current configuration to file"""
        try:
            config_dict = {
                'paths': asdict(self.paths),
                'trading': asdict(self.trading),
                'model': asdict(self.model)
            }
            
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
            
            logging.info(f"Configuration saved to {self.config_path}")
        except Exception as e:
            logging.error(f"Error saving config: {e}")