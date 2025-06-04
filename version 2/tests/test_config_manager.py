import pytest
import yaml
from pathlib import Path
from config_manager import ConfigManager

class TestConfigManager:
    
    def test_config_initialization(self, temp_directory):
        """Test inicialización básica"""
        config_path = temp_directory / "test_config.yaml"
        config = ConfigManager(str(config_path))
        
        assert config.paths.data_dir == "data"
        assert config.trading.trade_amount == 0.001
        assert config.model.sequence_length == 72
    
    def test_config_validation_success(self):
        """Test validación exitosa"""
        config = ConfigManager()
        assert config.validate_config() == True
    
    def test_config_validation_failure(self):
        """Test validación fallida"""
        config = ConfigManager()
        config.trading.trade_amount = -1  # Valor inválido
        assert config.validate_config() == False
    
    def test_config_save_load(self, temp_directory):
        """Test guardar y cargar configuración"""
        config_path = temp_directory / "test_config.yaml"
        config = ConfigManager(str(config_path))
        
        # Modificar configuración
        config.trading.trade_amount = 0.002
        config.save_config()
        
        # Cargar nueva instancia
        config2 = ConfigManager(str(config_path))
        assert config2.trading.trade_amount == 0.002
    
    def test_environment_variable_loading(self, monkeypatch):
        """Test carga de variables de entorno"""
        monkeypatch.setenv("TRADE_AMOUNT", "0.005")
        monkeypatch.setenv("MIN_CONFIDENCE", "0.7")
        
        config = ConfigManager()
        assert config.trading.trade_amount == 0.005
        assert config.trading.min_confidence == 0.7