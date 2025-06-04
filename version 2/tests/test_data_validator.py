import pytest
import pandas as pd
import numpy as np
from data_validator import DataValidator

class TestDataValidator:
    
    def test_valid_market_data(self, sample_market_data):
        """Test datos válidos"""
        is_valid, errors = DataValidator.validate_market_data(sample_market_data)
        assert is_valid == True
        assert len(errors) == 0
    
    def test_missing_columns(self):
        """Test columnas faltantes"""
        df = pd.DataFrame({'close': [100, 101, 102]})
        is_valid, errors = DataValidator.validate_market_data(df)
        assert is_valid == False
        assert any("Missing required columns" in error for error in errors)
    
    def test_invalid_ohlc_consistency(self):
        """Test inconsistencia OHLC"""
        df = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [99, 100, 101],  # High < Open (inválido)
            'low': [98, 99, 100],
            'close': [101, 102, 103],
            'volume': [1000, 1100, 1200]
        })
        is_valid, errors = DataValidator.validate_market_data(df)
        assert is_valid == False
    
    def test_data_cleaning(self):
        """Test limpieza de datos"""
        # Crear datos con outliers
        df = pd.DataFrame({
            'open': [100, 101, 1000, 102],  # Outlier en posición 2
            'high': [101, 102, 1001, 103],
            'low': [99, 100, 999, 101],
            'close': [100.5, 101.5, 1000.5, 102.5],
            'volume': [1000, 1100, 1200, 1300]
        })
        
        cleaned_df = DataValidator.clean_market_data(df)
        assert len(cleaned_df) < len(df)  # Outlier removido
    
    def test_empty_dataframe(self):
        """Test DataFrame vacío"""
        df = pd.DataFrame()
        is_valid, errors = DataValidator.validate_market_data(df)
        assert is_valid == False
        assert "DataFrame is empty" in errors[0]