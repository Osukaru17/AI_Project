import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Dict, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class DataValidator:
    """Validador robusto de datos de mercado"""
    
    @staticmethod
    def validate_market_data(df: pd.DataFrame, strict: bool = True) -> Tuple[bool, List[str]]:
        """
        Valida la integridad de datos de mercado
        
        Args:
            df: DataFrame con datos de mercado
            strict: Si True, aplica validaciones estrictas
            
        Returns:
            Tupla (es_válido, lista_errores)
        """
        errors = []
        
        if df is None or df.empty:
            errors.append("DataFrame está vacío o es None")
            return False, errors
        
        # Verificar columnas requeridas
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            errors.append(f"Columnas faltantes: {missing_cols}")
        
        # Verificar consistencia de precios OHLC
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            # High >= max(open, close)
            if not (df['high'] >= df[['open', 'close']].max(axis=1)).all():
                errors.append("Precios high inconsistentes con open/close")
            
            # Low <= min(open, close)
            if not (df['low'] <= df[['open', 'close']].min(axis=1)).all():
                errors.append("Precios low inconsistentes con open/close")
        
        # Verificar valores nulos
        if not df.empty:
            available_cols = [col for col in required_cols if col in df.columns]
            null_counts = df[available_cols].isnull().sum()
            if null_counts.any():
                errors.append(f"Valores nulos encontrados: {null_counts.to_dict()}")
        
        # Verificar valores negativos en precios y volumen
        if 'volume' in df.columns:
            if (df['volume'] < 0).any():
                errors.append("Volúmenes negativos detectados")
        
        price_cols = [col for col in ['open', 'high', 'low', 'close'] if col in df.columns]
        for col in price_cols:
            if (df[col] <= 0).any():
                errors.append(f"Precios no positivos en columna {col}")
        
        # Verificaciones estrictas
        if strict:
            # Verificar outliers extremos
            if 'close' in df.columns and len(df) > 1:
                price_changes = df['close'].pct_change().abs()
                extreme_changes = price_changes > 0.5  # Cambios > 50%
                if extreme_changes.any():
                    errors.append(f"Cambios de precio extremos detectados: {extreme_changes.sum()} casos")
        
        return len(errors) == 0, errors
    
    @staticmethod
    def clean_market_data(df: pd.DataFrame, config: Optional[Dict] = None) -> pd.DataFrame:
        """
        Limpia y corrige datos de mercado
        
        Args:
            df: DataFrame con datos de mercado
            config: Configuración de limpieza (opcional)
            
        Returns:
            DataFrame limpio
        """
        if config is None:
            config = {
                'remove_outliers': True,
                'fill_missing': True,
                'outlier_threshold': 0.2,  # 20% de cambio máximo
                'interpolation_method': 'linear'
            }
        
        try:
            if df is None or df.empty:
                logger.warning("DataFrame vacío para limpieza")
                return pd.DataFrame()
            
            df_clean = df.copy()
            
            # 1. Rellenar valores faltantes
            if config.get('fill_missing', True):
                numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
                
                # Forward fill primero, luego backward fill
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(method='ffill')
                df_clean[numeric_cols] = df_clean[numeric_cols].fillna(method='bfill')
                
                # Si aún hay NaN, rellenar con mediana
                for col in numeric_cols:
                    if df_clean[col].isnull().any():
                        median_val = df_clean[col].median()
                        df_clean[col] = df_clean[col].fillna(median_val)
            
            # 2. Corregir consistencia OHLC
            if all(col in df_clean.columns for col in ['open', 'high', 'low', 'close']):
                # Asegurar high >= max(open, close)
                df_clean['high'] = df_clean[['open', 'close', 'high']].max(axis=1)
                
                # Asegurar low <= min(open, close)
                df_clean['low'] = df_clean[['open', 'close', 'low']].min(axis=1)
            
            # 3. Remover outliers extremos
            if config.get('remove_outliers', True) and 'close' in df_clean.columns:
                threshold = config.get('outlier_threshold', 0.2)
                
                if len(df_clean) > 1:
                    price_changes = df_clean['close'].pct_change().abs()
                    outlier_mask = price_changes > threshold
                    
                    if outlier_mask.any():
                        logger.info(f"Removiendo {outlier_mask.sum()} outliers extremos")
                        
                        # Interpolar valores outlier
                        for col in ['open', 'high', 'low', 'close']:
                            if col in df_clean.columns:
                                df_clean.loc[outlier_mask, col] = np.nan
                                df_clean[col] = df_clean[col].interpolate(method='linear')
            
            # 4. Asegurar volúmenes positivos
            if 'volume' in df_clean.columns:
                df_clean.loc[df_clean['volume'] < 0, 'volume'] = 0
                
                # Si volumen es 0, usar mediana
                zero_volume_mask = df_clean['volume'] == 0
                if zero_volume_mask.any():
                    median_volume = df_clean['volume'][df_clean['volume'] > 0].median()
                    if not np.isnan(median_volume):
                        df_clean.loc[zero_volume_mask, 'volume'] = median_volume
            
            # 5. Asegurar precios positivos
            price_cols = [col for col in ['open', 'high', 'low', 'close'] if col in df_clean.columns]
            for col in price_cols:
                negative_mask = df_clean[col] <= 0
                if negative_mask.any():
                    logger.warning(f"Corrigiendo {negative_mask.sum()} precios no positivos en {col}")
                    # Usar interpolación para valores no positivos
                    df_clean.loc[negative_mask, col] = np.nan
                    df_clean[col] = df_clean[col].interpolate(method='linear')
                    
                    # Si aún hay problemas, usar mediana
                    if (df_clean[col] <= 0).any():
                        median_price = df_clean[col][df_clean[col] > 0].median()
                        if not np.isnan(median_price):
                            df_clean.loc[df_clean[col] <= 0, col] = median_price
            
            logger.info(f"Datos limpiados: {len(df_clean)} filas")
            return df_clean
            
        except Exception as e:
            logger.error(f"Error limpiando datos: {e}")
            return df  # Retornar datos originales si la limpieza falla
    
    @staticmethod
    def detect_anomalies(df: pd.DataFrame) -> Dict:
        """
        Detecta anomalías en los datos de mercado
        
        Args:
            df: DataFrame con datos de mercado
            
        Returns:
            Diccionario con información sobre anomalías
        """
        try:
            anomalies = {
                'gaps': [],
                'spikes': [],
                'flat_periods': [],
                'volume_anomalies': []
            }
            
            if df.empty or 'close' not in df.columns:
                return anomalies
            
            # 1. Detectar gaps de precio
            if len(df) > 1:
                price_changes = df['close'].pct_change().abs()
                gap_threshold = 0.1  # 10%
                gaps = price_changes > gap_threshold
                
                if gaps.any():
                    gap_indices = df.index[gaps].tolist()
                    anomalies['gaps'] = gap_indices[:10]  # Limitar a 10
            
            # 2. Detectar spikes de precio
            if len(df) > 5:
                rolling_std = df['close'].rolling(window=5).std()
                z_scores = np.abs((df['close'] - df['close'].rolling(window=5).mean()) / rolling_std)
                spikes = z_scores > 3
                
                if spikes.any():
                    spike_indices = df.index[spikes].tolist()
                    anomalies['spikes'] = spike_indices[:10]
            
            # 3. Detectar períodos planos (precio sin cambios)
            if len(df) > 3:
                price_diff = df['close'].diff().abs()
                flat_threshold = df['close'].std() * 0.001  # 0.1% del std
                flat_periods = price_diff < flat_threshold
                
                # Encontrar secuencias de períodos planos
                flat_sequences = []
                in_flat = False
                start_idx = None
                
                for i, is_flat in enumerate(flat_periods):
                    if is_flat and not in_flat:
                        in_flat = True
                        start_idx = i
                    elif not is_flat and in_flat:
                        in_flat = False
                        if i - start_idx > 5:  # Secuencia de más de 5 períodos
                            flat_sequences.append((start_idx, i-1))
                
                anomalies['flat_periods'] = flat_sequences[:5]
            
            # 4. Detectar anomalías de volumen
            if 'volume' in df.columns and len(df) > 5:
                median_volume = df['volume'].median()
                volume_threshold = median_volume * 10  # 10x el volumen mediano
                
                high_volume = df['volume'] > volume_threshold
                if high_volume.any():
                    high_vol_indices = df.index[high_volume].tolist()
                    anomalies['volume_anomalies'] = high_vol_indices[:10]
            
            return anomalies
            
        except Exception as e:
            logger.error(f"Error detectando anomalías: {e}")
            return {'error': str(e)}
    
    @staticmethod
    def validate_time_series(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Valida aspectos específicos de series temporales
        
        Args:
            df: DataFrame con datos de mercado (debe tener índice temporal)
            
        Returns:
            Tupla (es_válido, lista_errores)
        """
        errors = []
        
        try:
            # Verificar si tiene índice temporal
            if not isinstance(df.index, pd.DatetimeIndex):
                errors.append("Índice no es tipo DatetimeIndex")
                return len(errors) == 0, errors
            
            # Verificar orden temporal
            if not df.index.is_monotonic_increasing:
                errors.append("Índice temporal no está ordenado")
            
            # Verificar duplicados temporales
            if df.index.has_duplicates:
                duplicates_count = df.index.duplicated().sum()
                errors.append(f"Índice tiene {duplicates_count} timestamps duplicados")
            
            # Verificar gaps temporales grandes
            if len(df) > 1:
                time_diffs = df.index.to_series().diff()
                median_diff = time_diffs.median()
                
                # Gaps mayores a 5x la diferencia mediana
                large_gaps = time_diffs > (median_diff * 5)
                if large_gaps.any():
                    gap_count = large_gaps.sum()
                    errors.append(f"Detectados {gap_count} gaps temporales grandes")
            
            # Verificar rango temporal razonable
            time_range = df.index.max() - df.index.min()
            if time_range.total_seconds() < 3600:  # Menos de 1 hora
                errors.append("Rango temporal muy pequeño (< 1 hora)")
            
            return len(errors) == 0, errors
            
        except Exception as e:
            errors.append(f"Error validando serie temporal: {str(e)}")
            return False, errors