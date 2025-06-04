#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Predictor Simple de Bitcoin - Fallback
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime

logger = logging.getLogger('simple_predictor')

class SimplePricePredictor:
    """Predictor simple como fallback"""
    
    def __init__(self):
        self.prediction_history = []
        logger.info("SimplePricePredictor inicializado exitosamente")
    
    def predict_next_5min(self, data):
        """Predicción simple para próximos 5 minutos"""
        try:
            if data is None or data.empty:
                return 50000.0
            
            if 'close' not in data.columns:
                return 50000.0
            
            current_price = data['close'].iloc[-1]
            
            # Predicción basada en tendencia simple
            if len(data) >= 5:
                recent_prices = data['close'].tail(5)
                trend = (recent_prices.iloc[-1] - recent_prices.iloc[0]) / recent_prices.iloc[0]
                predicted_price = current_price * (1 + trend * 0.5)
                confidence = 0.6
            else:
                predicted_price = current_price * 1.001
                confidence = 0.5
            
            # Registrar predicción
            self.prediction_history.append({
                'timestamp': datetime.now(),
                'prediction': predicted_price,
                'confidence': confidence
            })
            
            return float(predicted_price)
            
        except Exception as e:
            logger.error(f"Error en predicción simple: {e}")
            return 50000.0
