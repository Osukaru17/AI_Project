import time
import threading
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class MetricsCollector:
    """Recolector de métricas del sistema de trading"""
    
    def __init__(self, config_manager=None):
        self.config = config_manager
        self.metrics = defaultdict(deque)
        self.is_collecting = False
        self.collection_thread = None
        self.start_time = datetime.now()
        
        # Configuración
        self.max_metric_history = 1000  # Máximo histórico por métrica
        self.collection_interval = 60   # Intervalo de recolección en segundos
        
        # Métricas del sistema
        self.system_metrics = {
            'predictions_made': 0,
            'trades_executed': 0,
            'successful_trades': 0,
            'failed_trades': 0,
            'total_profit_loss': 0.0,
            'accuracy_rate': 0.0,
            'uptime_seconds': 0
        }
        
        logger.info("MetricsCollector inicializado")
    
    def start_collection(self):
        """Inicia la recolección automática de métricas"""
        if self.is_collecting:
            logger.warning("MetricsCollector ya está recolectando")
            return
        
        self.is_collecting = True
        self.collection_thread = threading.Thread(target=self._collection_loop, daemon=True)
        self.collection_thread.start()
        logger.info("Recolección de métricas iniciada")
    
    def stop_collection(self):
        """Detiene la recolección de métricas"""
        self.is_collecting = False
        if self.collection_thread:
            self.collection_thread.join(timeout=5)
        logger.info("Recolección de métricas detenida")
    
    def _collection_loop(self):
        """Loop principal de recolección"""
        while self.is_collecting:
            try:
                self._collect_system_metrics()
                time.sleep(self.collection_interval)
            except Exception as e:
                logger.error(f"Error en collection loop: {e}")
                time.sleep(10)  # Esperar antes de reintentar
    
    def _collect_system_metrics(self):
        """Recolecta métricas del sistema"""
        try:
            # Actualizar uptime
            uptime = (datetime.now() - self.start_time).total_seconds()
            self.system_metrics['uptime_seconds'] = uptime
            
            # Calcular accuracy rate
            total_trades = self.system_metrics['successful_trades'] + self.system_metrics['failed_trades']
            if total_trades > 0:
                self.system_metrics['accuracy_rate'] = self.system_metrics['successful_trades'] / total_trades
            
            # Registrar métricas con timestamp
            timestamp = datetime.now()
            for metric_name, value in self.system_metrics.items():
                self.record_metric(metric_name, value, timestamp)
            
        except Exception as e:
            logger.error(f"Error recolectando métricas del sistema: {e}")
    
    def record_metric(self, metric_name: str, value: Any, timestamp: Optional[datetime] = None):
        """
        Registra una métrica
        
        Args:
            metric_name: Nombre de la métrica
            value: Valor de la métrica
            timestamp: Timestamp (opcional, usa datetime.now() si no se proporciona)
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        metric_entry = {
            'timestamp': timestamp,
            'value': value
        }
        
        # Agregar a la cola de métricas
        self.metrics[metric_name].append(metric_entry)
        
        # Mantener solo el histórico máximo
        if len(self.metrics[metric_name]) > self.max_metric_history:
            self.metrics[metric_name].popleft()
    
    def increment_counter(self, metric_name: str, increment: int = 1):
        """Incrementa un contador"""
        if metric_name in self.system_metrics:
            self.system_metrics[metric_name] += increment
        else:
            self.system_metrics[metric_name] = increment
        
        self.record_metric(metric_name, self.system_metrics[metric_name])
    
    def update_gauge(self, metric_name: str, value: float):
        """Actualiza un gauge (valor instantáneo)"""
        self.system_metrics[metric_name] = value
        self.record_metric(metric_name, value)
    
    def record_trade_result(self, success: bool, profit_loss: float = 0.0):
        """Registra el resultado de un trade"""
        if success:
            self.increment_counter('successful_trades')
        else:
            self.increment_counter('failed_trades')
        
        self.increment_counter('trades_executed')
        self.system_metrics['total_profit_loss'] += profit_loss
        self.record_metric('total_profit_loss', self.system_metrics['total_profit_loss'])
    
    def record_prediction(self, prediction: float, confidence: float):
        """Registra una predicción"""
        self.increment_counter('predictions_made')
        self.record_metric('prediction_value', prediction)
        self.record_metric('prediction_confidence', confidence)
    
    def get_metric_summary(self, metric_name: str, hours: int = 24) -> Dict:
        """
        Obtiene un resumen de una métrica
        
        Args:
            metric_name: Nombre de la métrica
            hours: Horas hacia atrás para el resumen
            
        Returns:
            Diccionario con estadísticas de la métrica
        """
        if metric_name not in self.metrics:
            return {'error': f'Métrica {metric_name} no encontrada'}
        
        # Filtrar por tiempo
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_entries = [
            entry for entry in self.metrics[metric_name]
            if entry['timestamp'] >= cutoff_time
        ]
        
        if not recent_entries:
            return {'error': f'No hay datos recientes para {metric_name}'}
        
        values = [entry['value'] for entry in recent_entries if isinstance(entry['value'], (int, float))]
        
        if not values:
            return {'error': f'No hay valores numéricos para {metric_name}'}
        
        return {
            'metric_name': metric_name,
            'period_hours': hours,
            'count': len(values),
            'min': min(values),
            'max': max(values),
            'avg': sum(values) / len(values),
            'latest': values[-1] if values else None,
            'latest_timestamp': recent_entries[-1]['timestamp'].isoformat() if recent_entries else None
        }
    
    def get_system_status(self) -> Dict:
        """Obtiene el estado general del sistema"""
        return {
            'uptime_hours': self.system_metrics['uptime_seconds'] / 3600,
            'predictions_made': self.system_metrics['predictions_made'],
            'trades_executed': self.system_metrics['trades_executed'],
            'success_rate': self.system_metrics['accuracy_rate'],
            'total_pnl': self.system_metrics['total_profit_loss'],
            'is_collecting': self.is_collecting,
            'metrics_count': len(self.metrics)
        }
    
    def export_metrics(self, filepath: Optional[str] = None) -> str:
        """
        Exporta métricas a archivo JSON
        
        Args:
            filepath: Ruta del archivo (opcional)
            
        Returns:
            Ruta del archivo creado
        """
        if filepath is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            reports_dir = Path('reports')
            reports_dir.mkdir(exist_ok=True)
            filepath = reports_dir / f'metrics_export_{timestamp}.json'
        
        try:
            # Preparar datos para exportación
            export_data = {
                'export_timestamp': datetime.now().isoformat(),
                'system_metrics': self.system_metrics,
                'historical_metrics': {}
            }
            
            # Convertir métricas históricas
            for metric_name, entries in self.metrics.items():
                export_data['historical_metrics'][metric_name] = [
                    {
                        'timestamp': entry['timestamp'].isoformat(),
                        'value': entry['value']
                    }
                    for entry in list(entries)  # Convertir deque a lista
                ]
            
            # Guardar archivo
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Métricas exportadas a: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Error exportando métricas: {e}")
            raise
    
    def clear_metrics(self, metric_name: Optional[str] = None):
        """
        Limpia métricas
        
        Args:
            metric_name: Nombre específico de métrica o None para limpiar todas
        """
        if metric_name:
            if metric_name in self.metrics:
                self.metrics[metric_name].clear()
                logger.info(f"Métrica {metric_name} limpiada")
        else:
            self.metrics.clear()
            self.system_metrics = {key: 0 for key in self.system_metrics}
            logger.info("Todas las métricas limpiadas")