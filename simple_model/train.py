"""
Script principal para entrenar el modelo simple
"""

from config import Config
from src.data_processor import DataProcessor
from src.feature_engineer import FeatureEngineer
from src.model_trainer import ModelTrainer

def main():
    print("🚀 BITCOIN PREDICTOR SIMPLE - ENTRENAMIENTO")
    print("=" * 50)
    
    # Configuración
    config = Config()
    
    # Inicializar componentes
    data_processor = DataProcessor(config)
    feature_engineer = FeatureEngineer(config)
    model_trainer = ModelTrainer(config)
    
    # 1. Descargar datos (solo la primera vez)
    try:
        data = data_processor.load_data()
    except:
        print("📥 Descargando datos por primera vez...")
        data = data_processor.download_data(period='2y')
    
    print(f"📊 Datos cargados: {len(data)} registros")
    
    # 2. Crear target
    target, price_changes = data_processor.create_target(data)
    
    # 3. Ingeniería de características
    features_df = feature_engineer.create_features(data)
    
    # 4. Preparar datos para entrenamiento
    # Eliminar target de features
    target_aligned = target.loc[features_df.index]
    
    # Seleccionar solo features numéricas
    feature_cols = features_df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in feature_cols if not col.startswith('target')]
    
    X = features_df[feature_cols]
    y = target_aligned
    
    print(f"🎯 Features finales: {len(feature_cols)}")
    print(f"📈 Registros para entrenamiento: {len(X)}")
    
    # 5. Entrenar modelo
    results = model_trainer.train(X, y)
    
    # 6. Guardar modelo
    model_trainer.save_model()
    
    print(f"\n🎉 ¡Entrenamiento completado!")
    print(f"📊 Accuracy final: {results['test_accuracy']:.4f}")
    
if __name__ == "__main__":
    main()