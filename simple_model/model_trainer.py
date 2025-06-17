"""
Entrenador de modelo simple enfocado en precisión
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
from config import Config

class ModelTrainer:
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.scaler = None
        self.feature_importance = None
    
    def train(self, X, y):
        """Entrena modelo de clasificación simple"""
        print("🧠 Entrenando modelo...")
        
        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.TEST_SIZE, 
            random_state=self.config.RANDOM_STATE,
            stratify=y
        )
        
        # Normalizar features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Modelo simple pero efectivo
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=self.config.RANDOM_STATE,
            class_weight='balanced'  # Para balancear clases
        )
        
        # Entrenar
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluar
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        print(f"📊 Accuracy Train: {train_score:.4f}")
        print(f"📊 Accuracy Test: {test_score:.4f}")
        
        # Predicciones detalladas
        y_pred = self.model.predict(X_test_scaled)
        
        print("\n📈 Reporte de Clasificación:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['Bajar', 'Subir']))
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n🔍 Top 10 Features más importantes:")
        print(self.feature_importance.head(10))
        
        return {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'model': self.model,
            'scaler': self.scaler
        }
    
    def save_model(self):
        """Guarda modelo y scaler"""
        model_path = self.config.MODELS_DIR / 'bitcoin_predictor.joblib'
        scaler_path = self.config.MODELS_DIR / 'scaler.joblib'
        importance_path = self.config.MODELS_DIR / 'feature_importance.csv'
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        self.feature_importance.to_csv(importance_path, index=False)
        
        print(f"💾 Modelo guardado: {model_path}")
        print(f"💾 Scaler guardado: {scaler_path}")
        
    def load_model(self):
        """Carga modelo y scaler"""
        model_path = self.config.MODELS_DIR / 'bitcoin_predictor.joblib'
        scaler_path = self.config.MODELS_DIR / 'scaler.joblib'
        
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        
        print(f"📂 Modelo cargado: {model_path}")