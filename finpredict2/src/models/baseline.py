"""
Modèles baseline et avancés pour prédiction boursière
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
# import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class BaselineModel:
    """
    Modèle baseline: Linear Regression
    
    Simple, rapide, interpretable.
    Établit la performance minimale à battre.
    """
    
    def __init__(self, model_type: str = "linear"):
        """
        Args:
            model_type: "linear" ou "ridge" (régularisation L2)
        """
        self.model_type = model_type
        
        if model_type == "linear":
            self.model = LinearRegression()
        elif model_type == "ridge":
            self.model = Ridge(alpha=1.0)
        else:
            raise ValueError(f"Type inconnu: {model_type}")
        
        logger.info(f"Baseline model initialisé: {model_type}")
    
    def fit(self, X_train, y_train):
        """Entraîner le modèle"""
        logger.info("Entraînement du modèle baseline...")
        self.model.fit(X_train, y_train)
        logger.info("✓ Entraînement terminé")
        return self
    
    def predict(self, X):
        """Prédictions"""
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """Évaluer les performances"""
        y_pred = self.predict(X_test)
        
        metrics = {
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred)
        }
        
        logger.info("\n" + "="*50)
        logger.info(f"ÉVALUATION - {self.model_type.upper()}")
        logger.info("="*50)
        logger.info(f"RMSE: {metrics['rmse']:.6f}")
        logger.info(f"MAE:  {metrics['mae']:.6f}")
        logger.info(f"R²:   {metrics['r2']:.6f}")
        logger.info("="*50 + "\n")
        
        return metrics
    
    def save(self, filepath: str):
        """Sauvegarder le modèle"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, filepath)
        logger.info(f"✓ Modèle sauvegardé: {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """Charger un modèle sauvegardé"""
        model = BaselineModel()
        model.model = joblib.load(filepath)
        logger.info(f"✓ Modèle chargé: {filepath}")
        return model


class XGBoostModel:
    """
    Modèle avancé: XGBoost
    
    Gradient Boosting performant pour données tabulaires.
    Capture les non-linéarités et interactions complexes.
    """
    
    def __init__(self, 
                 n_estimators: int = 500,
                 learning_rate: float = 0.01,
                 max_depth: int = 5,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 early_stopping_rounds: int = 50):
        """
        Args:
            n_estimators: Nombre d'arbres
            learning_rate: Taux d'apprentissage
            max_depth: Profondeur maximale des arbres
            subsample: Fraction de l'échantillon pour chaque arbre
            colsample_bytree: Fraction des features pour chaque arbre
            early_stopping_rounds: Arrêt anticipé si pas d'amélioration
        """
        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "objective": "reg:squarederror",
            "random_state": 42,
            "n_jobs": -1
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None
        
        logger.info("XGBoost model initialisé")
        logger.info(f"Paramètres: {self.params}")
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Entraîner le modèle XGBoost.
        
        Args:
            X_train: Features train
            y_train: Target train
            X_val: Features validation (optionnel, pour early stopping)
            y_val: Target validation
        """
        logger.info("Entraînement du modèle XGBoost...")
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model = xgb.XGBRegressor(**self.params)
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=False
        )
        
        logger.info(f"✓ Entraînement terminé ({self.model.best_iteration} iterations)")
        
        return self
    
    def predict(self, X):
        """Prédictions"""
        if self.model is None:
            raise ValueError("Modèle non entraîné! Utilisez fit() d'abord.")
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """Évaluer les performances"""
        y_pred = self.predict(X_test)
        
        metrics = {
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
            "mape": np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        logger.info("\n" + "="*50)
        logger.info("ÉVALUATION - XGBOOST")
        logger.info("="*50)
        logger.info(f"RMSE: {metrics['rmse']:.6f}")
        logger.info(f"MAE:  {metrics['mae']:.6f}")
        logger.info(f"R²:   {metrics['r2']:.6f}")
        logger.info(f"MAPE: {metrics['mape']:.2f}%")
        logger.info("="*50 + "\n")
        
        return metrics
    
    def get_feature_importance(self, feature_names: list, top_n: int = 20):
        """
        Retourne l'importance des features.
        
        Args:
            feature_names: Liste des noms de features
            top_n: Nombre de top features à afficher
            
        Returns:
            DataFrame avec importance
        """
        if self.model is None:
            raise ValueError("Modèle non entraîné!")
        
        importance = self.model.feature_importances_
        
        df_importance = pd.DataFrame({
            "feature": feature_names,
            "importance": importance
        }).sort_values("importance", ascending=False)
        
        logger.info(f"\n📊 Top {top_n} features les plus importantes:")
        for idx, row in df_importance.head(top_n).iterrows():
            logger.info(f"   {row['feature']:30s}: {row['importance']:.4f}")
        
        return df_importance
    
    def save(self, filepath: str):
        """Sauvegarder le modèle"""
        if self.model is None:
            raise ValueError("Modèle non entraîné!")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(filepath)
        logger.info(f"✓ Modèle sauvegardé: {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """Charger un modèle sauvegardé"""
        model_wrapper = XGBoostModel()
        model_wrapper.model = xgb.XGBRegressor()
        model_wrapper.model.load_model(filepath)
        logger.info(f"✓ Modèle chargé: {filepath}")
        return model_wrapper


class RandomForestModel:
    """
    Alternative: Random Forest
    
    Ensemble de décision trees, robuste aux outliers.
    """
    
    def __init__(self, 
                 n_estimators: int = 200,
                 max_depth: int = 10,
                 min_samples_split: int = 10):
        """
        Args:
            n_estimators: Nombre d'arbres
            max_depth: Profondeur maximale
            min_samples_split: Nombre minimum de samples pour split
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=-1
        )
        
        logger.info("Random Forest model initialisé")
    
    def fit(self, X_train, y_train):
        """Entraîner le modèle"""
        logger.info("Entraînement du Random Forest...")
        self.model.fit(X_train, y_train)
        logger.info("✓ Entraînement terminé")
        return self
    
    def predict(self, X):
        """Prédictions"""
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """Évaluer les performances"""
        y_pred = self.predict(X_test)
        
        metrics = {
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred)
        }
        
        logger.info("\n" + "="*50)
        logger.info("ÉVALUATION - RANDOM FOREST")
        logger.info("="*50)
        logger.info(f"RMSE: {metrics['rmse']:.6f}")
        logger.info(f"MAE:  {metrics['mae']:.6f}")
        logger.info(f"R²:   {metrics['r2']:.6f}")
        logger.info("="*50 + "\n")
        
        return metrics


if __name__ == "__main__":
    print("=== Test des modèles ===\n")
    
    # Générer des données synthétiques
    np.random.seed(42)
    X_train = np.random.randn(1000, 10)
    y_train = X_train[:, 0] + 0.5 * X_train[:, 1] + np.random.randn(1000) * 0.1
    
    X_test = np.random.randn(200, 10)
    y_test = X_test[:, 0] + 0.5 * X_test[:, 1] + np.random.randn(200) * 0.1
    
    # Test Baseline
    baseline = BaselineModel(model_type="linear")
    baseline.fit(X_train, y_train)
    baseline.evaluate(X_test, y_test)
    
    # Test XGBoost
    xgb_model = XGBoostModel(n_estimators=100, learning_rate=0.1)
    xgb_model.fit(X_train, y_train)
    xgb_model.evaluate(X_test, y_test)
    
    print("\n✓ Tests réussis")
