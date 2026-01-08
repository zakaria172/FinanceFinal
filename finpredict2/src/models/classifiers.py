"""
Classification models for market direction prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
# import xgboost as xgb
import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class RandomForestClassifierModel:
    """
    Random Forest Classifier for directional prediction.
    """
    
    def __init__(self, 
                 n_estimators: int = 200,
                 max_depth: int = 10,
                 min_samples_split: int = 10,
                 random_state: int = 42):
        """
        Args:
            n_estimators: Number of trees
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split an internal node
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )
        
        logger.info("Random Forest Classifier initialized")
    
    def fit(self, X_train, y_train):
        """Train the model"""
        logger.info("Training Random Forest Classifier...")
        self.model.fit(X_train, y_train)
        logger.info("✓ Training complete")
        return self
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Make probability predictions"""
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average='weighted'),
            "recall": recall_score(y_test, y_pred, average='weighted'),
            "f1": f1_score(y_test, y_pred, average='weighted')
        }
        
        logger.info("\n" + "="*50)
        logger.info("EVALUATION - RANDOM FOREST CLASSIFIER")
        logger.info("="*50)
        logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall:    {metrics['recall']:.4f}")
        logger.info(f"F1 Score:  {metrics['f1']:.4f}")
        logger.info("="*50 + "\n")
        
        return metrics
    
    def save(self, filepath: str):
        """Save the model"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, filepath)
        logger.info(f"✓ Model saved: {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """Load a saved model"""
        model = RandomForestClassifierModel()
        model.model = joblib.load(filepath)
        logger.info(f"✓ Model loaded: {filepath}")
        return model


class XGBoostClassifierModel:
    """
    XGBoost Classifier for directional prediction.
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
            n_estimators: Number of trees
            learning_rate: Learning rate
            max_depth: Maximum depth of trees
            subsample: Subsample ratio of columns when constructing each tree
            colsample_bytree: Subsample ratio of columns when constructing each tree
            early_stopping_rounds: Rounds for early stopping
        """
        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
            "use_label_encoder": False
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None
        
        logger.info("XGBoost Classifier initialized")
        logger.info(f"Params: {self.params}")
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
        """
        logger.info("Training XGBoost Classifier...")
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model = xgb.XGBClassifier(**self.params)
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=False
        )
        
        logger.info(f"✓ Training complete (Best iteration: {self.model.best_iteration})")
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained! Call fit() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Make probability predictions"""
        if self.model is None:
            raise ValueError("Model not trained! Call fit() first.")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average='weighted'),
            "recall": recall_score(y_test, y_pred, average='weighted'),
            "f1": f1_score(y_test, y_pred, average='weighted')
        }
        
        logger.info("\n" + "="*50)
        logger.info("EVALUATION - XGBOOST CLASSIFIER")
        logger.info("="*50)
        logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall:    {metrics['recall']:.4f}")
        logger.info(f"F1 Score:  {metrics['f1']:.4f}")
        logger.info("="*50 + "\n")
        
        return metrics
    
    def get_feature_importance(self, feature_names: list, top_n: int = 20):
        """
        Return feature importance.
        """
        if self.model is None:
            raise ValueError("Model not trained!")
        
        importance = self.model.feature_importances_
        
        df_importance = pd.DataFrame({
            "feature": feature_names,
            "importance": importance
        }).sort_values("importance", ascending=False)
        
        logger.info(f"\n📊 Top {top_n} most important features:")
        for idx, row in df_importance.head(top_n).iterrows():
            logger.info(f"   {row['feature']:30s}: {row['importance']:.4f}")
        
        return df_importance
    
    def save(self, filepath: str):
        """Save the model"""
        if self.model is None:
            raise ValueError("Model not trained!")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(filepath)
        logger.info(f"✓ Model saved: {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """Load a saved model"""
        model_wrapper = XGBoostClassifierModel()
        model_wrapper.model = xgb.XGBClassifier()
        model_wrapper.model.load_model(filepath)
        logger.info(f"✓ Model loaded: {filepath}")
        return model_wrapper


if __name__ == "__main__":
    print("=== Testing Classifiers Module ===\n")
    
    # Generate synthetic data
    np.random.seed(42)
    X_train = np.random.randn(1000, 10)
    # Binary target (0 or 1)
    y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] + np.random.randn(1000) * 0.1 > 0).astype(int)
    
    X_test = np.random.randn(200, 10)
    y_test = (X_test[:, 0] + 0.5 * X_test[:, 1] + np.random.randn(200) * 0.1 > 0).astype(int)
    
    # Test Random Forest Classifier
    rf_model = RandomForestClassifierModel(n_estimators=50)
    rf_model.fit(X_train, y_train)
    rf_model.evaluate(X_test, y_test)
    
    # Test XGBoost Classifier
    xgb_model = XGBoostClassifierModel(n_estimators=50, learning_rate=0.1)
    xgb_model.fit(X_train, y_train)
    xgb_model.evaluate(X_test, y_test)
    
    print("\n✓ Tests passed")
