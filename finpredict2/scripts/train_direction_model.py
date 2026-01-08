import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

def train_and_save_model():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "features_dataset.csv")
    models_dir = os.path.join(base_dir, "models")
    
    os.makedirs(models_dir, exist_ok=True)
    
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Create Target based on return_1d
    df["Direction"] = (df["return_1d"] > 0).astype(int)
    
    # Define Features
    feature_cols = [
        "return_1d",
        "return_5d",
        "return_20d",
        "volatility_5", 
        "volatility_20"
    ]
    
    # Handle NaN
    df = df.dropna(subset=feature_cols)
    
    X = df[feature_cols]
    y = df["Direction"]
    
    print(f"Optimizing RandomForestClassifier on {len(X)} samples...")
    
    # Define Hyperparameter Space
    param_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 5, 10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }
    
    # TimeSeriesSplit for cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    rf = RandomForestClassifier(random_state=42)
    
    # Randomized Search
    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=20,
        cv=tscv,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    search.fit(X, y)
    
    print(f"Best Parameters: {search.best_params_}")
    print(f"Best Cross-Validation Accuracy: {search.best_score_:.4f}")
    
    best_model = search.best_estimator_
    
    # Save Model and Features
    model_path = os.path.join(models_dir, "rf_direction_model.pkl")
    features_path = os.path.join(models_dir, "rf_direction_features.pkl")
    
    joblib.dump(best_model, model_path)
    joblib.dump(list(X.columns), features_path)
    
    print(f"Model saved to {model_path}")
    print(f"Features saved to {features_path}")

if __name__ == "__main__":
    train_and_save_model()
