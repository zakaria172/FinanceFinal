import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

def train_and_save_price_model():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "features_dataset.csv")
    models_dir = os.path.join(base_dir, "models")
    
    os.makedirs(models_dir, exist_ok=True)
    
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Define Target and Drop irrelevant columns
    target_col = "target_price_1d"
    if target_col not in df.columns:
        print(f"Error: {target_col} column not found in dataset.")
        return

    # Features selection
    feature_cols = [
        "return_1d",
        "return_5d",
        "return_20d",
        "volatility_5", 
        "volatility_20",
        "close"
    ]
    
    # Handle NaN/Inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + [target_col])
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"Optimizing RandomForestRegressor on {len(X)} samples...")
    
    # Hyperparameter Space
    param_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 5, 10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    rf = RandomForestRegressor(random_state=42)
    
    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=20,
        cv=tscv,
        scoring='r2',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    search.fit(X, y)
    
    print(f"Best Parameters: {search.best_params_}")
    print(f"Best Cross-Validation R2: {search.best_score_:.4f}")
    
    best_model = search.best_estimator_
    
    # Save
    model_path = os.path.join(models_dir, "rf_price_model.pkl")
    features_path = os.path.join(models_dir, "rf_price_features.pkl")
    
    joblib.dump(best_model, model_path)
    joblib.dump(list(X.columns), features_path)
    
    print(f"Price Prediction Model saved to {model_path}")
    print(f"Features saved to {features_path}")

if __name__ == "__main__":
    train_and_save_price_model()
