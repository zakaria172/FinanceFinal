import pandas as pd
import numpy as np
import os
import joblib
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

def train_and_save_roi_model():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "features_dataset.csv")
    models_dir = os.path.join(base_dir, "models")
    
    os.makedirs(models_dir, exist_ok=True)
    
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Target for ROI is usually return_30d (or similar based on project name)
    # Looking at features_dataset logic, we use return_30d
    target_col = "target_return_30d" 
    if target_col not in df.columns:
        # Fallback to any return_30d column
        potential_targets = [c for c in df.columns if "return_30d" in c]
        if potential_targets:
            target_col = potential_targets[0]
        else:
            print("Error: Return 30d target column not found.")
            return

    # Prepare features: drop non-numeric or metadata columns
    exclude_cols = ["date", "ticker", "instrument", "source_file", "Ticker_enc"] + \
                   [col for col in df.columns if col.startswith("target_")]
    X = df.drop(columns=[col for col in exclude_cols if col in df.columns])
    y = df[target_col]
    
    # Handle NaN
    valid_idx = y.notna()
    X = X[valid_idx].fillna(0)
    y = y[valid_idx]
    
    print(f"Optimizing XGBoost ROI Model on {len(X)} samples...")
    
    # Hyperparameter Space
    param_dist = {
        'n_estimators': [100, 200, 400],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2]
    }
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
    
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=15,
        cv=tscv,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    search.fit(X, y)
    
    print(f"Best Parameters: {search.best_params_}")
    print(f"Best CV MSE: {-search.best_score_:.4f}")
    
    best_model = search.best_estimator_
    
    # Save
    model_path = os.path.join(models_dir, "xgboost_return_30d.joblib")
    joblib.dump(best_model, model_path)
    
    print(f"ROI Prediction Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save_roi_model()
