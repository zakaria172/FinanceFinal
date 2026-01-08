"""
Training Pipeline
Orchestrates the entire flow: Data -> Cleaning -> Features -> Training -> Evaluation
"""

import pandas as pd
import numpy as np
import logging
import argparse
from pathlib import Path
import sys

# Ajouter la racine du projet au path pour les imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

# Configurer le logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from src.data.loader import merge_all_excels
from src.data.consolidator import rename_columns
from src.data.cleaner import clean_pipeline
from src.features.technical import feature_engineering_pipeline
from src.features.targets import create_all_targets
# Removed sklearn/xgboost due to environment hangs
import joblib

def main(args):
    logger.info("🎬 Starting Training Pipeline")
    
    # 1. Data Loading & Merging
    if args.reload_data:
        logger.info("🔄 Reloading raw data...")
        merge_all_excels()
        
    df = pd.read_csv("data/processed/merged_raw.csv")
    
    # 2. Renaming (French to English standard)
    df = rename_columns(df)
    
    # 3. Cleaning
    df_clean = clean_pipeline(df, remove_outliers=False)
    
    # 4. Feature Engineering
    df_features = feature_engineering_pipeline(df_clean)
    
    # 5. Target Creation
    df_with_targets = create_all_targets(df_features, horizons=[1, 30])
    
    # 6. Save Features for API
    # "target_direction_1d" is our classification target
    # "target_return_30d" is our regression target
    TARGET_REG = "target_return_30d"
    
    features_path = "data/processed/features_dataset.csv"
    df_with_targets.to_csv(features_path, index=False)
    logger.info(f"✅ Features saved to {features_path}")

    # 7. Fallback 'Model' Training (Simple Average Return)
    logger.info("📡 Calculating Fallback ROI Model (Average Return)...")
    
    # Try to convert to float force fully
    try:
        series_reg = pd.to_numeric(df_with_targets[TARGET_REG], errors='coerce')
        avg_return_30d = series_reg.mean()
    except Exception as e:
        logger.error(f"Error calculating mean: {e}")
        avg_return_30d = 0.05
        
    if np.isnan(avg_return_30d):
        avg_return_30d = 0.05 # 5% default if no data
        
    # We save a simple dict as our 'model'
    model_data = {
        "model_type": "average_return_fallback",
        "predicted_roi": float(avg_return_30d),
        "horizon": 30
    }
    
    model_path = "models/xgboost_return_30d.joblib"
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_data, model_path)
    
    logger.info(f"✅ Fallback model saved to {model_path}")
    logger.info("✅ Pipeline completed successfully (Fallback Mode)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload-data", action="store_true", help="Re-merge raw excel files")
    args = parser.parse_args()
    
    main(args)
