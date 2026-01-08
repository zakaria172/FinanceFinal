import pandas as pd
import numpy as np
import logging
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

from src.data.consolidator import rename_columns
from src.data.cleaner import clean_pipeline
from src.features.technical import feature_engineering_pipeline
from src.features.targets import create_all_targets

def main():
    logger.info("🎬 Starting Simple Test")
    try:
        df = pd.read_csv("data/processed/merged_raw.csv")
        logger.info(f"Raw shape: {df.shape}")
        
        df = rename_columns(df)
        logger.info(f"Renamed shape: {df.shape}")
        
        df = clean_pipeline(df)
        logger.info(f"Cleaned shape: {df.shape}")
        
        df = feature_engineering_pipeline(df)
        logger.info(f"Features shape: {df.shape}")
        
        df = create_all_targets(df, horizons=[1, 30])
        logger.info(f"Targets shape: {df.shape}")
        
        print("✅ Simple Test Success")
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()
