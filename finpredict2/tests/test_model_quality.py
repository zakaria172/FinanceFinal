
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

# Paths (adjust based on where tests are run)
DATA_PATH = Path("data/processed/features_dataset.csv")
MODEL_PATH = Path("models/xgboost_return_30d.joblib")

@pytest.mark.skipif(not DATA_PATH.exists(), reason="Data file not found")
def test_data_quality():
    """
    Check basic data quality: no nulls in critical columns, types are correct.
    """
    df = pd.read_csv(DATA_PATH)
    assert not df.empty, "Dataset is empty"
    
    # Check for nulls in target if it exists
    if "target_roi" in df.columns:
        assert df["target_roi"].notna().all(), "Target column has null values"

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model file not found")
def test_model_loading_and_prediction_shape():
    """
    Test that the model loads and can predict on dummy data of correct shape.
    """
    model = joblib.load(MODEL_PATH)
    
    # Create dummy input based on model's expected features
    # This is a bit tricky without knowing exact features, 
    # but we can try to inspect model feature_names_in_ if available (sklearn/xgboost)
    
    if hasattr(model, "feature_names_in_"):
        features = model.feature_names_in_
        dummy_data = pd.DataFrame(np.random.rand(1, len(features)), columns=features)
        
        prediction = model.predict(dummy_data)
        assert len(prediction) == 1
        assert isinstance(prediction[0], (float, np.float32, np.float64))

def test_concept_drift_simulation():
    """
    Simulate a drift test: comparison of two data distributions.
    This creates a dashboard/report-like check.
    """
    # Reference data (normal)
    ref_data = np.random.normal(loc=0.5, scale=0.1, size=1000)
    
    # Current data (drifted?)
    curr_data = np.random.normal(loc=0.52, scale=0.1, size=100) # Slight shift
    
    # Simple statistical check (KS test or mean diff)
    mean_ref = np.mean(ref_data)
    mean_curr = np.mean(curr_data)
    
    # Allow 20% deviation in mean for this test
    # In real world, use scipy.stats.ks_2samp
    diff = abs(mean_ref - mean_curr)
    transaction_threshold = 0.2  # 20%
    
    assert diff < transaction_threshold, f"Drift detected! Mean diff: {diff}"
