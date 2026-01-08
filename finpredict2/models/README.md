# Models Directory

This directory contains the trained machine learning models.

## Model Files (Not included in Git)
Due to their large size, the following trained models are excluded from version control:

- `xgboost_return_30d.joblib` - XGBoost model for ROI prediction
- `rf_direction_model.pkl` - Random Forest classifier for market direction
- `rf_direction_features.pkl` - Feature list for direction model
- `rf_price_model.pkl` - Random Forest regressor for price prediction
- `rf_price_features.pkl` - Feature list for price model

## How to Generate Models
Run the training scripts from the project root:
```bash
python scripts/train_roi_model.py
python scripts/train_direction_model.py
python scripts/train_price_model.py
```

Models will be automatically saved to this directory.
