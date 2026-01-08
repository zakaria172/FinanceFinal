from fastapi import APIRouter, Depends, HTTPException, status
from typing import List
from sqlalchemy.orm import Session
from . import models, schemas, database
from .auth import get_current_user
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/investment",
    tags=["investment"]
)

# Load models (lazy loading)
ROI_MODEL_PATH = Path("models/xgboost_return_30d.joblib")
DIRECTION_MODEL_PATH = Path("models/rf_direction_model.pkl")
DIRECTION_FEATURES_PATH = Path("models/rf_direction_features.pkl")
PRICE_MODEL_PATH = Path("models/rf_price_model.pkl")
PRICE_FEATURES_PATH = Path("models/rf_price_features.pkl")

_roi_model = None
_dir_model = None
_dir_features = None
_price_model = None
_price_features = None

def get_roi_model():
    global _roi_model
    if _roi_model is None:
        if ROI_MODEL_PATH.exists():
            _roi_model = joblib.load(ROI_MODEL_PATH)
            logger.info(f"Loaded ROI model from {ROI_MODEL_PATH}")
        else:
            logger.warning(f"ROI model not found at {ROI_MODEL_PATH}")
    return _roi_model

def get_direction_model():
    global _dir_model, _dir_features
    if _dir_model is None:
        if DIRECTION_MODEL_PATH.exists() and DIRECTION_FEATURES_PATH.exists():
            _dir_model = joblib.load(DIRECTION_MODEL_PATH)
            _dir_features = joblib.load(DIRECTION_FEATURES_PATH)
            logger.info(f"Loaded Direction model and features")
        else:
            logger.warning("Direction model or features not found")
    return _dir_model, _dir_features

def get_price_model():
    global _price_model, _price_features
    if _price_model is None:
        if PRICE_MODEL_PATH.exists() and PRICE_FEATURES_PATH.exists():
            _price_model = joblib.load(PRICE_MODEL_PATH)
            _price_features = joblib.load(PRICE_FEATURES_PATH)
            logger.info(f"Loaded Price model and features")
        else:
            logger.warning("Price model or features not found")
    return _price_model, _price_features

@router.put("/capital", response_model=schemas.User)
def update_capital(
    capital_update: schemas.UserUpdateCapital,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(database.get_db)
):
    """
    Update the logged-in user's initial capital.
    """
    current_user.initial_capital = capital_update.initial_capital
    db.commit()
    db.refresh(current_user)
    return current_user

@router.get("/simulate", response_model=schemas.InvestmentPrediction)
def simulate_investment(
    amount: float = None,
    days: int = 30,
    ticker: str = None,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(database.get_db)
):
    """
    Simulate investment return based on user's capital,
    predicting the market return for the next 30 days.
    """
    if current_user.initial_capital is None or current_user.initial_capital <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Initial capital not set. Please set capital first."
        )

    # 1. Get the latest data to make a prediction
    # In a real scenario, we would fetch the latest market data for the user's portfolio
    # For this demo, we'll load the latest row from our processed data
    # (Assuming single ticker or global market view for simplicity)
    
    try:
        # Load latest features (in production this would come from a live data feed)
        df = pd.read_csv("data/processed/features_dataset.csv")
        
        # Sort by date to get the very last available market state
        # Sort by date
        if "date" in df.columns:
            df = df.sort_values("date")
        
        # Filter by ticker if provided
        selected_ticker = ticker if ticker else None
        if selected_ticker:
            df_ticker = df[df["ticker"] == selected_ticker]
            if not df_ticker.empty:
                df = df_ticker
            else:
                logger.warning(f"Ticker {selected_ticker} not found, using latest available data")

        # Get the last row (latest state)
        latest_features = df.iloc[[-1]].copy()
        
        # 2. Make Prediction
        roi_model = get_roi_model()
        dir_model, dir_features = get_direction_model()
        price_model, price_features = get_price_model()
        
        predicted_return = 0.05
        predicted_direction = 0
        predicted_price = 0.0
        interpretation = "Analyse en cours..."
        recommendation = "ATTENDRE"
        
        # Predicted ROI
        # ... (keep as is)
        if roi_model is None:
            logger.warning("No ROI model found, using hardcoded fallback")
        elif isinstance(roi_model, dict) and roi_model.get("model_type") == "average_return_fallback":
            predicted_return = roi_model.get("predicted_roi", 0.05)
        else:
            try:
                # Prepare features for ROI model (current implementation drops specific cols)
                exclude_cols = ["date", "ticker", "instrument", "source_file", "Ticker_enc"] + \
                               [col for col in latest_features.columns if col.startswith("target_")]
                X_roi = latest_features.drop(columns=[col for col in exclude_cols if col in latest_features.columns])
                predicted_return = roi_model.predict(X_roi)[0]
            except Exception as e:
                logger.error(f"ROI Prediction failed: {e}")

        # Predicted Direction
        if dir_model is not None and dir_features is not None:
            try:
                X_dir = latest_features[dir_features]
                predicted_direction = int(dir_model.predict(X_dir)[0])
            except Exception as e:
                logger.error(f"Direction Prediction failed: {e}")

        # Predicted Price (Tomorrow)
        if price_model is not None and price_features is not None:
            try:
                X_price = latest_features[price_features]
                predicted_price = float(price_model.predict(X_price)[0])
            except Exception as e:
                logger.error(f"Price Prediction failed: {e}")
        else:
            # Fallback for predicted price
            current_price = latest_features["close"].values[0] if "close" in latest_features.columns else 0
            predicted_price = current_price * (1 + (predicted_return / 30)) # Very rough 1-day step
        
        # 4. Calculate Final Values (moved before interpretation for scaled_return)
        initial = amount if amount is not None else current_user.initial_capital
        actual_days = days if days > 0 else 30
        scaled_return = predicted_return * (actual_days / 30)

        # 3. Interpretation Logic
        if predicted_direction == 1:
            if scaled_return > 0.02:
                interpretation = "Forte opportunité d'achat. Le modèle détecte une tendance nettement haussière avec un rendement solide."
                recommendation = "OUI"
            else:
                interpretation = "Tendance haussière détectée, mais avec une croissance modérée. Prudence conseillée pour le court terme."
                recommendation = "OUI (Modéré)"
        else:
            if scaled_return < 0:
                interpretation = "Risque de baisse détecté. Le modèle suggère une tendance baissière ou instable pour cette période."
                recommendation = "NON"
            else:
                interpretation = "Tendance neutre ou incertaine. Bien que le rendement soit positif, l'absence de direction claire suggère d'attendre."
                recommendation = "ATTENDRE"
        
        roi_pct = scaled_return * 100
        final = initial * (1 + scaled_return)
        
        return {
            "roi_percentage": round(roi_pct, 2),
            "final_capital": round(final, 2),
            "predicted_return": round(scaled_return, 4),
            "duration_days": actual_days,
            "direction": predicted_direction,
            "interpretation": interpretation,
            "predicted_price": round(predicted_price, 2),
            "recommendation": recommendation
        }

    except Exception as e:
        logger.error(f"Error in simulation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error calculating investment simulation"
        )

@router.post("/simulations", response_model=schemas.Simulation)
def save_simulation(
    simulation: schemas.SimulationCreate,
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user)
):
    db_sim = models.Simulation(**simulation.dict(), user_id=current_user.id)
    db.add(db_sim)
    db.commit()
    db.refresh(db_sim)
    return db_sim

@router.get("/simulations", response_model=List[schemas.Simulation])
def get_simulations(
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user)
):
    return db.query(models.Simulation).filter(models.Simulation.user_id == current_user.id).all()
