
import pytest
from unittest.mock import MagicMock, patch
import pandas as pd

# Mock dataset for simulation
mock_df = pd.DataFrame({
    "date": ["2023-01-01", "2023-01-02"],
    "ticker": ["ABC", "ABC"],
    "return_1d": [0.01, 0.02],
    "return_5d": [0.03, 0.04],
    "return_20d": [0.05, 0.06],
    "volatility_5": [0.1, 0.11],
    "volatility_20": [0.2, 0.21],
    "close": [350.0, 351.0]
})

@pytest.fixture
def token(client):
    # Ensure user exists
    client.post(
        "/register",
        json={"username": "invuser", "email": "inv@example.com", "password": "password"}
    )
    response = client.post(
        "/token",
        data={"username": "invuser", "password": "password"}
    )
    return response.json()["access_token"]

def test_update_capital(client, token):
    response = client.put(
        "/investment/capital",
        json={"initial_capital": 10000.0},
        headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert response.json()["initial_capital"] == 10000.0

@patch("src.api.investment.pd.read_csv")
@patch("src.api.investment.joblib.load")
@patch("src.api.investment.Path.exists")
def test_simulate_investment(mock_exists, mock_load, mock_read_csv, client, token):
    # Setup mocks
    mock_read_csv.return_value = mock_df
    
    # Mock models (ROI, Direction, Price)
    mock_roi_model = MagicMock()
    mock_roi_model.predict.return_value = [0.1] # 10% return
    
    mock_dir_model = MagicMock()
    mock_dir_model.predict.return_value = [1] # Bullish direction

    mock_price_model = MagicMock()
    mock_price_model.predict.return_value = [350.5] # Predicted price
    
    # joblib.load side effects: 
    # ROI model, then Direction Model, then Direction Features, then Price Model, then Price Features
    mock_load.side_effect = [
        mock_roi_model, 
        mock_dir_model, ["return_1d", "return_5d", "return_20d", "volatility_5", "volatility_20"],
        mock_price_model, ["return_1d", "return_5d", "return_20d", "volatility_5", "volatility_20", "close"]
    ]
    mock_exists.return_value = True

    # First set capital
    client.put(
        "/investment/capital",
        json={"initial_capital": 1000.0},
        headers={"Authorization": f"Bearer {token}"}
    )

    response = client.get(
        "/investment/simulate?days=30",
        headers={"Authorization": f"Bearer {token}"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["roi_percentage"] == 10.0
    assert data["final_capital"] == 1100.0
    assert "direction" in data
    assert "interpretation" in data
    assert data["predicted_price"] == 350.5
    assert data["direction"] == 1
    assert "recommendation" in data
    assert "OUI" in data["recommendation"]
    assert "haussière" in data["interpretation"]
