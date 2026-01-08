"""
Feature engineering: Indicateurs techniques financiers
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def calculate_returns(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """
    Calcule les rendements journaliers (simples et logarithmiques).
    
    IMPORTANT: Utilise shift() pour éviter le data leakage.
    
    Return simple: (P_t - P_t-1) / P_t-1
    Return log: log(P_t / P_t-1)
    
    Args:
        df: DataFrame avec colonne de prix
        price_col: Nom de la colonne de prix (défaut: "close")
        
    Returns:
        DataFrame avec colonnes return_1d et log_return_1d
    """
    df_features = df.copy()
    
    # Grouper par ticker pour calculer les returns par action
    df_features["return_1d"] = df_features.groupby("ticker")[price_col].pct_change()
    
    # Log return (plus adapté pour ML car additif)
    df_features["log_return_1d"] = df_features.groupby("ticker")[price_col].transform(
        lambda x: np.log(x / x.shift(1))
    )
    
    # Returns sur plusieurs périodes
    df_features["return_5d"] = df_features.groupby("ticker")[price_col].pct_change(periods=5)
    df_features["return_20d"] = df_features.groupby("ticker")[price_col].pct_change(periods=20)
    
    logger.info("✓ Rendements calculés (1j, 5j, 20j)")
    
    return df_features


def calculate_moving_averages(df: pd.DataFrame, 
                              price_col: str = "close",
                              windows: list = [5, 20, 50]) -> pd.DataFrame:
    """
    Calcule les moyennes mobiles simples (SMA).
    
    MA_n = moyenne des n derniers jours
    
    Args:
        df: DataFrame avec colonne de prix
        price_col: Colonne de prix
        windows: Liste des fenêtres (défaut: [5, 20, 50])
        
    Returns:
        DataFrame avec colonnes MA_5, MA_20, MA_50, etc.
    """
    df_features = df.copy()
    
    for window in windows:
        col_name = f"ma_{window}"
        df_features[col_name] = (
            df_features.groupby("ticker")[price_col]
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        
        # Ratio prix / MA (indicateur de tendance)
        df_features[f"price_to_ma_{window}"] = df_features[price_col] / df_features[col_name]

        # Distance au trend (MA) - From Notebook
        df_features[f"dist_MA_{window}"] = (df_features[price_col] - df_features[col_name]) / df_features[col_name]

        # Moyenne des rendements - From Notebook
        if "ret_1d" in df_features.columns: # Assuming ret_1d represents returns
             df_features[f"ma_ret_{window}"] = df_features.groupby("ticker")["ret_1d"].transform(lambda s: s.rolling(window).mean())
        elif "return_1d" in df_features.columns:
             df_features[f"ma_ret_{window}"] = df_features.groupby("ticker")["return_1d"].transform(lambda s: s.rolling(window).mean())

    logger.info(f"✓ Moyennes mobiles calculées: {windows}")
    
    return df_features


def calculate_volatility(df: pd.DataFrame, 
                        return_col: str = "log_return_1d",
                        windows: list = [5, 20]) -> pd.DataFrame:
    """
    Calcule la volatilité historique (écart-type des rendements).
    
    Volatility = std(returns) sur une fenêtre glissante
    
    Args:
        df: DataFrame avec colonne de rendements
        return_col: Colonne des rendements
        windows: Fenêtres de calcul
        
    Returns:
        DataFrame avec colonnes volatility_5, volatility_20, etc.
    """
    df_features = df.copy()
    
    for window in windows:
        col_name = f"volatility_{window}"
        df_features[col_name] = (
            df_features.groupby("ticker")[return_col]
            .rolling(window=window, min_periods=1)
            .std()
            .reset_index(level=0, drop=True)
        )
    
    logger.info(f"✓ Volatilité calculée: {windows}")
    
    return df_features


def calculate_momentum(df: pd.DataFrame, 
                      price_col: str = "close",
                      periods: list = [5, 10, 20]) -> pd.DataFrame:
    """
    Calcule le momentum (Rate of Change - ROC).
    
    ROC = (Prix_t - Prix_t-n) / Prix_t-n
    
    Args:
        df: DataFrame avec colonne de prix
        price_col: Colonne de prix
        periods: Périodes de calcul
        
    Returns:
        DataFrame avec colonnes momentum_5, momentum_10, etc.
    """
    df_features = df.copy()
    
    for period in periods:
        col_name = f"momentum_{period}"
        df_features[col_name] = (
            df_features.groupby("ticker")[price_col].pct_change(periods=period)
        )
    
    logger.info(f"✓ Momentum calculé: {periods}")
    
    return df_features


def calculate_rsi(df: pd.DataFrame, 
                 price_col: str = "close",
                 period: int = 14) -> pd.DataFrame:
    """
    Calcule le Relative Strength Index (RSI).
    
    RSI mesure la force de la tendance (0-100):
    - RSI > 70: surachat (potentiel baisse)
    - RSI < 30: survente (potentiel hausse)
    
    Args:
        df: DataFrame avec prix
        period: Période de calcul (défaut: 14)
        
    Returns:
        DataFrame avec colonne rsi
    """
    df_features = df.copy()
    
    # Calculer les variations de prix
    delta = df_features.groupby("ticker")[price_col].diff()
    
    # Séparer gains et pertes
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    # Moyennes mobiles exponentielles
    avg_gain = gain.groupby(df_features["ticker"]).transform(
        lambda x: x.ewm(span=period, min_periods=period).mean()
    )
    avg_loss = loss.groupby(df_features["ticker"]).transform(
        lambda x: x.ewm(span=period, min_periods=period).mean()
    )
    
    # RSI
    rs = avg_gain / avg_loss
    df_features["rsi"] = 100 - (100 / (1 + rs))
    
    logger.info(f"✓ RSI calculé (période: {period})")
    
    return df_features


def add_lag_features(df: pd.DataFrame, 
                    columns: list,
                    lags: list = [1, 2, 3, 5]) -> pd.DataFrame:
    """
    Ajoute des features décalées (lag features).
    
    CRITIQUE POUR ÉVITER DATA LEAKAGE: Utiliser les valeurs passées seulement!
    
    Args:
        df: DataFrame
        columns: Colonnes à décaler
        lags: Liste des décalages
        
    Returns:
        DataFrame avec colonnes lag_<col>_<n>
    """
    df_features = df.copy()
    
    for col in columns:
        if col not in df_features.columns:
            logger.warning(f"Colonne '{col}' introuvable, ignorée")
            continue
            
        for lag in lags:
            lag_col_name = f"lag_{col}_{lag}"
            df_features[lag_col_name] = (
                df_features.groupby("ticker")[col].shift(lag)
            )
    
    logger.info(f"✓ Lag features ajoutées: {len(columns)} colonnes × {len(lags)} lags")
    
    return df_features


def calculate_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule des features basées sur le volume.
    
    - Volume MA (moyenne mobile)
    - Volume ratio (volume / moyenne)
    - Price × Volume
    
    Args:
        df: DataFrame avec colonne volume
        
    Returns:
        DataFrame avec features de volume
    """
    df_features = df.copy()
    
    if "volume" not in df_features.columns:
        logger.warning("Colonne 'volume' introuvable")
        return df_features
    
    # Moyenne mobile du volume
    df_features["volume_ma_20"] = (
        df_features.groupby("ticker")["volume"]
        .rolling(window=20, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    
    # Ratio volume / moyenne (détecte pics de volume)
    df_features["volume_ratio"] = df_features["volume"] / df_features["volume_ma_20"]
    
    # Prix × Volume (mesure d'activité)
    if "close" in df_features.columns:
        df_features["price_volume"] = df_features["close"] * df_features["volume"]
    
    logger.info("✓ Features de volume calculées")
    
    return df_features


def calculate_amplitude(df: pd.DataFrame, 
                       high_col: str = "high", 
                       low_col: str = "low") -> pd.DataFrame:
    """
    Calcule l'amplitude journalière (High - Low).
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec colonne amplitude
    """
    df_features = df.copy()
    
    if high_col in df_features.columns and low_col in df_features.columns:
        df_features["amplitude"] = df_features[high_col] - df_features[low_col]
        logger.info("✓ Amplitude calculée")
    else:
        logger.warning(f"Colonnes {high_col} ou {low_col} manquantes pour amplitude")
        
    return df_features


def calculate_price_variations(df: pd.DataFrame, 
                              open_col: str = "open", 
                              close_col: str = "close") -> pd.DataFrame:
    """
    Calcule les variations intraday (Close - Open).
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec var_cours_ouverture et pct_var_cours_ouverture
    """
    df_features = df.copy()
    
    if open_col in df_features.columns and close_col in df_features.columns:
        # Variation absolue
        df_features["var_cours_ouverture"] = df_features[close_col] - df_features[open_col]
        
        # Variation relative (%)
        # On évite la division par zéro avec replace
        df_features["pct_var_cours_ouverture"] = (
            df_features["var_cours_ouverture"] / df_features[open_col].replace(0, np.nan)
        ) * 100
        
        logger.info("✓ Variations intraday calculées")
    else:
        logger.warning(f"Colonnes {open_col} ou {close_col} manquantes pour variations")
        
    return df_features


def calculate_value_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule des features de valeur (prix moyen, ratio volume/cap).
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame avec prix_moyen_transaction et volume_capitalisation
    """
    df_features = df.copy()
    
    # Prix moyen transaction = Turnover / Volume
    if "turnover" in df_features.columns and "volume" in df_features.columns:
        df_features["prix_moyen_transaction"] = (
            df_features["turnover"] / df_features["volume"].replace(0, np.nan)
        )
    
    # Volume / Capitalisation
    if "volume" in df_features.columns and "market_cap" in df_features.columns:
        df_features["volume_capitalisation"] = (
            df_features["volume"] / df_features["market_cap"].replace(0, np.nan)
        )
        
    logger.info("✓ Features de valeur calculées")
    return df_features


def feature_engineering_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline complet de feature engineering.
    
    Args:
        df: DataFrame nettoyé (après cleaner.py)
        
    Returns:
        DataFrame avec toutes les features techniques
    """
    logger.info("\n" + "="*50)
    logger.info("DÉBUT DU FEATURE ENGINEERING")
    logger.info("="*50)
    
    df_features = df.copy()
    
    # Enforce numeric types for price/volume columns to avoid 'inhomogeneous' errors
    cols_to_fix = ["open", "high", "low", "close", "volume", "turnover", "market_cap", "adj_close"]
    for col in cols_to_fix:
        if col in df_features.columns:
            df_features[col] = pd.to_numeric(df_features[col], errors='coerce')
    
    # 1. Rendements
    df_features = calculate_returns(df_features)
    
    # 2. Moyennes mobiles
    df_features = calculate_moving_averages(df_features, windows=[5, 20, 50])
    
    # 3. Volatilité
    df_features = calculate_volatility(df_features, windows=[5, 20])
    
    # 4. Momentum
    df_features = calculate_momentum(df_features, periods=[5, 10, 20])
    
    # 5. RSI
    df_features = calculate_rsi(df_features, period=14)
    
    # 6. Features de volume
    df_features = calculate_volume_features(df_features)

    # 7. Features additionnelles (Notebook)
    df_features = calculate_amplitude(df_features)
    df_features = calculate_price_variations(df_features)
    df_features = calculate_value_features(df_features)
    
    # 7. Lag features (pour captures patterns temporels)
    lag_columns = ["close", "volume", "log_return_1d"]
    df_features = add_lag_features(df_features, columns=lag_columns, lags=[1, 2, 5])
    
    # Supprimer les lignes avec NaN générées par rolling/shift
    # (garder assez de données historiques)
    initial_rows = len(df_features)
    df_features = df_features.dropna()
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Features créées: {len(df_features.columns)} colonnes")
    logger.info(f"Lignes après suppression NaN: {len(df_features)} ({len(df_features)/initial_rows*100:.2f}%)")
    logger.info("="*50 + "\n")
    
    return df_features


if __name__ == "__main__":
    print("=== Test du module technical ===\n")
    
    # Créer des données de test
    dates = pd.date_range("2024-01-01", periods=30)
    test_df = pd.DataFrame({
        "date": dates,
        "ticker": ["ATW"] * 30,
        "close": np.random.randn(30).cumsum() + 100,
        "volume": np.random.randint(1000, 5000, 30)
    })
    
    print("Dataset de test:", test_df.shape)
    
    # Appliquer feature engineering
    features = feature_engineering_pipeline(test_df)
    
    print("\nAprès feature engineering:", features.shape)
    print("\nColonnes créées:")
    print(list(features.columns))
