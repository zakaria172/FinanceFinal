"""
Création des variables cibles (targets) pour ML
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def create_price_target(df: pd.DataFrame, 
                       price_col: str = "close",
                       horizon: int = 1) -> pd.DataFrame:
    """
    Crée une target de prédiction de prix futur.
    
    Target = Prix dans N jours
    
    Args:
        df: DataFrame avec prix
        price_col: Colonne de prix à prédire
        horizon: Nombre de jours dans le futur (1, 5, 10, etc.)
        
    Returns:
        DataFrame avec colonne target_price_<horizon>d
    """
    df_target = df.copy()
    
    target_col = f"target_price_{horizon}d"
    
    # Shift négatif = valeur future
    df_target[target_col] = (
        df_target.groupby("ticker")[price_col].shift(-horizon)
    )
    
    logger.info(f"✓ Target créée: {target_col}")
    
    return df_target


def create_return_target(df: pd.DataFrame,
                        price_col: str = "close",
                        horizon: int = 1,
                        log_return: bool = True) -> pd.DataFrame:
    """
    Crée une target de prédiction de rendement futur.
    
    ✅ RECOMMANDÉ: Les rendements sont stationnaires et normalisés.
    
    Return simple = (Prix_t+n - Prix_t) / Prix_t
    Log return = log(Prix_t+n / Prix_t)
    
    Args:
        df: DataFrame avec prix
        price_col: Colonne de prix
        horizon: Horizon de prédiction (jours)
        log_return: Si True, utilise log return (recommandé)
        
    Returns:
        DataFrame avec colonne target_return_<horizon>d
    """
    df_target = df.copy()
    
    target_col = f"target_return_{horizon}d"
    
    # Prix futur
    future_price = df_target.groupby("ticker")[price_col].shift(-horizon)
    current_price = df_target[price_col]
    
    if log_return:
        # Log return
        df_target[target_col] = np.log(future_price / current_price)
    else:
        # Return simple
        df_target[target_col] = (future_price - current_price) / current_price
    
    logger.info(f"✓ Target créée: {target_col} (log={log_return})")
    
    return df_target


def create_direction_target(df: pd.DataFrame,
                           price_col: str = "close",
                           horizon: int = 1,
                           threshold: float = 0.0) -> pd.DataFrame:
    """
    Crée une target de classification directionnelle (up/down).
    
    Target:
    - 1 (UP): si prix_futur > prix_actuel * (1 + threshold)
    - 0 (DOWN): sinon
    
    Args:
        df: DataFrame avec prix
        price_col: Colonne de prix
        horizon: Horizon de prédiction (jours)
        threshold: Seuil minimum de variation (défaut: 0.0 = tout mouvement)
        
    Returns:
        DataFrame avec colonne target_direction_<horizon>d
    """
    df_target = df.copy()
    
    target_col = f"target_direction_{horizon}d"
    
    # Prix futur
    future_price = df_target.groupby("ticker")[price_col].shift(-horizon)
    current_price = df_target[price_col]
    
    # 1 si hausse > threshold, 0 sinon
    df_target[target_col] = (
        (future_price > current_price * (1 + threshold)).astype(int)
    )
    
    # Calculer la distribution des classes
    class_dist = df_target[target_col].value_counts()
    logger.info(f"✓ Target créée: {target_col}")
    logger.info(f"   Distribution: UP={class_dist.get(1, 0)}, DOWN={class_dist.get(0, 0)}")
    
    return df_target


def create_multiclass_target(df: pd.DataFrame,
                            price_col: str = "close",
                            horizon: int = 1,
                            up_threshold: float = 0.02,
                            down_threshold: float = -0.02) -> pd.DataFrame:
    """
    Crée une target de classification multi-classes.
    
    Classes:
    - 2 (BUY): hausse > up_threshold (ex: +2%)
    - 1 (HOLD): entre down_threshold et up_threshold
    - 0 (SELL): baisse < down_threshold (ex: -2%)
    
    Args:
        df: DataFrame avec prix
        price_col: Colonne de prix
        horizon: Horizon de prédiction
        up_threshold: Seuil de hausse significative (défaut: 2%)
        down_threshold: Seuil de baisse significative (défaut: -2%)
        
    Returns:
        DataFrame avec colonne target_multiclass_<horizon>d
    """
    df_target = df.copy()
    
    target_col = f"target_multiclass_{horizon}d"
    
    # Calculer le rendement futur
    future_price = df_target.groupby("ticker")[price_col].shift(-horizon)
    current_price = df_target[price_col]
    future_return = (future_price - current_price) / current_price
    
    # Classifier
    df_target[target_col] = 1  # HOLD par défaut
    df_target.loc[future_return > up_threshold, target_col] = 2  # BUY
    df_target.loc[future_return < down_threshold, target_col] = 0  # SELL
    
    # Distribution
    class_dist = df_target[target_col].value_counts().sort_index()
    logger.info(f"✓ Target créée: {target_col}")
    logger.info(f"   SELL (0)={class_dist.get(0, 0)}, HOLD (1)={class_dist.get(1, 0)}, BUY (2)={class_dist.get(2, 0)}")
    
    return df_target


def create_all_targets(df: pd.DataFrame,
                      horizons: list = [1, 5, 10]) -> pd.DataFrame:
    """
    Crée tous les types de targets pour plusieurs horizons.
    
    Args:
        df: DataFrame avec features
        horizons: Liste d'horizons de prédiction
        
    Returns:
        DataFrame avec toutes les targets
    """
    logger.info("\n" + "="*50)
    logger.info("CRÉATION DES VARIABLES CIBLES")
    logger.info("="*50)
    
    df_targets = df.copy()
    
    for horizon in horizons:
        logger.info(f"\nHorizon: {horizon} jour(s)")
        
        # 1. Prix futur
        df_targets = create_price_target(df_targets, horizon=horizon)
        
        # 2. Rendement futur (RECOMMANDÉ)
        df_targets = create_return_target(df_targets, horizon=horizon, log_return=True)
        
        # 3. Direction (up/down)
        df_targets = create_direction_target(df_targets, horizon=horizon)
    
    logger.info("\n" + "="*50)
    logger.info(f"Targets créées pour {len(horizons)} horizons")
    logger.info("="*50 + "\n")
    
    return df_targets


def prepare_ml_dataset(df: pd.DataFrame,
                      target_col: str,
                      feature_cols: list = None,
                      drop_na: bool = True) -> tuple:
    """
    Prépare le dataset final pour ML.
    
    Sépare les features (X) et la target (y).
    
    Args:
        df: DataFrame complet
        target_col: Nom de la colonne target
        feature_cols: Liste des colonnes features (si None, utilise toutes sauf target)
        drop_na: Si True, supprime les lignes avec NaN
        
    Returns:
        Tuple (X, y, feature_names)
    """
    df_ml = df.copy()
    
    # Supprimer NaN si demandé
    if drop_na:
        initial_rows = len(df_ml)
        df_ml = df_ml.dropna(subset=[target_col])
        logger.info(f"Lignes avec target valide: {len(df_ml)}/{initial_rows}")
    
    # Sélectionner les features
    if feature_cols is None:
        # Exclure les colonnes non-features
        exclude_cols = ["date", "ticker", "instrument"] + \
                      [col for col in df_ml.columns if col.startswith("target_")]
        feature_cols = [col for col in df_ml.columns if col not in exclude_cols]
    
    # Vérifier que les features existent
    missing_features = [col for col in feature_cols if col not in df_ml.columns]
    if missing_features:
        logger.warning(f"Features manquantes: {missing_features}")
        feature_cols = [col for col in feature_cols if col in df_ml.columns]
    
    # Extraire X et y
    X = df_ml[feature_cols]
    y = df_ml[target_col]
    
    logger.info(f"\n📊 Dataset ML préparé:")
    logger.info(f"   Features (X): {X.shape}")
    logger.info(f"   Target (y): {y.shape}")
    logger.info(f"   Nombre de features: {len(feature_cols)}")
    
    return X, y, feature_cols


if __name__ == "__main__":
    print("=== Test du module targets ===\n")
    
    # Créer des données de test
    dates = pd.date_range("2024-01-01", periods=30)
    test_df = pd.DataFrame({
        "date": dates,
        "ticker": ["ATW"] * 30,
        "close": np.random.randn(30).cumsum() + 100,
        "volume": np.random.randint(1000, 5000, 30)
    })
    
    print("Dataset de test:", test_df.shape)
    
    # Créer les targets
    with_targets = create_all_targets(test_df, horizons=[1, 5])
    
    print("\nColonnes target créées:")
    target_cols = [col for col in with_targets.columns if col.startswith("target_")]
    print(target_cols)
    
    print("\nExemple de valeurs:")
    print(with_targets[["close", "target_price_1d", "target_return_1d", "target_direction_1d"]].head(10))
