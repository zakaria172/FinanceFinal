"""
Split temporel pour séries financières
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import TimeSeriesSplit
import logging

logger = logging.getLogger(__name__)


def temporal_train_test_split(df: pd.DataFrame,
                              train_ratio: float = 0.7,
                              val_ratio: float = 0.15,
                              date_col: str = "date") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split chronologique train/validation/test.
    
    IMPORTANT: En finance, on ne peut JAMAIS utiliser random split!
    Le split doit respecter l'ordre temporel.
    
    Args:
        df: DataFrame trié par date
        train_ratio: Proportion pour train (défaut: 70%)
        val_ratio: Proportion pour validation (défaut: 15%)
        date_col: Nom de la colonne date
        
    Returns:
        Tuple (train_df, val_df, test_df)
    """
    # Vérifier que le DataFrame est trié
    if not df[date_col].is_monotonic_increasing:
        logger.warning("⚠️ DataFrame non trié par date, tri en cours...")
        df = df.sort_values(date_col)
    
    total_rows = len(df)
    train_size = int(total_rows * train_ratio)
    val_size = int(total_rows * val_ratio)
    
    # Split chronologique
    train_df = df.iloc[:train_size]
    val_df = df.iloc[train_size:train_size + val_size]
    test_df = df.iloc[train_size + val_size:]
    
    logger.info("\n" + "="*50)
    logger.info("SPLIT TEMPOREL")
    logger.info("="*50)
    logger.info(f"Total: {total_rows} lignes")
    logger.info(f"Train: {len(train_df)} lignes ({len(train_df)/total_rows*100:.1f}%)")
    logger.info(f"  Période: {train_df[date_col].min()} → {train_df[date_col].max()}")
    logger.info(f"Val:   {len(val_df)} lignes ({len(val_df)/total_rows*100:.1f}%)")
    logger.info(f"  Période: {val_df[date_col].min()} → {val_df[date_col].max()}")
    logger.info(f"Test:  {len(test_df)} lignes ({len(test_df)/total_rows*100:.1f}%)")
    logger.info(f"  Période: {test_df[date_col].min()} → {test_df[date_col].max()}")
    logger.info("="*50 + "\n")
    
    return train_df, val_df, test_df


def temporal_split_by_date(df: pd.DataFrame,
                           train_end_date: str,
                           val_end_date: str,
                           date_col: str = "date") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split par dates spécifiques.
    
    Utile quand vous connaissez les dates exactes de découpage.
    
    Args:
        df: DataFrame avec dates
        train_end_date: Date de fin du train (format: "YYYY-MM-DD")
        val_end_date: Date de fin de validation
        date_col: Nom de la colonne date
        
    Returns:
        Tuple (train_df, val_df, test_df)
    """
    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)
    
    train_df = df[df[date_col] <= train_end]
    val_df = df[(df[date_col] > train_end) & (df[date_col] <= val_end)]
    test_df = df[df[date_col] > val_end]
    
    logger.info(f"\n📅 Split par dates:")
    logger.info(f"   Train: jusqu'au {train_end_date} ({len(train_df)} lignes)")
    logger.info(f"   Val:   {train_end_date} → {val_end_date} ({len(val_df)} lignes)")
    logger.info(f"   Test:  après {val_end_date} ({len(test_df)} lignes)")
    
    return train_df, val_df, test_df


def walk_forward_split(df: pd.DataFrame,
                      n_splits: int = 5,
                      test_size_ratio: float = 0.2) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Cross-validation temporelle (Walk-Forward).
    
    Principe: À chaque fold, le train grandit et le test avance.
    
    Fold 1: [Train 1] → [Test 1]
    Fold 2: [Train 1 + Test 1] → [Test 2]
    Fold 3: [Train 1 + Test 1 + Test 2] → [Test 3]
    
    Args:
        df: DataFrame
        n_splits: Nombre de folds
        test_size_ratio: Taille du test par rapport au total
        
    Returns:
        Liste de tuples (train_indices, test_indices)
    """
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=int(len(df) * test_size_ratio))
    
    splits = []
    for fold, (train_idx, test_idx) in enumerate(tscv.split(df), 1):
        splits.append((train_idx, test_idx))
        logger.info(f"Fold {fold}: Train={len(train_idx)}, Test={len(test_idx)}")
    
    logger.info(f"\n✓ {n_splits} folds créés pour walk-forward validation")
    
    return splits


def prepare_train_test_arrays(train_df: pd.DataFrame,
                              test_df: pd.DataFrame,
                              target_col: str,
                              feature_cols: List[str] = None) -> Tuple:
    """
    Prépare les arrays X et y pour train et test.
    
    Args:
        train_df: DataFrame train
        test_df: DataFrame test
        target_col: Nom de la target
        feature_cols: Liste des features (si None, auto-détecte)
        
    Returns:
        Tuple (X_train, X_test, y_train, y_test)
    """
    # Auto-détecter les features si non spécifiées
    if feature_cols is None:
        exclude_cols = ["date", "ticker", "instrument"] + \
                      [col for col in train_df.columns if col.startswith("target_")]
        feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    # Extraire X et y
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    logger.info(f"\n📊 Arrays préparés:")
    logger.info(f"   X_train: {X_train.shape}")
    logger.info(f"   y_train: {y_train.shape}")
    logger.info(f"   X_test: {X_test.shape}")
    logger.info(f"   y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test


def check_data_leakage(train_df: pd.DataFrame,
                      test_df: pd.DataFrame,
                      date_col: str = "date") -> bool:
    """
    Vérifie qu'il n'y a pas de fuite de données (data leakage).
    
    Conditions:
    1. Toutes les dates de train < toutes les dates de test
    2. Pas de chevauchement
    
    Args:
        train_df: DataFrame train
        test_df: DataFrame test
        date_col: Colonne date
        
    Returns:
        True si pas de leakage, False sinon
    """
    train_max_date = train_df[date_col].max()
    test_min_date = test_df[date_col].min()
    
    if train_max_date >= test_min_date:
        logger.error(f"❌ DATA LEAKAGE DÉTECTÉ!")
        logger.error(f"   Train max date: {train_max_date}")
        logger.error(f"   Test min date: {test_min_date}")
        return False
    
    logger.info(f"✓ Pas de data leakage")
    logger.info(f"   Gap temporel: {train_max_date} → {test_min_date}")
    
    return True


if __name__ == "__main__":
    print("=== Test du module split ===\n")
    
    # Créer des données de test
    dates = pd.date_range("2020-01-01", periods=1000)
    test_df = pd.DataFrame({
        "date": dates,
        "ticker": ["ATW"] * 1000,
        "close": np.random.randn(1000).cumsum() + 100,
        "feature1": np.random.randn(1000),
        "target_return_1d": np.random.randn(1000) * 0.02
    })
    
    print("Dataset de test:", test_df.shape)
    
    # Test split temporel
    train, val, test = temporal_train_test_split(test_df, train_ratio=0.7, val_ratio=0.15)
    
    # Vérifier data leakage
    check_data_leakage(train, test, date_col="date")
    
    print("\n✓ Tests réussis")
