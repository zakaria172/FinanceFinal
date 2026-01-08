"""
Module de nettoyage et validation des données
"""

import pandas as pd
import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def convert_dates(df: pd.DataFrame, date_column: str = "date") -> pd.DataFrame:
    """
    Convertit la colonne date en datetime.
    
    Args:
        df: DataFrame avec colonne date
        date_column: Nom de la colonne date
        
    Returns:
        DataFrame avec dates converties
    """
    df_clean = df.copy()
    
    logger.info(f"Conversion de la colonne '{date_column}' en datetime...")
    
    try:
        # Essayer plusieurs formats courants
        df_clean[date_column] = pd.to_datetime(df_clean[date_column], 
                                                errors='coerce',
                                                dayfirst=True)
        
        # Compter les dates invalides
        invalid_dates = df_clean[date_column].isna().sum()
        if invalid_dates > 0:
            logger.warning(f"⚠️ {invalid_dates} dates invalides détectées")
        
        logger.info(f"✓ Dates converties: {df_clean[date_column].min()} à {df_clean[date_column].max()}")
        
    except Exception as e:
        logger.error(f"Erreur lors de la conversion des dates: {e}")
        raise
    
    return df_clean


def handle_missing_values(df: pd.DataFrame, strategy: str = "smart") -> pd.DataFrame:
    """
    Gère les valeurs manquantes selon une stratégie adaptée à la finance.
    
    Stratégies:
    - Prix (OHLC): forward-fill (propagation du dernier prix connu)
    - Volume/Contracts: remplir par 0 (pas de transactions)
    - Market cap: forward-fill
    
    Args:
        df: DataFrame à nettoyer
        strategy: "smart" (défaut) ou "drop"
        
    Returns:
        DataFrame nettoyé
    """
    df_clean = df.copy()
    
    initial_rows = len(df_clean)
    missing_before = df_clean.isna().sum().sum()
    
    logger.info(f"Valeurs manquantes avant nettoyage: {missing_before}")
    
    if strategy == "drop":
        # Supprimer toutes les lignes avec valeurs manquantes
        df_clean = df_clean.dropna()
        logger.info(f"Lignes supprimées: {initial_rows - len(df_clean)}")
        
    elif strategy == "smart":
        # Groupe par ticker pour traiter chaque action séparément
        price_columns = ["open", "high", "low", "close", "adj_close"]
        volume_columns = ["volume", "contracts"]
        cap_columns = ["market_cap"]
        
        # Forward-fill pour les prix (par ticker)
        for col in price_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean.groupby("ticker")[col].fillna(method='ffill')
        
        # Zéro pour volumes
        for col in volume_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(0)
        
        # Forward-fill pour market cap
        for col in cap_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean.groupby("ticker")[col].fillna(method='ffill')
        
        # Supprimer les lignes encore manquantes après traitement
        df_clean = df_clean.dropna(subset=["date", "ticker", "close"])
    
    missing_after = df_clean.isna().sum().sum()
    logger.info(f"✓ Valeurs manquantes après nettoyage: {missing_after}")
    
    return df_clean


def remove_invalid_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Supprime les données invalides:
    - Prix = 0 (données erronées)
    - Prix négatifs
    - Volumes négatifs
    
    Args:
        df: DataFrame à nettoyer
        
    Returns:
        DataFrame sans données invalides
    """
    df_clean = df.copy()
    initial_rows = len(df_clean)
    
    # Supprimer les prix = 0 ou négatifs
    price_columns = ["open", "high", "low", "close"]
    for col in price_columns:
        if col in df_clean.columns:
            invalid_count = ((df_clean[col] <= 0) | (df_clean[col].isna())).sum()
            if invalid_count > 0:
                logger.warning(f"⚠️ {invalid_count} valeurs invalides dans '{col}'")
                df_clean = df_clean[df_clean[col] > 0]
    
    # Supprimer volumes négatifs
    if "volume" in df_clean.columns:
        df_clean = df_clean[df_clean["volume"] >= 0]
    
    rows_removed = initial_rows - len(df_clean)
    logger.info(f"✓ {rows_removed} lignes invalides supprimées ({rows_removed/initial_rows*100:.2f}%)")
    
    return df_clean


def detect_outliers(df: pd.DataFrame, column: str, method: str = "iqr", 
                    threshold: float = 3.0) -> pd.Series:
    """
    Détecte les outliers dans une colonne.
    
    Méthodes:
    - IQR (Interquartile Range): valeurs en dehors de [Q1-1.5*IQR, Q3+1.5*IQR]
    - Z-score: valeurs avec |z| > threshold
    
    Args:
        df: DataFrame
        column: Colonne à analyser
        method: "iqr" ou "zscore"
        threshold: Seuil pour z-score (défaut: 3.0)
        
    Returns:
        Series booléenne (True = outlier)
    """
    if method == "iqr":
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
        
    elif method == "zscore":
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        outliers = z_scores > threshold
    
    else:
        raise ValueError(f"Méthode inconnue: {method}")
    
    outlier_count = outliers.sum()
    logger.info(f"Outliers détectés dans '{column}': {outlier_count} ({outlier_count/len(df)*100:.2f}%)")
    
    return outliers


def sort_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trie le DataFrame par ticker puis par date.
    
    IMPORTANT pour les features temporelles (lag, rolling).
    
    Args:
        df: DataFrame à trier
        
    Returns:
        DataFrame trié
    """
    df_sorted = df.copy()
    
    logger.info("Tri par ticker et date...")
    df_sorted = df_sorted.sort_values(by=["ticker", "date"]).reset_index(drop=True)
    
    logger.info("✓ Dataset trié")
    
    return df_sorted


def clean_pipeline(df: pd.DataFrame, remove_outliers: bool = False) -> pd.DataFrame:
    """
    Pipeline complet de nettoyage.
    
    Steps:
    1. Convertir les dates
    2. Supprimer les données invalides
    3. Gérer les valeurs manquantes
    4. (Optionnel) Détecter et signaler les outliers
    5. Trier les données
    
    Args:
        df: DataFrame brut
        remove_outliers: Si True, supprime les outliers automatiquement
        
    Returns:
        DataFrame nettoyé et prêt pour feature engineering
    """
    logger.info("\n" + "="*50)
    logger.info("DÉBUT DU PIPELINE DE NETTOYAGE")
    logger.info("="*50)
    
    initial_shape = df.shape
    logger.info(f"Shape initial: {initial_shape}")
    
    # 1. Convertir les dates
    df = convert_dates(df)
    
    # 2. Supprimer invalides
    df = remove_invalid_data(df)
    
    # 3. Gérer les manquantes
    df = handle_missing_values(df, strategy="smart")
    
    # 4. Outliers (optionnel)
    if remove_outliers and "close" in df.columns:
        outliers = detect_outliers(df, "close", method="iqr")
        df = df[~outliers]
        logger.info(f"Outliers supprimés: {outliers.sum()}")
    
    # 5. Trier
    df = sort_data(df)
    
    final_shape = df.shape
    logger.info(f"\n{'='*50}")
    logger.info(f"Shape final: {final_shape}")
    logger.info(f"Lignes conservées: {final_shape[0]/initial_shape[0]*100:.2f}%")
    logger.info("="*50 + "\n")
    
    return df


if __name__ == "__main__":
    print("=== Test du module cleaner ===\n")
    
    # Créer des données de test
    test_df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "ticker": ["ATW", "ATW", "ATW"],
        "open": [100, 105, 0],  # 0 invalide
        "close": [105, 110, 108],
        "volume": [1000, 1200, -100]  # -100 invalide
    })
    
    print("Avant nettoyage:")
    print(test_df)
    
    cleaned = clean_pipeline(test_df, remove_outliers=False)
    
    print("\nAprès nettoyage:")
    print(cleaned)
