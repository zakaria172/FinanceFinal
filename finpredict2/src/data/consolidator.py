"""
Module de consolidation et harmonisation des données
"""

import pandas as pd
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


# Mapping des colonnes Excel vers noms standards finance
COLUMN_MAPPING = {
    "Séance": "date",
    "Instrument": "instrument",
    "Ticker": "ticker",
    "Ouverture": "open",
    "Dernier Cours": "close",
    "+haut du jour": "high",
    "+bas du jour": "low",
    "Nombre de titres échangés": "volume",
    "Volume des échanges": "turnover",
    "Nombre de contrats": "contracts",
    "Capitalisation": "market_cap",
    "Cours ajusté": "adj_close"
}


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renomme les colonnes selon les standards finance.
    
    Args:
        df: DataFrame avec colonnes Excel originales
        
    Returns:
        DataFrame avec colonnes renommées
    """
    # Créer une copie pour éviter les modifications in-place
    df_renamed = df.copy()
    
    # Renommer seulement les colonnes qui existent
    existing_columns = {col: COLUMN_MAPPING[col] 
                       for col in df.columns 
                       if col in COLUMN_MAPPING}
    
    df_renamed = df_renamed.rename(columns=existing_columns)
    
    logger.info(f"Colonnes renommées: {len(existing_columns)}/{len(COLUMN_MAPPING)}")
    
    return df_renamed


def validate_schema(df: pd.DataFrame, required_columns: List[str] = None) -> bool:
    """
    Valide que le DataFrame contient les colonnes essentielles.
    
    Args:
        df: DataFrame à valider
        required_columns: Liste des colonnes requises (optionnel)
        
    Returns:
        True si valide, False sinon
    """
    if required_columns is None:
        # Colonnes minimales pour l'analyse financière
        required_columns = ["date", "ticker", "open", "high", "low", "close", "volume"]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        logger.warning(f"⚠️ Colonnes manquantes: {missing_columns}")
        return False
    
    logger.info("✓ Schéma validé")
    return True


def concat_dataframes(dfs: List[pd.DataFrame], validate: bool = True) -> pd.DataFrame:
    """
    Concatène plusieurs DataFrames verticalement.
    
    IMPORTANT: Utilise concat (pas merge) car toutes les feuilles ont
    la même structure et on veut empiler les lignes.
    
    Args:
        dfs: Liste de DataFrames à concaténer
        validate: Si True, valide le schéma avant concat
        
    Returns:
        DataFrame unique consolidé
    """
    logger.info(f"Concaténation de {len(dfs)} DataFrames...")
    
    if validate:
        for i, df in enumerate(dfs):
            if not validate_schema(df):
                logger.warning(f"DataFrame {i} a un schéma invalide")
    
    # Concaténation verticale (axis=0 = empiler les lignes)
    df_consolidated = pd.concat(dfs, axis=0, ignore_index=True)
    
    logger.info(f"✓ Dataset consolidé: {df_consolidated.shape[0]} lignes, {df_consolidated.shape[1]} colonnes")
    
    return df_consolidated


def prepare_dataframe(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Prépare un DataFrame individuel pour la consolidation.
    
    Steps:
    1. Ajouter la colonne ticker si absente
    2. Renommer les colonnes
    3. Sélectionner les colonnes pertinentes
    
    Args:
        df: DataFrame brut
        ticker: Code de l'action
        
    Returns:
        DataFrame préparé
    """
    df_prep = df.copy()
    
    # Ajouter le ticker si absent
    if "Ticker" not in df_prep.columns and "ticker" not in df_prep.columns:
        df_prep["ticker"] = ticker
        logger.info(f"Ticker '{ticker}' ajouté")
    
    # Renommer les colonnes
    df_prep = rename_columns(df_prep)
    
    # Sélectionner les colonnes existantes dans l'ordre standard
    standard_columns = ["date", "ticker", "open", "high", "low", "close", 
                       "volume", "turnover", "contracts", "market_cap", "adj_close"]
    
    available_columns = [col for col in standard_columns if col in df_prep.columns]
    df_prep = df_prep[available_columns]
    
    return df_prep


def consolidate_all_data(sheets_data: List[Dict[str, pd.DataFrame]], 
                         ticker_extractor=None) -> pd.DataFrame:
    """
    Consolide toutes les feuilles Excel en un seul DataFrame.
    
    Args:
        sheets_data: Liste de dicts {nom_feuille: DataFrame}
        ticker_extractor: Fonction pour extraire le ticker du nom de feuille
        
    Returns:
        DataFrame consolidé
    """
    from .loader import extract_ticker
    
    if ticker_extractor is None:
        ticker_extractor = extract_ticker
    
    all_dfs = []
    
    # Parcourir tous les fichiers et toutes les feuilles
    for file_sheets in sheets_data:
        for sheet_name, df in file_sheets.items():
            logger.info(f"Traitement: {sheet_name}")
            
            ticker = ticker_extractor(sheet_name)
            df_prepared = prepare_dataframe(df, ticker)
            
            all_dfs.append(df_prepared)
    
    # Concaténer tout
    df_final = concat_dataframes(all_dfs, validate=True)
    
    return df_final


if __name__ == "__main__":
    print("=== Test du module consolidator ===\n")
    
    # Test de renommage
    test_df = pd.DataFrame({
        "Séance": ["2024-01-01"],
        "Ouverture": [100.0],
        "Dernier Cours": [105.0]
    })
    
    renamed = rename_columns(test_df)
    print("Colonnes originales:", list(test_df.columns))
    print("Colonnes renommées:", list(renamed.columns))
    print("\n✓ Test réussi")
