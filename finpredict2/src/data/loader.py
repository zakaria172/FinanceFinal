from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_CSV = Path("data/processed/merged_raw.csv")
OUT_PARQUET = Path("data/processed/merged_raw.parquet")


def load_excel_raw(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)

    # Ajout d'une colonne pour savoir d'où vient la ligne
    df["source_file"] = path.name

    # Si Ticker n'existe pas ou est vide -> on met le nom du fichier
    if "Ticker" not in df.columns:
        df["Ticker"] = path.stem.upper()

    # (pas de nettoyage / pas de conversion types)
    return df


def merge_all_excels():
    files = list(RAW_DIR.glob("*.xlsx"))
    if not files:
        raise RuntimeError("Aucun fichier .xlsx trouvé dans data/raw")

    dfs = []
    for f in files:
        print(f"📥 Lecture : {f.name}")
        dfs.append(load_excel_raw(f))

    merged = pd.concat(dfs, ignore_index=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Sauvegarde (CSV + Parquet)
    merged.to_csv(OUT_CSV, index=False)
    merged.to_parquet(OUT_PARQUET, index=False)

    print(f"Fusion terminée : {merged.shape[0]} lignes, {merged.shape[1]} colonnes")
    print(f" CSV : {OUT_CSV}")
    print(f" Parquet : {OUT_PARQUET}")


if __name__ == "__main__":
    merge_all_excels()
