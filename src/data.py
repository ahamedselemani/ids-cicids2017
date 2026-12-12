"""F1 - Chargement et nettoyage des CSV CICIDS2017."""
import numpy as np
import pandas as pd

from src.config import CLEAN_FILE, LABEL_COL, PROCESSED_DIR, RAW_DIR


def load_raw() -> pd.DataFrame:
    """Lit et concatène tous les CSV de data/raw/."""
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun CSV dans {RAW_DIR}. Voir le README.")
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip()  # les noms d'origine ont des espaces
        frames.append(df)
        print(f"{f.name}: {len(df):,} lignes")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Infinis -> NaN, suppression des NaN, doublons et colonnes constantes."""
    n0 = len(df)
    df[LABEL_COL] = df[LABEL_COL].str.strip()
    # Corrige les caractères mal encodés dans les étiquettes des attaques web
    df[LABEL_COL] = df[LABEL_COL].str.replace("�", "-", regex=False)

    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df.drop_duplicates()

    constant = [c for c in num_cols if df[c].nunique() <= 1]
    df = df.drop(columns=constant)

    # float32 pour diviser la mémoire par deux
    float_cols = df.select_dtypes(include="float64").columns
    df[float_cols] = df[float_cols].astype("float32")

    print(f"Lignes : {n0:,} -> {len(df):,} ; colonnes constantes supprimées : {len(constant)}")
    return df.reset_index(drop=True)


def main() -> None:
    df = clean(load_raw())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_FILE, index=False)
    print(f"Sauvegardé : {CLEAN_FILE}")
    print(df[LABEL_COL].value_counts())


if __name__ == "__main__":
    main()
