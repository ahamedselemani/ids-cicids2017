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
        # latin1 : le fichier des attaques web contient un tiret mal encodé
        df = pd.read_csv(f, encoding="latin1", skipinitialspace=True, low_memory=False)
        df.columns = df.columns.str.strip()  # les noms d'origine ont des espaces
        n_read = len(df)
        df = df.dropna(subset=[LABEL_COL])  # lignes entièrement vides (fichier du jeudi)
        for c in df.columns.drop(LABEL_COL):
            if not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = pd.to_numeric(
                    df[c].replace({"Infinity": np.inf, "-Infinity": -np.inf}), errors="coerce")
            df[c] = df[c].astype("float32")  # divise la mémoire par deux
        frames.append(df)
        print(f"{f.name}: {len(df):,} lignes ({n_read - len(df):,} lignes vides retirées)")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Infinis -> NaN, suppression des NaN, doublons, colonnes constantes et en double."""
    n0 = len(df)
    df[LABEL_COL] = df[LABEL_COL].str.strip()
    # Remplace les caractères non ASCII des étiquettes (ex. « Web Attack – Brute Force »)
    df[LABEL_COL] = df[LABEL_COL].str.replace(r"[^\x00-\x7F]+", "-", regex=True)

    num_cols = df.columns.drop(LABEL_COL)
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df.drop_duplicates()

    constant = [c for c in num_cols if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    # Colonnes au contenu identique (ex. 'Fwd Header Length.1')
    duplicated_cols = [c for c in df.columns if c.endswith(".1")
                       and c[:-2] in df.columns and df[c].equals(df[c[:-2]])]
    df = df.drop(columns=duplicated_cols)

    print(f"Lignes : {n0:,} -> {len(df):,} ; colonnes constantes supprimées : {len(constant)} ; "
          f"colonnes en double supprimées : {duplicated_cols}")
    return df.reset_index(drop=True)


def main() -> None:
    df = clean(load_raw())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_FILE, index=False)
    print(f"Sauvegardé : {CLEAN_FILE}")
    print(df[LABEL_COL].value_counts())


if __name__ == "__main__":
    main()
