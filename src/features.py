"""F2 - Encodage des étiquettes et découpage stratifié train / validation / test."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import BENIGN_LABEL, CLEAN_FILE, LABEL_COL, RANDOM_STATE, TEST_SIZE, VAL_SIZE


def load_clean() -> pd.DataFrame:
    return pd.read_parquet(CLEAN_FILE)


def make_targets(df: pd.DataFrame, task: str = "binary"):
    """Retourne X, y et l'encodeur (None en binaire)."""
    X = df.drop(columns=[LABEL_COL])
    if task == "binary":
        y = (df[LABEL_COL] != BENIGN_LABEL).astype(int)  # 1 = attaque
        return X, y, None
    encoder = LabelEncoder()
    y = pd.Series(encoder.fit_transform(df[LABEL_COL]), index=df.index)
    return X, y, encoder


def split(X, y):
    """Découpage stratifié 70 / 15 / 15. La normalisation se fait ensuite,
    ajustée sur le jeu d'entraînement uniquement (dans un Pipeline)."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_ratio, stratify=y_tmp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
