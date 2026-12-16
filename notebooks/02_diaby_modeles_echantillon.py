"""02 - Premiers modèles sur un échantillon de CICIDS2017 (F3, F4).

Auteur : Diaby - Semaines 2-3

But : vérifier que les 3 modèles fonctionnent et obtenir de premiers scores
sur un échantillon de 100 000 flux, AVANT de passer aux 2,8 millions de lignes.

Lancement, depuis la racine du projet :
    python notebooks/02_diaby_modeles_echantillon.py

Résultats :
    - tableaux affichés dans le terminal
    - reports/resultats_echantillon_binaire.csv
    - reports/resultats_echantillon_multiclasse.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Permet d'importer le dossier src/ quand on lance le script depuis la racine du projet
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import clean, load_raw  # noqa: E402

# ----------------------------------------------------------------------------
# Paramètres de l'expérience (on peut les changer et relancer)
# ----------------------------------------------------------------------------
RANDOM_STATE = 42       # graine : rend les résultats reproductibles
SAMPLE_SIZE = 100_000   # taille de l'échantillon
TEST_SIZE = 0.2         # 80 % entraînement / 20 % test
USE_PORT = False        # l'EDA a montré que "Destination Port" peut servir de raccourci :
                        # on l'exclut par défaut. Mettre True pour comparer.
REPORTS_DIR = ROOT / "reports"


# ----------------------------------------------------------------------------
# 1. Données : chargement, nettoyage, échantillon stratifié
# ----------------------------------------------------------------------------
def load_sample() -> pd.DataFrame:
    """Charge et nettoie tout le dataset, puis tire un échantillon stratifié.

    Le nettoyage (dont la suppression des doublons) est fait AVANT
    l'échantillonnage et le découpage, pour éviter qu'une même ligne se
    retrouve à la fois dans l'entraînement et dans le test.
    """
    df = clean(load_raw())

    # Échantillon proportionnel, mais on garde TOUTES les lignes des classes rares
    # (sinon Heartbleed, avec ~11 flux, disparaîtrait de l'échantillon).
    frac = min(1.0, SAMPLE_SIZE / len(df))
    counts = df["Label"].value_counts()
    rare = counts[counts * frac < 50].index
    sample = pd.concat([
        df[~df["Label"].isin(rare)].groupby("Label").sample(frac=frac, random_state=RANDOM_STATE),
        df[df["Label"].isin(rare)],
    ])
    print(f"\nÉchantillon : {len(sample):,} flux (classes rares gardées en entier : {list(rare)})")
    return sample.reset_index(drop=True)


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=["Label"])
    if not USE_PORT and "Destination Port" in X.columns:
        X = X.drop(columns=["Destination Port"])
    return X


# ----------------------------------------------------------------------------
# 2. Les 3 modèles (pondération des classes = gestion du déséquilibre, F3)
# ----------------------------------------------------------------------------
def get_models() -> dict:
    return {
        # Référence simple. Elle a besoin de données normalisées -> StandardScaler.
        "Régression logistique": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        # Les modèles à base d'arbres n'ont pas besoin de normalisation.
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE, verbose=-1),
    }


# ----------------------------------------------------------------------------
# 3. Entraînement et évaluation
# ----------------------------------------------------------------------------
def run_binary(sample: pd.DataFrame) -> pd.DataFrame:
    """Normal (0) contre attaque (1)."""
    print("\n" + "=" * 70 + "\nCLASSIFICATION BINAIRE : normal / attaque\n" + "=" * 70)
    X = get_features(sample)
    y = (sample["Label"] != "BENIGN").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    rows = []
    for name, model in get_models().items():
        t0 = time.time()
        model.fit(X_train, y_train)
        duration = time.time() - t0
        y_pred = model.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        rows.append({
            "modèle": name,
            "rappel_attaques": recall_score(y_test, y_pred),
            "précision_attaques": precision_score(y_test, y_pred),
            "f1_attaques": f1_score(y_test, y_pred),
            "taux_faux_positifs": fp / (fp + tn),
            "accuracy": accuracy_score(y_test, y_pred),
            "temps_entraînement_s": duration,
        })
        print(f"{name:<25} entraîné en {duration:6.1f} s")

    results = pd.DataFrame(rows).set_index("modèle")
    print("\n" + results.round(4).to_string())
    print("\nSeuils du sujet : rappel et précision >= 0,95 ; faux positifs <= 0,01")
    ok = ((results["rappel_attaques"] >= 0.95) & (results["précision_attaques"] >= 0.95)
          & (results["taux_faux_positifs"] <= 0.01))
    for name, passed in ok.items():
        print(f"  {name:<25} {'OK' if passed else 'pas encore'}")
    return results


def run_multiclass(sample: pd.DataFrame) -> pd.DataFrame:
    """Identifier le type d'attaque (15 classes)."""
    print("\n" + "=" * 70 + "\nCLASSIFICATION MULTICLASSE : type d'attaque\n" + "=" * 70)
    X = get_features(sample)
    encoder = LabelEncoder()
    y = encoder.fit_transform(sample["Label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    rows, reports = [], {}
    for name, model in get_models().items():
        t0 = time.time()
        model.fit(X_train, y_train)
        duration = time.time() - t0
        y_pred = model.predict(X_test)
        rows.append({
            "modèle": name,
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "f1_pondéré": f1_score(y_test, y_pred, average="weighted"),
            "accuracy": accuracy_score(y_test, y_pred),
            "temps_entraînement_s": duration,
        })
        reports[name] = classification_report(
            y_test, y_pred, labels=range(len(encoder.classes_)),
            target_names=encoder.classes_, digits=3, zero_division=0)
        print(f"{name:<25} entraîné en {duration:6.1f} s")

    results = pd.DataFrame(rows).set_index("modèle")
    print("\n" + results.round(4).to_string())
    print("\nSeuil du sujet : F1 macro >= 0,80 (classes rares à signaler)")

    best = results["f1_macro"].idxmax()
    print(f"\nDétail par classe du meilleur modèle ({best}) :\n")
    print(reports[best])
    return results


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    sample = load_sample()
    print(f"Caractéristiques utilisées : {get_features(sample).shape[1]} "
          f"(Destination Port {'incluse' if USE_PORT else 'exclue'})")

    binary = run_binary(sample)
    binary.to_csv(REPORTS_DIR / "resultats_echantillon_binaire.csv")

    multi = run_multiclass(sample)
    multi.to_csv(REPORTS_DIR / "resultats_echantillon_multiclasse.csv")

    print("\nRésultats enregistrés dans reports/resultats_echantillon_*.csv")


if __name__ == "__main__":
    main()