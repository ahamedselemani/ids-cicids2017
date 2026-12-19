"""04 - Modèle final : validation croisée, entraînement sur toutes les données, sauvegarde.

Auteur : Diaby

1. Validation croisée stratifiée (5 plis) de LightGBM sur un échantillon,
   pour vérifier que les scores sont stables (et pas dus à un seul découpage).
2. Entraînement de LightGBM sur 80 % de TOUTES les données nettoyées,
   évaluation sur les 20 % restants.
3. Sauvegarde des modèles dans models/ (livrable obligatoire).

Lancement, depuis la racine du projet :
    python notebooks/04_diaby_modele_final.py

Recharger le modèle plus tard :
    import joblib
    bundle = joblib.load("models/lightgbm_binaire.joblib")
    bundle["model"].predict(X[bundle["features"]])
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import clean, load_raw  # noqa: E402

RANDOM_STATE = 42
CV_SAMPLE = 200_000      # taille de l'échantillon pour la validation croisée
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def make_model() -> LGBMClassifier:
    return LGBMClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                          random_state=RANDOM_STATE, verbose=-1)


def features(df: pd.DataFrame) -> pd.DataFrame:
    # Mêmes choix que les scripts 02 et 03 : Destination Port exclue
    return df.drop(columns=["Label", "Destination Port"], errors="ignore")


def cross_validation(df: pd.DataFrame) -> dict:
    """Validation croisée 5 plis sur un échantillon stratifié."""
    print("\n=== Validation croisée (5 plis, LightGBM) ===")
    frac = min(1.0, CV_SAMPLE / len(df))
    sample = df.groupby("Label").sample(frac=frac, random_state=RANDOM_STATE)
    X = features(sample)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    y_bin = (sample["Label"] != "BENIGN").astype(int)
    res_bin = cross_validate(make_model(), X, y_bin, cv=cv,
                             scoring=["recall", "precision", "f1"])
    # Multiclasse : les classes avec moins de 5 exemples empêchent 5 plis -> retirées ici
    counts = sample["Label"].value_counts()
    keep = sample["Label"].isin(counts[counts >= 5].index)
    y_multi = LabelEncoder().fit_transform(sample.loc[keep, "Label"])
    res_multi = cross_validate(make_model(), X[keep], y_multi, cv=cv, scoring=["f1_macro"])

    summary = {
        "binaire_rappel": res_bin["test_recall"],
        "binaire_precision": res_bin["test_precision"],
        "binaire_f1": res_bin["test_f1"],
        "multiclasse_f1_macro": res_multi["test_f1_macro"],
    }
    out = {k: {"moyenne": float(v.mean()), "ecart_type": float(v.std())} for k, v in summary.items()}
    for k, v in out.items():
        print(f"  {k:<22} {v['moyenne']:.4f} ± {v['ecart_type']:.4f}")
    return out


def train_and_save(df: pd.DataFrame, task: str) -> dict:
    """Entraîne LightGBM sur 80 % de toutes les données, évalue sur 20 %, sauvegarde."""
    print(f"\n=== Modèle final {task} (toutes les données) ===")
    X = features(df)
    encoder = None
    if task == "binaire":
        y = (df["Label"] != "BENIGN").astype(int).values
    else:
        encoder = LabelEncoder()
        y = encoder.fit_transform(df["Label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    model = make_model()
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"  entraîné sur {len(X_train):,} flux en {time.time() - t0:.0f} s")
    y_pred = model.predict(X_test)

    if task == "binaire":
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics = {"rappel": recall_score(y_test, y_pred),
                   "precision": precision_score(y_test, y_pred),
                   "taux_faux_positifs": fp / (fp + tn)}
    else:
        metrics = {"f1_macro": f1_score(y_test, y_pred, average="macro"),
                   "f1_pondere": f1_score(y_test, y_pred, average="weighted")}
    metrics = {k: float(v) for k, v in metrics.items()}
    for k, v in metrics.items():
        print(f"  {k:<20} {v:.4f}")

    path = MODELS_DIR / f"lightgbm_{task}.joblib"
    joblib.dump({"model": model, "features": list(X.columns), "label_encoder": encoder,
                 "metrics_test": metrics}, path, compress=3)
    print(f"  modèle sauvegardé : {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} Mo)")
    return metrics


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    df = clean(load_raw())

    results = {"validation_croisee": cross_validation(df),
               "test_binaire": train_and_save(df, "binaire"),
               "test_multiclasse": train_and_save(df, "multiclasse")}
    (REPORTS_DIR / "resultats_modele_final.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRésultats enregistrés dans reports/resultats_modele_final.json")


if __name__ == "__main__":
    main()