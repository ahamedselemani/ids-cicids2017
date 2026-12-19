"""06 - Modèle final multiclasse : configuration validée par la validation croisée.

Auteur : Diaby

Pourquoi ce script : entraîné sur de gros volumes (scripts 04 et 05), le modèle
multiclasse s'effondre (F1 macro 0,24 puis 0,17), alors qu'entraîné sur un
échantillon proportionnel il donne 0,887 (script evaluation.py) et 0,897 en
validation croisée (script 04). On reprend donc EXACTEMENT cette configuration
validée : échantillon proportionnel de 200 000 flux du jeu d'entraînement,
classes rares gardées en entier, class_weight="balanced".
Le modèle est évalué sur le jeu de TEST complet (~500 000 flux, même découpage
que les scripts 04 et 05).

Lancement : python notebooks/06_diaby_multiclasse_echantillon.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import clean, load_raw  # noqa: E402

RANDOM_STATE = 42
TRAIN_SIZE = 200_000   # taille de l'échantillon d'entraînement (proportionnel)
MODEL_PATH = ROOT / "models" / "lightgbm_multiclasse.joblib"
RESULTS_PATH = ROOT / "reports" / "resultats_modele_final.json"


def main() -> None:
    df = clean(load_raw())
    X = df.drop(columns=["Label", "Destination Port"], errors="ignore")
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Label"])
    # Même découpage que le script 04 (même graine) : le test est identique
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # Échantillon proportionnel du jeu d'entraînement ; classes rares gardées en entier
    rng = np.random.default_rng(RANDOM_STATE)
    frac = min(1.0, TRAIN_SIZE / len(y_train))
    keep = []
    for c in np.unique(y_train):
        idx = np.flatnonzero(y_train == c)
        n = len(idx) if len(idx) * frac < 50 else int(round(len(idx) * frac))
        keep.append(rng.choice(idx, size=n, replace=False))
    keep = np.concatenate(keep)
    X_tr, y_tr = X_train.iloc[keep], y_train[keep]
    print(f"\nEntraînement : {len(X_tr):,} flux (échantillon proportionnel, classes rares en entier)")

    model = LGBMClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                           random_state=RANDOM_STATE, verbose=-1)
    t0 = time.time()
    model.fit(X_tr, y_tr)
    print(f"Entraîné en {time.time() - t0:.0f} s")

    y_pred = model.predict(X_test)
    metrics = {"f1_macro": float(f1_score(y_test, y_pred, average="macro")),
               "f1_pondere": float(f1_score(y_test, y_pred, average="weighted"))}
    print(f"\nTest complet ({len(X_test):,} flux) :")
    print(f"  f1_macro    {metrics['f1_macro']:.4f}")
    print(f"  f1_pondere  {metrics['f1_pondere']:.4f}\n")
    print(classification_report(y_test, y_pred, labels=range(len(encoder.classes_)),
                                target_names=encoder.classes_, digits=3, zero_division=0))

    joblib.dump({"model": model, "features": list(X.columns), "label_encoder": encoder,
                 "metrics_test": metrics,
                 "methode": f"échantillon proportionnel de {TRAIN_SIZE} flux + class_weight balanced"},
                MODEL_PATH, compress=3)
    print(f"Modèle sauvegardé : {MODEL_PATH.relative_to(ROOT)}")

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {}
    results.setdefault("test_multiclasse_essais_rates", []).append(results.get("test_multiclasse"))
    results["test_multiclasse"] = metrics
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats mis à jour : {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()