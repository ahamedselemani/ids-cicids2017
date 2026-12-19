"""05 - Modèle final multiclasse, version corrigée.

Auteur : Diaby

Pourquoi ce script : dans le script 04, le modèle multiclasse entraîné sur les
2 millions de flux avec class_weight="balanced" s'est effondré (F1 macro 0,24),
alors que la validation croisée donnait 0,897. Sur toutes les données, l'écart
de poids entre BENIGN (~1,8 million de flux) et Heartbleed (~9 flux) devient
énorme (plus de 100 000 fois) et rend l'entraînement de LightGBM instable.

Correction (appliquée au jeu d'ENTRAÎNEMENT uniquement) :
  1. sous-échantillonnage des grandes classes : au plus 100 000 flux par classe ;
  2. poids de classe adoucis : racine carrée des poids "balanced".
Le jeu de TEST reste complet (~500 000 flux, distribution réelle).

Lancement : python notebooks/05_diaby_multiclasse_final.py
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
MAX_PER_CLASS = 100_000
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

    # 1. Au plus 100 000 flux par classe dans l'entraînement
    rng = np.random.default_rng(RANDOM_STATE)
    keep = np.concatenate([
        rng.choice(np.flatnonzero(y_train == c), size=min((y_train == c).sum(), MAX_PER_CLASS),
                   replace=False)
        for c in np.unique(y_train)])
    X_tr, y_tr = X_train.iloc[keep], y_train[keep]
    print(f"\nEntraînement : {len(X_tr):,} flux (au plus {MAX_PER_CLASS:,} par classe)")

    # 2. Poids adoucis : racine carrée des poids "balanced", moyenne ramenée à 1
    classes, counts = np.unique(y_tr, return_counts=True)
    w_class = np.sqrt(len(y_tr) / (len(classes) * counts))
    w_class = dict(zip(classes, w_class / w_class.mean()))
    weights = np.array([w_class[c] for c in y_tr])

    model = LGBMClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    t0 = time.time()
    model.fit(X_tr, y_tr, sample_weight=weights)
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
                 "methode": f"<= {MAX_PER_CLASS} flux par classe + poids racine(balanced)"},
                MODEL_PATH, compress=3)
    print(f"Modèle sauvegardé : {MODEL_PATH.relative_to(ROOT)}")

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {}
    results["test_multiclasse_premiere_version"] = results.get("test_multiclasse")
    results["test_multiclasse"] = metrics
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats mis à jour : {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()