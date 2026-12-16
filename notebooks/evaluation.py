"""03 - Évaluation, restitution et interprétation des modèles (F5, F6).

Auteur : Clément

But : produire toutes les figures et tableaux d'évaluation pour le rapport
et la soutenance, sur le MÊME jeu de test pour les 3 modèles.

    1. Tableau comparatif des modèles (binaire + multiclasse)
    2. Matrices de confusion
    3. Courbes ROC (binaire)
    4. F1 par classe pour chaque modèle (multiclasse)
    5. Importance des variables (LightGBM) et SHAP
    6. Analyse des erreurs : quelles classes sont confondues ?

Lancement, depuis la racine du projet :
    python notebooks/03_clement_evaluation.py

Résultats :
    reports/figures/eval_*.png
    reports/eval_*.csv
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import clean, load_raw  # noqa: E402

# ----------------------------------------------------------------------------
# Paramètres (identiques au script de Diaby pour que les résultats soient comparables)
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
SAMPLE_SIZE = 100_000   # mettre None pour utiliser toutes les données (beaucoup plus long)
TEST_SIZE = 0.2
USE_PORT = False
SHAP_SAMPLES = 2_000    # nombre de flux expliqués par SHAP (SHAP est lent)

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------------
# 1. Données et modèles
# ----------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = clean(load_raw())
    if SAMPLE_SIZE is None or SAMPLE_SIZE >= len(df):
        return df.reset_index(drop=True)
    frac = SAMPLE_SIZE / len(df)
    counts = df["Label"].value_counts()
    rare = counts[counts * frac < 50].index      # classes rares gardées en entier
    sample = pd.concat([
        df[~df["Label"].isin(rare)].groupby("Label").sample(frac=frac, random_state=RANDOM_STATE),
        df[df["Label"].isin(rare)],
    ])
    print(f"\nÉchantillon : {len(sample):,} flux")
    return sample.reset_index(drop=True)


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=["Label"])
    if not USE_PORT and "Destination Port" in X.columns:
        X = X.drop(columns=["Destination Port"])
    return X


def get_models() -> dict:
    return {
        "Régression logistique": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE, verbose=-1),
    }


def train_all(X_train, y_train) -> dict:
    models = get_models()
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        print(f"  {name:<25} entraîné en {time.time() - t0:6.1f} s")
    return models


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure : reports/figures/{name}")


# ----------------------------------------------------------------------------
# 2. Évaluation binaire : tableau, matrices de confusion, courbes ROC
# ----------------------------------------------------------------------------
def evaluate_binary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    print("\n" + "=" * 70 + "\nBINAIRE : normal / attaque\n" + "=" * 70)
    X = get_features(df)
    y = (df["Label"] != "BENIGN").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    models = train_all(X_train, y_train)

    rows = []
    fig_cm, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        rows.append({
            "modèle": name,
            "rappel_attaques": recall_score(y_test, y_pred),
            "précision_attaques": precision_score(y_test, y_pred),
            "f1_attaques": f1_score(y_test, y_pred),
            "taux_faux_positifs": fp / (fp + tn),
            "attaques_manquées": int(fn),
            "fausses_alertes": int(fp),
            "accuracy": accuracy_score(y_test, y_pred),
        })
        cm_pct = cm / cm.sum(axis=1, keepdims=True)
        labels = np.array([[f"{v:,}\n({p:.2%})" for v, p in zip(r1, r2)] for r1, r2 in zip(cm, cm_pct)])
        sns.heatmap(cm_pct, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Normal", "Attaque"], yticklabels=["Normal", "Attaque"])
        ax.set_title(name)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
    fig_cm.suptitle("Matrices de confusion – classification binaire (jeu de test)")
    save(fig_cm, "eval_confusion_binaire.png")

    # Courbes ROC des 3 modèles sur le même graphique
    fig_roc, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax1)
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax2)
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Hasard")
    ax1.set_title("Courbes ROC")
    ax1.legend(loc="lower right")
    ax2.set_xlim(0, 0.05)
    ax2.set_ylim(0.90, 1.0)
    ax2.set_title("Zoom : faux positifs < 5 %")
    ax2.legend(loc="lower right")
    save(fig_roc, "eval_roc_binaire.png")

    results = pd.DataFrame(rows).set_index("modèle")
    print("\n" + results.round(4).to_string())
    return results, models, X_test


# ----------------------------------------------------------------------------
# 3. Évaluation multiclasse : tableau, F1 par classe, matrice de confusion, erreurs
# ----------------------------------------------------------------------------
def evaluate_multiclass(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 70 + "\nMULTICLASSE : type d'attaque\n" + "=" * 70)
    X = get_features(df)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Label"])
    classes = encoder.classes_
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    models = train_all(X_train, y_train)

    rows, per_class, preds = [], {}, {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        preds[name] = y_pred
        rows.append({
            "modèle": name,
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "f1_pondéré": f1_score(y_test, y_pred, average="weighted"),
            "accuracy": accuracy_score(y_test, y_pred),
        })
        _, _, f1, support = precision_recall_fscore_support(
            y_test, y_pred, labels=range(len(classes)), zero_division=0)
        per_class[name] = f1
    results = pd.DataFrame(rows).set_index("modèle")
    print("\n" + results.round(4).to_string())

    # F1 par classe, avec le nombre d'exemples de test (pour signaler les classes rares)
    f1_table = pd.DataFrame(per_class, index=classes)
    f1_table["exemples_test"] = support
    f1_table = f1_table.sort_values("exemples_test", ascending=False)
    f1_table.to_csv(REPORTS_DIR / "eval_f1_par_classe.csv")
    print("\nF1 par classe :\n" + f1_table.round(3).to_string())

    fig, ax = plt.subplots(figsize=(12, 6))
    f1_table.drop(columns="exemples_test").plot.barh(ax=ax, width=0.8)
    ax.set_yticks(range(len(f1_table)),
                  [f"{c} (n={n})" for c, n in zip(f1_table.index, f1_table["exemples_test"])])
    ax.invert_yaxis()
    ax.axvline(0.8, color="red", ls="--", lw=1, label="Seuil 0,80")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1-score")
    ax.set_title("F1 par classe et par modèle (n = nombre d'exemples de test)")
    ax.legend(loc="lower right")
    save(fig, "eval_f1_par_classe.png")

    # Matrice de confusion du meilleur modèle
    best = results["f1_macro"].idxmax()
    cm = confusion_matrix(y_test, preds[best], labels=range(len(classes)))
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cm_pct, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                xticklabels=classes, yticklabels=classes, cbar_kws={"label": "part de la classe réelle"})
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(f"Matrice de confusion normalisée – {best} (multiclasse)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, "eval_confusion_multiclasse.png")

    # Analyse des erreurs : les confusions les plus fréquentes
    errors = []
    for i, true_c in enumerate(classes):
        for j, pred_c in enumerate(classes):
            if i != j and cm[i, j] > 0:
                errors.append({"classe_réelle": true_c, "prédite_comme": pred_c,
                               "nombre": int(cm[i, j]),
                               "part_de_la_classe": cm[i, j] / cm[i].sum()})
    errors = pd.DataFrame(errors).sort_values("nombre", ascending=False)
    errors.to_csv(REPORTS_DIR / "eval_erreurs_multiclasse.csv", index=False)
    print(f"\nConfusions les plus fréquentes ({best}) :")
    print(errors.head(10).to_string(index=False, formatters={"part_de_la_classe": "{:.1%}".format}))
    return results


# ----------------------------------------------------------------------------
# 4. Interprétation : importance des variables et SHAP (LightGBM, binaire)
# ----------------------------------------------------------------------------
def interpret(models: dict, X_test: pd.DataFrame) -> None:
    print("\n" + "=" * 70 + "\nINTERPRÉTATION (LightGBM, binaire)\n" + "=" * 70)
    lgbm = models["LightGBM"]

    importance = (pd.Series(lgbm.booster_.feature_importance(importance_type="gain"),
                            index=X_test.columns)
                  .sort_values(ascending=False))
    importance = 100 * importance / importance.sum()
    importance.to_csv(REPORTS_DIR / "eval_importance_variables.csv", header=["importance_%"])
    fig, ax = plt.subplots(figsize=(9, 7))
    importance.head(20).iloc[::-1].plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("Part du gain total (%)")
    ax.set_title("20 variables les plus importantes – LightGBM (binaire)")
    save(fig, "eval_importance_variables.png")
    print("\nTop 10 des variables :\n" + importance.head(10).round(2).to_string())

    try:
        import shap
    except ImportError:
        print("\nSHAP non installé (pip install shap) : figure SHAP ignorée.")
        return
    X_shap = X_test.sample(n=min(SHAP_SAMPLES, len(X_test)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(lgbm)
    values = explainer.shap_values(X_shap)
    if isinstance(values, list):   # certaines versions renvoient une liste [classe 0, classe 1]
        values = values[1]
    shap.summary_plot(values, X_shap, max_display=15, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP – impact des variables sur la prédiction « attaque »", y=1.02)
    save(fig, "eval_shap_binaire.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    binary, models_bin, X_test_bin = evaluate_binary(df)
    multi = evaluate_multiclass(df)
    interpret(models_bin, X_test_bin)

    # Tableau comparatif final (pour le rapport et les slides)
    summary = binary[["rappel_attaques", "précision_attaques", "taux_faux_positifs"]].join(
        multi[["f1_macro"]])
    summary["seuils_atteints"] = ((summary["rappel_attaques"] >= 0.95)
                                  & (summary["précision_attaques"] >= 0.95)
                                  & (summary["taux_faux_positifs"] <= 0.01)
                                  & (summary["f1_macro"] >= 0.80))
    summary.to_csv(REPORTS_DIR / "eval_tableau_comparatif.csv")
    print("\n" + "=" * 70 + "\nTABLEAU COMPARATIF FINAL\n" + "=" * 70)
    print(summary.round(4).to_string())
    print("\nSeuils : rappel et précision >= 0,95 ; faux positifs <= 0,01 ; F1 macro >= 0,80")
    print("\nTout est enregistré dans reports/ et reports/figures/")


if __name__ == "__main__":
    main()
