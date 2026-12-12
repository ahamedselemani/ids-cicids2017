"""F5, F6 - Évaluation sur le même jeu de test pour tous les modèles."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, f1_score,
                             recall_score, precision_score, confusion_matrix, RocCurveDisplay)

from src.config import FIGURES_DIR, MODELS_DIR
from src.features import load_clean, make_targets, split

MODEL_NAMES = ["logreg", "random_forest", "lightgbm"]


def evaluate(task: str = "binary") -> pd.DataFrame:
    df = load_clean()
    X, y, _ = make_targets(df, task)
    *_, X_test, _, _, y_test = split(X, y)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in MODEL_NAMES:
        model = joblib.load(MODELS_DIR / f"{name}_{task}.joblib")
        y_pred = model.predict(X_test)
        print(f"\n=== {name} ({task}) ===")
        print(classification_report(y_test, y_pred, digits=4, zero_division=0))

        row = {"model": name, "f1_macro": f1_score(y_test, y_pred, average="macro")}
        if task == "binary":
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            row.update(recall=recall_score(y_test, y_pred),
                       precision=precision_score(y_test, y_pred),
                       fpr=fp / (fp + tn))
            RocCurveDisplay.from_estimator(model, X_test, y_test)
            plt.savefig(FIGURES_DIR / f"roc_{name}.png", dpi=150, bbox_inches="tight")
            plt.close()
        rows.append(row)

        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true",
                                                values_format=".2f")
        plt.savefig(FIGURES_DIR / f"cm_{name}_{task}.png", dpi=150, bbox_inches="tight")
        plt.close()

    results = pd.DataFrame(rows).set_index("model")
    results.to_csv(FIGURES_DIR.parent / f"results_{task}.csv")
    print(results)
    return results


if __name__ == "__main__":
    sns.set_theme()
    evaluate("binary")
    evaluate("multiclass")
