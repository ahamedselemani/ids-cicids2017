"""F3, F4 - Entraînement des modèles avec pondération des classes."""
import joblib
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_STATE
from src.features import load_clean, make_targets, split


def get_models() -> dict:
    """Les trois modèles obligatoires. La pondération (class_weight) ne
    s'applique qu'à l'entraînement."""
    return {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE),
        "lightgbm": LGBMClassifier(
            n_estimators=400, class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE, verbose=-1),
    }


def main(task: str = "binary") -> None:
    df = load_clean()
    X, y, encoder = make_targets(df, task)
    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in get_models().items():
        print(f"Entraînement : {name} ({task})")
        model.fit(X_train, y_train)
        joblib.dump(model, MODELS_DIR / f"{name}_{task}.joblib")
    if encoder is not None:
        joblib.dump(encoder, MODELS_DIR / "label_encoder.joblib")


if __name__ == "__main__":
    main("binary")
    main("multiclass")
