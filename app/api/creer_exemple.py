"""Crée un fichier CSV d'exemple pour la démonstration : app/demo/exemple_flux.csv

Il contient des flux du jeu de TEST (jamais vus à l'entraînement, même découpage
que les scripts 04 et 06) : 150 flux normaux et quelques flux de chaque attaque,
avec leur vraie étiquette dans la colonne Label pour comparer avec la prédiction.

Lancement, depuis la racine du projet :
    python app/api/creer_exemple.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data import clean, load_raw  # noqa: E402

OUT = ROOT / "app" / "demo" / "exemple_flux.csv"


def main() -> None:
    df = clean(load_raw())
    _, test = train_test_split(df, test_size=0.2, stratify=df["Label"], random_state=42)
    parts = [test[test["Label"] == "BENIGN"].sample(150, random_state=1)]
    for label, group in test[test["Label"] != "BENIGN"].groupby("Label"):
        parts.append(group.sample(min(len(group), 10), random_state=1))
    demo = pd.concat(parts).sample(frac=1, random_state=1)   # mélange les lignes
    OUT.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(OUT, index=False)
    print(f"{len(demo)} flux écrits dans {OUT.relative_to(ROOT)}")
    print(demo["Label"].value_counts().to_string())


if __name__ == "__main__":
    main()
