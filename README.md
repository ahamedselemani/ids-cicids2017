# Détection d'intrusions sur CICIDS2017

Projet de groupe (Master Data Science et IA, 8 semaines) : système de détection d'intrusions (IDS)
par apprentissage automatique, entraîné sur le dataset **CICIDS2017**, pour distinguer le trafic
normal des attaques (classification binaire) et identifier le type d'attaque (multiclasse).

## Équipe

| Membre | Rôle principal |
|--------|----------------|
| Soniya Ahamed Selemani | Données : nettoyage, préparation (F1, F2) |
| Nabintou Diaby| Modélisation : entraînement, réglage (F3, F4) |
| Clement Adama Josue Sagna | Évaluation et restitution (F5, F6) |

## Structure du dépôt

```
ids-cicids2017/
├── data/
│   ├── raw/            # CSV CICIDS2017 d'origine (non versionnés)
│   └── processed/      # données nettoyées en Parquet (non versionnées)
├── notebooks/          # exploration et expériences (01_eda, 02_..., ...)
├── src/                # code réutilisable du pipeline
│   ├── config.py       # chemins, graine aléatoire, paramètres
│   ├── data.py         # chargement et nettoyage (F1)
│   ├── features.py     # encodage, découpage stratifié, normalisation (F2)
│   ├── train.py        # entraînement des modèles (F3, F4)
│   └── evaluate.py     # métriques, matrices de confusion, ROC (F5)
├── models/             # modèles sauvegardés (.joblib, non versionnés)
├── reports/
│   └── figures/        # graphiques pour le rapport
├── tests/
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/<votre-compte>/ids-cicids2017.git
cd ids-cicids2017
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Données

Les données ne sont **pas** versionnées : elles sont trop volumineuses pour GitHub.

1. Télécharger *MachineLearningCSV.zip* depuis la page CIC-IDS2017 du Canadian Institute for
   Cybersecurity (University of New Brunswick).
2. Décompresser les 8 fichiers CSV dans `data/raw/`.

## Exécution du pipeline

```bash
python -m src.data        # nettoyage -> data/processed/cicids2017_clean.parquet
python -m src.train       # entraînement -> models/
python -m src.evaluate    # métriques et figures -> reports/
```

## Pipeline

Ingestion → nettoyage → découpage stratifié → transformation (normalisation, rééquilibrage sur
l'entraînement uniquement) → modélisation → évaluation → restitution.

**Modèles comparés** : régression logistique (référence), Random Forest, LightGBM / XGBoost, MLP (option).

## Critères d'acceptation (indicatifs)

| Métrique | Seuil |
|----------|-------|
| Rappel et précision sur les attaques (binaire) | ≥ 95 % |
| Taux de faux positifs | ≤ 1 % |
| F1-score macro (multiclasse) | ≥ 80 % |

## Résultats

*À compléter.*

## Références

- Sharafaldin, I., Lashkari, A. H., Ghorbani, A. A. (2018). *Toward Generating a New Intrusion
  Detection Dataset and Intrusion Traffic Characterization*. ICISSP 2018.
- Engelen, G., Rimmer, V., Joosen, W. (2021). *Troubleshooting an Intrusion Detection Dataset:
  the CICIDS2017 Case Study*. IEEE SPW 2021.
