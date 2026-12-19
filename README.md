# Détection d'intrusions sur CICIDS2017

Projet de groupe – Master Data Science et IA.
Système de détection d'intrusions (IDS) par apprentissage automatique : distinguer le trafic
réseau normal des attaques (binaire) et identifier le type d'attaque (multiclasse).

## Équipe

| Membre | Rôle |
|--------|------|
| Soniya Ahamed Selemani | Données : exploration, nettoyage, préparation, intégration du dépôt |
| Nabintou Diaby | Modélisation : modèles, déséquilibre, validation croisée, modèles finaux |
| Josué Clément | Évaluation : métriques, figures, interprétation, interface de démonstration |

## Résultats du modèle final (LightGBM, jeu de test de 499 596 flux)

| Critère | Résultat | Seuil du sujet |
|---|---|---|
| Binaire – rappel des attaques | 99,92 % | ≥ 95 % |
| Binaire – précision | 99,14 % | ≥ 95 % |
| Binaire – taux de faux positifs | 0,18 % | ≤ 1 % |
| Multiclasse – F1 macro | 0,852 (0,897 ± 0,022 en validation croisée) | ≥ 0,80 |

## Installation

    git clone https://github.com/ahamedselemani/ids-cicids2017.git
    cd ids-cicids2017
    python -m venv .venv
    .venv\Scripts\activate          # Linux/Mac : source .venv/bin/activate
    pip install -r requirements.txt

## Données

Les données ne sont pas versionnées (environ 885 Mo).
Télécharger `MachineLearningCSV.zip` sur la page CIC-IDS2017 de l'University of New Brunswick
(https://www.unb.ca/cic/datasets/ids-2017.html) et placer les 8 fichiers CSV dans `data/raw/`.

## Lancer le projet (dans l'ordre, depuis la racine)

| Script | Contenu | Durée |
|---|---|---|
| `notebooks/01_as_exploration.py` | Analyse exploratoire, figures `eda_*` | ~5 min |
| `notebooks/02_diaby_modeles_echantillon.py` | 3 modèles sur un échantillon de 100 000 flux | ~5 min |
| `notebooks/evaluation.py` | Évaluation des 3 modèles, figures `eval_*`, SHAP | ~10 min |
| `notebooks/04_diaby_modele_final.py` | Validation croisée 5 plis, modèle final binaire | ~30 min |
| `notebooks/05_diaby_multiclasse_final.py` | Essai multiclasse sur gros volume (non retenu, voir rapport) | ~5 min |
| `notebooks/06_diaby_multiclasse_echantillon.py` | Modèle final multiclasse | ~5 min |

Le nettoyage est dans `src/data.py`. Les modèles sauvegardés sont dans `models/`
(`lightgbm_binaire.joblib`, `lightgbm_multiclasse.joblib`), les figures dans `reports/figures/`.

## Interface de démonstration (React + API Python)

Nécessite Node.js (version LTS, https://nodejs.org) et les modèles dans `models/`.

Terminal 1 – API Python (depuis la racine du projet) :

    uvicorn app.api.main:app --reload

Terminal 2 – interface React :

    cd app/web
    npm install
    npm run dev

Ouvrir http://localhost:5173, puis « Analyser le fichier d'exemple » (273 flux du jeu de test,
jamais vus à l'entraînement, dans `app/demo/exemple_flux.csv`).

## Structure

    data/raw/            CSV CICIDS2017 (non versionnés)
    notebooks/           scripts d'analyse et de modélisation
    src/                 chargement et nettoyage des données
    models/              modèles LightGBM sauvegardés
    reports/figures/     figures du rapport
    app/api/             API FastAPI (prédictions avec les modèles sauvegardés)
    app/web/             interface React de démonstration

## Références

- Sharafaldin, Lashkari, Ghorbani (2018). Toward Generating a New Intrusion Detection Dataset
  and Intrusion Traffic Characterization. ICISSP.
- Engelen, Rimmer, Joosen (2021). Troubleshooting an Intrusion Detection Dataset:
  the CICIDS2017 Case Study. IEEE SPW.