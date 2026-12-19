# Détection d'intrusions sur CICIDS2017

Projet de groupe – Master Data Science et IA.
Système de détection d'intrusions (IDS) par apprentissage automatique : distinguer le trafic
réseau normal des attaques (binaire) et identifier le type d'attaque (multiclasse).

## Équipe

| Membre | Rôle |
|--------|------|
| Soniya Ahamed Selemani | Données : exploration, nettoyage, préparation |
| Nabintou Diaby | Modélisation : modèles, déséquilibre, validation croisée, modèle final |
| Clément [nom] | Évaluation : métriques, figures, interprétation |

## Résultats principaux (LightGBM)

| Tâche | Résultat | Seuil du sujet |
|---|---|---|
| Binaire – rappel des attaques | 99,9 % | ≥ 95 % |
| Binaire – précision | 99,1 % | ≥ 95 % |
| Binaire – taux de faux positifs | 0,18 % | ≤ 1 % |
| Multiclasse – F1 macro (validation croisée 5 plis) | 0,897 ± 0,022 | ≥ 0,80 |

## Installation

    git clone https://github.com/ahamedselemani/ids-cicids2017.git
    cd ids-cicids2017
    python -m venv .venv
    .venv\Scripts\activate          # Linux/Mac : source .venv/bin/activate
    pip install -r requirements.txt

## Données

Les données ne sont pas versionnées (environ 885 Mo).
Télécharger `MachineLearningCSV.zip` sur la page CIC-IDS2017 de l'University of New Brunswick
(unb.ca/cic/datasets/ids-2017.html) et placer les 8 fichiers CSV dans `data/raw/`.

## Lancer le projet (dans l'ordre, depuis la racine)

| Script | Contenu | Durée |
|---|---|---|
| `notebooks/01_as_exploration.py` | Analyse exploratoire, figures `eda_*` | ~5 min |
| `notebooks/02_diaby_modeles_echantillon.py` | 3 modèles sur un échantillon de 100 000 flux | ~5 min |
| `notebooks/evaluation.py` | Évaluation complète, figures `eval_*`, SHAP | ~10 min |
| `notebooks/04_diaby_modele_final.py` | Validation croisée, modèle final binaire | ~30 min |
| `notebooks/05_diaby_multiclasse_final.py` | Modèle final multiclasse | ~5 min |

Le nettoyage des données est dans `src/data.py`. Les modèles sauvegardés sont dans `models/`,
les figures dans `reports/figures/`.

## Structure

    data/raw/            CSV CICIDS2017 (non versionnés)
    notebooks/           scripts d'analyse et de modélisation
    src/                 chargement et nettoyage des données
    models/              modèles LightGBM sauvegardés (.joblib)
    reports/figures/     figures pour le rapport

## Références

- Sharafaldin, Lashkari, Ghorbani (2018). Toward Generating a New Intrusion Detection Dataset
  and Intrusion Traffic Characterization. ICISSP.
- Engelen, Rimmer, Joosen (2021). Troubleshooting an Intrusion Detection Dataset:
  the CICIDS2017 Case Study. IEEE SPW.