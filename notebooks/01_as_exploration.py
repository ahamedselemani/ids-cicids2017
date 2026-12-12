"""Analyse exploratoire de CICIDS2017 (version script).

Lancement, depuis la racine du projet :  python notebooks/01_as_exploration.py
Les figures sont enregistrées dans reports/figures/ (aucune fenêtre ne s'ouvre).
"""
import matplotlib
matplotlib.use("Agg")  # enregistre les figures sans les afficher


# ==============================================================================
# # 01 – Analyse exploratoire de CICIDS2017
#
# **Auteur :** Ahamed Selemani — Semaine 1
#
# Objectifs de ce notebook :
# 1. Charger les 8 fichiers CSV et comprendre leur structure.
# 2. Étudier la répartition des classes (trafic normal / attaques) et le déséquilibre.
# 3. Repérer les problèmes de qualité : valeurs infinies, manquantes, doublons, colonnes constantes.
# 4. Regarder quelques caractéristiques et leurs corrélations.
# 5. En tirer les décisions de nettoyage pour `src/data.py` (F1).
#
# > Les figures sont enregistrées dans `reports/figures/` pour le rapport.
# ==============================================================================

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

# Racine du projet : le premier dossier parent qui contient data/raw
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "raw").exists())
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("*.csv"))
print(f"Racine du projet : {ROOT}")
print(f"{len(files)} fichiers CSV trouvés :")
for f in files:
    print(f"  {f.name:<65} {f.stat().st_size / 1e6:8.1f} Mo")

# ==============================================================================
# ## 1. Chargement
#
# Points d'attention connus sur ce dataset :
# - les noms de colonnes commencent par un **espace** (`" Label"`) → on les nettoie ;
# - le fichier des attaques web contient un caractère mal encodé (un tiret « – ») → on lit en `latin1`
#   puis on remplace les caractères non ASCII des étiquettes par `-` ;
# - le fichier des attaques web du jeudi contient des **lignes entièrement vides** → on les retire ;
# - certaines valeurs sont écrites `Infinity` → on les convertit en vrais infinis ;
# - on convertit les colonnes numériques en `float32` dès la lecture pour **diviser la mémoire par deux**.
#
# On ajoute une colonne `Day` (le fichier d'origine) pour analyser les attaques par jour.
# ==============================================================================

def day_from_name(name: str) -> str:
    # 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv' -> 'Friday-Afternoon-DDos'
    stem = name.replace(".pcap_ISCX.csv", "")
    return re.sub(r"-?[Ww]orking[Hh]ours", "", stem)

frames = []
for f in files:
    df_day = pd.read_csv(f, encoding="latin1", skipinitialspace=True, low_memory=False)
    df_day.columns = df_day.columns.str.strip()
    n_read = len(df_day)
    # Certains fichiers contiennent des lignes entièrement vides (sans étiquette) : on les retire
    df_day = df_day.dropna(subset=["Label"])
    # Toutes les colonnes sauf Label sont numériques ("Infinity" -> inf, texte invalide -> NaN)
    for c in df_day.columns.drop("Label"):
        if not pd.api.types.is_numeric_dtype(df_day[c]):
            df_day[c] = pd.to_numeric(
                df_day[c].replace({"Infinity": np.inf, "-Infinity": -np.inf}), errors="coerce")
        df_day[c] = df_day[c].astype("float32")
    df_day["Day"] = day_from_name(f.name)
    frames.append(df_day)
    print(f"{f.name:<65} {len(df_day):>10,} lignes ({n_read - len(df_day):,} lignes vides retirées)")

df = pd.concat(frames, ignore_index=True)
del frames

df["Label"] = df["Label"].str.strip().str.replace(r"[^\x00-\x7F]+", "-", regex=True)

print(f"\nTotal : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
print(f"Mémoire : {df.memory_usage(deep=True).sum() / 1e9:.2f} Go")

print(df.head())

# Types de colonnes : combien de numériques / texte ?
print(df.dtypes.value_counts())

# Liste des caractéristiques (sans Label et Day)
features = [c for c in df.columns if c not in ("Label", "Day")]
print(f"{len(features)} caractéristiques :")
print(features)

# ==============================================================================
# ## 2. Répartition des classes
#
# C'est le point central du projet : le déséquilibre détermine le choix des métriques
# (rappel, F1 par classe plutôt qu'accuracy) et la stratégie de rééquilibrage (F3).
# ==============================================================================

counts = df["Label"].value_counts()
dist = pd.DataFrame({"flux": counts, "pourcentage": 100 * counts / len(df)})
print(dist)

fig, ax = plt.subplots(figsize=(10, 6))
counts.sort_values().plot.barh(ax=ax, color="steelblue")
ax.set_xscale("log")
ax.set_xlabel("Nombre de flux (échelle logarithmique)")
ax.set_title("CICIDS2017 – nombre de flux par classe")
for i, v in enumerate(counts.sort_values()):
    ax.text(v, i, f" {v:,}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_repartition_classes.png", dpi=150)
plt.close()

# Vue binaire : normal vs attaque
df["is_attack"] = (df["Label"] != "BENIGN").astype("int8")
binary = df["is_attack"].value_counts().rename({0: "Normal (BENIGN)", 1: "Attaque"})
print(binary)
print((100 * binary / len(df)).round(2).astype(str) + " %")

fig, ax = plt.subplots(figsize=(5, 4))
binary.plot.bar(ax=ax, color=["seagreen", "firebrick"], rot=0)
ax.set_ylabel("Nombre de flux")
ax.set_title("Répartition binaire")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_repartition_binaire.png", dpi=150)
plt.close()

# Classes rares : moins de 1 000 flux → à signaler dans le rapport (F1 macro)
rare = counts[counts < 1000]
print("Classes rares (< 1 000 flux) :")
print(rare)

# Quelles attaques chaque jour ?
print(pd.crosstab(df["Label"], df["Day"]))

# ==============================================================================
# ## 3. Qualité des données
#
# On mesure chaque problème **avant** de décider comment le traiter.
# ==============================================================================

num = df[features].select_dtypes(include="number")

inf_counts = np.isinf(num).sum()
nan_counts = num.isna().sum()
quality = pd.DataFrame({"valeurs_infinies": inf_counts, "valeurs_manquantes": nan_counts})
quality = quality[(quality > 0).any(axis=1)]
print("Colonnes contenant des infinis ou des NaN :")
print(quality)

rows_with_problem = (np.isinf(num) | num.isna()).any(axis=1)
print(f"Lignes avec au moins un infini ou NaN : {rows_with_problem.sum():,} "
      f"({100 * rows_with_problem.mean():.3f} %)")
print("\nRépartition de ces lignes par classe :")
print(df.loc[rows_with_problem, "Label"].value_counts())

# Doublons (sur les caractéristiques + étiquette, sans la colonne Day)
dup = df.duplicated(subset=features)
print(f"Lignes dupliquées : {dup.sum():,} ({100 * dup.mean():.2f} %)")
print("\nDoublons par classe :")
print(df.loc[dup, "Label"].value_counts())

# Colonnes constantes (une seule valeur) : inutiles pour l'apprentissage
constant_cols = [c for c in num.columns if num[c].nunique(dropna=False) <= 1]
print(f"{len(constant_cols)} colonnes constantes :")
print(constant_cols)

# Colonnes en double (contenu identique, ex. 'Fwd Header Length' et 'Fwd Header Length.1')
cols = [c for c in num.columns if c not in constant_cols]
sample_hash = num[cols].sample(n=min(200_000, len(num)), random_state=42)
dup_cols = sample_hash.T.duplicated()
duplicate_cols = list(sample_hash.columns[dup_cols.values])
print(f"Colonnes identiques à une autre (sur échantillon) : {duplicate_cols}")

# Valeurs négatives : surprenant pour des durées, tailles ou nombres de paquets
neg = (num < 0).sum()
neg = neg[neg > 0].sort_values(ascending=False)
print("Colonnes avec des valeurs négatives :")
print(neg)

# ==============================================================================
# ## 4. Quelques caractéristiques
#
# On travaille sur un **échantillon stratifié** de 300 000 flux pour que les graphiques soient rapides.
# ==============================================================================

clean = df[~rows_with_problem]
frac = min(1.0, 300_000 / len(clean))
sample = clean.groupby("Label").sample(frac=frac, random_state=42)
print(f"Échantillon : {len(sample):,} flux")

key_features = [c for c in ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                            "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean",
                            "Destination Port", "Init_Win_bytes_forward"]
                if c in df.columns]
print(sample[key_features].describe().T)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, key_features[:6]):
    data = sample[[col, "is_attack"]].copy()
    data[col] = np.log1p(data[col].clip(lower=0))
    sns.boxplot(data=data, x="is_attack", y=col, ax=ax, showfliers=False,
                hue="is_attack", palette=["seagreen", "firebrick"], legend=False)
    ax.set_xticks([0, 1], ["Normal", "Attaque"])
    ax.set_xlabel("")
    ax.set_ylabel(f"log(1 + {col})")
fig.suptitle("Distribution de quelques caractéristiques : normal vs attaque")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_boxplots_features.png", dpi=150)
plt.close()

# Ports de destination les plus fréquents par type de trafic
if "Destination Port" in df.columns:
    top_ports = (sample.groupby("Label")["Destination Port"]
                       .agg(lambda s: s.value_counts().head(3).index.astype(int).tolist()))
    print(top_ports)

# ==============================================================================
# ## 5. Corrélations
#
# Beaucoup de caractéristiques de CICFlowMeter sont redondantes (moyenne / max / total d'une même grandeur).
# Les paires très corrélées sont des candidates à la suppression ou à la PCA (F7).
# ==============================================================================

corr_cols = [c for c in features if c in sample.columns
             and c not in constant_cols and c not in duplicate_cols]
corr = sample[corr_cols].corr()

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, xticklabels=False, yticklabels=False)
ax.set_title("Matrice de corrélation des caractéristiques (échantillon)")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_correlations.png", dpi=150)
plt.close()

upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
high = (upper.stack().rename("corr").reset_index()
             .rename(columns={"level_0": "feature_1", "level_1": "feature_2"}))
high = high[high["corr"].abs() > 0.95].sort_values("corr", key=abs, ascending=False)
print(f"{len(high)} paires avec |corrélation| > 0,95")
print(high.head(20))

# ==============================================================================
# ## 6. Synthèse et décisions pour le nettoyage (F1)
#
# *À compléter avec les chiffres obtenus ci-dessus.*
#
# | Constat | Chiffre | Décision |
# |---|---|---|
# | Lignes avec valeurs infinies / NaN | … | Supprimer (part négligeable) |
# | Lignes dupliquées | … | Supprimer |
# | Colonnes constantes | … | Supprimer |
# | Colonnes en double | … | Supprimer |
# | Valeurs négatives | … | À discuter (erreurs de CICFlowMeter ?) |
# | Part de trafic normal | … % | Pondération des classes, métriques par classe |
# | Classes rares (< 1 000 flux) | … | Signaler, éventuellement regrouper (ex. attaques web) |
# | Paires très corrélées | … | Sélection de variables / PCA (F7) |
#
# **Points à discuter avec l'encadrant :**
# - regrouper ou non les classes très rares (Heartbleed, Infiltration, SQL Injection) ;
# - la colonne `Destination Port` : risque que le modèle apprenne des ports plutôt que des comportements ;
# - les erreurs d'étiquetage documentées par Engelen et al. (2021).
# ==============================================================================
