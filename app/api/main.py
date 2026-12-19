"""API de démonstration de l'IDS (FastAPI).

Elle charge les deux modèles LightGBM sauvegardés dans models/ et expose :
    GET  /api/sante       -> état de l'API et des modèles
    GET  /api/resultats   -> résultats du projet (métriques, tableau comparatif, figures)
    POST /api/predire     -> prédictions sur un fichier CSV de flux (format CICIDS2017)
    GET  /api/exemple     -> prédictions sur le fichier d'exemple app/demo/exemple_flux.csv
    GET  /figures/...     -> figures de reports/figures/

Lancement, depuis la racine du projet :
    uvicorn app.api.main:app --reload
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
EXEMPLE = ROOT / "app" / "demo" / "exemple_flux.csv"
MAX_ROWS = 5_000  # limite de lignes analysées par fichier (démonstration)

app = FastAPI(title="IDS CICIDS2017 – démonstration")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
FIG_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=FIG_DIR), name="figures")


def _load(name: str):
    path = MODELS_DIR / name
    return joblib.load(path) if path.exists() else None


BINAIRE = _load("lightgbm_binaire.joblib")
MULTI = _load("lightgbm_multiclasse.joblib")


def _read_flows(raw: bytes) -> pd.DataFrame:
    """Lit un CSV de flux au format CICIDS2017 (mêmes corrections que src/data.py)."""
    df = pd.read_csv(io.BytesIO(raw), encoding="latin1", skipinitialspace=True, low_memory=False)
    df.columns = df.columns.str.strip()
    if "Label" in df.columns:
        df["Label"] = (df["Label"].astype(str).str.strip()
                       .str.replace(r"[^\x00-\x7F]+", "-", regex=True))
    return df.head(MAX_ROWS)


def _features(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Met les colonnes dans l'ordre attendu par le modèle ; repère les lignes invalides."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Colonnes manquantes dans le CSV : {missing[:5]}"
                                 f"{' …' if len(missing) > 5 else ''}")
    X = df[columns].replace({"Infinity": np.inf, "-Infinity": -np.inf})
    X = X.apply(pd.to_numeric, errors="coerce").astype("float32")
    valid = np.isfinite(X.to_numpy()).all(axis=1)
    return X, valid


@app.get("/api/sante")
def sante():
    return {"api": "ok", "modele_binaire": BINAIRE is not None, "modele_multiclasse": MULTI is not None}


@app.get("/api/resultats")
def resultats():
    out = {"figures": sorted(p.name for p in FIG_DIR.glob("*.png"))}
    final = REPORTS_DIR / "resultats_modele_final.json"
    if final.exists():
        out["modele_final"] = json.loads(final.read_text(encoding="utf-8"))
    comparatif = REPORTS_DIR / "eval_tableau_comparatif.csv"
    if comparatif.exists():
        out["comparatif"] = pd.read_csv(comparatif).to_dict(orient="records")
    return out


@app.post("/api/predire")
async def predire(fichier: UploadFile = File(...)):
    return _analyser(await fichier.read())


@app.get("/api/exemple")
def exemple():
    if not EXEMPLE.exists():
        raise HTTPException(404, "Fichier d'exemple absent : lancez python app/api/creer_exemple.py")
    return _analyser(EXEMPLE.read_bytes())


def _analyser(raw: bytes) -> dict:
    if BINAIRE is None:
        raise HTTPException(503, "Modèle binaire introuvable dans models/ : lancez d'abord le script 04.")
    try:
        df = _read_flows(raw)
    except Exception as exc:  # fichier illisible
        raise HTTPException(400, f"Fichier CSV illisible : {exc}") from exc

    X, valid = _features(df, BINAIRE["features"])
    n = len(df)
    proba = np.full(n, np.nan)
    proba[valid] = BINAIRE["model"].predict_proba(X[valid])[:, 1]
    types = np.full(n, None, dtype=object)
    if MULTI is not None and valid.any():
        Xm, _ = _features(df, MULTI["features"])
        types[valid] = MULTI["label_encoder"].inverse_transform(MULTI["model"].predict(Xm[valid]))

    truth = df["Label"].tolist() if "Label" in df.columns else [None] * n
    lignes = []
    for i in range(n):
        if not valid[i]:
            lignes.append({"id": i + 1, "valide": False, "vrai": truth[i]})
            continue
        attaque = bool(proba[i] >= 0.5)
        if not attaque:
            type_ = "BENIGN"
        elif types[i] is None or types[i] == "BENIGN":
            type_ = "Indéterminé"   # le modèle binaire voit une attaque, le multiclasse non
        else:
            type_ = types[i]
        lignes.append({
            "id": i + 1, "valide": True,
            "attaque": attaque,
            "proba_attaque": round(float(proba[i]), 4),
            "type": type_,
            "vrai": truth[i],
        })

    ok = [l for l in lignes if l["valide"]]
    resume = {"total": n, "invalides": n - len(ok),
              "attaques": sum(l["attaque"] for l in ok),
              "normaux": sum(not l["attaque"] for l in ok)}
    if ok and ok[0]["vrai"] is not None:
        resume["exactitude_binaire"] = float(np.mean(
            [l["attaque"] == (l["vrai"] != "BENIGN") for l in ok]))
        if MULTI is not None:
            resume["exactitude_type"] = float(np.mean([l["type"] == l["vrai"] for l in ok]))
    types_detectes = pd.Series([l["type"] for l in ok if l["attaque"]]).value_counts()
    resume["types_detectes"] = types_detectes.to_dict()
    return {"resume": resume, "lignes": lignes}
