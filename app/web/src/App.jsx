import ParticleBackground from "./ParticleBackground";
import { useEffect, useState } from "react";

const GITHUB = "https://github.com/ahamedselemani/ids-cicids2017";

// Légendes des figures produites par les scripts du projet
const LEGENDES = {
  "eda_repartition_classes.png": "Nombre de flux par classe (échelle logarithmique)",
  "eda_repartition_binaire.png": "Répartition trafic normal / attaques",
  "eda_boxplots_features.png": "Quelques caractéristiques : normal contre attaque",
  "eda_correlations.png": "Corrélations entre caractéristiques",
  "eval_confusion_binaire.png": "Matrices de confusion des 3 modèles (binaire)",
  "eval_roc_binaire.png": "Courbes ROC des 3 modèles",
  "eval_f1_par_classe.png": "F1 par classe et par modèle",
  "eval_confusion_multiclasse.png": "Matrice de confusion à 15 classes (LightGBM)",
  "eval_importance_variables.png": "Variables les plus importantes (LightGBM)",
  "eval_shap_binaire.png": "Valeurs SHAP : ce qui pousse vers « attaque »",
};

// Nombres au format français : 99,92 % et 0,852
const num = (x, d = 3) =>
  x == null ? "–" : Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => (x == null ? "–" : `${num(100 * x, d)} %`);

export default function App() {
  const [onglet, setOnglet] = useState("demo");
  const [sante, setSante] = useState(null);

  useEffect(() => {
    fetch("/api/sante").then((r) => r.json()).then(setSante).catch(() => setSante({ api: "ko" }));
  }, []);

    return (
    <>
    <ParticleBackground />
    <div className="page">
      <header className="entete">
        <div>
          <p className="surtitre">Master Data Science et IA · Projet de groupe</p>
          <h1>Détection d'intrusions sur CICIDS2017</h1>
        </div>
        <EtatApi sante={sante} />
      </header>

      <nav className="onglets">
        {[["demo", "Démonstration"], ["resultats", "Résultats du projet"], ["apropos", "À propos"]].map(
          ([id, nom]) => (
            <button key={id} className={onglet === id ? "actif" : ""} onClick={() => setOnglet(id)}>
              {nom}
            </button>
          )
        )}
      </nav>

      <main>
        {onglet === "demo" && <Demo />}
        {onglet === "resultats" && <Resultats />}
        {onglet === "apropos" && <APropos />}
      </main>
    </div>
    </>
  );
}
function EtatApi({ sante }) {
  if (!sante) return <span className="pastille">Connexion…</span>;
  if (sante.api !== "ok") return <span className="pastille ko">API arrêtée</span>;
  const ok = sante.modele_binaire && sante.modele_multiclasse;
  return <span className={`pastille ${ok ? "ok" : "ko"}`}>{ok ? "Modèles chargés" : "Modèle manquant"}</span>;
}

/* ------------------------------------------------------------------ */
/* Onglet 1 : démonstration                                            */
/* ------------------------------------------------------------------ */
function Demo() {
  const [fichier, setFichier] = useState(null);
  const [resultat, setResultat] = useState(null);
  const [erreur, setErreur] = useState(null);
  const [chargement, setChargement] = useState(false);
  const [filtre, setFiltre] = useState("tous");

  async function analyser(requete) {
    setChargement(true);
    setErreur(null);
    setResultat(null);
    try {
      const r = await requete();
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Erreur de l'API");
      setResultat(data);
    } catch (e) {
      setErreur(e.message === "Failed to fetch" ? "L'API Python ne répond pas (port 8000)." : e.message);
    } finally {
      setChargement(false);
    }
  }

  const envoyerFichier = () => {
    const form = new FormData();
    form.append("fichier", fichier);
    analyser(() => fetch("/api/predire", { method: "POST", body: form }));
  };

  return (
    <section>
      <div className="carte intro">
        <h2>Analyser des flux réseau</h2>
        <p>
          Chargez un fichier CSV au format CICIDS2017 (une ligne par flux). Le modèle binaire décide si
          chaque flux est normal ou une attaque, puis le modèle multiclasse identifie le type d'attaque.
        </p>
        <div className="actions">
          <button className="principal" disabled={chargement} onClick={() => analyser(() => fetch("/api/exemple"))}>
            Analyser le fichier d'exemple
          </button>
          <span className="ou">ou</span>
          <label className="fichier">
            <input type="file" accept=".csv" onChange={(e) => setFichier(e.target.files[0] || null)} />
            {fichier ? fichier.name : "Choisir un fichier CSV…"}
          </label>
          <button disabled={!fichier || chargement} onClick={envoyerFichier}>
            Analyser ce fichier
          </button>
        </div>
        {chargement && <p className="info">Analyse en cours…</p>}
        {erreur && <p className="erreur">{erreur}</p>}
      </div>

      {resultat && <ResultatAnalyse resultat={resultat} filtre={filtre} setFiltre={setFiltre} />}
    </section>
  );
}

function ResultatAnalyse({ resultat, filtre, setFiltre }) {
  const { resume, lignes } = resultat;
  const avecVerite = resume.exactitude_binaire != null;
  const types = Object.entries(resume.types_detectes || {});
  const maxType = Math.max(1, ...types.map(([, n]) => n));

  const visibles = lignes.filter((l) => {
    if (!l.valide) return filtre === "tous";
    if (filtre === "attaques") return l.attaque;
    if (filtre === "erreurs") return avecVerite && l.type !== l.vrai;
    return true;
  });

  return (
    <>
      <div className="chiffres">
        <Chiffre titre="Flux analysés" valeur={resume.total} />
        <Chiffre titre="Normaux" valeur={resume.normaux} classe="vert" />
        <Chiffre titre="Attaques détectées" valeur={resume.attaques} classe="rouge" />
        {avecVerite && <Chiffre titre="Bonne décision normal / attaque" valeur={pct(resume.exactitude_binaire)} />}
        {resume.exactitude_type != null && <Chiffre titre="Bon type d'attaque" valeur={pct(resume.exactitude_type)} />}
      </div>

      {types.length > 0 && (
        <div className="carte">
          <h3>Types d'attaques détectés</h3>
          {types.map(([nom, n]) => (
            <div className="barre-ligne" key={nom}>
              <span className="barre-nom">{nom}</span>
              <span className="barre"><span style={{ width: `${(100 * n) / maxType}%` }} /></span>
              <span className="barre-valeur">{n}</span>
            </div>
          ))}
        </div>
      )}

      <div className="carte">
        <div className="tableau-entete">
          <h3>Détail par flux</h3>
          <div className="filtres">
            {[["tous", "Tous"], ["attaques", "Attaques"], ...(avecVerite ? [["erreurs", "Erreurs"]] : [])].map(
              ([id, nom]) => (
                <button key={id} className={filtre === id ? "actif" : ""} onClick={() => setFiltre(id)}>
                  {nom}
                </button>
              )
            )}
          </div>
        </div>
        <div className="defilement">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Décision</th>
                <th>Probabilité d'attaque</th>
                <th>Type prédit</th>
                {avecVerite && <th>Vraie étiquette</th>}
              </tr>
            </thead>
            <tbody>
              {visibles.slice(0, 500).map((l) => (
                <tr key={l.id}>
                  <td>{l.id}</td>
                  {l.valide ? (
                    <>
                      <td>
                        <span className={`badge ${l.attaque ? "rouge" : "vert"}`}>
                          {l.attaque ? "Attaque" : "Normal"}
                        </span>
                      </td>
                      <td>
                        <span className="proba">
                          <span style={{ width: `${100 * l.proba_attaque}%` }} />
                        </span>
                        {pct(l.proba_attaque)}
                      </td>
                      <td>{l.type}</td>
                    </>
                  ) : (
                    <td colSpan={3} className="info">Flux invalide (valeur manquante ou infinie)</td>
                  )}
                  {avecVerite && (
                    <td className={l.valide && l.type !== l.vrai ? "faux" : ""}>{l.vrai}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {visibles.length > 500 && <p className="info">Affichage limité aux 500 premières lignes.</p>}
      </div>
    </>
  );
}

function Chiffre({ titre, valeur, classe = "" }) {
  return (
    <div className={`chiffre ${classe}`}>
      <span className="valeur">{valeur}</span>
      <span className="titre">{titre}</span>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Onglet 2 : résultats du projet                                      */
/* ------------------------------------------------------------------ */
function Resultats() {
  const [data, setData] = useState(null);
  const [zoom, setZoom] = useState(null);

  useEffect(() => {
    fetch("/api/resultats").then((r) => r.json()).then(setData).catch(() => setData({}));
  }, []);
  if (!data) return <p className="info">Chargement…</p>;

  const final = data.modele_final || {};
  const bin = final.test_binaire || {};
  const multi = final.test_multiclasse || {};
  const cv = final.validation_croisee || {};

  const criteres = [
    ["Rappel des attaques", bin.rappel, (x) => x >= 0.95, "≥ 95 %", pct(bin.rappel, 2)],
    ["Précision des attaques", bin.precision, (x) => x >= 0.95, "≥ 95 %", pct(bin.precision, 2)],
    ["Taux de faux positifs", bin.taux_faux_positifs, (x) => x <= 0.01, "≤ 1 %", pct(bin.taux_faux_positifs, 2)],
    ["F1 macro (multiclasse)", multi.f1_macro, (x) => x >= 0.8, "≥ 0,80", num(multi.f1_macro)],
  ];

  return (
    <section>
      <div className="carte">
        <h2>Modèle final LightGBM : critères du sujet</h2>
        <p className="info">Mesurés sur le jeu de test complet (environ 500 000 flux jamais vus à l'entraînement).</p>
        <div className="chiffres">
          {criteres.map(([nom, x, test, seuil, texte]) => (
            <div key={nom} className={`chiffre ${x == null ? "" : test(x) ? "vert" : "rouge"}`}>
              <span className="valeur">{texte}</span>
              <span className="titre">{nom}</span>
              <span className="seuil">Seuil {seuil} {x != null && (test(x) ? "· atteint" : "· non atteint")}</span>
            </div>
          ))}
        </div>
        {cv.multiclasse_f1_macro && (
          <p className="info">
            Validation croisée 5 plis : rappel {pct(cv.binaire_rappel?.moyenne, 2)} ±{" "}
            {pct(cv.binaire_rappel?.ecart_type, 2)}, F1 macro {num(cv.multiclasse_f1_macro.moyenne)} ±{" "}
            {num(cv.multiclasse_f1_macro.ecart_type)}.
          </p>
        )}
      </div>

      {data.comparatif && (
        <div className="carte">
          <h3>Comparaison des 3 modèles (échantillon de 100 000 flux)</h3>
          <div className="defilement">
            <table>
              <thead>
                <tr>
                  <th>Modèle</th><th>Rappel</th><th>Précision</th><th>Faux positifs</th><th>F1 macro</th><th>Seuils</th>
                </tr>
              </thead>
              <tbody>
                {data.comparatif.map((m) => (
                  <tr key={m["modèle"]}>
                    <td>{m["modèle"]}</td>
                    <td>{pct(m.rappel_attaques, 2)}</td>
                    <td>{pct(m["précision_attaques"], 2)}</td>
                    <td>{pct(m.taux_faux_positifs, 2)}</td>
                    <td>{num(m.f1_macro)}</td>
                    <td>
                      <span className={`badge ${String(m.seuils_atteints) === "True" ? "vert" : "rouge"}`}>
                        {String(m.seuils_atteints) === "True" ? "Atteints" : "Non atteints"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="carte">
        <h3>Figures</h3>
        {(data.figures || []).length === 0 && <p className="info">Aucune figure dans reports/figures/.</p>}
        <div className="galerie">
          {(data.figures || []).map((f) => (
            <figure key={f} onClick={() => setZoom(f)}>
              <img src={`/figures/${f}`} alt={LEGENDES[f] || f} />
              <figcaption>{LEGENDES[f] || f}</figcaption>
            </figure>
          ))}
        </div>
      </div>

      {zoom && (
        <div className="zoom" onClick={() => setZoom(null)}>
          <img src={`/figures/${zoom}`} alt={LEGENDES[zoom] || zoom} />
          <p>{LEGENDES[zoom] || zoom} · cliquer pour fermer</p>
        </div>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Onglet 3 : à propos                                                 */
/* ------------------------------------------------------------------ */
function APropos() {
  return (
    <section className="carte apropos">
      <h2>Le projet</h2>
      <p>
        Système de détection d'intrusions par apprentissage automatique, entraîné sur CICIDS2017 (Canadian
        Institute for Cybersecurity) : 2,8 millions de flux réseau capturés sur 5 jours, 14 types d'attaques.
      </p>
      <h3>Démarche</h3>
      <ol>
        <li>Nettoyage : suppression des doublons (11,7 %), des valeurs infinies et des colonnes constantes.</li>
        <li>Comparaison de 3 modèles : régression logistique, Random Forest, LightGBM.</li>
        <li>Déséquilibre (80 % de trafic normal) traité par pondération des classes.</li>
        <li>Validation croisée 5 plis, puis modèle final évalué sur ~500 000 flux.</li>
      </ol>
      <h3>Équipe</h3>
      <ul>
        <li>Soniya Ahamed Selemani : données, exploration, nettoyage</li>
        <li>Nabintou Diaby : modélisation, validation croisée, modèles finaux</li>
        <li>Josué Clément : évaluation, figures, interprétation</li>
      </ul>
      <p>
        Code source : <a href={GITHUB} target="_blank" rel="noreferrer">{GITHUB}</a>
      </p>
    </section>
  );
}
