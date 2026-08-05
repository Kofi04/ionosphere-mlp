"""API de prédiction ionosphere (FastAPI).

L'utilisateur saisit les 34 attributs d'une mesure radar, le réseau entraîné
par experiences/entrainer_modele_final.py prédit la classe 'g' ou 'b'.

Lancement :
    python -m app.main                              # http://127.0.0.1:8000
    python -m uvicorn app.main:app --reload
"""

import json
import os
from pathlib import Path

# Keras 3 sur backend PyTorch, comme pour l'entraînement. Le choix doit être
# fait avant le premier import de keras.
os.environ.setdefault("KERAS_BACKEND", "torch")
# Bride le parallélisme BLAS : le modèle est minuscule, et les threads
# supplémentaires coûtent plus qu'ils ne rapportent sur une prédiction unitaire.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import keras
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

DOSSIER = Path(__file__).resolve().parent
DOSSIER_MODELE = DOSSIER / "modele"
CHEMIN_MODELE = DOSSIER_MODELE / "modele_ionosphere.keras"
CHEMIN_META = DOSSIER_MODELE / "meta_modele.json"
CHEMIN_EXEMPLES = DOSSIER_MODELE / "exemples.json"

COMMANDE_ENTRAINEMENT = "python -m experiences.entrainer_modele_final"

app = FastAPI(title="Prédiction ionosphere", version="1.0")
templates = Jinja2Templates(directory=str(DOSSIER / "templates"))

# Les artefacts sont chargés une seule fois au démarrage. compile=False évite
# de reconstruire l'optimiseur et la métrique personnalisée, inutiles en
# prédiction et qui exigeraient de fournir erreur_quadratique en custom_objects.
_erreur_chargement = None
try:
    modele = keras.saving.load_model(CHEMIN_MODELE, compile=False)
    with open(CHEMIN_META, encoding="utf-8") as f:
        meta = json.load(f)
    with open(CHEMIN_EXEMPLES, encoding="utf-8") as f:
        exemples = json.load(f)
except (OSError, ValueError) as exc:  # artefacts manquants -> message explicite
    modele, meta, exemples = None, {}, []
    _erreur_chargement = str(exc)

_rng = np.random.default_rng()


class DemandePrediction(BaseModel):
    """Corps attendu par POST /predictions : les 34 attributs radar."""

    attributs: list[float]


def _erreur(message, code=400):
    """Réponse d'erreur JSON structurée, au format { error, message }."""
    return JSONResponse(status_code=code, content={"error": True, "message": message})


@app.get("/", response_class=HTMLResponse)
def page_accueil(request: Request):
    """Sert la page du formulaire."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/infos")
def infos():
    """Métadonnées du modèle : hyperparamètres et performances attendues."""
    if modele is None:
        return _erreur(
            f"Modèle non chargé. Lancez d'abord l'entraînement : "
            f"{COMMANDE_ENTRAINEMENT} ({_erreur_chargement})",
            code=503,
        )
    return meta


@app.get("/exemples/aleatoire")
def exemple_aleatoire():
    """Un exemple tiré au hasard du dataset, pour préremplir le formulaire."""
    if not exemples:
        return _erreur("Aucun exemple disponible (artefacts manquants).", code=503)
    return exemples[int(_rng.integers(len(exemples)))]


@app.post("/predictions")
def predire(demande: DemandePrediction):
    """Prédit la classe à partir des 34 attributs."""
    if modele is None:
        return _erreur(
            f"Modèle non chargé. Lancez d'abord l'entraînement : "
            f"{COMMANDE_ENTRAINEMENT}.",
            code=503,
        )

    n_attendu = meta.get("n_attributs", 34)
    valeurs = demande.attributs
    if len(valeurs) != n_attendu:
        return _erreur(
            f"{n_attendu} attributs attendus, {len(valeurs)} reçus.", code=400
        )
    if any(not np.isfinite(v) for v in valeurs):
        return _erreur("Tous les attributs doivent être des nombres finis.", code=400)

    x = np.asarray(valeurs, dtype=np.float32).reshape(1, -1)
    proba_good = float(modele.predict(x, verbose=0)[0, 0])  # sortie sigmoïde = P(g)

    seuil = meta.get("seuil_decision", 0.5)
    classe = "g" if proba_good >= seuil else "b"
    # Confiance = probabilité de la classe effectivement prédite.
    confiance = proba_good if classe == "g" else 1.0 - proba_good
    return {
        "classe": classe,
        "libelle": meta.get("libelles_classes", {}).get(classe, classe),
        "probabilite_good": round(proba_good, 4),
        "confiance": round(confiance, 4),
        "seuil": seuil,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
