"""Tests de l'API de prédiction (FastAPI TestClient).

Nécessite les artefacts dans app/modele/. Ils sont versionnés dans le dépôt ;
ils peuvent être régénérés avec :
    python -m experiences.entrainer_modele_final
"""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main as application

client = TestClient(application.app)


@pytest.fixture(scope="module")
def un_exemple():
    with open(application.CHEMIN_EXEMPLES, encoding="utf-8") as f:
        return json.load(f)[0]


def test_modele_charge():
    # Si les artefacts manquent, les autres tests n'ont plus de sens.
    assert application.modele is not None, application._erreur_chargement


def test_infos():
    reponse = client.get("/infos")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["n_attributs"] == 34
    assert corps["n_neurones_caches"] == 21
    assert "accuracy_validation" in corps
    assert "evaluation_validation" in corps


def test_prediction_valide(un_exemple):
    reponse = client.post("/predictions", json={"attributs": un_exemple["attributs"]})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["classe"] in {"g", "b"}
    assert 0.0 <= corps["probabilite_good"] <= 1.0
    # La confiance porte sur la classe prédite, elle est donc toujours >= 0.5.
    assert 0.5 <= corps["confiance"] <= 1.0


def test_mauvais_nombre_attributs():
    reponse = client.post("/predictions", json={"attributs": [0.1, 0.2, 0.3]})
    assert reponse.status_code == 400
    corps = reponse.json()
    assert corps["error"] is True
    assert "attribut" in corps["message"].lower()


def test_valeur_non_finie(un_exemple):
    # NaN et inf n'existent pas en JSON standard : le littéral 1e400 est du
    # JSON valide qui devient inf côté serveur, ce qui exerce le garde-fou.
    attributs = list(un_exemple["attributs"])
    corps_brut = '{"attributs": [1e400, ' + ", ".join(repr(v) for v in attributs[1:]) + "]}"
    reponse = client.post(
        "/predictions", content=corps_brut, headers={"content-type": "application/json"}
    )
    assert reponse.status_code == 400
    assert reponse.json()["error"] is True


def test_attribut_non_numerique(un_exemple):
    attributs = list(un_exemple["attributs"])
    attributs[0] = "abc"
    reponse = client.post("/predictions", json={"attributs": attributs})
    assert reponse.status_code == 422  # validation pydantic


def test_coherence_avec_le_modele(un_exemple):
    """La probabilité renvoyée par l'API égale l'appel direct au modèle."""
    reponse = client.post("/predictions", json={"attributs": un_exemple["attributs"]})
    proba_api = reponse.json()["probabilite_good"]

    x = np.asarray(un_exemple["attributs"], dtype=np.float32).reshape(1, -1)
    proba_directe = float(application.modele.predict(x, verbose=0)[0, 0])
    assert proba_api == pytest.approx(proba_directe, abs=1e-4)


def test_exemple_aleatoire():
    reponse = client.get("/exemples/aleatoire")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert len(corps["attributs"]) == 34
    assert corps["vraie_classe"] in {"g", "b"}


def test_page_accueil():
    reponse = client.get("/")
    assert reponse.status_code == 200
    assert "ionosphere" in reponse.text.lower()
