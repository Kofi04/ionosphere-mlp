"""Tests des métriques de classification et de la figure d'évaluation."""

import numpy as np
import pytest

from reseau.donnees import charger_donnees
from reseau.evaluation import (
    accuracy,
    accuracy_baseline,
    evaluer,
    matrice_confusion,
    metriques_par_classe,
    tracer_evaluation,
)


@pytest.fixture(scope="module")
def donnees():
    return charger_donnees()


def test_matrice_confusion_cas_connu():
    # 2 vrais 'b' (0.0) puis 3 vrais 'g' (1.0), seuil 0.5.
    y_vrai = np.array([[0.0], [0.0], [1.0], [1.0], [1.0]], dtype=np.float32)
    proba = np.array([[0.10], [0.90], [0.80], [0.55], [0.20]], dtype=np.float32)
    #                   vn      fp       vp      vp       fn
    assert matrice_confusion(y_vrai, proba) == (1, 1, 1, 2)


def test_matrice_confusion_coherente_avec_accuracy(donnees):
    _, y = donnees
    rng = np.random.default_rng(0)
    proba = rng.uniform(size=(len(y), 1)).astype(np.float32)
    vn, fp, fn, vp = matrice_confusion(y, proba)
    assert vn + fp + fn + vp == len(y)
    assert (vn + vp) / len(y) == pytest.approx(accuracy(y, proba))


def test_seuil_extreme_predit_une_seule_classe():
    y_vrai = np.array([[0.0], [1.0], [1.0]], dtype=np.float32)
    proba = np.array([[0.30], [0.60], [0.90]], dtype=np.float32)
    # Seuil 0.0 : tout est classé 'g', aucun négatif prédit.
    assert matrice_confusion(y_vrai, proba, seuil=0.0) == (0, 1, 0, 2)
    # Seuil > 1 : tout est classé 'b', aucun positif prédit.
    assert matrice_confusion(y_vrai, proba, seuil=1.1) == (1, 0, 2, 0)


def test_baseline_est_la_classe_majoritaire(donnees):
    _, y = donnees
    assert accuracy_baseline(y) == pytest.approx(225 / 351, rel=1e-6)
    # La baseline suit la classe majoritaire, quelle qu'elle soit.
    y_minoritaire_g = np.array([[0.0], [0.0], [0.0], [1.0]], dtype=np.float32)
    assert accuracy_baseline(y_minoritaire_g) == pytest.approx(0.75)


def test_metriques_par_classe_sans_erreur():
    metriques = metriques_par_classe(vn=10, fp=0, fn=0, vp=20)
    for classe in ("b", "g"):
        assert metriques[classe] == pytest.approx({"precision": 1.0, "rappel": 1.0, "f1": 1.0})


def test_metriques_par_classe_division_par_zero():
    # Classe 'g' jamais prédite : précision indéfinie, ramenée à 0.0 (pas NaN).
    metriques = metriques_par_classe(vn=10, fp=0, fn=5, vp=0)
    assert metriques["g"]["precision"] == 0.0
    assert metriques["g"]["rappel"] == 0.0
    assert metriques["g"]["f1"] == 0.0
    assert metriques["b"]["rappel"] == pytest.approx(1.0)


def test_evaluer_retourne_une_structure_exportable(capsys):
    y_vrai = np.array([[0.0], [0.0], [1.0], [1.0], [1.0]], dtype=np.float32)
    proba = np.array([[0.10], [0.90], [0.80], [0.55], [0.20]], dtype=np.float32)
    evaluation = evaluer("Test", y_vrai, proba)
    assert evaluation["matrice_confusion"] == {"vn": 1, "fp": 1, "fn": 1, "vp": 2}
    assert evaluation["accuracy"] == pytest.approx(0.6)
    assert evaluation["accuracy_baseline"] == pytest.approx(0.6)
    assert set(evaluation["metriques_par_classe"]) == {"b", "g"}
    # La sortie console reste en ASCII (console Windows en cp1252).
    capsys.readouterr().out.encode("ascii")


def test_tracer_evaluation_produit_une_image(tmp_path):
    evaluation = {
        "accuracy": 0.9437,
        "accuracy_baseline": 0.6479,
        "matrice_confusion": {"vn": 21, "fp": 4, "fn": 0, "vp": 46},
        "metriques_par_classe": {
            "b": {"precision": 1.0, "rappel": 0.84, "f1": 0.913},
            "g": {"precision": 0.92, "rappel": 1.0, "f1": 0.9583},
        },
    }
    chemin = tmp_path / "evaluation.png"
    tracer_evaluation(evaluation, chemin=chemin)
    assert chemin.exists() and chemin.stat().st_size > 10_000
