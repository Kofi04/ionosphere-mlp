"""Tests des données et du modèle."""

import numpy as np
import pytest

from reseau.donnees import charger_donnees, decouper_apprentissage_validation
from reseau.modele import (
    construire_modele,
    erreur_quadratique,
    reinitialiser_poids,
    sse_numpy,
)


@pytest.fixture(scope="module")
def donnees():
    return charger_donnees()


def test_chargement_donnees(donnees):
    X, y = donnees
    assert X.shape == (351, 34)
    assert y.shape == (351, 1)
    assert X.dtype == np.float32
    # Les attributs du dataset sont déjà normalisés dans [-1, 1].
    assert X.min() >= -1.0 and X.max() <= 1.0
    assert set(np.unique(y)) == {0.0, 1.0}
    assert int(y.sum()) == 225  # 225 'g' pour 126 'b' d'après la doc UCI


def test_decoupage_stratifie(donnees):
    X, y = donnees
    X_app, X_val, y_app, y_val = decouper_apprentissage_validation(X, y)
    assert len(X_app) + len(X_val) == 351
    assert len(X_val) == pytest.approx(0.2 * 351, abs=1)
    proportion_globale = y.mean()
    assert y_app.mean() == pytest.approx(proportion_globale, abs=0.01)
    assert y_val.mean() == pytest.approx(proportion_globale, abs=0.01)
    # Le découpage est figé : deux appels donnent le même résultat.
    X_app2, _, _, _ = decouper_apprentissage_validation(X, y)
    assert np.array_equal(X_app, X_app2)


def test_architecture_modele():
    modele = construire_modele(n_neurones=7, taux_apprentissage=0.3)
    assert len(modele.layers) == 2  # 3 couches = entrée + 2 couches Dense
    couche_cachee, couche_sortie = modele.layers
    assert couche_cachee.units == 7
    assert couche_sortie.units == 1
    assert couche_cachee.activation.__name__ == "sigmoid"
    assert couche_sortie.activation.__name__ == "sigmoid"
    assert float(modele.optimizer.learning_rate) == pytest.approx(0.3)


def test_erreur_quadratique_egale_calcul_manuel():
    y_vrai = np.array([[1.0], [0.0], [1.0]], dtype=np.float32)
    y_predit = np.array([[0.8], [0.3], [0.5]], dtype=np.float32)
    attendu = (1 - 0.8) ** 2 + (0 - 0.3) ** 2 + (1 - 0.5) ** 2
    assert float(erreur_quadratique(y_vrai, y_predit)) == pytest.approx(attendu, rel=1e-5)
    assert sse_numpy(y_vrai, y_predit) == pytest.approx(attendu, rel=1e-5)


def test_reinitialisation_change_les_poids():
    modele = construire_modele(n_neurones=5, taux_apprentissage=0.5)
    reinitialiser_poids(modele)
    noyau_1 = modele.layers[0].get_weights()[0].copy()
    reinitialiser_poids(modele)
    noyau_2, biais_2 = modele.layers[0].get_weights()
    assert not np.array_equal(noyau_1, noyau_2)
    assert np.allclose(biais_2, 0.0)
    # Bornes de l'initialisation Glorot uniform.
    limite = np.sqrt(6.0 / (34 + 5))
    assert np.abs(noyau_2).max() <= limite


def test_reinitialisation_reproductible_avec_graine():
    modele = construire_modele(n_neurones=5, taux_apprentissage=0.5)
    reinitialiser_poids(modele, np.random.default_rng(3))
    noyau_1 = modele.layers[0].get_weights()[0].copy()
    reinitialiser_poids(modele, np.random.default_rng(3))
    noyau_2 = modele.layers[0].get_weights()[0]
    assert np.array_equal(noyau_1, noyau_2)


def test_apprentissage_fait_baisser_le_sse(donnees):
    X, y = donnees
    X_app, _, y_app, _ = decouper_apprentissage_validation(X, y)
    modele = construire_modele(n_neurones=10, taux_apprentissage=0.5)
    sse_avant = sse_numpy(y_app, modele.predict(X_app, verbose=0))
    modele.fit(X_app, y_app, epochs=30, batch_size=len(X_app), verbose=0)
    sse_apres = sse_numpy(y_app, modele.predict(X_app, verbose=0))
    assert sse_apres < sse_avant
