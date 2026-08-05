"""Tests des critères de sélection des hyperparamètres.

Les critères sont testés sur des données synthétiques, sans lancer le moindre
entraînement : ce sont des règles de décision pures.
"""

import numpy as np
import pytest

from experiences.nombre_iterations import epoque_stabilisation
from experiences.taille_couche_cachee import neurones_optimal
from experiences.taux_apprentissage import epoque_convergence, taux_optimal


def _ligne_neurones(n, sse):
    return {"n_neurones": str(n), "sse_app_moyen": str(sse)}


def test_neurones_optimal_prend_le_debut_du_plateau():
    # Le minimum est à n=4 (10.0) ; le seuil à 5 % vaut 10.5, atteint dès n=3.
    lignes = [_ligne_neurones(1, 20.0), _ligne_neurones(2, 12.0),
              _ligne_neurones(3, 10.4), _ligne_neurones(4, 10.0)]
    assert neurones_optimal(lignes) == 3


def test_neurones_optimal_tolerance_stricte_donne_le_minimum():
    lignes = [_ligne_neurones(1, 20.0), _ligne_neurones(2, 12.0),
              _ligne_neurones(3, 10.4), _ligne_neurones(4, 10.0)]
    assert neurones_optimal(lignes, tolerance=0.0) == 4


def test_epoque_convergence_repere_le_passage_sous_le_seuil():
    # Valeur finale 10 -> seuil 11, franchi au 3e point (indice 2).
    courbe = np.array([30.0, 15.0, 10.9, 10.2, 10.0])
    assert epoque_convergence(courbe) == 3


def test_epoque_stabilisation_jamais_atteinte():
    # Décroissance géométrique de 10 % par pas : toujours au-dessus du seuil.
    courbe = 100.0 * np.power(0.9, np.arange(300))
    assert epoque_stabilisation(courbe) == len(courbe)


def test_epoque_stabilisation_sur_courbe_plate():
    # La comparaison porte sur une fenêtre de 100 époques : le critère ne se
    # déclenche qu'une fois la fenêtre ENTIÈRE dans la partie plate, donc 100
    # époques après le début du plateau et non dès son premier point.
    courbe = np.concatenate([np.linspace(100.0, 10.0, 100), np.full(100, 10.0)])
    assert epoque_stabilisation(courbe) == 199


def _ligne_taux(taux, sse, instabilite, convergence):
    return {"taux": str(taux), "sse_app_final_moyen": str(sse),
            "instabilite_finale": str(instabilite),
            "epoque_convergence": str(convergence)}


def test_taux_optimal_ecarte_les_instables():
    lignes = [
        _ligne_taux(0.1, 50.0, 0.001, 400),   # stable mais mauvais SSE
        _ligne_taux(0.5, 20.0, 0.010, 300),   # stable, bon SSE
        _ligne_taux(5.0, 5.0, 0.200, 100),    # meilleur SSE mais instable
    ]
    taux, _ = taux_optimal(lignes)
    assert taux == 0.5


def test_taux_optimal_departage_par_la_vitesse():
    # Deux taux stables à moins de 5 % l'un de l'autre : le plus rapide gagne.
    lignes = [
        _ligne_taux(0.5, 20.5, 0.010, 450),
        _ligne_taux(1.0, 20.0, 0.010, 200),
    ]
    taux, raison = taux_optimal(lignes)
    assert taux == 1.0
    assert "2 taux stables" in raison


def test_taux_optimal_sans_aucun_taux_stable():
    lignes = [
        _ligne_taux(2.0, 10.0, 0.30, 100),
        _ligne_taux(5.0, 8.0, 0.90, 90),
    ]
    taux, raison = taux_optimal(lignes)
    assert taux == 2.0  # le moins instable
    assert "aucun taux stable" in raison


def test_taux_optimal_ignore_les_divergences():
    lignes = [
        _ligne_taux(0.5, 20.0, 0.010, 300),
        _ligne_taux(9.0, float("nan"), float("inf"), 1),
    ]
    taux, _ = taux_optimal(lignes)
    assert taux == 0.5


def test_criteres_reproduisent_les_resultats_publies():
    """Les CSV versionnés donnent bien les hyperparamètres annoncés."""
    from experiences.taille_couche_cachee import lire_resultats
    from experiences.taux_apprentissage import lire_resume

    assert neurones_optimal(lire_resultats()) == 21
    taux, _ = taux_optimal(lire_resume())
    assert taux == pytest.approx(0.5)
