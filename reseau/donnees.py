"""Chargement et découpage du dataset ionosphere (UCI Machine Learning Repository).

351 mesures radar, 34 attributs numériques déjà normalisés dans [-1, 1], et une
étiquette binaire : 'g' (good, une structure a été détectée dans l'ionosphère)
ou 'b' (bad, le signal traverse sans rien détecter).
"""

import numpy as np

from reseau.chemins import FICHIER_DONNEES

GRAINE_DECOUPAGE = 42  # fige le découpage apprentissage/validation
PART_VALIDATION = 0.2


def charger_donnees(chemin=FICHIER_DONNEES):
    """Charge le dataset et code les étiquettes en 0.0 / 1.0.

    Args:
        chemin: fichier CSV au format UCI (34 attributs puis 'g' ou 'b').

    Returns:
        X: tableau float32 de forme (351, 34).
        y: tableau float32 de forme (351, 1), 1.0 pour 'g' et 0.0 pour 'b'.
    """
    brut = np.genfromtxt(chemin, delimiter=",", dtype=str)
    X = brut[:, :-1].astype(np.float32)
    y = (brut[:, -1] == "g").astype(np.float32).reshape(-1, 1)
    return X, y


def decouper_apprentissage_validation(X, y):
    """Découpe stratifié 80 % apprentissage / 20 % validation.

    Le découpage est stratifié (les proportions g/b sont conservées des deux
    côtés) et figé par une graine, pour que toutes les expériences comparent
    leurs résultats sur exactement les mêmes exemples.

    Returns:
        (X_app, X_val, y_app, y_val)
    """
    from sklearn.model_selection import train_test_split

    return train_test_split(
        X,
        y,
        test_size=PART_VALIDATION,
        stratify=y,
        random_state=GRAINE_DECOUPAGE,
    )
