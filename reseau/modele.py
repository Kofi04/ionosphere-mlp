"""Construction du réseau, mesure du SSE et ré-initialisation des poids.

Architecture : 34 entrées -> couche cachée sigmoïde -> 1 neurone de sortie
sigmoïde, entraînée par rétro-propagation (SGD).

Keras est importé dans le corps des fonctions plutôt qu'en tête de module :
l'import coûte plusieurs secondes, et les scripts qui ne font que retracer des
figures depuis les CSV n'en ont pas besoin.
"""

import numpy as np


def erreur_quadratique(y_vrai, y_predit):
    """SSE : somme sur tous les exemples de (cible - sortie)^2."""
    from keras import ops

    return ops.sum(ops.square(y_vrai - y_predit))


def sse_numpy(y_vrai, y_predit):
    """Même SSE, calculé côté NumPy pour évaluer sans repasser par Keras."""
    return float(np.sum(np.square(y_vrai - y_predit)))


def construire_modele(n_neurones, taux_apprentissage, n_entrees=34):
    """Compile le réseau feed-forward à 3 couches.

    La fonction de coût est `mse` (= SSE / P) : elle a le même minimum que le
    SSE mais un gradient qui ne dépend pas de la taille du lot, donc plus
    stable numériquement. Le SSE reste suivi comme métrique.

    Args:
        n_neurones: taille de la couche cachée.
        taux_apprentissage: pas de descente de gradient (eta) passé à SGD.
        n_entrees: nombre d'attributs en entrée.
    """
    import keras

    modele = keras.Sequential(
        [
            keras.layers.Input(shape=(n_entrees,)),
            keras.layers.Dense(n_neurones, activation="sigmoid"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    modele.compile(
        optimizer=keras.optimizers.SGD(learning_rate=taux_apprentissage),
        loss="mse",
        metrics=[erreur_quadratique],
    )
    return modele


def reinitialiser_poids(modele, rng=None):
    """Retire des poids Glorot-uniform neufs et remet les biais à zéro.

    Réécrire les poids d'un modèle déjà compilé évite de payer la
    reconstruction Keras entre deux répétitions, ce qui représente l'essentiel
    du temps de calcul sur un balayage de plusieurs centaines d'entraînements.

    Le tirage est fait manuellement avec NumPy car en Keras 3, rappeler
    l'initialiseur stocké dans une couche redonne exactement les mêmes valeurs :
    sa graine est figée à la construction, et toutes les répétitions seraient
    alors identiques.

    Args:
        modele: modèle Keras déjà construit.
        rng: générateur NumPy ; un générateur non semé est créé par défaut.
    """
    if rng is None:
        rng = np.random.default_rng()
    for couche in modele.layers:
        poids = couche.get_weights()
        if len(poids) == 2:  # couche Dense : noyau + biais
            noyau, biais = poids
            fan_in, fan_out = noyau.shape
            limite = np.sqrt(6.0 / (fan_in + fan_out))
            nouveau_noyau = rng.uniform(-limite, limite, noyau.shape).astype(noyau.dtype)
            couche.set_weights([nouveau_noyau, np.zeros_like(biais)])
