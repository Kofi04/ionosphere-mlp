"""Réseau feed-forward à 3 couches pour la classification du dataset ionosphere.

Le package regroupe le code partagé entre les expériences et l'application :
chargement des données, construction du modèle, métriques d'évaluation.
"""

import os

# Keras 3 délègue le calcul à un backend (TensorFlow, JAX ou PyTorch). Le choix
# doit être fait avant le premier import de keras, d'où cette ligne en tête du
# package : tout module qui importe `reseau` hérite du bon backend.
os.environ.setdefault("KERAS_BACKEND", "torch")
