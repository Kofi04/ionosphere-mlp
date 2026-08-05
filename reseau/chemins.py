"""Chemins du projet, résolus à partir de l'emplacement du package.

Les scripts peuvent ainsi être lancés depuis n'importe quel répertoire courant.
"""

from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

DOSSIER_DONNEES = RACINE / "data"
DOSSIER_RESULTATS = RACINE / "resultats"
DOSSIER_FIGURES = DOSSIER_RESULTATS / "figures"
DOSSIER_MODELE = RACINE / "app" / "modele"

FICHIER_DONNEES = DOSSIER_DONNEES / "ionosphere.data"


def preparer_dossiers():
    """Crée les dossiers de sortie manquants."""
    for dossier in (DOSSIER_RESULTATS, DOSSIER_FIGURES, DOSSIER_MODELE):
        dossier.mkdir(parents=True, exist_ok=True)
