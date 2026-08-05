"""Exporte les 71 exemples de validation dans un fichier texte lisible.

Ce sont exactement les exemples que le modèle d'estimation n'a jamais vus, donc
ceux qui ont servi à mesurer les performances rapportées. Le fichier indique la
vraie classe de chaque ligne, ce qui permet de vérifier les prédictions de
l'application sur des données réelles.

Le modèle déployé, lui, est entraîné sur les 351 exemples et les a donc tous
vus : ces lignes restent utiles pour tester l'interface, pas pour mesurer une
performance.

Utilisation :
    python -m experiences.exporter_exemples_test [--sortie CHEMIN]
"""

import argparse
from pathlib import Path

from reseau.chemins import RACINE
from reseau.donnees import charger_donnees, decouper_apprentissage_validation

SORTIE_DEFAUT = RACINE / "app" / "exemples_jamais_vus.txt"


def exporter(chemin_sortie):
    """Écrit un exemple par bloc, avec sa vraie classe en commentaire."""
    X, y = charger_donnees()
    _, X_val, _, y_val = decouper_apprentissage_validation(X, y)

    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin_sortie, "w", encoding="utf-8") as f:
        f.write("# Exemples de validation : les 20% mis de cote, jamais utilises\n")
        f.write("# pour choisir les hyperparametres. Copier une ligne de 34 nombres\n")
        f.write("# et la coller dans l'application, puis comparer a la vraie classe.\n")
        f.write(f"# Total : {len(X_val)} exemples.\n\n")
        for i in range(len(X_val)):
            vraie_classe = "g" if y_val[i, 0] == 1.0 else "b"
            ligne = ",".join(f"{v:.5g}" for v in X_val[i])
            f.write(f"# --- exemple {i + 1} | vraie classe : {vraie_classe} ---\n")
            f.write(ligne + "\n\n")

    n_g = int(y_val.sum())
    print(f"Ecrit {len(X_val)} exemples dans : {chemin_sortie}")
    print(f"  dont {n_g} de classe 'g' et {len(X_val) - n_g} de classe 'b'")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--sortie", default=str(SORTIE_DEFAUT))
    args = parseur.parse_args()
    exporter(args.sortie)
