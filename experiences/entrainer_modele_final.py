"""Entraîne le modèle final et produit les artefacts consommés par l'application.

Deux entraînements sont menés, pour deux usages distincts :
  1. sur les 80 % d'apprentissage, afin d'ESTIMER honnêtement les performances
     sur les 20 % jamais vus — c'est ce chiffre que l'application affiche ;
  2. sur les 351 exemples, afin de DÉPLOYER le meilleur modèle possible.

Artefacts produits dans app/modele/ :
  - modele_ionosphere.keras : le réseau entraîné sur toutes les données ;
  - meta_modele.json        : hyperparamètres, évaluation, libellés de classes ;
  - exemples.json           : quelques exemples pour préremplir le formulaire.

Utilisation :
    python -m experiences.entrainer_modele_final [--n-neurones 21] [--taux 0.5]
                                                 [--epoques 1000]
    python -m experiences.entrainer_modele_final --graphique-seul
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np

from reseau.chemins import DOSSIER_FIGURES, DOSSIER_MODELE, preparer_dossiers
from reseau.donnees import charger_donnees, decouper_apprentissage_validation
from reseau.evaluation import (
    SEUIL_DECISION,
    accuracy,
    evaluer,
    tracer_evaluation,
)
from reseau.modele import construire_modele, reinitialiser_poids

N_NEURONES_DEFAUT = 21
TAUX_DEFAUT = 0.5
EPOQUES_DEFAUT = 1000  # early stopping mesuré par l'expérience nombre_iterations
N_EXEMPLES_EXPORT = 30
GRAINE_EXPORT = 7  # tirage reproductible des exemples exportés

FICHIER_MODELE = DOSSIER_MODELE / "modele_ionosphere.keras"
FICHIER_META = DOSSIER_MODELE / "meta_modele.json"
FICHIER_EXEMPLES = DOSSIER_MODELE / "exemples.json"
FICHIER_FIGURE = DOSSIER_FIGURES / "evaluation_modele_final.png"

LIBELLES_CLASSES = {
    "g": "good — le radar a détecté une structure dans l'ionosphère",
    "b": "bad — pas de structure détectée (signal traversant)",
}


def entrainer(modele, X, y, epoques):
    """Retire des poids neufs puis entraîne en batch complet."""
    reinitialiser_poids(modele)
    modele.fit(X, y, epochs=epoques, batch_size=len(X), verbose=0)


def principal(n_neurones, taux, epoques):
    """Entraîne, évalue, exporte les artefacts et trace la figure."""
    preparer_dossiers()
    X, y = charger_donnees()

    # 1. Estimation des performances sur des données jamais vues.
    X_app, X_val, y_app, y_val = decouper_apprentissage_validation(X, y)
    modele_estimation = construire_modele(n_neurones, taux)
    entrainer(modele_estimation, X_app, y_app, epoques)
    proba_app = modele_estimation.predict(X_app, verbose=0)
    proba_val = modele_estimation.predict(X_val, verbose=0)
    acc_app = accuracy(y_app, proba_app)
    acc_val = accuracy(y_val, proba_val)
    print(f"Precision apprentissage : {acc_app:.1%}")
    print(f"Precision validation (20% jamais vus) : {acc_val:.1%}")

    # Le détail des erreurs n'a de sens que sur les données jamais vues : sur
    # l'apprentissage, la matrice refléterait surtout la capacité à mémoriser.
    evaluation_val = evaluer("Validation - 20% jamais vus", y_val, proba_val)

    # 2. Modèle déployé, entraîné sur l'ensemble des données.
    modele_final = construire_modele(n_neurones, taux)
    entrainer(modele_final, X, y, epoques)
    acc_total = accuracy(y, modele_final.predict(X, verbose=0))
    print(f"\nPrecision sur les 351 exemples (modele deploye) : {acc_total:.1%}")
    print("  (optimiste : ces exemples ont servi a l'entrainement)")
    modele_final.save(FICHIER_MODELE)

    meta = {
        "n_neurones_caches": n_neurones,
        "taux_apprentissage": taux,
        "epoques": epoques,
        "n_attributs": int(X.shape[1]),
        "seuil_decision": SEUIL_DECISION,
        "accuracy_validation": round(acc_val, 4),
        "accuracy_apprentissage": round(acc_app, 4),
        "accuracy_toutes_donnees": round(acc_total, 4),
        "evaluation_validation": evaluation_val,
        "libelles_classes": LIBELLES_CLASSES,
        "date_entrainement": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(FICHIER_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    rng = np.random.default_rng(GRAINE_EXPORT)
    indices = rng.choice(len(X), size=min(N_EXEMPLES_EXPORT, len(X)), replace=False)
    exemples = [
        {
            "attributs": [round(float(v), 5) for v in X[i]],
            "vraie_classe": "g" if y[i, 0] == 1.0 else "b",
        }
        for i in indices
    ]
    with open(FICHIER_EXEMPLES, "w", encoding="utf-8") as f:
        json.dump(exemples, f, ensure_ascii=False, indent=2)

    print(f"\nArtefacts enregistres dans : {DOSSIER_MODELE}")
    tracer_evaluation(evaluation_val, FICHIER_FIGURE)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--n-neurones", type=int, default=N_NEURONES_DEFAUT)
    parseur.add_argument("--taux", type=float, default=TAUX_DEFAUT)
    parseur.add_argument("--epoques", type=int, default=EPOQUES_DEFAUT)
    parseur.add_argument(
        "--graphique-seul", action="store_true",
        help="redessine la figure depuis meta_modele.json, sans reentrainer "
             "(evite de remplacer le modele deploye par un nouveau tirage)")
    args = parseur.parse_args()

    if args.graphique_seul:
        preparer_dossiers()
        with open(FICHIER_META, encoding="utf-8") as f:
            tracer_evaluation(json.load(f)["evaluation_validation"], FICHIER_FIGURE)
    else:
        principal(args.n_neurones, args.taux, args.epoques)
