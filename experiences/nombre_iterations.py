"""Recherche du nombre optimal d'itérations (époques).

Avec l'architecture et le taux retenus par les deux expériences précédentes, le
réseau est entraîné très longtemps en enregistrant à chaque époque le SSE
d'apprentissage ET de validation. Deux points d'arrêt sont calculés :

  - STABILISATION : première époque où l'amélioration relative du SSE
    d'apprentissage sur une fenêtre de FENETRE époques passe sous
    TOLERANCE_RELATIVE ;
  - EARLY STOPPING : époque du minimum du SSE de validation, au-delà de
    laquelle le réseau se dégrade sur des données jamais vues.

Utilisation :
    python -m experiences.nombre_iterations --n-neurones N --taux T
                                            [--epoques E] [--repetitions R]
    python -m experiences.nombre_iterations --courbe-seulement --n-neurones N --taux T
"""

import argparse
import time

import numpy as np

from reseau.chemins import DOSSIER_FIGURES, DOSSIER_RESULTATS, preparer_dossiers
from reseau.donnees import charger_donnees, decouper_apprentissage_validation
from reseau.modele import construire_modele, reinitialiser_poids

N_NEURONES_DEFAUT = 21
TAUX_DEFAUT = 0.5
EPOQUES_DEFAUT = 10000
REPETITIONS_DEFAUT = 10
FENETRE = 100
TOLERANCE_RELATIVE = 0.01

CSV_COURBE = DOSSIER_RESULTATS / "nombre_iterations.csv"
FICHIER_FIGURE = DOSSIER_FIGURES / "nombre_iterations.png"


def epoque_stabilisation(courbe):
    """Première époque où l'amélioration relative passe sous la tolérance.

    Returns:
        L'indice de l'époque, ou len(courbe) si le critère n'est jamais atteint.
    """
    for e in range(FENETRE, len(courbe)):
        avant = courbe[e - FENETRE]
        if avant > 0 and (avant - courbe[e]) / avant < TOLERANCE_RELATIVE:
            return e
    return len(courbe)


def lancer_apprentissage(n_neurones, taux, epoques, repetitions):
    """Entraîne sur un long horizon et enregistre les deux courbes moyennes."""
    X, y = charger_donnees()
    X_app, X_val, y_app, y_val = decouper_apprentissage_validation(X, y)
    taille_batch = len(X_app)  # rétro-propagation batch : 1 itération = 1 époque

    courbes_app, courbes_val = [], []
    modele = construire_modele(n_neurones, taux)
    for r in range(repetitions):
        reinitialiser_poids(modele)
        depart = time.time()
        historique = modele.fit(X_app, y_app, epochs=epoques,
                                batch_size=taille_batch,
                                validation_data=(X_val, y_val),
                                validation_batch_size=len(X_val), verbose=0)
        courbes_app.append(historique.history["erreur_quadratique"])
        courbes_val.append(historique.history["val_erreur_quadratique"])
        print(
            f"run {r + 1}/{repetitions} : SSE app final = {courbes_app[-1][-1]:.3f}, "
            f"SSE val final = {courbes_val[-1][-1]:.3f}  ({time.time() - depart:.1f}s)",
            flush=True,
        )

    app_moyen = np.mean(courbes_app, axis=0)
    val_moyen = np.mean(courbes_val, axis=0)
    np.savetxt(
        CSV_COURBE,
        np.column_stack([np.arange(1, epoques + 1), app_moyen, val_moyen]),
        delimiter=",",
        header="epoque,sse_app_moyen,sse_val_moyen",
        comments="",
        fmt="%.6f",
    )
    print(f"Enregistre : {CSV_COURBE}")


def tracer_courbe(n_neurones, taux):
    """Trace les deux courbes d'apprentissage et repère les points d'arrêt."""
    donnees = np.genfromtxt(CSV_COURBE, delimiter=",", names=True)
    epoques_axe = donnees["epoque"]
    app_moyen = donnees["sse_app_moyen"]
    val_moyen = donnees["sse_val_moyen"]

    stabilisation = epoque_stabilisation(app_moyen)
    stabilisation_atteinte = stabilisation < len(app_moyen)
    meilleure_val = int(np.argmin(val_moyen)) + 1

    # Les messages restent en ASCII : la console Windows par défaut échoue sur
    # les caractères hors cp1252 quand la sortie est redirigée.
    if stabilisation_atteinte:
        print(
            f"\nStabilisation du SSE d'apprentissage : "
            f"~{stabilisation} epoques (SSE app ~ {app_moyen[stabilisation - 1]:.3f})"
        )
    else:
        print(
            f"\nPas de stabilisation du SSE d'apprentissage en {len(app_moyen)} epoques "
            f"(amelioration encore > {TOLERANCE_RELATIVE:.0%} par {FENETRE} epoques : "
            f"le reseau continue de memoriser)"
        )
    print(
        f"Minimum du SSE de validation (early stopping) : "
        f"~{meilleure_val} epoques (SSE val ~ {val_moyen[meilleure_val - 1]:.3f})"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 5))
    plt.plot(epoques_axe, app_moyen, label="SSE apprentissage (moyenne)")
    plt.plot(epoques_axe, val_moyen, label="SSE validation (moyenne)")
    if stabilisation_atteinte:
        plt.axvline(stabilisation, color="red", linestyle="--",
                    label=f"stabilisation ≈ {stabilisation} époques")
    else:
        # Entrée de légende sans trait : il n'y a pas de point à pointer.
        plt.plot([], [], " ",
                 label=f"pas de stabilisation ≤ {len(app_moyen)} époques")
    plt.axvline(meilleure_val, color="green", linestyle=":",
                label=f"min. validation ≈ {meilleure_val} époques")
    plt.yscale("log")
    plt.xlabel("Époque (itération)")
    plt.ylabel("SSE (échelle log)")
    plt.title(f"Courbes d'apprentissage : {n_neurones} neurones cachés, "
              f"η = {taux} (ionosphere)")
    plt.legend()
    plt.grid(True, alpha=0.4, which="both")
    plt.tight_layout()
    plt.savefig(FICHIER_FIGURE, dpi=120)
    plt.close(fig)
    print(f"Enregistre : {FICHIER_FIGURE}")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--n-neurones", type=int, default=N_NEURONES_DEFAUT)
    parseur.add_argument("--taux", type=float, default=TAUX_DEFAUT)
    parseur.add_argument("--epoques", type=int, default=EPOQUES_DEFAUT)
    parseur.add_argument("--repetitions", type=int, default=REPETITIONS_DEFAUT)
    parseur.add_argument("--courbe-seulement", action="store_true")
    args = parseur.parse_args()

    preparer_dossiers()
    if not args.courbe_seulement:
        lancer_apprentissage(args.n_neurones, args.taux, args.epoques, args.repetitions)
    tracer_courbe(args.n_neurones, args.taux)
