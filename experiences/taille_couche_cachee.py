"""Recherche du nombre optimal de neurones dans la couche cachée.

Pour chaque taille de 1 à 50, le réseau est entraîné plusieurs fois depuis des
poids aléatoires différents, sur un budget fixe de 200 époques. Comparer les
architectures à budget égal isole l'effet de la capacité : le nombre d'époques
nécessaire fait l'objet d'une expérience distincte.

Le nombre retenu est le premier dont le SSE moyen entre dans une tolérance de
5 % autour du meilleur SSE du balayage. Ce critère chiffré repère le début du
plateau, où la capacité supplémentaire n'apporte plus de gain mesurable, et
reste reproductible contrairement à une lecture visuelle de la courbe.

Utilisation :
    python -m experiences.taille_couche_cachee [--repetitions R] [--epoques E]
                                               [--neurones-min A] [--neurones-max B]
    python -m experiences.taille_couche_cachee --courbe-seulement
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from reseau.chemins import DOSSIER_FIGURES, DOSSIER_RESULTATS, preparer_dossiers
from reseau.donnees import charger_donnees, decouper_apprentissage_validation
from reseau.modele import construire_modele, reinitialiser_poids, sse_numpy

REPETITIONS_DEFAUT = 10
EPOQUES_DEFAUT = 200
NEURONES_MIN_DEFAUT = 1
NEURONES_MAX_DEFAUT = 50
# Taux provisoire : il faut bien une valeur pour démarrer, et le classement des
# architectures est peu sensible à ce choix tant que l'entraînement converge.
# Le taux est affiné par l'expérience `taux_apprentissage`.
TAUX_PROVISOIRE = 0.5
TOLERANCE_PLATEAU = 0.05

CSV_RESULTATS = DOSSIER_RESULTATS / "taille_couche_cachee.csv"
FICHIER_FIGURE = DOSSIER_FIGURES / "taille_couche_cachee.png"


def ajouter_ligne(chemin_csv, ligne):
    """Ajoute une ligne au CSV, en écrivant l'en-tête si le fichier est neuf.

    L'écriture se fait ligne par ligne pour qu'un balayage interrompu ne perde
    pas les tailles déjà mesurées : la reprise se fait avec --neurones-min.
    """
    nouveau_fichier = not Path(chemin_csv).exists()
    with open(chemin_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ligne.keys())
        if nouveau_fichier:
            writer.writeheader()
        writer.writerow(ligne)


def lancer_balayage(repetitions, epoques, neurones_min, neurones_max, taux, chemin_csv):
    """Balaie les tailles de couche cachée et enregistre les SSE moyens."""
    X, y = charger_donnees()
    X_app, X_val, y_app, y_val = decouper_apprentissage_validation(X, y)
    taille_batch = len(X_app)  # rétro-propagation batch : 1 mise à jour par époque

    for n_neurones in range(neurones_min, neurones_max + 1):
        # Le modèle est construit une fois par architecture ; entre deux
        # répétitions seuls les poids sont retirés, ce qui évite le coût de
        # compilation Keras sur plusieurs centaines d'entraînements.
        modele = construire_modele(n_neurones, taux)
        sse_app_reps, sse_val_reps = [], []
        depart = time.time()
        for _ in range(repetitions):
            reinitialiser_poids(modele)
            modele.fit(X_app, y_app, epochs=epoques, batch_size=taille_batch, verbose=0)
            sse_app_reps.append(sse_numpy(y_app, modele.predict(X_app, verbose=0)))
            sse_val_reps.append(sse_numpy(y_val, modele.predict(X_val, verbose=0)))
        ligne = {
            "n_neurones": n_neurones,
            "sse_app_moyen": float(np.mean(sse_app_reps)),
            "sse_app_ecart_type": float(np.std(sse_app_reps)),
            "sse_app_min": float(np.min(sse_app_reps)),
            "sse_val_moyen": float(np.mean(sse_val_reps)),
            "sse_val_ecart_type": float(np.std(sse_val_reps)),
            "n_exemples_app": len(X_app),
            "n_exemples_val": len(X_val),
        }
        ajouter_ligne(chemin_csv, ligne)
        print(
            f"n_neurones={n_neurones:3d}  SSE app={ligne['sse_app_moyen']:8.3f} "
            f"(+/-{ligne['sse_app_ecart_type']:6.3f})  "
            f"SSE val={ligne['sse_val_moyen']:7.3f}  "
            f"({time.time() - depart:.1f}s)",
            flush=True,
        )


def lire_resultats(chemin_csv=CSV_RESULTATS):
    """Relit le CSV, trié par nombre de neurones."""
    with open(chemin_csv, newline="") as f:
        return sorted(csv.DictReader(f), key=lambda l: int(l["n_neurones"]))


def neurones_optimal(lignes, tolerance=TOLERANCE_PLATEAU):
    """Premier nombre de neurones dont le SSE moyen atteint le plateau."""
    moyennes = np.array([float(l["sse_app_moyen"]) for l in lignes])
    seuil = moyennes.min() * (1 + tolerance)
    indice = int(np.argmax(moyennes <= seuil))
    return int(lignes[indice]["n_neurones"])


def tracer_courbe(chemin_csv=CSV_RESULTATS, chemin_figure=FICHIER_FIGURE):
    """Trace le SSE en fonction de la taille de la couche cachée."""
    lignes = lire_resultats(chemin_csv)
    n_optimal = neurones_optimal(lignes)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = [int(l["n_neurones"]) for l in lignes]
    app_moyen = np.array([float(l["sse_app_moyen"]) for l in lignes])
    app_ecart = np.array([float(l["sse_app_ecart_type"]) for l in lignes])
    val_moyen = np.array([float(l["sse_val_moyen"]) for l in lignes])
    n_app = np.array([float(l["n_exemples_app"]) for l in lignes])
    n_val = np.array([float(l["n_exemples_val"]) for l in lignes])

    fig, (haut, bas) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    haut.plot(n, app_moyen, "-o", markersize=3, label="SSE moyen (apprentissage)")
    haut.fill_between(n, app_moyen - app_ecart, app_moyen + app_ecart, alpha=0.25,
                      label="±1 écart-type")
    haut.axvline(n_optimal, color="red", linestyle="--",
                 label=f"n optimal ≈ {n_optimal} (début du plateau)")
    haut.set_ylabel("SSE (apprentissage)")
    haut.set_title("SSE en fonction du nombre de neurones cachés (ionosphere)")
    haut.legend()
    haut.grid(True, alpha=0.4)

    # Le panneau du bas rapporte l'erreur PAR EXEMPLE : les deux ensembles
    # n'ont pas la même taille, leurs SSE bruts ne sont pas comparables.
    bas.plot(n, app_moyen / n_app, "-o", markersize=3, color="green",
             label="SSE / exemple (apprentissage)")
    bas.plot(n, val_moyen / n_val, "-s", markersize=3, color="tab:blue",
             label="SSE / exemple (validation)")
    bas.axvline(n_optimal, color="red", linestyle="--")
    bas.set_xlabel("Nombre de neurones cachés")
    bas.set_ylabel("SSE par exemple")
    bas.set_title("Écart apprentissage / validation")
    bas.legend()
    bas.grid(True, alpha=0.4)

    fig.tight_layout()
    fig.savefig(chemin_figure, dpi=120)
    plt.close(fig)
    print(f"n optimal (plateau a {TOLERANCE_PLATEAU:.0%} du meilleur SSE) : {n_optimal}")
    print(f"Enregistre : {chemin_figure}")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--repetitions", type=int, default=REPETITIONS_DEFAUT)
    parseur.add_argument("--epoques", type=int, default=EPOQUES_DEFAUT)
    parseur.add_argument("--neurones-min", type=int, default=NEURONES_MIN_DEFAUT)
    parseur.add_argument("--neurones-max", type=int, default=NEURONES_MAX_DEFAUT)
    parseur.add_argument("--taux", type=float, default=TAUX_PROVISOIRE)
    parseur.add_argument("--csv", default=str(CSV_RESULTATS))
    parseur.add_argument("--courbe-seulement", action="store_true")
    args = parseur.parse_args()

    preparer_dossiers()
    if not args.courbe_seulement:
        lancer_balayage(args.repetitions, args.epoques, args.neurones_min,
                        args.neurones_max, args.taux, args.csv)
    tracer_courbe(args.csv)
