"""Recherche du taux d'apprentissage optimal (eta).

Le balayage suit une grille logarithmique : l'effet du taux se joue en ordres
de grandeur, passer de 0.01 à 0.02 change autant le comportement que passer de
1 à 2. Pour chaque taux, la courbe complète du SSE est conservée afin de
comparer les vitesses de convergence, pas seulement les valeurs finales.

Le taux retenu est déterminé en deux temps :
  1. les taux INSTABLES sont écartés — oscillation relative du SSE sur les
     dernières époques au-dessus de SEUIL_INSTABILITE, ou divergence ;
  2. parmi les taux stables dont le SSE final est à moins de 5 % du meilleur,
     celui qui CONVERGE LE PLUS VITE l'emporte.

Utilisation :
    python -m experiences.taux_apprentissage --n-neurones N [--epoques E]
                                             [--repetitions R] [--taux 0.01 0.1 ...]
    python -m experiences.taux_apprentissage --courbe-seulement --n-neurones N
"""

import argparse
import csv
import time

import numpy as np

from reseau.chemins import DOSSIER_FIGURES, DOSSIER_RESULTATS, preparer_dossiers
from reseau.donnees import charger_donnees, decouper_apprentissage_validation
from reseau.modele import construire_modele, reinitialiser_poids, sse_numpy

N_NEURONES_DEFAUT = 21
EPOQUES_DEFAUT = 500
REPETITIONS_DEFAUT = 10
TAUX_DEFAUT = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
# Fenêtre (en époques) sur laquelle l'oscillation finale est mesurée, et seuil
# d'oscillation relative au-delà duquel un taux est déclaré instable.
FENETRE_STABILITE = 50
SEUIL_INSTABILITE = 0.02
TOLERANCE_SSE = 0.05

CSV_RESUME = DOSSIER_RESULTATS / "taux_apprentissage.csv"
CSV_COURBES = DOSSIER_RESULTATS / "taux_apprentissage_courbes.csv"
FICHIER_FIGURE_SSE = DOSSIER_FIGURES / "taux_apprentissage.png"
FICHIER_FIGURE_CONVERGENCE = DOSSIER_FIGURES / "taux_apprentissage_convergence.png"


def epoque_convergence(courbe):
    """Première époque où le SSE moyen passe sous 1.1 x sa valeur finale."""
    seuil = 1.1 * courbe[-1]
    return int(np.argmax(courbe <= seuil)) + 1


def lancer_balayage(n_neurones, epoques, repetitions, grille_taux):
    """Entraîne le réseau pour chaque taux et enregistre résumé et courbes."""
    X, y = charger_donnees()
    X_app, X_val, y_app, y_val = decouper_apprentissage_validation(X, y)
    taille_batch = len(X_app)

    resume, courbes_moyennes = [], {}
    for taux in grille_taux:
        modele = construire_modele(n_neurones, taux)
        courbes, sse_app_reps, sse_val_reps = [], [], []
        depart = time.time()
        for _ in range(repetitions):
            reinitialiser_poids(modele)
            historique = modele.fit(X_app, y_app, epochs=epoques,
                                    batch_size=taille_batch, verbose=0)
            courbes.append(historique.history["erreur_quadratique"])
            sse_app_reps.append(sse_numpy(y_app, modele.predict(X_app, verbose=0)))
            sse_val_reps.append(sse_numpy(y_val, modele.predict(X_val, verbose=0)))

        courbe_moyenne = np.mean(courbes, axis=0)
        courbes_moyennes[taux] = courbe_moyenne

        fin = courbe_moyenne[-FENETRE_STABILITE:]
        if np.any(~np.isfinite(courbe_moyenne)):
            instabilite = float("inf")  # divergence : NaN ou inf dans la courbe
        else:
            instabilite = float(np.std(fin) / np.mean(fin))
        ligne = {
            "taux": taux,
            "sse_app_final_moyen": float(np.mean(sse_app_reps)),
            "sse_app_ecart_type": float(np.std(sse_app_reps)),
            "sse_val_final_moyen": float(np.mean(sse_val_reps)),
            "instabilite_finale": instabilite,
            "epoque_convergence": epoque_convergence(courbe_moyenne),
            "n_exemples_app": len(X_app),
            "n_exemples_val": len(X_val),
        }
        resume.append(ligne)
        print(
            f"taux={taux:5.2f}  SSE app={ligne['sse_app_final_moyen']:8.3f}  "
            f"SSE val={ligne['sse_val_final_moyen']:7.3f}  "
            f"instabilite={instabilite:.4f}  "
            f"convergence~{ligne['epoque_convergence']:4d} ep.  "
            f"({time.time() - depart:.1f}s)",
            flush=True,
        )

    with open(CSV_RESUME, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=resume[0].keys())
        writer.writeheader()
        writer.writerows(resume)

    # Une colonne par taux, pour retracer les courbes sans relancer le calcul.
    entetes = ["epoque"] + [f"taux_{t}" for t in grille_taux]
    colonnes = [np.arange(1, epoques + 1)] + [courbes_moyennes[t] for t in grille_taux]
    np.savetxt(CSV_COURBES, np.column_stack(colonnes), delimiter=",",
               header=",".join(entetes), comments="", fmt="%.6f")
    print(f"Enregistre : {CSV_RESUME} et {CSV_COURBES}")


def lire_resume(chemin=CSV_RESUME):
    """Relit le CSV de résumé, trié par taux."""
    with open(chemin, newline="") as f:
        return sorted(csv.DictReader(f), key=lambda l: float(l["taux"]))


def taux_optimal(lignes):
    """Applique le critère décrit en tête de module.

    Returns:
        (taux, raison) — la raison résume le décompte des candidats retenus.
    """
    stables = [l for l in lignes
               if float(l["instabilite_finale"]) < SEUIL_INSTABILITE]
    if not stables:  # tout oscille : le moins instable l'emporte
        return float(min(lignes, key=lambda l: float(l["instabilite_finale"]))["taux"]), \
            "aucun taux stable, choix du moins instable"
    meilleur_sse = min(float(l["sse_app_final_moyen"]) for l in stables)
    candidats = [l for l in stables
                 if float(l["sse_app_final_moyen"]) <= meilleur_sse * (1 + TOLERANCE_SSE)]
    gagnant = min(candidats, key=lambda l: int(l["epoque_convergence"]))
    return float(gagnant["taux"]), (
        f"{len(stables)} taux stables, {len(candidats)} a moins de "
        f"{TOLERANCE_SSE:.0%} du meilleur SSE, le plus rapide l'emporte"
    )


def tracer_courbes(n_neurones):
    """Trace le SSE final par taux et les courbes de convergence superposées."""
    lignes = lire_resume()
    optimal, raison = taux_optimal(lignes)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    taux = np.array([float(l["taux"]) for l in lignes])
    app = np.array([float(l["sse_app_final_moyen"]) for l in lignes])
    app_ecart = np.array([float(l["sse_app_ecart_type"]) for l in lignes])
    val = np.array([float(l["sse_val_final_moyen"]) for l in lignes])
    n_app = np.array([float(l["n_exemples_app"]) for l in lignes])
    n_val = np.array([float(l["n_exemples_val"]) for l in lignes])

    # Figure 1 : SSE final en fonction du taux, axe logarithmique.
    fig, (haut, bas) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    haut.errorbar(taux, app, yerr=app_ecart, fmt="-o", capsize=3,
                  label="SSE final moyen (apprentissage) ±1σ")
    haut.axvline(optimal, color="red", linestyle="--",
                 label=f"taux optimal = {optimal}")
    haut.set_xscale("log")
    haut.set_ylabel("SSE (apprentissage)")
    haut.set_title(f"SSE final en fonction du taux d'apprentissage "
                   f"({n_neurones} neurones cachés, ionosphere)")
    haut.legend()
    haut.grid(True, alpha=0.4, which="both")

    bas.plot(taux, app / n_app, "-o", color="green",
             label="SSE / exemple (apprentissage)")
    bas.plot(taux, val / n_val, "-s", color="tab:blue",
             label="SSE / exemple (validation)")
    bas.axvline(optimal, color="red", linestyle="--")
    bas.set_xscale("log")
    bas.set_xlabel("Taux d'apprentissage η (échelle log)")
    bas.set_ylabel("SSE par exemple")
    bas.set_title("Apprentissage vs validation")
    bas.legend()
    bas.grid(True, alpha=0.4, which="both")
    fig.tight_layout()
    fig.savefig(FICHIER_FIGURE_SSE, dpi=120)
    plt.close(fig)

    # Figure 2 : courbes de convergence superposées, une par taux.
    donnees = np.genfromtxt(CSV_COURBES, delimiter=",", names=True)
    epoques_axe = donnees["epoque"]
    fig = plt.figure(figsize=(10, 6))
    couleurs = plt.cm.viridis(np.linspace(0, 1, len(taux)))
    for t, couleur in zip(taux, couleurs):
        nom_colonne = f"taux_{t}".replace(".", "")  # genfromtxt retire les points
        plt.plot(epoques_axe, donnees[nom_colonne], color=couleur,
                 label=f"η = {t}" + (" (optimal)" if t == optimal else ""),
                 linewidth=2.2 if t == optimal else 1.2)
    plt.yscale("log")
    plt.xlabel("Époque (itération)")
    plt.ylabel("SSE moyen (apprentissage, échelle log)")
    plt.title(f"Vitesse de convergence selon le taux d'apprentissage "
              f"({n_neurones} neurones cachés)")
    plt.legend(ncol=3, fontsize=9)
    plt.grid(True, alpha=0.4, which="both")
    plt.tight_layout()
    plt.savefig(FICHIER_FIGURE_CONVERGENCE, dpi=120)
    plt.close(fig)

    print(f"Taux optimal : {optimal} ({raison})")
    print(f"Enregistre : {FICHIER_FIGURE_SSE} et {FICHIER_FIGURE_CONVERGENCE}")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--n-neurones", type=int, default=N_NEURONES_DEFAUT)
    parseur.add_argument("--epoques", type=int, default=EPOQUES_DEFAUT)
    parseur.add_argument("--repetitions", type=int, default=REPETITIONS_DEFAUT)
    parseur.add_argument("--taux", type=float, nargs="+", default=TAUX_DEFAUT)
    parseur.add_argument("--courbe-seulement", action="store_true")
    args = parseur.parse_args()

    preparer_dossiers()
    if not args.courbe_seulement:
        lancer_balayage(args.n_neurones, args.epoques, args.repetitions, args.taux)
    tracer_courbes(args.n_neurones)
