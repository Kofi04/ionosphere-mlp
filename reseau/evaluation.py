"""Métriques de classification et figure d'évaluation.

Le SSE guide l'entraînement mais ne dit rien du taux de bonnes classifications :
deux sorties de 0.49 et 0.51 ont des SSE quasi identiques alors qu'elles
tombent de part et d'autre du seuil de décision. Ce module fournit les
métriques qui portent, elles, sur la décision finale.
"""

import numpy as np

SEUIL_DECISION = 0.5  # sortie sigmoïde >= 0.5 -> classe 'g'

# Palette de visualisation. Elle vérifie une séparation ΔE >= 8 en simulation
# de vision daltonienne et un contraste >= 3:1 sur la surface : un seul dégradé
# bleu porte la magnitude (matrice de confusion), deux teintes nettement
# distinctes portent l'identité des classes (métriques par classe).
SURFACE = "#fcfcfb"
ENCRE = "#0b0b0b"
ENCRE_SECONDAIRE = "#52514e"
ENCRE_ATTENUEE = "#898781"
SERIE_G = "#2a78d6"  # bleu — classe 'g'
SERIE_B = "#eb6834"  # orange — classe 'b'
RAMPE_BLEUE = ("#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b")


def accuracy(y_vrai, proba, seuil=SEUIL_DECISION):
    """Proportion de bonnes prédictions au seuil donné."""
    predictions = (proba >= seuil).astype(np.float32)
    return float(np.mean(predictions == y_vrai))


def accuracy_baseline(y_vrai):
    """Accuracy d'un classifieur qui répond toujours la classe majoritaire.

    Le dataset compte 225 'g' pour 126 'b' : répondre systématiquement 'g'
    atteint déjà 64 %. C'est cette valeur, et non 50 %, qui sert de référence
    pour juger une accuracy.
    """
    proportion_g = float(np.mean(y_vrai))
    return max(proportion_g, 1.0 - proportion_g)


def matrice_confusion(y_vrai, proba, seuil=SEUIL_DECISION):
    """Matrice de confusion binaire, retournée sous la forme (vn, fp, fn, vp).

    Positif = classe 'g', négatif = classe 'b'. Un faux négatif est une
    structure ionosphérique manquée, un faux positif une fausse alerte : deux
    erreurs de conséquences différentes, que l'accuracy globale confond.
    """
    predit = (np.asarray(proba) >= seuil).reshape(-1)
    vrai = np.asarray(y_vrai).reshape(-1) == 1.0
    return (
        int(np.sum(~vrai & ~predit)),  # vn
        int(np.sum(~vrai & predit)),   # fp
        int(np.sum(vrai & ~predit)),   # fn
        int(np.sum(vrai & predit)),    # vp
    )


def _ratio(numerateur, denominateur):
    """Division protégée : 0.0 si le dénominateur est nul."""
    return numerateur / denominateur if denominateur else 0.0


def metriques_par_classe(vn, fp, fn, vp):
    """Précision, rappel et F1 de chaque classe à partir de la matrice."""
    metriques = {}
    for classe, (corrects, predits, reels) in {
        "b": (vn, vn + fn, vn + fp),
        "g": (vp, vp + fp, vp + fn),
    }.items():
        precision = _ratio(corrects, predits)
        rappel = _ratio(corrects, reels)
        metriques[classe] = {
            "precision": precision,
            "rappel": rappel,
            "f1": _ratio(2 * precision * rappel, precision + rappel),
        }
    return metriques


def evaluer(titre, y_vrai, proba, seuil=SEUIL_DECISION):
    """Affiche l'évaluation complète et la retourne sous forme de dict.

    Le dict est directement sérialisable en JSON pour accompagner le modèle
    exporté. Les messages restent en ASCII : la console Windows par défaut
    (cp1252) échoue sur les caractères hors de ce jeu quand la sortie est
    redirigée.
    """
    vn, fp, fn, vp = matrice_confusion(y_vrai, proba, seuil)
    acc = accuracy(y_vrai, proba, seuil)
    base = accuracy_baseline(y_vrai)
    n_b, n_g = vn + fp, fn + vp
    metriques = metriques_par_classe(vn, fp, fn, vp)

    print(f"\n--- {titre} ({n_b + n_g} exemples) ---")
    print(f"Accuracy : {acc:.1%}   (baseline 'toujours la classe majoritaire' : {base:.1%})")
    print(f"Matrice de confusion (seuil {seuil:.2f}) :")
    print("                   Predit b   Predit g")
    print(f"    Vrai b ({n_b:3d})      {vn:5d}      {fp:5d}")
    print(f"    Vrai g ({n_g:3d})      {fn:5d}      {vp:5d}")
    for classe in ("b", "g"):
        m = metriques[classe]
        print(f"    Classe {classe} : precision {m['precision']:6.1%}"
              f"   rappel {m['rappel']:6.1%}   f1 {m['f1']:6.1%}")

    return {
        "accuracy": round(acc, 4),
        "accuracy_baseline": round(base, 4),
        "matrice_confusion": {"vn": vn, "fp": fp, "fn": fn, "vp": vp},
        "metriques_par_classe": {
            classe: {nom: round(valeur, 4) for nom, valeur in m.items()}
            for classe, m in metriques.items()
        },
    }


def tracer_evaluation(evaluation, chemin, seuil=SEUIL_DECISION):
    """Dessine la matrice de confusion et les métriques de classification.

    La matrice est colorée par la proportion de chaque ligne et non par
    l'effectif brut : les deux classes n'ont pas la même taille, et un dégradé
    sur les comptes rendrait la classe majoritaire visuellement mieux classée
    qu'elle ne l'est. Les effectifs restent écrits dans chaque case.

    Args:
        evaluation: dict retourné par `evaluer`.
        chemin: fichier PNG de sortie.
        seuil: seuil de décision, affiché dans le titre.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    mc = evaluation["matrice_confusion"]
    comptes = np.array([[mc["vn"], mc["fp"]], [mc["fn"], mc["vp"]]], dtype=float)
    effectifs = comptes.sum(axis=1)
    proportions = comptes / np.maximum(effectifs[:, None], 1.0)

    fig = plt.figure(figsize=(13, 6.4), facecolor=SURFACE)
    grille = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.1], height_ratios=[1.0, 1.3],
                              left=0.10, right=0.95, top=0.82, bottom=0.16,
                              hspace=0.70, wspace=0.30)
    axe_matrice = fig.add_subplot(grille[:, 0])
    axe_accuracy = fig.add_subplot(grille[0, 1])
    axe_classes = fig.add_subplot(grille[1, 1])
    for axe in (axe_matrice, axe_accuracy, axe_classes):
        axe.set_facecolor(SURFACE)
        for bord in axe.spines.values():
            bord.set_visible(False)

    # Matrice de confusion.
    rampe = LinearSegmentedColormap.from_list("bleu_sequentiel", RAMPE_BLEUE)
    axe_matrice.imshow(proportions, cmap=rampe, vmin=0.0, vmax=1.0)
    for ligne in range(2):
        for colonne in range(2):
            part = proportions[ligne, colonne]
            axe_matrice.text(
                colonne, ligne, f"{int(comptes[ligne, colonne])}\n{part:.0%}",
                ha="center", va="center", fontsize=15,
                color=SURFACE if part > 0.5 else ENCRE,
                fontweight="bold" if ligne == colonne else "normal",
            )
    axe_matrice.set_xticks([0, 1])
    axe_matrice.set_xticklabels(["Prédit « b »", "Prédit « g »"])
    axe_matrice.set_yticks([0, 1])
    axe_matrice.set_yticklabels([f"Vrai « b »\n({int(effectifs[0])} ex.)",
                                 f"Vrai « g »\n({int(effectifs[1])} ex.)"])
    # Les cases sont séparées par un écart de fond plutôt que par une bordure.
    axe_matrice.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    axe_matrice.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    axe_matrice.grid(which="minor", color=SURFACE, linewidth=2)
    axe_matrice.tick_params(which="both", length=0, labelsize=10,
                            colors=ENCRE_SECONDAIRE)
    axe_matrice.set_title(f"Matrice de confusion (seuil {seuil:.2f})\n"
                          "couleur = part de la ligne",
                          fontsize=12, color=ENCRE, pad=14)
    axe_matrice.set_xlabel(
        "hors diagonale : en haut à droite les fausses alertes,\n"
        "en bas à gauche les structures manquées",
        fontsize=9, color=ENCRE_ATTENUEE, labelpad=12)

    # Accuracy comparée à la baseline.
    acc = evaluation["accuracy"]
    base = evaluation["accuracy_baseline"]
    barres = axe_accuracy.barh([1, 0], [acc, base], height=0.5,
                               color=[SERIE_G, ENCRE_ATTENUEE])
    for barre, valeur in zip(barres, (acc, base)):
        axe_accuracy.text(valeur + 0.025, barre.get_y() + barre.get_height() / 2,
                          f"{valeur:.1%}", va="center", fontsize=11.5, color=ENCRE)
    axe_accuracy.set_yticks([1, 0])
    axe_accuracy.set_yticklabels(["Réseau", "Baseline\n(classe majoritaire)"])
    axe_accuracy.set_xlim(0, 1.18)
    axe_accuracy.set_xticks([])
    axe_accuracy.tick_params(length=0, labelsize=9.5, colors=ENCRE_SECONDAIRE)
    reduction = (acc - base) / (1 - base) if base < 1 else 0.0
    axe_accuracy.set_title(f"Accuracy — {reduction:.0%} de l'erreur de la baseline éliminée",
                           fontsize=12, color=ENCRE, pad=12)

    # Précision / rappel / F1 par classe.
    metriques = evaluation["metriques_par_classe"]
    noms = ("precision", "rappel", "f1")
    positions = np.arange(len(noms))
    for classe, couleur, sens in (("g", SERIE_G, 1), ("b", SERIE_B, -1)):
        valeurs = [metriques[classe][nom] for nom in noms]
        barres = axe_classes.barh(positions + sens * 0.19, valeurs, height=0.34,
                                  color=couleur, label=f"Classe « {classe} »")
        for barre, valeur in zip(barres, valeurs):
            axe_classes.text(valeur + 0.02, barre.get_y() + barre.get_height() / 2,
                             f"{valeur:.0%}", va="center", fontsize=9.5,
                             color=ENCRE_SECONDAIRE)
    axe_classes.set_yticks(positions)
    axe_classes.set_yticklabels(["Précision", "Rappel", "F1"])
    axe_classes.set_xlim(0, 1.15)
    axe_classes.set_xticks([])
    axe_classes.invert_yaxis()
    axe_classes.tick_params(length=0, labelsize=9.5, colors=ENCRE_SECONDAIRE)
    # Placée sous le panneau : à l'intérieur, elle recouvrirait les barres F1.
    axe_classes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2,
                       frameon=False, fontsize=9.5, labelcolor=ENCRE_SECONDAIRE)
    axe_classes.set_title("Métriques par classe — la classe minoritaire « b » est moins bien apprise",
                          fontsize=12, color=ENCRE, pad=12)

    fig.suptitle("Évaluation du modèle final sur les 20 % de validation "
                 "(jamais vus à l'entraînement)",
                 fontsize=13.5, color=ENCRE, y=0.95)
    fig.savefig(chemin, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    print(f"Graphique enregistre : {chemin}")
