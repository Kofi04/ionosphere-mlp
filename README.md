# ionosphere-mlp

Réseau de neurones feed-forward entraîné par rétro-propagation pour classer des
signaux radar ionosphériques, avec la recherche méthodique de ses trois
hyperparamètres et une application web de démonstration.

**94,4 % de bonnes classifications** sur des données jamais vues, contre 64,8 %
pour un classifieur naïf — soit 84 % de l'erreur de référence éliminée.

![Évaluation du modèle final](resultats/figures/evaluation_modele_final.png)

---

## Le problème

Le [dataset ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) (UCI)
rassemble 351 mesures d'un radar à haute fréquence pointé vers l'ionosphère.
Chaque mesure est décrite par 34 attributs numériques et porte une étiquette :

- **`g` (good)** — le signal a rencontré une structure dans l'ionosphère et en
  est revenu : la mesure est exploitable ;
- **`b` (bad)** — le signal a traversé sans rien détecter.

Les classes sont déséquilibrées : **225 `g` pour 126 `b`**, soit 64,1 % / 35,9 %.
Ce déséquilibre est déterminant pour l'interprétation des résultats, et il est
traité explicitement plus bas.

## L'approche

Un réseau à trois couches, entraîné par rétro-propagation en batch complet :

```
34 entrées  ──►  n neurones cachés (sigmoïde)  ──►  1 neurone de sortie (sigmoïde)
```

La sortie sigmoïde s'interprète comme la probabilité de la classe `g` ; le seuil
de décision est fixé à 0,5. L'implémentation utilise **Keras 3 sur backend
PyTorch** : Keras fournit l'API, PyTorch exécute les calculs et les gradients.

Trois hyperparamètres sont recherchés, chacun par une expérience dédiée :
la **taille de la couche cachée**, le **taux d'apprentissage** et le **nombre
d'itérations**.

### Protocole

- Découpage **stratifié 80/20** (280 exemples d'apprentissage, 71 de validation),
  figé par une graine pour que toutes les expériences comparent leurs résultats
  sur exactement les mêmes exemples.
- Chaque configuration est entraînée **10 fois** depuis des poids initiaux
  différents, et comparée sur la **moyenne** ± écart-type. Un réseau qui ne
  converge bien qu'avec un tirage chanceux n'est pas un bon réseau.
- Chaque choix repose sur un **critère chiffré**, pas sur une lecture visuelle de
  la courbe : « la courbe a l'air plate » n'est pas reproductible, un seuil l'est.
- La fonction de coût est `mse` (proportionnelle au SSE, même minimum, gradient
  indépendant de la taille du lot) ; le **SSE** est suivi comme métrique.

---

## Résultats

| Hyperparamètre | Valeur retenue | Critère |
|---|---|---|
| Neurones cachés | **21** | premier n dont le SSE moyen entre dans 5 % du meilleur du balayage |
| Taux d'apprentissage η | **0,5** | le plus rapide parmi les taux stables à moins de 5 % du meilleur SSE |
| Itérations | **≈ 1060 époques** | minimum du SSE de validation (early stopping) |

### Taille de la couche cachée

![SSE en fonction du nombre de neurones](resultats/figures/taille_couche_cachee.png)

| n | 1 | 5 | 10 | 15 | **21** | 30 | 50 |
|---|---|---|---|---|---|---|---|
| SSE apprentissage | 46,8 | 34,8 | 31,6 | 29,9 | **29,5** | 28,6 | 28,2 |

La courbe chute franchement jusqu'à ~10 neurones — en dessous, le réseau manque
de capacité pour tracer la frontière de décision — puis forme un plateau. Le
meilleur SSE du balayage (28,12) est atteint à n = 43 ; le seuil de tolérance à
5 % vaut 29,53, franchi pour la première fois à **n = 21**.

Passer de 21 à 43 neurones double le nombre de paramètres et le temps de calcul
pour gagner 4,7 % de SSE. La capacité supplémentaire ne sert plus.

L'écart-type (bande colorée) se resserre quand n grandit : avec peu de neurones,
le hasard de l'initialisation pèse lourdement sur le résultat final.

### Taux d'apprentissage

![SSE final par taux](resultats/figures/taux_apprentissage.png)

| η | 0,01 | 0,05 | 0,2 | **0,5** | 1,0 | 2,0 | 5,0 |
|---|---|---|---|---|---|---|---|
| SSE apprentissage | 61,1 | 51,7 | 29,7 | **21,6** | 15,4 | 8,1 | 3,6 |
| SSE validation | 15,0 | 12,2 | 6,2 | **4,7** | 4,05 | 4,4 | 5,0 |
| Oscillation finale | 0,2 % | 0,7 % | 1,2 % | **0,9 %** | 2,3 % | 2,9 % | 3,0 % |

Sur le seul SSE d'apprentissage, « plus grand = mieux » — jusqu'à η = 5. Deux
autres lectures corrigent cette impression :

1. l'**oscillation** du SSE en fin d'entraînement dépasse le seuil de 2 % dès
   η = 1, signe que le pas de gradient dépasse le fond de la vallée ;
2. le SSE de **validation** dessine un U avec un minimum vers η ≈ 1 : au-delà, le
   réseau fonce dans le sur-apprentissage.

Le critère retient **η = 0,5**, la valeur la plus sûre. η = 1,0 donne le meilleur
SSE de validation mais franchit le seuil de stabilité — les deux réponses sont
défendables, la zone [0,5 ; 1] est la bonne.

![Vitesse de convergence par taux](resultats/figures/taux_apprentissage_convergence.png)

### Nombre d'itérations

![Courbes d'apprentissage](resultats/figures/nombre_iterations.png)

| Époque | 100 | 500 | **1062** | 2000 | 5000 | 10000 |
|---|---|---|---|---|---|---|
| SSE apprentissage | 39,2 | 21,9 | **14,4** | 7,8 | 3,6 | 1,7 |
| SSE validation | 8,5 | 4,7 | **4,19** | 4,3 | 4,6 | 5,4 |

C'est le résultat le plus instructif, et il donne deux réponses différentes selon
la courbe qu'on regarde :

1. **Le SSE d'apprentissage ne se stabilise jamais.** Même après 10 000 époques,
   l'amélioration reste supérieure à 1 % par tranche de 100 époques. Avec
   21 neurones, le réseau a assez de capacité pour continuer à mémoriser les
   280 exemples presque indéfiniment. Le SSE d'apprentissage seul **ne fournit
   pas de point d'arrêt utile**.
2. **Le SSE de validation atteint son minimum vers 1060 époques** puis remonte
   régulièrement (+28 % à 10 000 époques). Chaque époque supplémentaire améliore
   le score d'apprentissage tout en dégradant le réseau sur des données jamais
   vues : c'est la définition du sur-apprentissage, mesurée.

La réponse retenue est **~1060 itérations**. C'est aussi la plus économe : dix
fois moins de calcul que 10 000 époques, pour un réseau objectivement meilleur.

### Modèle final

Avec n = 21, η = 0,5 et 1000 époques, évalué sur les 71 exemples de validation :

| Métrique | Classe `b` | Classe `g` |
|---|---|---|
| Précision | 100 % | 92 % |
| Rappel | 84 % | 100 % |
| F1 | 91 % | 96 % |

**Accuracy : 94,4 %** contre une baseline de 64,8 % (répondre toujours `g`).
C'est cet écart, et non le chiffre brut, qui démontre que le réseau a appris.

La matrice de confusion révèle ce que l'accuracy seule masque : **les 4 erreurs
sont toutes des fausses alertes, aucune structure réelle n'est manquée**
(rappel de 100 % sur `g`). Pour un instrument scientifique, c'est l'asymétrie
souhaitable : mieux vaut filtrer du bruit en aval que perdre définitivement une
observation. En contrepartie, la classe minoritaire `b` est moins bien apprise —
conséquence directe du déséquilibre 64/36, chaque exemple `g` pesant davantage
dans la somme des erreurs.

---

## Structure du dépôt

```
ionosphere-mlp/
├── data/
│   └── ionosphere.data              Données brutes (UCI)
├── reseau/                          Package partagé
│   ├── chemins.py                   Chemins du projet
│   ├── donnees.py                   Chargement et découpage
│   ├── modele.py                    Construction, SSE, ré-initialisation
│   └── evaluation.py                Métriques et figure d'évaluation
├── experiences/
│   ├── taille_couche_cachee.py      Recherche du nombre de neurones
│   ├── taux_apprentissage.py        Recherche du taux d'apprentissage
│   ├── nombre_iterations.py         Recherche du point d'arrêt
│   ├── entrainer_modele_final.py    Modèle déployé + artefacts
│   └── exporter_exemples_test.py    Export des exemples de validation
├── resultats/
│   ├── *.csv                        Mesures brutes de chaque expérience
│   └── figures/                     Figures générées
├── app/                             Application web de démonstration
│   ├── main.py                      API FastAPI
│   ├── templates/index.html         Interface
│   └── modele/                      Modèle entraîné + métadonnées
└── tests/                           Suite pytest
```

## Installation

```bash
git clone https://github.com/<utilisateur>/ionosphere-mlp.git
cd ionosphere-mlp

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

### Rejouer les expériences

```bash
# Taille de la couche cachée — balayage de 1 à 50 neurones
python -m experiences.taille_couche_cachee

# Taux d'apprentissage — grille logarithmique, avec le n retenu
python -m experiences.taux_apprentissage --n-neurones 21

# Nombre d'itérations — 10 000 époques, avec n et eta retenus
python -m experiences.nombre_iterations --n-neurones 21 --taux 0.5
```

Chaque script accepte `--help`, ainsi que `--repetitions` et `--epoques` pour
ajuster le budget de calcul. **`--courbe-seulement` retrace les figures depuis
les CSV versionnés sans relancer le moindre entraînement** — c'est la façon la
plus rapide de reproduire les figures de ce README.

### Entraîner le modèle déployé

```bash
python -m experiences.entrainer_modele_final
```

Produit `app/modele/` : le réseau entraîné, ses métadonnées et des exemples pour
l'interface. `--graphique-seul` redessine la figure d'évaluation depuis les
métadonnées existantes, sans remplacer le modèle déployé.

### Lancer l'application

```bash
python -m app.main          # http://127.0.0.1:8000
```

L'interface permet de saisir les 34 attributs à la main, de coller une ligne du
dataset ou de charger un exemple aléatoire. L'API expose trois routes :

| Route | Méthode | Rôle |
|---|---|---|
| `/predictions` | POST | Classe un vecteur de 34 attributs |
| `/infos` | GET | Hyperparamètres et performances du modèle |
| `/exemples/aleatoire` | GET | Un exemple du dataset avec sa vraie classe |

Le fichier `app/exemples_jamais_vus.txt` contient les 71 exemples de validation
avec leur vraie classe, pour tester l'application sur des données réelles.

### Tests

```bash
python -m pytest tests -v
```

34 tests couvrant le chargement des données, l'architecture du réseau, le calcul
du SSE, les critères de sélection des hyperparamètres, les métriques de
classification et l'API. Un test vérifie que les critères appliqués aux CSV
versionnés redonnent bien les hyperparamètres annoncés dans ce README.

---

## Limites connues

Trois réserves, qui portent sur la précision des chiffres et non sur les
conclusions.

**Les résultats ne sont pas reproductibles au bit près.** Les poids initiaux
sont tirés sans graine fixe, à dessein : c'est ce qui donne un sens à la moyenne
et à l'écart-type sur 10 répétitions. Relancer une expérience produira des
valeurs légèrement différentes. Le découpage des données, lui, est figé.

**Le choix de n = 21 est à la limite du bruit.** L'écart entre n = 19 (29,62) et
le seuil de tolérance (29,53) vaut 0,09, soit trois fois moins que l'incertitude
sur la moyenne. Toute valeur entre ~16 et ~21 est également défendable : ce qui
compte est le raisonnement « l'erreur se stabilise, la capacité supplémentaire
ne sert plus », pas la décimale.

**L'ensemble de validation est petit.** Avec 71 exemples, un seul exemple pèse
1,4 point d'accuracy. Les métriques par classe reposent sur 4 erreurs : leur
message qualitatif est robuste — les erreurs sont des fausses alertes, la classe
minoritaire est moins bien apprise, les deux observations se sont reproduites sur
des entraînements indépendants — mais les décimales ne le sont pas.

## Données

Sigillito, V., Wing, S., Hutton, L. et Baker, K. (1989). *Ionosphere*.
UCI Machine Learning Repository. https://doi.org/10.24432/C5W01B
Distribué sous licence Creative Commons Attribution 4.0.

## Stack

Python · Keras 3 · PyTorch · scikit-learn · NumPy · Matplotlib · FastAPI · pytest
