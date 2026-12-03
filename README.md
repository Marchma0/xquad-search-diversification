# xQuAD : diversifier les résultats de recherche

Reproduction de *Explicit Search Result Diversification through Sub-Queries* (Santos, Peng, Macdonald et Ounis, ECIR 2010 ; [DOI 10.1007/978-3-642-12275-0_11](https://doi.org/10.1007/978-3-642-12275-0_11)).

Une recherche comme « jaguar » peut viser un animal ou une voiture. xQuAD reclasse les résultats pour couvrir plusieurs sens tout en restant pertinent.

**Auteurs :** Nada Nagoudi, Alex Maloigne, Kamel Nehlil

## Résultat principal

Sur 20 Newsgroups et 20 requêtes :

- avec des sous-requêtes **tirées des thèmes connus**, l'idée du papier, xQuAD améliore nettement alpha-nDCG@10 (BM25 : 0,706 → 0,893 ; DPH : 0,663 → 0,879) ;
- avec des sous-requêtes **devinées par K-Means**, il n'y a pas de gain significatif (tableau) ;
- sur u-MAP-IA, xQuAD fait moins bien que la baseline ; sur i-MAP-IA, les résultats varient selon la variante.

Détails et limites : [docs/RAPPORT.md](docs/RAPPORT.md).

| alpha-nDCG@10 | BM25 | DPH |
|---|---|---|
| Baseline | 0,7063 | 0,6625 |
| MMR | 0,7088 | 0,6973 |
| IA-Select | 0,6991 | 0,7089 |
| QFilter | 0,7154 | 0,6798 |
| xQuAD-U | 0,7077 | 0,6909 |

## Installation

Il faut Python 3.12 et Java 11 ou plus (variable `JAVA_HOME`).

```
pip install -r requirements.txt
```

## Utilisation

```
python -m pytest             # tests, sans Java
python src/experiment.py     # expérience complète, environ 7 minutes
```

Le premier lancement télécharge Terrier (environ 100 Mo) et 20 Newsgroups. Le notebook `notebooks/experiences.ipynb` affiche les résultats.

## Formules

À chaque étape, xQuAD choisit le document d qui maximise :

$$r(d,q)\left[\sum_i i_X(q_i,q)\,\frac{r(d,q_i)}{m(q_i)}\right]^{\omega}$$

- r : score de pertinence ; q_i : sous-requête (aspect)
- m(q_i) : ce qui couvre déjà q_i parmi les documents choisis
- i_X : importance de l'aspect, uniforme (U), selon le nombre de résultats (N), ou inspirée de ReDDE (R) et CRCS (C)

## Structure

| Chemin | Contenu |
|---|---|
| `src/xquad.py` | xQuAD, MMR, IA-Select, QFilter |
| `src/retrieval.py` | BM25 et DPH avec PyTerrier |
| `src/metrics.py` | alpha-nDCG, MAP-IA |
| `src/experiment.py` | Protocole complet |
| `notebooks/` | Tableaux et graphique |
| `tests/` | Tests automatiques |
| `docs/` | Rapport, résultats |
