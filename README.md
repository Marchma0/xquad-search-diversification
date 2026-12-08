# xQuAD : diversifier les résultats de recherche

[![Tests](https://github.com/Marchma0/xquad-search-diversification/actions/workflows/tests.yml/badge.svg)](https://github.com/Marchma0/xquad-search-diversification/actions/workflows/tests.yml)

Reproduction de *Explicit Search Result Diversification through Sub-Queries* (Santos, Peng, Macdonald et Ounis, ECIR 2010 ; [DOI 10.1007/978-3-642-12275-0_11](https://doi.org/10.1007/978-3-642-12275-0_11)).

Une recherche comme « jaguar » peut viser un animal ou une voiture. xQuAD reclasse les résultats pour couvrir plusieurs sens tout en restant pertinent.

**Auteurs :** Nada Nagoudi, Alex Maloigne, Kamel Nehlil

## Résultat principal

Sur 20 Newsgroups et 20 requêtes :

- avec les **vrais thèmes** comme sous-requêtes, xQuAD améliore nettement la diversité ;
- avec des thèmes **devinés par K-Means**, pas de gain significatif ;
- sur MAP-IA, xQuAD-U baisse, contrairement au papier.

| alpha-nDCG@10 | BM25 | DPH |
|---|---|---|
| Baseline | 0,7063 | 0,6625 |
| xQuAD-U, K-Means | 0,7077 | 0,6909 |
| IA-Select, vrais thèmes | 0,8680 | 0,8716 |
| xQuAD-U, vrais thèmes | 0,8933 | 0,8786 |

Détails et limites : [docs/RAPPORT.md](docs/RAPPORT.md).

## Installation

Il faut Python 3.12 et Java 11 ou plus (variable `JAVA_HOME`).

```
pip install -r requirements.txt
```

## Utilisation

```
python -m pytest             # tests, sans Java (lancés aussi sur GitHub à chaque push)
python src/experiment.py     # expérience complète, quelques minutes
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
| `results/` | Mesures de toutes les requêtes (`resultats.csv`) |
| `docs/` | Rapport détaillé |
