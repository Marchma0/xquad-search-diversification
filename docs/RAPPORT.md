# Rapport : reprise du projet xQuAD

## Conclusion

Après correction, **xQuAD ne dépasse pas nettement BM25 ou DPH sur nos données**. Les anciennes conclusions (« nos résultats confirment le papier ») ne sont plus défendables. Cela ne contredit pas le papier : nos données et nos sous-requêtes sont très différentes.

`presentation.pdf` contient encore les **anciens** résultats.

## Erreurs corrigées

| Erreur | Effet |
|---|---|
| Le classement était renvoyé sans ordre (`set`) | Scores faussés |
| Scores négatifs élevés à une puissance | Valeurs invalides (`NaN`) |
| n(q_i) additionnait des scores au lieu de compter des documents | iN, iR* et iC ne suivaient pas le papier |
| iC prenait les premiers documents de la liste, non les mieux classés | Importance fausse |
| IA-Select ne tenait pas compte des aspects déjà couverts | Aucune diversification |
| QFilter calculait 10 // 20 = 0 document par aspect | Toujours vide |
| Les lignes BM25 et DPH du tableau 2 montraient xQuAD-U | Mauvaise référence |
| « BM25 » du tableau 1 était l'ordre du jeu de données | Mauvaise référence |
| Une seule requête, tous les documents pertinents | Évaluation non valable |

\* iR comptait bien des documents, mais seulement parmi les candidats ; le compte porte maintenant sur toute la collection, comme pour iN et iC.

## Protocole

- 20 Newsgroups complet, sans en-têtes, pieds ni citations.
- 20 requêtes fixées avant de voir les résultats.
- Pertinent = contient tous les mots de la requête **et** appartient à un thème regroupant au moins 5 % de ces documents. L'aspect est le thème.
- 1000 candidats au plus, 20 groupes K-Means, 10 termes par groupe, omega = 0,7 (non réglé).
- Les groupes sont faits sur les candidats de chaque baseline ; l'ancien notebook utilisait 500 documents filtrés par mot-clé.
- Les scores négatifs sont ramenés à 0.

## Résultats : alpha-nDCG moyen

| Méthode | BM25 @10 | BM25 @100 | DPH @10 | DPH @100 |
|---|---|---|---|---|
| Baseline | 0,7063 | 0,8039 | 0,6625 | 0,7882 |
| MMR | 0,7088 | 0,8198 | 0,6973 | 0,8077 |
| IA-Select | 0,6991 | 0,8330 | 0,7089 | 0,8352 |
| QFilter | 0,7154 | 0,8296 | 0,6798 | 0,8045 |
| xQuAD-U | 0,7077 | 0,8200 | 0,6909 | 0,8169 |
| xQuAD-N | 0,6928 | 0,8175 | 0,6860 | 0,8155 |
| xQuAD-R | 0,6968 | 0,8006 | 0,6741 | 0,7996 |
| xQuAD-C | 0,7039 | 0,8154 | 0,6806 | 0,8163 |

- Aucune variante de xQuAD ne diffère significativement de sa baseline (Wilcoxon, p > 0,17).
- Seul QFilter@100 passe sous p = 0,05 (BM25 : 0,014 ; DPH : 0,030), sans correction pour les 28 tests effectués.
- Sur u-MAP-IA, les variantes de xQuAD sont sous leur baseline.

Toutes les mesures : `resultats.csv` et `../notebooks/experiences.ipynb`.

## Limites

- La pertinence est une règle automatique, pas un jugement humain. Elle favorise les méthodes qui retrouvent les mots exacts.
- Les sous-requêtes K-Means ne correspondent pas forcément aux thèmes ; le papier utilise surtout des aspects fournis par des experts.
- « bike » n'a qu'un thème retenu : elle ne mesure pas la diversité.
- Notre MAP-IA divise par les documents pertinents *trouvés*, pas par tous : elle reste à revoir.
- Dans xQuAD, la masse initiale vaut 0 (traitée comme 1) ; le papier ne précise pas ce cas.
- Le papier règle omega par validation croisée, pas nous.
