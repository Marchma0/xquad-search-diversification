# Rapport : reprise du projet xQuAD

## Conclusion

- **Avec les vrais thèmes comme sous-requêtes**, la situation du papier, xQuAD améliore fortement alpha-nDCG : le résultat principal du papier se retrouve.
- **Avec K-Means**, aucun gain significatif. Le papier trouve aussi que les sous-requêtes automatiques marchent moins bien que les vrais sous-thèmes.
- **Sur u-MAP-IA**, xQuAD est sous la baseline, contrairement au papier. Sur i-MAP-IA, c'est variable (xQuAD-R dépasse parfois la baseline).

## Pourquoi les anciens chiffres semblaient confirmer le papier

L'ancien code, rejoué, redonne les mêmes valeurs (alpha-nDCG@10, « space mission ») : BM25 0,4315, xQuAD-U 0,6075, xQuAD-C 0,7826. Mais l'ancienne évaluation comptait tout document comme pertinent :

| Classement | alpha-nDCG@10 |
|---|---|
| BM25 | 0,4315 |
| Ancien xQuAD-U | 0,6075 |
| Ancien xQuAD-C | 0,7826 |
| **Documents tirés au hasard** (moyenne de 200 tirages) | **0,9217** |

Le hasard gagnait : cette mesure ne récompensait que la variété. Les 10 documents de l'ancien xQuAD-C ne contenaient jamais « space » et « mission » ensemble.

## Avec les thèmes connus

Chaque sous-requête contient les 10 mots les plus typiques d'un thème. Comme dans le papier, la méthode reçoit donc une information que l'évaluation utilise aussi. alpha-nDCG@10, 20 requêtes, omega = 0,7, p contre la baseline (Wilcoxon) :

| Sous-requêtes | BM25 | p | DPH | p |
|---|---|---|---|---|
| Aucune (baseline) | 0,7063 | | 0,6625 | |
| K-Means | 0,7077 | 0,75 | 0,6909 | 0,45 |
| Mots des thèmes | 0,8933 | 0,0003 | 0,8786 | 0,0001 |
| Thème exact de chaque document | 0,9284 | 0,0001 | 0,9412 | 0,0001 |

Ce test a été fait à part : il n'est pas encore dans `src/experiment.py`.

Changer omega (0,2 ou 1) ou partir d'une masse de 1 ne change pas la conclusion pour K-Means.

Avec un MAP-IA corrigé (division par tous les documents pertinents, au plus k), u-MAP-IA@10 passe de 0,2197 à 0,1775 avec BM25 et de 0,2246 à 0,1782 avec DPH (mots des thèmes). Varier fait perdre des documents du thème principal.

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
- Dans `resultats.csv`, MAP-IA divise par les documents pertinents *trouvés*, pas par tous : elle reste à revoir.
- Dans xQuAD, la masse initiale vaut 0 (traitée comme 1) ; le papier ne précise pas ce cas.
- Le papier règle omega par validation croisée, pas nous.
