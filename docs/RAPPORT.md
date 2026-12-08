# Rapport : reprise du projet xQuAD

## Conclusion

- **Diversité (alpha-nDCG), vrais thèmes :** xQuAD-U est la meilleure méthode, loin devant la baseline. Cela va dans le sens du papier.
- **Diversité, thèmes devinés par K-Means :** pas de gain significatif pour xQuAD.
- **MAP-IA, vrais thèmes :** xQuAD-U baisse, contrairement au papier.
- **MAP-IA, K-Means :** seul xQuAD-R dépasse souvent la baseline (gain net à 100 avec BM25 : p = 0,011 pour u-MAP-IA et 0,002 pour i-MAP-IA, sans correction pour tests multiples).

## Pourquoi les anciens chiffres semblaient confirmer le papier

L'ancien code, rejoué, redonne les mêmes valeurs (alpha-nDCG@10, « space mission ») : BM25 0,4315, xQuAD-U 0,6075, xQuAD-C 0,7826. Mais l'ancienne évaluation comptait tout document comme pertinent :

| Classement | alpha-nDCG@10 |
|---|---|
| BM25 | 0,4315 |
| Ancien xQuAD-U | 0,6075 |
| Ancien xQuAD-C | 0,7826 |
| **Documents tirés au hasard** (moyenne de 200 tirages) | **0,9217** |

Le hasard gagnait : cette mesure ne récompensait que la variété. Les 10 documents de l'ancien xQuAD-C ne contenaient jamais « space » et « mission » ensemble.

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
| MAP-IA ignorait les documents pertinents non trouvés | Scores trop hauts |

\* iR comptait bien des documents, mais seulement parmi les candidats ; le compte porte maintenant sur toute la collection, comme pour iN et iC.

## Protocole

- 20 Newsgroups complet, sans en-têtes, pieds ni citations.
- 20 requêtes fixées avant de voir les résultats.
- Pertinent = contient tous les mots de la requête **et** appartient à un thème regroupant au moins 5 % de ces documents. L'aspect est le thème.
- 1000 candidats au plus, 20 groupes K-Means, 10 termes par groupe, omega = 0,7 (non réglé).
- Deux sources de sous-requêtes : K-Means, et vrais thèmes.
- Les groupes sont faits sur les candidats de chaque baseline ; l'ancien notebook utilisait 500 documents filtrés par mot-clé.
- Les scores négatifs sont ramenés à 0.

## Résultats : moyenne sur 20 requêtes

« Vrais thèmes » : chaque sous-requête contient les 10 mots les plus typiques d'un thème. Comme dans le papier, la méthode reçoit donc une information que l'évaluation utilise aussi.

### alpha-nDCG (diversité)

| Thèmes | Méthode | BM25 @10 | BM25 @100 | DPH @10 | DPH @100 |
|---|---|---|---|---|---|
| aucun | Baseline | 0,7063 | 0,8039 | 0,6625 | 0,7882 |
| aucun | MMR | 0,7088 | 0,8198 | 0,6973 | 0,8077 |
| K-Means | IA-Select | 0,6991 | 0,8330 | 0,7089 | 0,8352 |
| K-Means | QFilter | 0,7154 | 0,8296 | 0,6798 | 0,8045 |
| K-Means | xQuAD-U | 0,7077 | 0,8200 | 0,6909 | 0,8169 |
| K-Means | xQuAD-N | 0,6928 | 0,8175 | 0,6860 | 0,8155 |
| K-Means | xQuAD-R | 0,6968 | 0,8006 | 0,6741 | 0,7996 |
| K-Means | xQuAD-C | 0,7039 | 0,8154 | 0,6806 | 0,8163 |
| vrais | IA-Select | 0,8680 | 0,9179 | 0,8716 | 0,9208 |
| vrais | QFilter | 0,8010 | 0,8043 | 0,8099 | 0,8029 |
| vrais | xQuAD-U | 0,8933 | 0,9382 | 0,8786 | 0,9345 |
| vrais | xQuAD-N | 0,8630 | 0,9272 | 0,8684 | 0,9211 |
| vrais | xQuAD-R | 0,8274 | 0,8946 | 0,7982 | 0,8743 |
| vrais | xQuAD-C | 0,8232 | 0,9281 | 0,8355 | 0,9218 |

Avec les vrais thèmes, xQuAD-U contre la baseline (Wilcoxon) : p ≤ 0,0003 dans les quatre cas. Avec K-Means, aucune variante de xQuAD ne diffère significativement (p > 0,17).

### u-MAP-IA

| Thèmes | Méthode | BM25 @10 | BM25 @100 | DPH @10 | DPH @100 |
|---|---|---|---|---|---|
| aucun | Baseline | 0,2197 | 0,1933 | 0,2246 | 0,2020 |
| aucun | MMR | 0,1979 | 0,1675 | 0,1952 | 0,1663 |
| K-Means | IA-Select | 0,1934 | 0,1320 | 0,1913 | 0,1328 |
| K-Means | QFilter | 0,2148 | 0,1652 | 0,2171 | 0,1676 |
| K-Means | xQuAD-U | 0,1755 | 0,1857 | 0,2035 | 0,1873 |
| K-Means | xQuAD-N | 0,1754 | 0,1867 | 0,2065 | 0,1910 |
| K-Means | xQuAD-R | 0,2186 | 0,2049 | 0,2358 | 0,2064 |
| K-Means | xQuAD-C | 0,1987 | 0,1876 | 0,2117 | 0,1907 |
| vrais | IA-Select | 0,1499 | 0,1717 | 0,1514 | 0,1712 |
| vrais | QFilter | 0,1552 | 0,1192 | 0,1580 | 0,1198 |
| vrais | xQuAD-U | 0,1775 | 0,1800 | 0,1782 | 0,1807 |
| vrais | xQuAD-N | 0,1797 | 0,1781 | 0,1741 | 0,1801 |
| vrais | xQuAD-R | 0,2013 | 0,1979 | 0,2039 | 0,1989 |
| vrais | xQuAD-C | 0,1955 | 0,1788 | 0,1820 | 0,1808 |

### i-MAP-IA

| Thèmes | Méthode | BM25 @10 | BM25 @100 | DPH @10 | DPH @100 |
|---|---|---|---|---|---|
| aucun | Baseline | 0,3566 | 0,3159 | 0,3682 | 0,3339 |
| aucun | MMR | 0,3149 | 0,2637 | 0,3155 | 0,2633 |
| K-Means | IA-Select | 0,3235 | 0,1823 | 0,3219 | 0,1894 |
| K-Means | QFilter | 0,3517 | 0,2560 | 0,3571 | 0,2638 |
| K-Means | xQuAD-U | 0,2858 | 0,3027 | 0,3412 | 0,3056 |
| K-Means | xQuAD-N | 0,2859 | 0,3062 | 0,3504 | 0,3120 |
| K-Means | xQuAD-R | 0,3713 | 0,3442 | 0,4068 | 0,3430 |
| K-Means | xQuAD-C | 0,3333 | 0,3075 | 0,3592 | 0,3113 |
| vrais | IA-Select | 0,1552 | 0,1468 | 0,1550 | 0,1468 |
| vrais | QFilter | 0,2035 | 0,1683 | 0,2059 | 0,1724 |
| vrais | xQuAD-U | 0,2292 | 0,2316 | 0,2274 | 0,2359 |
| vrais | xQuAD-N | 0,2205 | 0,2211 | 0,2099 | 0,2256 |
| vrais | xQuAD-R | 0,3057 | 0,3017 | 0,3045 | 0,3015 |
| vrais | xQuAD-C | 0,2594 | 0,2250 | 0,2203 | 0,2253 |

MAP-IA divise ici par le nombre de documents pertinents, au plus k. Varier peut faire perdre des documents du thème principal, ce qui fait baisser cette mesure.

QFilter peut renvoyer moins de k documents (avec les vrais thèmes à 100 : 63 en moyenne).

Toutes les mesures : `../results/resultats.csv` et `../notebooks/experiences.ipynb`.

## Limites

- La pertinence est une règle automatique, pas un jugement humain. Elle favorise les méthodes qui retrouvent les mots exacts.
- Les sous-requêtes K-Means ne correspondent pas forcément aux thèmes ; le papier utilise surtout des aspects fournis par des experts.
- « bike » n'a qu'un thème retenu : elle ne mesure pas la diversité.
- Dans xQuAD, la masse initiale vaut 0 (traitée comme 1) ; le papier ne précise pas ce cas.
- Le papier règle omega par validation croisée, pas nous.
