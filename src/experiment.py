"""Protocole complet : python src/experiment.py (écrit docs/resultats.csv)."""

import re
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

import metrics
import xquad as xq
from retrieval import Searcher, aspect_scores, top_docs

ROOT = Path(__file__).resolve().parent.parent

# Requêtes choisies avant de regarder les résultats, car présentes dans plusieurs thèmes.
QUERIES = [
    "space mission", "drive", "key", "power", "card", "driver", "window",
    "bike", "health", "gun", "game", "monitor", "church", "israel", "engine",
    "chip", "law", "rights", "doctor", "insurance",
]
CUTOFFS = (10, 100)
N_CANDIDATES = 1000
N_CLUSTERS = 20
N_TERMS = 10
OMEGA = 0.7
MIN_SHARE = 0.05


def relevance(query, documents, labels):
    """Pertinents : documents contenant tous les mots de la requête, dans un
    thème regroupant au moins MIN_SHARE de ces documents. Renvoie {doc: {thème}}.
    """
    patterns = [re.compile(rf"\b{re.escape(w)}s?\b", re.I) for w in query.split()]
    hits = [i for i, d in enumerate(documents) if all(p.search(d) for p in patterns)]
    share = pd.Series([labels[i] for i in hits]).value_counts(normalize=True)
    kept = set(share[share >= MIN_SHARE].index)
    return {i: {labels[i]} for i in hits if labels[i] in kept}


def sub_queries(texts):
    """K-Means sur les textes ; les meilleurs termes de chaque groupe."""
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    mat = vec.fit_transform(texts)
    k = min(N_CLUSTERS, mat.shape[0])
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(mat)
    terms = vec.get_feature_names_out()
    queries = (
        " ".join(terms[j] for j in c.argsort()[-N_TERMS:][::-1])
        for c in km.cluster_centers_
    )
    return list(dict.fromkeys(queries))


def run():
    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    documents, labels = data.data, data.target
    searcher = Searcher(documents, ROOT / "pt_index")
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf = vec.fit_transform(documents)

    rows = []
    for query in QUERIES:
        rels = relevance(query, documents, labels)
        for model in ("BM25", "DPH"):
            cands = top_docs(searcher.scores(query, model), N_CANDIDATES)
            aspects = sub_queries([documents[i] for i in cands])
            scores = aspect_scores(searcher, query, aspects, cands, model)
            a_vecs, q_vec = vec.transform(aspects), vec.transform([query])
            for k in CUTOFFS:
                rankings = {
                    model: cands[:k],
                    "MMR": xq.mmr(cands, q_vec, tfidf, k),
                    "IA-Select": xq.ia_select(cands, a_vecs, tfidf, k),
                    "QFilter": xq.qfilter(cands, a_vecs, tfidf, k),
                }
                for name in "UNRC":
                    rankings[f"xQuAD-{name}"] = xq.xquad(
                        cands, scores, getattr(xq, f"i{name}"), k, OMEGA
                    )
                for method, ranking in rankings.items():
                    rows.append({
                        "query": query, "model": model, "method": method, "k": k,
                        "n_aspects": len({a for s in rels.values() for a in s}),
                        "n_docs": len(ranking),
                        "alpha-nDCG": metrics.alpha_ndcg(ranking, rels, k=k),
                        "u-MAP-IA": metrics.map_ia_uniform(ranking, rels, k=k),
                        "i-MAP-IA": metrics.map_ia_ideal(ranking, rels, k=k),
                    })
        print(f"{query} : terminé", flush=True)
    return pd.DataFrame(rows)


def summary(df):
    """Moyenne sur les requêtes."""
    return (
        df.groupby(["model", "method", "k"], sort=False)[
            ["alpha-nDCG", "u-MAP-IA", "i-MAP-IA"]
        ].mean().unstack("k").round(4)
    )


if __name__ == "__main__":
    results = run()
    results.to_csv(ROOT / "docs" / "resultats.csv", index=False)
    print(summary(results).to_string())
