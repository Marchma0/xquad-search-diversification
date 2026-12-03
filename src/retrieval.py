"""Recherche BM25 / DPH avec PyTerrier, sur un seul index partagé."""

import re
from pathlib import Path

import numpy as np
import pandas as pd


class Searcher:
    def __init__(self, documents, index_path="pt_index"):
        import pyterrier as pt

        self.n_docs = len(documents)
        path = Path(index_path).resolve()
        if not (path / "data.properties").exists():
            pt.IterDictIndexer(str(path)).index(
                {"docno": str(i), "text": text} for i, text in enumerate(documents)
            )
        index = pt.IndexFactory.of(str(path))
        if index.getCollectionStatistics().getNumberOfDocuments() != self.n_docs:
            raise ValueError(f"l'index {path} ne correspond pas aux documents")
        self._models = {
            name: pt.terrier.Retriever(index, wmodel=name, num_results=self.n_docs)
            for name in ("BM25", "DPH")
        }

    def scores(self, query, model="BM25"):
        """Score de tous les documents ; négatifs ramenés à 0 (xQuAD l'exige)."""
        out = np.zeros(self.n_docs)
        clean = " ".join(re.findall(r"[^\W_]+", query))
        if clean:
            res = self._models[model].transform(
                pd.DataFrame([{"qid": "1", "query": clean}])
            )
            out[res["docno"].astype(int).to_numpy()] = res["score"].to_numpy()
        return np.maximum(out, 0)


def top_docs(scores, n):
    """Identifiants des n meilleurs documents de score strictement positif."""
    order = np.argsort(-scores, kind="stable")[:n]
    return [int(i) for i in order if scores[i] > 0]


def aspect_scores(searcher, query, aspects, doc_ids, model):
    """Prépare les scores attendus par xquad()."""
    full = np.column_stack([searcher.scores(a, model) for a in aspects])
    return {
        "q": searcher.scores(query, model)[doc_ids],
        "aspects": full[doc_ids],
        "n_results": (full > 0).sum(axis=0),
    }
