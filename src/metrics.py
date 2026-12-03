"""Métriques de diversité : alpha-nDCG et MAP-IA."""

import numpy as np


def alpha_ndcg(results, subtopic_rels, alpha=0.5, k=10):
    """
    Compute alpha-nDCG@k for a ranked list of results.
    results: list of doc indices (ranked)
    subtopic_rels: dict mapping doc index to set/list of covered subtopics/aspects
    alpha: redundancy penalty parameter (0.5 for equal weight)
    k: cutoff for evaluation
    Returns: alpha-nDCG@k
    """
    if not subtopic_rels or not results:
        return 0.0
    aspects = set()
    for rels in subtopic_rels.values():
        aspects.update(rels)
    if not aspects:
        return 0.0
    aspects = list(aspects)
    aspect_idx = {a: i for i, a in enumerate(aspects)}
    # Build relevance matrix: docs x aspects
    doc_idx = {d: i for i, d in enumerate(results[:k])}
    rel_matrix = np.zeros((len(results[:k]), len(aspects)), dtype=np.float32)
    for i, d in enumerate(results[:k]):
        for a in subtopic_rels.get(d, []):
            if a in aspect_idx:
                rel_matrix[i, aspect_idx[a]] = 1
    # Compute DCG
    seen = np.zeros(len(aspects), dtype=np.int32)
    dcg = 0.0
    for i in range(rel_matrix.shape[0]):
        gain = np.sum((1 - alpha) ** seen * rel_matrix[i])
        seen += rel_matrix[i].astype(np.int32)
        dcg += gain / np.log2(i + 2)
    # Compute ideal DCG (IDCG)
    ideal_seen = np.zeros(len(aspects), dtype=np.int32)
    idcg = 0.0
    rel_matrix_full = np.zeros((len(subtopic_rels), len(aspects)), dtype=np.float32)
    doc_list = list(subtopic_rels.keys())
    for i, d in enumerate(doc_list):
        for a in subtopic_rels.get(d, []):
            if a in aspect_idx:
                rel_matrix_full[i, aspect_idx[a]] = 1
    selected = set()
    for i in range(min(k, len(doc_list))):
        # For each doc not yet selected, compute gain
        gains = np.sum((1 - alpha) ** ideal_seen * rel_matrix_full, axis=1)
        gains = np.where([d not in selected for d in doc_list], gains, -np.inf)
        best_idx = np.argmax(gains)
        if gains[best_idx] <= 0:
            break
        idcg += gains[best_idx] / np.log2(i + 2)
        ideal_seen += rel_matrix_full[best_idx].astype(np.int32)
        selected.add(doc_list[best_idx])
    return float(dcg / idcg) if idcg > 0 else 0.0

def map_ia(results, subtopic_rels, aspect_importance=None, k=10):
    """
    Compute MAP-IA@k for a ranked list of results.
    AP of each aspect is divided by min(k, number of relevant docs for it).
    results: list of doc indices (ranked)
    subtopic_rels: dict mapping doc index to set/list of covered subtopics/aspects
    aspect_importance: dict mapping aspect to importance (uniform if None)
    k: cutoff for evaluation
    Returns: MAP-IA@k
    """
    if not subtopic_rels or not results:
        return 0.0
    aspects = set()
    for rels in subtopic_rels.values():
        aspects.update(rels)
    if not aspects:
        return 0.0
    aspects = list(aspects)
    aspect_idx = {a: i for i, a in enumerate(aspects)}
    rel_matrix = np.zeros((len(results[:k]), len(aspects)), dtype=np.int8)
    for i, d in enumerate(results[:k]):
        for a in subtopic_rels.get(d, []):
            if a in aspect_idx:
                rel_matrix[i, aspect_idx[a]] = 1
    if aspect_importance is None:
        aspect_importance = {a: 1/len(aspects) for a in aspects}
    ap_sum = 0.0
    for j, a in enumerate(aspects):
        rels = rel_matrix[:, j]
        num_rel = rels.sum()
        if num_rel == 0:
            continue
        # Find positions where relevant
        rel_pos = np.flatnonzero(rels)
        # Compute precisions at each relevant position
        if rel_pos.size == 0:
            continue
        precs = np.cumsum(rels)[rel_pos] / (rel_pos + 1)
        total = sum(1 for rels_d in subtopic_rels.values() if a in rels_d)
        ap = precs.sum() / min(k, total)
        ap_sum += aspect_importance[a] * ap
    return float(ap_sum)

def map_ia_uniform(results, subtopic_rels, k=10):
    """
    Uniform MAP-IA (u-MAP-IA): all aspects equally important.
    """
    return map_ia(results, subtopic_rels, aspect_importance=None, k=k)

def map_ia_ideal(results, subtopic_rels, k=10):
    """
    Ideal MAP-IA (i-MAP-IA): aspect importance is the ratio of relevant docs covering each aspect
    over all relevant docs for the query (as in the paper's description).
    """
    # Compute aspect importance as: |docs relevant to aspect| / |all relevant docs|
    aspects = set()
    for rels in subtopic_rels.values():
        aspects.update(rels)
    if not aspects:
        return 0.0
    aspects = list(aspects)
    aspect_importance = {}
    total_rels = len(subtopic_rels)
    for a in aspects:
        count = sum(1 for doc_aspects in subtopic_rels.values() if a in doc_aspects)
        aspect_importance[a] = count / total_rels if total_rels > 0 else 0.0
    return map_ia(results, subtopic_rels, aspect_importance=aspect_importance, k=k)
