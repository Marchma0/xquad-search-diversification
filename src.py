## xQuad algorithm

def xquad(q, R_q, Q_q, retrieval_func, documents, iX, tau, omega, rf_name):
    """
    Optimized xQuAD algorithm using numpy for batch computation.
    q: query
    R_q: set/list of candidate documents (can be indices or (idx, doc) tuples)
    Q_q: set/list of sub-queries/aspects
    retrieval_func: function or callable that returns scores for doc_indices and query (should be bm25_pyterrier_r_from_docs or dph_pyterrier_r_from_docs)
    documents: list of all documents (needed for index)
    iX: function iX(q_i, q, *ix_args) returning importance of aspect q_i for q
    tau: number of documents to select
    omega: diversification parameter (float)
    *args: additional arguments for iX (e.g., Q_q, R_q, retrieval_func, documents, tau, scores, etc.)
    """
    import numpy as np
    from tqdm import tqdm
    S_q = []
    Q_q = list(Q_q)
    if len(R_q) > 0 and isinstance(R_q[0], tuple) and len(R_q[0]) == 2:
        doc_indices = [d[0] for d in R_q]
    else:
        doc_indices = list(R_q)
    m = np.zeros(len(Q_q), dtype=np.float32)
    selected = set()
    # Precompute all scores for doc_indices and all queries (main + sub-queries)
    all_queries = [q] + list(Q_q)
    scores = {}
    for q_ in tqdm(all_queries):
        scores[q_] = retrieval_func(doc_indices, q_, documents=documents, index_path=f"./pt_index_{rf_name}{q_}")
    for _ in range(tau):
        r_d_q = scores[q]
        rel_matrix = np.zeros((len(doc_indices), len(Q_q)), dtype=np.float32)
        for j, qj in enumerate(Q_q):
            rel_matrix[:, j] = scores[qj]
        # Pass scores to iX for efficient reuse
        iX_vec = None
        if iX.__name__ == 'iU':
            iX_vec = np.array([iX(qi, q, Q_q, R_q, retrieval_func, documents, tau, scores) for qi in Q_q], dtype=np.float32)
        elif iX.__name__ in ['iN', 'iR', 'iC']:
            iX_vec = np.array([
                iX(qi, q, Q_q, R_q, retrieval_func, documents, tau, scores)
                for qi in Q_q
            ], dtype=np.float32)
        else:
            iX_vec = np.array([iX(qi, q, *args) for qi in Q_q], dtype=np.float32)
        m_safe = np.where(m != 0, m, 1)
        sum_aspects = (iX_vec * rel_matrix / m_safe).sum(axis=1)
        r_d_q_Qq = r_d_q * (sum_aspects ** omega)
        # Mask already selected docs
        for idx, d in enumerate(doc_indices):
            if d in selected:
                r_d_q_Qq[idx] = -np.inf
        d_star_idx = np.argmax(r_d_q_Qq)
        d_star = doc_indices[d_star_idx]
        S_q.append(d_star)
        m += rel_matrix[d_star_idx, :]
        selected.add(d_star)
    return set(S_q)


## iX functions

"""
All iX functions are defined as follows:
iX(q_i, q, *args) args: Q_q, R_q, retrieval_func, documents, tau, j_func, scores
"""

import numpy as np

def iU(q_i, q, *args):
    """
    iU(q_i, q, Q_q, R_q, retrieval_func, documents, tau, scores)
    """
    Q_q = list(args[0])
    return 1 / len(Q_q)

def iN(q_i, q, *args):
    """
    iN(q_i, q, Q_q, R_q, retrieval_func, documents, tau, scores)
    """
    Q_q, R_q, retrieval_func, documents, tau, scores = (list(args) + [None]*6)[:6]
    Q_q = list(Q_q)
    R_q = list(R_q)
    if len(R_q) > 0 and isinstance(R_q[0], tuple) and len(R_q[0]) == 2:
        doc_indices = [d[0] for d in R_q]
    else:
        doc_indices = list(R_q)
    if scores is not None:
        rel_matrix = np.zeros((len(doc_indices), len(Q_q)), dtype=np.float32)
        for j, qj in enumerate(Q_q):
            rel_matrix[:, j] = scores[qj]
    else:
        scores = {}
        for qj in Q_q:
            scores[qj] = retrieval_func(doc_indices, qj, documents=documents)
        rel_matrix = np.zeros((len(doc_indices), len(Q_q)), dtype=np.float32)
        for j, qj in enumerate(Q_q):
            rel_matrix[:, j] = scores[qj]
    n_qi = rel_matrix[:, Q_q.index(q_i)].sum()
    n_qjs = rel_matrix.sum(axis=0)
    denominator = n_qjs.sum()
    return n_qi / denominator if denominator != 0 else 0

def iR(q_i, q, *args):
    """
    iR(q_i, q, Q_q, R_q, retrieval_func, documents, tau, scores)
    """
    Q_q, R_q, retrieval_func, documents, tau, scores = (list(args) + [None]*6)[:6]
    Q_q = list(Q_q)
    R_q = list(R_q)
    if len(R_q) > 0 and isinstance(R_q[0], tuple) and len(R_q[0]) == 2:
        doc_indices = [d[0] for d in R_q]
    else:
        doc_indices = list(R_q)
    if scores is not None:
        r_d_q = scores[q]
        r_d_qi = scores[q_i]
    else:
        r_d_q = retrieval_func(doc_indices, q, documents=documents)
        r_d_qi = retrieval_func(doc_indices, q_i, documents=documents)
    n_qi = (r_d_qi > 0).sum()
    total = np.sum(r_d_q * r_d_qi * n_qi * (r_d_qi > 0))
    return total

def iC(q_i, q, *args):
    """
    iC(q_i, q, Q_q, R_q, retrieval_func, documents, tau, scores)
    """
    Q_q, R_q, retrieval_func, documents, tau, scores = (list(args) + [None]*6)[:6]
    Q_q = list(Q_q)
    R_q = list(R_q)
    if len(R_q) > 0 and isinstance(R_q[0], tuple) and len(R_q[0]) == 2:
        doc_indices = [d[0] for d in R_q]
    else:
        doc_indices = list(R_q)
    if scores is not None:
        rel_matrix = np.zeros((len(doc_indices), len(Q_q)), dtype=np.float32)
        for j, qj in enumerate(Q_q):
            rel_matrix[:, j] = scores[qj]
    else:
        scores = {}
        for qj in Q_q:
            scores[qj] = retrieval_func(doc_indices, qj, documents=documents)
        rel_matrix = np.zeros((len(doc_indices), len(Q_q)), dtype=np.float32)
        for j, qj in enumerate(Q_q):
            rel_matrix[:, j] = scores[qj]
    n_qi = rel_matrix[:, Q_q.index(q_i)].sum()
    max_nqj = rel_matrix.sum(axis=0).max()
    top_tau_docs = np.arange(min(tau, len(doc_indices)))
    n_hat_qi = rel_matrix[top_tau_docs, Q_q.index(q_i)].sum()
    if n_hat_qi == 0 or max_nqj == 0:
        return 0
    sum_term = 0.0
    for idx in top_tau_docs:
        if rel_matrix[idx, Q_q.index(q_i)] > 0:
            scores_q = scores[q]
            def _j_func(doc_idx, q, scores_q, doc_indices):
                import numpy as np
                order = np.argsort(-scores_q)
                ranked_doc_indices = np.array(doc_indices)[order]
                try:
                    rank = np.where(ranked_doc_indices == doc_idx)[0][0]
                except IndexError:
                    rank = len(ranked_doc_indices)
                return rank
            sum_term += tau - _j_func(doc_indices[idx], q, scores_q, doc_indices)
    return (n_qi / max_nqj) * (1 / n_hat_qi) * sum_term



# --- PyTerrier Retrieval Baselines ---

def bm25(doc_indices, query, documents=None, index_path=None, reuse_index=True):
    """
    Returns BM25 scores for the given doc_indices and query using PyTerrier.
    doc_indices: list of document indices to score
    query: str (single query) or pandas DataFrame (multiple queries)
    documents: list of all documents (required if index needs to be built)
    index_path: path to store or reuse the PyTerrier index. If None, a unique path is generated per call.
    reuse_index: if True, will reuse existing index if present
    """
    import pyterrier as pt
    import numpy as np
    import pandas as pd
    import os
    import uuid
    if not pt.started():
        pt.init()
    if index_path is None:
        index_path = f"./pt_index_bm25{query}"
    if documents is None:
        raise ValueError("documents must be provided if index needs to be built")
    docs = [{"docno": str(i), "text": doc} for i, doc in enumerate(documents)]
    if not reuse_index or not os.path.exists(os.path.join(index_path, "data.properties")):
        indexer = pt.IterDictIndexer(index_path)
        indexref = indexer.index(docs)
    else:
        indexref = index_path
    index = pt.IndexFactory.of(indexref)
    bm25 = pt.BatchRetrieve(index, wmodel="BM25")
    if isinstance(query, str):
        query_df = pd.DataFrame([{"qid": "q1", "query": query}])
    elif isinstance(query, pd.DataFrame):
        query_df = query
    else:
        raise ValueError("query must be a string or pandas DataFrame")
    bm25_res = bm25.transform(query_df)
    if isinstance(query, str):
        scores_dict = {int(row.docno): row.score for _, row in bm25_res.iterrows()}
        return np.array([scores_dict.get(d, 0.0) for d in doc_indices], dtype=np.float32)
    else:
        # For DataFrame queries, return a dict: qid -> scores array for doc_indices
        scores_by_qid = {}
        for qid, group in bm25_res.groupby("qid"):
            scores_dict = {int(row.docno): row.score for _, row in group.iterrows()}
            scores_by_qid[qid] = np.array([scores_dict.get(d, 0.0) for d in doc_indices], dtype=np.float32)
        return scores_by_qid

def dph(doc_indices, query, documents=None, index_path=None, reuse_index=True):
    """
    Returns DPH scores for the given doc_indices and query using PyTerrier.
    doc_indices: list of document indices to score
    query: str (single query) or pandas DataFrame (multiple queries)
    documents: list of all documents (required if index needs to be built)
    index_path: path to store or reuse the PyTerrier index. If None, a unique path is generated per call.
    reuse_index: if True, will reuse existing index if present
    """
    import pyterrier as pt
    import numpy as np
    import pandas as pd
    import os
    import uuid
    if not pt.started():
        pt.init()
    if index_path is None:
        index_path = f"./pt_index_dph{query}"
    if documents is None:
        raise ValueError("documents must be provided if index needs to be built")
    docs = [{"docno": str(i), "text": doc} for i, doc in enumerate(documents)]
    if not reuse_index or not os.path.exists(os.path.join(index_path, "data.properties")):
        indexer = pt.IterDictIndexer(index_path)
        indexref = indexer.index(docs)
    else:
        indexref = index_path
    index = pt.IndexFactory.of(indexref)
    dph = pt.BatchRetrieve(index, wmodel="DPH")
    if isinstance(query, str):
        query_df = pd.DataFrame([{"qid": "q1", "query": query}])
    elif isinstance(query, pd.DataFrame):
        query_df = query
    else:
        raise ValueError("query must be a string or pandas DataFrame")
    dph_res = dph.transform(query_df)
    if isinstance(query, str):
        scores_dict = {int(row.docno): row.score for _, row in dph_res.iterrows()}
        return np.array([scores_dict.get(d, 0.0) for d in doc_indices], dtype=np.float32)
    else:
        # For DataFrame queries, return a dict: qid -> scores array for doc_indices
        scores_by_qid = {}
        for qid, group in dph_res.groupby("qid"):
            scores_dict = {int(row.docno): row.score for _, row in group.iterrows()}
            scores_by_qid[qid] = np.array([scores_dict.get(d, 0.0) for d in doc_indices], dtype=np.float32)
        return scores_by_qid
    
## Evaluation metrics

def alpha_ndcg(results, subtopic_rels, alpha=0.5, k=10):
    """
    Compute alpha-nDCG@k for a ranked list of results.
    results: list of doc indices (ranked)
    subtopic_rels: dict mapping doc index to set/list of covered subtopics/aspects
    alpha: redundancy penalty parameter (0.5 for equal weight)
    k: cutoff for evaluation
    Returns: alpha-nDCG@k
    """
    import numpy as np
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
    results: list of doc indices (ranked)
    subtopic_rels: dict mapping doc index to set/list of covered subtopics/aspects
    aspect_importance: dict mapping aspect to importance (uniform if None)
    k: cutoff for evaluation
    Returns: MAP-IA@k
    """
    import numpy as np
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
        ap = precs.mean()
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


# --- TABLE 1 ---
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



def mmr(R_q, Q_q, tau=10, tfidf_matrix=None, tfidf_vectorizer=None, query=""):
    selected = []
    remaining = [doc[0] for doc in R_q] if isinstance(R_q[0], tuple) else list(R_q)

    for _ in range(tau):
        if not selected:
            selected.append(remaining.pop(0))
            continue

        scores = []
        for d in remaining:
            sim_to_query = cosine_similarity(tfidf_matrix[d], tfidf_vectorizer.transform([query]))[0, 0]
            max_sim_selected = max(cosine_similarity(tfidf_matrix[d], tfidf_matrix[s])[0, 0] for s in selected)
            mmr_score = 0.7 * sim_to_query - 0.3 * max_sim_selected
            scores.append((d, mmr_score))

        d_star = max(scores, key=lambda x: x[1])[0]
        selected.append(d_star)
        remaining.remove(d_star)

    return selected

# def sim(d1, d2):
#     # Simple dummy similarity: overlap of IDs or you can use TF-IDF cosine similarity
#     return 1.0 if d1 == d2 else 0.0
def sim(d1, d2):
    return cosine_similarity(tfidf_matrix[d1], tfidf_matrix[d2])[0,0]

def ia_select(R_q, Q_q, tau=10, tfidf_matrix=None, tfidf_vectorizer=None):
    selected = []
    remaining = [doc[0] for doc in R_q] if isinstance(R_q[0], tuple) else list(R_q)
    aspect_coverage = {q_i: set() for q_i in Q_q}

    for _ in range(tau):
        scores = []
        for d in remaining:
            score = 0.0
            for q_i in Q_q:
                if d not in aspect_coverage[q_i]:
                    # Score de similarité entre le document et l'aspect q_i
                    sim_score = cosine_similarity(tfidf_matrix[d], tfidf_vectorizer.transform([q_i]))[0, 0]
                    score += sim_score
            scores.append((d, score))
        if not scores:
            break
        d_star = max(scores, key=lambda x: x[1])[0]
        selected.append(d_star)
        remaining.remove(d_star)
        for q_i in Q_q:
            aspect_coverage[q_i].add(d_star)

    return selected

def qfilter(R_q, Q_q, tau=10, tfidf_matrix=None, tfidf_vectorizer=None):
    selected = []
    remaining = [doc[0] for doc in R_q] if isinstance(R_q[0], tuple) else list(R_q)
    count_per_aspect = {q_i: 0 for q_i in Q_q}
    max_per_aspect = tau // len(Q_q)

    for d in remaining:
        for q_i in Q_q:
            sim_score = cosine_similarity(tfidf_matrix[d], tfidf_vectorizer.transform([q_i]))[0, 0]
            if sim_score > 0.2 and count_per_aspect[q_i] < max_per_aspect:
                selected.append(d)
                count_per_aspect[q_i] += 1
                break
        if len(selected) >= tau:
            break
    return selected
