"""xQuAD (Santos et al., ECIR 2010) et méthodes de comparaison.

Toutes les fonctions renvoient une liste ordonnée d'identifiants de documents.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# --- Importance des aspects : iX(scores, i, tau) ---
# scores["q"]         : r(d, q) pour chaque candidat
# scores["aspects"]   : r(d, q_i), matrice candidats x aspects
# scores["n_results"] : n(q_i), nombre de documents trouvés pour chaque aspect


def iU(scores, i, tau):
    """Équation 1 : importance uniforme."""
    return 1 / scores["aspects"].shape[1]


def iN(scores, i, tau):
    """Équation 2 : part des résultats obtenus par l'aspect."""
    n = scores["n_results"]
    return n[i] / n.sum() if n.sum() else 0.0


def iR(scores, i, tau):
    """Équation 3 : estimateur inspiré de ReDDE."""
    return float(
        np.sum(scores["q"] * scores["aspects"][:, i]) * scores["n_results"][i]
    )


def iC(scores, i, tau):
    """Équation 4 : estimateur inspiré de CRCS (rangs comptés à partir de 1)."""
    n = scores["n_results"]
    top = np.argsort(-scores["q"], kind="stable")[:tau]
    ranks = np.arange(1, len(top) + 1)
    covered = scores["aspects"][top, i] > 0
    if not covered.any() or n.max() == 0:
        return 0.0
    return float(n[i] / n.max() / covered.sum() * (tau - ranks[covered]).sum())


def xquad(doc_ids, scores, iX, tau=10, omega=0.7):
    """Algorithme 1 : sélection gloutonne de tau documents, dans l'ordre."""
    doc_ids = list(doc_ids)
    rel = np.asarray(scores["aspects"], dtype=float)
    rel_q = np.asarray(scores["q"], dtype=float)
    if rel.min(initial=0) < 0 or rel_q.min(initial=0) < 0:
        raise ValueError("les scores doivent être positifs ou nuls")
    importance = np.array([iX(scores, i, tau) for i in range(rel.shape[1])])
    mass = np.zeros(rel.shape[1])
    available = np.ones(len(doc_ids), dtype=bool)
    ranking = []
    for _ in range(min(tau, len(doc_ids))):
        # Un aspect pas encore couvert a une masse nulle : on divise alors par 1.
        safe_mass = np.where(mass != 0, mass, 1)
        value = rel_q * ((importance * rel / safe_mass).sum(axis=1) ** omega)
        best = int(np.argmax(np.where(available, value, -np.inf)))
        ranking.append(doc_ids[best])
        mass += rel[best]
        available[best] = False
    return ranking


# --- Méthodes de comparaison ---
# candidates : identifiants triés par la baseline ; tfidf : matrice indexée par identifiant


def mmr(candidates, query_vec, tfidf, tau=10, lam=0.7):
    """MMR (Carbonell & Goldstein, 1998)."""
    candidates = list(candidates)
    vecs = tfidf[candidates]
    to_query = cosine_similarity(vecs, query_vec).ravel()
    max_sim = np.zeros(len(candidates))
    available = np.ones(len(candidates), dtype=bool)
    ranking = []
    best = 0  # premier document de la baseline
    for _ in range(min(tau, len(candidates))):
        if ranking:
            value = lam * to_query - (1 - lam) * max_sim
            best = int(np.argmax(np.where(available, value, -np.inf)))
        ranking.append(candidates[best])
        available[best] = False
        max_sim = np.maximum(max_sim, cosine_similarity(vecs, vecs[best]).ravel())
    return ranking


def ia_select(candidates, aspect_vecs, tfidf, tau=10):
    """IA-Select (Agrawal et al., 2009), aspects d'importance égale."""
    candidates = list(candidates)
    quality = np.clip(cosine_similarity(tfidf[candidates], aspect_vecs), 0, 1)
    # Probabilité que chaque aspect ne soit pas encore satisfait.
    utility = np.full(quality.shape[1], 1 / quality.shape[1])
    available = np.ones(len(candidates), dtype=bool)
    ranking = []
    for _ in range(min(tau, len(candidates))):
        gain = np.where(available, quality @ utility, -np.inf)
        best = int(np.argmax(gain))
        ranking.append(candidates[best])
        available[best] = False
        utility = utility * (1 - quality[best])
    return ranking


def qfilter(candidates, aspect_vecs, tfidf, tau=10, threshold=0.2):
    """QFilter (Radlinski & Dumais, 2006) : quota de documents par aspect.

    Peut renvoyer moins de tau documents si trop peu dépassent le seuil.
    """
    candidates = list(candidates)
    sims = cosine_similarity(tfidf[candidates], aspect_vecs)
    quota = max(1, tau // sims.shape[1])
    counts = np.zeros(sims.shape[1], dtype=int)
    ranking = []
    for doc, row in zip(candidates, sims):
        free = np.flatnonzero((row > threshold) & (counts < quota))
        if free.size:
            counts[free[0]] += 1
            ranking.append(doc)
        if len(ranking) >= tau:
            break
    return ranking
