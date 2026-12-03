import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import metrics
import xquad as xq


@pytest.fixture
def scores():
    return {
        "q": np.array([1.0, 3.0, 2.0]),
        "aspects": np.array([[0.0, 2.0], [2.0, 0.0], [2.0, 0.0]]),
        "n_results": np.array([30, 10]),
    }


def test_xquad_keeps_order_and_diversifies(scores):
    # 8 couvre le même aspect que 7 : 9, seul sur l'autre aspect, passe avant.
    scores["q"] = np.array([2.5, 3.0, 2.0])
    assert xq.xquad([9, 7, 8], scores, xq.iU, tau=3) == [7, 9, 8]


def test_xquad_rejects_negative_scores(scores):
    scores["aspects"][0, 0] = -1
    with pytest.raises(ValueError):
        xq.xquad([9, 7, 8], scores, xq.iU)


def test_xquad_tau_larger_than_candidates(scores):
    assert len(xq.xquad([9, 7, 8], scores, xq.iU, tau=50)) == 3


def test_importance_formulas(scores):
    assert xq.iU(scores, 0, 2) == 0.5
    assert xq.iN(scores, 0, 2) == 0.75
    assert xq.iR(scores, 0, 2) == (3 * 2 + 2 * 2) * 30
    # top 2 = lignes 1 puis 2, rangs 1 et 2 : (2-1)+(2-2) = 1, n^ = 2
    assert xq.iC(scores, 0, 2) == 0.5
    assert xq.iC(scores, 1, 2) == 0


def test_ia_select_diversifies():
    tfidf = csr_matrix([[1.0, 0.0], [1.0, 0.1], [0.2, 1.0]])
    assert xq.ia_select([0, 1, 2], csr_matrix(np.eye(2)), tfidf, 2)[1] in (0, 2)
    assert 2 in xq.ia_select([0, 1, 2], csr_matrix(np.eye(2)), tfidf, 2)


def test_qfilter_not_empty_with_more_aspects_than_tau():
    assert xq.qfilter([0, 1], csr_matrix(np.eye(3)), csr_matrix(np.eye(3)), tau=2) == [0, 1]


def test_mmr_penalises_duplicates():
    tfidf = csr_matrix([[1.0, 0.0], [1.0, 0.0], [0.8, 0.6]])
    q = csr_matrix([[0.9, 0.3]])
    assert xq.mmr([0, 1, 2], q, tfidf, 2) == [0, 2]


def test_alpha_ndcg():
    rels = {1: {"a"}, 2: {"a"}, 3: {"b"}}
    assert metrics.alpha_ndcg([1, 3, 2], rels, k=3) == pytest.approx(1)
    assert metrics.alpha_ndcg([1, 2, 3], rels, k=3) < 1
    assert metrics.alpha_ndcg([], rels) == 0


def test_map_ia_counts_missed_documents():
    rels = {i: {"a"} for i in range(4)}
    # 1 seul pertinent trouvé, au rang 1 ; min(10, 4) = 4
    assert metrics.map_ia_uniform([0, 99], rels, k=10) == pytest.approx(0.25)
    assert metrics.map_ia_uniform([0, 1, 2, 3], rels, k=10) == pytest.approx(1)
    assert metrics.map_ia_uniform([0, 1], rels, k=2) == pytest.approx(1)
