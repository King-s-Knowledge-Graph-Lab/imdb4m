import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("networkx")
pytest.importorskip("rdflib")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tutorials"))

import imdb4m_tutorial_utils as tu  # noqa: E402


def _unit(rng, n, d):
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _embeddings(rng):
    ids = np.array([f"tt{i:07d}" for i in range(9)], dtype=object)
    emb = {m: {"ids": ids, "X": _unit(rng, 9, 6)} for m in ("image", "video", "audio", "text", "kg")}
    emb["video"] = {"ids": ids[:8], "X": emb["video"]["X"][:8]}
    return emb


def test_standardise_similarity_matches_embedding_projections():
    pytest.importorskip("sklearn")
    sys.path.insert(0, str(REPO))
    from plots import embedding_projections as ep

    X = _unit(np.random.default_rng(1), 12, 5)
    S = X @ X.T
    np.testing.assert_array_equal(tu.standardise_similarity(S), ep.standardise_similarity(S))


def test_fused_neighbors_is_weighted_mean_of_standardised_similarities():
    emb = _embeddings(np.random.default_rng(0))
    ids = tu.common_movie_ids(emb)
    assert len(ids) == 8
    query = str(ids[3])
    total = sum(tu.DEFAULT_FUSION_WEIGHTS.values())
    expected = np.zeros(len(ids))
    for m, w in tu.DEFAULT_FUSION_WEIGHTS.items():
        X = tu.restrict_to_ids(emb[m]["ids"], emb[m]["X"], ids).astype(np.float64)
        S = X @ X.T
        off = ~np.eye(len(ids), dtype=bool)
        expected += w / total * (S[3] - S[off].mean()) / S[off].std()
    got = tu.fused_neighbors(query, emb, k=7)
    assert [mid for mid, _ in got] == [str(ids[j]) for j in np.argsort(-expected) if j != 3]
    np.testing.assert_allclose([s for _, s in got], sorted(np.delete(expected, 3), reverse=True), rtol=1e-5)


def test_fused_neighbors_default_weights_and_single_modality_unchanged():
    assert tu.DEFAULT_FUSION_WEIGHTS == {"image": 2.0, "video": 1.0, "audio": 1.0, "text": 1.5, "kg": 1.5}
    emb = _embeddings(np.random.default_rng(2))
    X = emb["image"]["X"]
    got = tu.top_k_neighbors("tt0000000", emb["image"]["ids"], X, k=3)
    sims = X @ X[0]
    assert [s for _, s in got] == [float(v) for v in sorted(sims[1:], reverse=True)[:3]]


def test_fused_neighbors_rejects_unknown_query_and_zero_weights():
    emb = _embeddings(np.random.default_rng(3))
    with pytest.raises(ValueError):
        tu.fused_neighbors("tt9999999", emb)
    with pytest.raises(ValueError):
        tu.fused_neighbors("tt0000001", emb, weights={"image": 0.0})
