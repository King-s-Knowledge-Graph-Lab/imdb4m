import numpy as np
import pytest
from sklearn.preprocessing import normalize

from scripts.analysis import lift_table as lt
from scripts.eval_v2 import lift_v2

ep = lt.ep


def _data(n=60, d=8, k=3, seed=0, scale=1.5):
    rng = np.random.default_rng(seed)
    y = np.array([f"c{i % k}" for i in range(n)], dtype=object)
    centers = rng.normal(size=(k, d))
    X = normalize(centers[[int(c[1]) for c in y]] + rng.normal(scale=scale, size=(n, d))).astype(np.float32)
    return X, y


def _sim(seed=0, n=30):
    X, _ = _data(n=n, seed=seed)
    return (X @ X.T).astype(np.float32)


def test_standardise_similarity_off_diagonal_moments_and_diagonal():
    S = _sim()
    Z = ep.standardise_similarity(S)
    off = ~np.eye(len(S), dtype=bool)
    assert Z.dtype == np.float32
    assert np.allclose(np.diag(Z), 0.0)
    assert float(Z[off].astype(np.float64).mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(Z[off].astype(np.float64).std()) == pytest.approx(1.0, abs=1e-6)
    vals = S[off].astype(np.float64)
    assert Z[3, 7] == pytest.approx((S[3, 7] - vals.mean()) / vals.std(ddof=0), rel=1e-6)


def test_standardise_similarity_ignores_the_diagonal_and_is_affine_invariant():
    S = _sim().astype(np.float64)
    S2 = S.copy()
    np.fill_diagonal(S2, 123.0)
    assert np.array_equal(ep.standardise_similarity(S), ep.standardise_similarity(S2))
    assert np.allclose(ep.standardise_similarity(3.0 * S - 0.4), ep.standardise_similarity(S), atol=1e-12)


def test_standardise_similarity_rejects_bad_input():
    with pytest.raises(ValueError):
        ep.standardise_similarity(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        ep.standardise_similarity(np.ones((4, 4)))
    with pytest.raises(ValueError):
        ep.fusion_similarities([_sim()], "rank")


def test_fusion_similarities_none_is_the_identity():
    sims = [_sim(0), _sim(1)]
    out = ep.fusion_similarities(sims, "none")
    assert all(a is b for a, b in zip(out, sims))
    z = ep.fusion_similarities(sims, "zscore")
    assert all(np.array_equal(a, ep.standardise_similarity(b)) for a, b in zip(z, sims))


def test_zscore_late_row_is_the_ncc_of_the_mean_of_standardised_matrices():
    X, y = _data()
    Xb, _ = _data(seed=3, scale=0.5)
    pool = {"text_avg": X, "image": Xb}
    row = lt.Row("t_i", "late", ("text_avg", "image"))
    preds, _ = lt.predict_rows(pool, np.arange(len(y)), y, (row,), fusion_norm="zscore")
    Z = [ep.standardise_similarity((M @ M.T).astype(np.float32)) for M in (X, Xb)]
    assert list(preds["t_i"]) == list(ep.ncc_sim_loo_predict(ep._weighted_similarity(Z, [1, 1]), y))


def test_zscore_leaves_single_majority_early_and_one_modality_late_rows_unchanged():
    X, y = _data()
    Xb, _ = _data(seed=3)
    pool = {"image": X, "video": Xb, "audio": X, "kg": Xb, "text_avg": X}
    rows = (*lt.MOVIE_ROWS, lt.Row("one", "late", ("video",)))
    idx = np.arange(5, 60)
    a, _ = lt.predict_rows(pool, idx, y[idx], rows, pca_dim=4, fusion_norm="none")
    b, _ = lt.predict_rows(pool, idx, y[idx], rows, pca_dim=4, fusion_norm="zscore")
    for r in rows:
        if r.kind in ("majority", "single", "early") or r.row_id == "one":
            assert list(a[r.row_id]) == list(b[r.row_id]), r.row_id
    assert list(b["one"]) == list(b["video"])


def test_zscore_statistics_use_the_target_rows_only():
    X, y = _data(n=80)
    Xb, _ = _data(n=80, seed=4)
    pool = {"text_avg": X, "image": Xb}
    idx = np.arange(10, 70)
    row = lt.Row("t_i", "late", ("text_avg", "image"))
    full, _ = lt.predict_rows(pool, idx, y[idx], (row,), fusion_norm="zscore")
    sub, _ = lt.predict_rows({k: v[idx] for k, v in pool.items()}, np.arange(len(idx)), y[idx], (row,),
                             fusion_norm="zscore")
    assert list(full["t_i"]) == list(sub["t_i"])


def test_nested_cv_standardises_once_over_all_rows(monkeypatch):
    Xa, y = _data(seed=1)
    Xb, _ = _data(seed=2)
    shapes = []
    real = ep.standardise_similarity

    def spy(S):
        shapes.append(S.shape)
        return real(S)

    monkeypatch.setattr(ep, "standardise_similarity", spy)
    r = ep.supervised_late_fusion_cv_predict([Xa, Xb], y, seed=0, fusion_norm="zscore")
    assert shapes == [(len(y), len(y))] * 2
    m = ep.compute_supervised_late_fusion_cv_metrics([Xa, Xb], y, modality_names=["a", "b"], seed=0,
                                                     fusion_norm="zscore")
    assert shapes == [(len(y), len(y))] * 4
    assert np.mean(r["fold_acc"]) == pytest.approx(m["ncc_acc"])
    none = ep.supervised_late_fusion_cv_predict([Xa, Xb], y, seed=0)
    assert none["outer_folds"] == r["outer_folds"]


def test_nested_cv_diagonal_never_enters_a_score():
    X, y = _data()
    S = (X @ X.T).astype(np.float32)
    train, test = np.arange(0, 40), np.arange(40, 60)
    p = ep._ncc_train_test_predict(S, y, train, test)
    S2 = S.copy()
    np.fill_diagonal(S2, 1e6)
    assert list(ep._ncc_train_test_predict(S2, y, train, test)) == list(p)


def test_appendix_late_metrics_zscore_report_ncc_only():
    X, y = _data()
    Xb, _ = _data(seed=3)
    m = ep.compute_late_fusion_metrics([X, Xb], y, weights=(2.0, 1.0), fusion_norm="zscore")
    assert set(m) == {"n", "n_classes", "ncc_acc", "ncc_baseline"}
    Z = [ep.standardise_similarity((M @ M.T).astype(np.float32)) for M in (X, Xb)]
    assert m["ncc_acc"] == ep.ncc_sim_loo_accuracy(ep._weighted_similarity(Z, (2.0, 1.0)), y)
    raw = ep.compute_late_fusion_metrics([X, Xb], y, weights=(2.0, 1.0))
    assert {"silhouette_cosine", "ari_kmeans"} <= set(raw)


def test_w11_pairs_cover_the_handover_list_once():
    pairs = {(a, b) for a, b, _ in (*lift_v2.KEY_PAIRS, *lift_v2.W11_PAIRS)}
    assert len(pairs) == len(lift_v2.KEY_PAIRS) + len(lift_v2.W11_PAIRS)
    names = {n for n, _ in lift_v2.SUBSETS}
    assert all(a in names and (b in names) for a, b in pairs)
    five, four = "T+I+V+A+K", "T+I+V+A"
    expected = {(five, s) for s in ("I+V+A+K", "T+V+A+K", "T+I+A+K", "T+I+V+K", "T+I+V+A")}
    expected |= {(four, s) for s in ("I+V+A", "T+V+A", "T+I+A", "T+I+V")}
    expected |= {(top, m) for top in (five, four) for m in "TIVAK"}
    expected |= {("T+V", "T"), ("T+I", "T"), ("T+V+A", "T+A"), ("T+I+A", "T+A"), ("T+V+A+K", "T+A+K"),
                 ("T+I+A+K", "T+A+K")}
    assert expected <= pairs


def test_similarity_stats_match_standardisation():
    X, _ = _data()
    st = lift_v2.similarity_stats(X)
    S = (X @ X.T).astype(np.float32)
    Z = ep.standardise_similarity(S)
    assert Z[1, 2] == pytest.approx((S[1, 2] - st["mean"]) / st["std"], rel=1e-6)
