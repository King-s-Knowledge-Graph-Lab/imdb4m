import csv
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.w7 import retrieval_figure as rf

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
OPENED: list = []
_RECORDING = [False]


def _audit(event, args):
    if _RECORDING[0] and event == "open" and isinstance(args[0], (str, bytes, Path)):
        OPENED.append((str(args[0]), args[1]))


sys.addaudithook(_audit)


def test_top_k_excludes_query_and_breaks_ties_by_entity_id():
    pool = ["tt3", "tt1", "tt2", "tt0"]
    sims = np.array([0.5, 0.9, 0.9, 1.0])
    assert rf.top_k(sims, pool, qi=3, k=3) == [("tt1", 0.9), ("tt2", 0.9), ("tt3", 0.5)]


def test_fused_weights_image_twice():
    mats = {m: np.eye(3) for m in rf.COLUMNS}
    mats["image"] = np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    s = rf.similarities(mats, 0, "none")
    assert s["fused"][1] == pytest.approx(2 / 6)


def test_fused_zscore_is_weighted_mean_of_standardised_matrices():
    rng = np.random.default_rng(0)
    mats = {}
    for m in rf.COLUMNS:
        X = rng.normal(size=(7, 4))
        mats[m] = X / np.linalg.norm(X, axis=1, keepdims=True)
    s = rf.similarities(mats, 2, "zscore")
    ep = rf._projections()
    expected = sum(w / 6 * ep.standardise_similarity(mats[m] @ mats[m].T)[2] for m, w in rf.FUSION_WEIGHTS.items())
    off = np.arange(7) != 2
    np.testing.assert_allclose(s["fused"][off], expected[off], rtol=1e-5, atol=1e-6)
    for m in rf.COLUMNS:
        np.testing.assert_array_equal(s[m], rf.similarities(mats, 2, "none")[m])
    assert list(rf.FUSION_WEIGHTS) == ["image", "video", "audio", "kg", "text_avg"]
    assert rf.FUSION_WEIGHTS["image"] == 2.0 and sum(rf.FUSION_WEIGHTS.values()) == 6.0


def test_zscore_score_is_not_labelled_cosine():
    assert rf.SCORE_COLUMN == {"none": "cosine", "zscore": "score"}
    assert "standardised score" in rf.CSV_NOTE_ZSCORE and "not a cosine similarity" in rf.CSV_NOTE_ZSCORE
    assert rf.OUT_DIR == rf.REPO / "results/w11_retrieval_figure"


def test_none_needs_out_dir():
    with pytest.raises(SystemExit):
        rf.main(["--fusion-norm", "none", "--no-manifest"])


def _read(path):
    with open(path, newline="") as fh:
        note = fh.readline()
        return note, list(csv.DictReader(fh))


GRAPH_PRESENT = (rf.REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz").exists()
W7_CSV = rf.REPO / "results/w7/retrieval_tt0378194.csv"


@pytest.mark.skipif(not GRAPH_PRESENT, reason="graph not present")
def test_figure_reads_no_image_file(tmp_path):
    OPENED.clear()
    _RECORDING[0] = True
    try:
        assert rf.main(["--out-dir", str(tmp_path), "--no-manifest"]) == 0
    finally:
        _RECORDING[0] = False
    read = [p for p, mode in OPENED if Path(p).suffix.lower() in IMAGE_SUFFIXES and "r" in str(mode)]
    assert read == []
    note, rows = _read(tmp_path / "retrieval_tt0378194.csv")
    assert note.startswith("# titles as on IMDb") and "standardised score" in note
    assert len(rows) == 6 * 5 and set(rows[0]) >= {"score"} and "cosine" not in rows[0]
    assert all(r["entity_id"] != "tt0378194" for r in rows)
    if W7_CSV.exists():
        _, w7 = _read(W7_CSV)
        single = [{**{c: v for c, v in r.items() if c != "cosine"}, "score": r["cosine"]}
                  for r in w7 if r["modality"] != "fused"]
        assert [r for r in rows if r["modality"] != "fused"] == single


@pytest.mark.skipif(not (GRAPH_PRESENT and W7_CSV.exists()), reason="graph or results/w7 not present")
def test_fusion_norm_none_reproduces_w7_csv(tmp_path):
    assert rf.main(["--fusion-norm", "none", "--out-dir", str(tmp_path), "--no-manifest"]) == 0
    assert (tmp_path / "retrieval_tt0378194.csv").read_bytes() == W7_CSV.read_bytes()
