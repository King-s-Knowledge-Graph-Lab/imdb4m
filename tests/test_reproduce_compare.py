"""Comparison and tolerance logic of ``reproduce/`` and the consistency of ``reproduce/expected.json``."""
import json
from pathlib import Path

import pytest

from reproduce import compare

EXPECTED = Path(__file__).resolve().parents[1] / "reproduce" / "expected.json"


@pytest.mark.parametrize("printed,decimals", [("98.44", 2), ("1,802,289", 0), ("0.017", 3), ("5.32e-5", 2),
                                              ("-6.1", 1), ("100", 0)])
def test_decimals_of(printed, decimals):
    assert compare.decimals_of(printed) == decimals


def test_tolerance_exact_kinds():
    assert compare.tolerance_for("1,802,289", "int") == 0
    assert compare.tolerance_for("yes", "exact") == 0
    assert compare.tolerance_for("yes", "bool") == 0


def test_tolerance_fixed_and_sci():
    assert compare.tolerance_for("98.44", "fixed") == pytest.approx(0.005)
    assert compare.tolerance_for("77.6", "fixed") == pytest.approx(0.05)
    assert compare.tolerance_for("219712", "fixed") == pytest.approx(0.5)
    assert compare.tolerance_for("5.32e-5", "sci") == pytest.approx(0.5e-7)
    assert compare.tolerance_for("4.6e-13", "sci") == pytest.approx(0.5e-14)


def test_printed_and_numeric_round_trip():
    assert compare.printed(1802289, "int") == "1,802,289"
    assert compare.printed(0.0168461, "fixed", 3) == "0.017"
    assert compare.printed(5.320574e-05, "sci", 2) == "5.32e-5"
    assert compare.printed(4.61273e-13, "sci", 1) == "4.6e-13"
    assert compare.printed(True, "bool") == "yes"
    assert compare.numeric("1,802,289", "int") == 1802289
    assert compare.numeric("5.32e-5", "sci") == pytest.approx(5.32e-5)


def entry(paper, kind, **kw):
    return {"key": "k", "paper": paper, "kind": kind, "value": compare.numeric(paper, kind),
            "tolerance": compare.tolerance_for(paper, kind), "requires": kw.pop("requires", "quick"), **kw}


def test_fixed_within_half_unit_passes():
    e = entry("77.6", "fixed")
    assert compare.compare_one(e, 77.5568)["status"] == "pass"
    assert compare.compare_one(e, 77.6499)["status"] == "pass"
    assert compare.compare_one(e, 77.66)["status"] == "fail"
    assert compare.compare_one(e, 77.54)["status"] == "fail"


def test_boundary_and_source_rounding():
    e = entry("63.8", "fixed")
    assert compare.compare_one(e, 63.75)["status"] == "pass"
    assert compare.compare_one(e, 63.74996)["status"] == "fail"
    e["source_rounding"] = 0.5e-4
    assert compare.compare_one(e, 63.74996)["status"] == "pass"


def test_counts_are_exact():
    e = entry("1,802,289", "int")
    assert compare.compare_one(e, 1802289)["status"] == "pass"
    assert compare.compare_one(e, 1802288)["status"] == "fail"
    assert compare.compare_one(e, 1802289.4)["status"] == "fail"


def test_sci():
    e = entry("4.6e-13", "sci")
    assert compare.compare_one(e, 4.61273e-13)["status"] == "pass"
    assert compare.compare_one(e, 4.7e-13)["status"] == "fail"


def test_exact_and_bool():
    assert compare.compare_one(entry("image", "exact"), "image")["status"] == "pass"
    assert compare.compare_one(entry("image", "exact"), "text")["status"] == "fail"
    assert compare.compare_one(entry("yes", "bool"), True)["status"] == "pass"
    assert compare.compare_one(entry("yes", "bool"), False)["status"] == "fail"


def test_missing_nan_and_non_numeric():
    e = entry("77.6", "fixed")
    assert compare.compare_one(e, None)["status"] == "missing"
    assert compare.compare_one(e, float("nan"))["status"] == "fail"
    assert compare.compare_one(e, "n/a")["status"] == "fail"


def test_compare_all_skips_modes_not_run():
    rows = compare.compare_all([entry("1", "int", requires="quick"), entry("2.0", "fixed", requires="bootstrap"),
                                entry("3", "int", requires="shacl")], {"k": 1}, {"quick"})
    assert [r["status"] for r in rows] == ["pass", "skipped", "skipped"]
    s = compare.summary(rows)
    assert s == {"pass": 1, "fail": 0, "missing": 0, "skipped": 2, "checked": 1}


def test_expected_json_is_consistent():
    data = json.loads(EXPECTED.read_text(encoding="utf-8"))
    keys = [e["key"] for e in data["values"]]
    assert len(keys) == len(set(keys))
    for e in data["values"]:
        assert e["requires"] in ("quick", "bootstrap", "probe", "shacl")
        assert e["tolerance"] == compare.tolerance_for(e["paper"], e["kind"])
        assert e["value"] == compare.numeric(e["paper"], e["kind"])
        assert e["source"]
    assert data["meta"]["graph_sha256"].startswith("63bba980")
    assert data["not_reproduced"]


def test_relation_specs_kinds_and_keys():
    from reproduce.steps.relations import specs

    single = [{"relation": "audio/recordingOf/composer", "n_queries": "126", "in_paper_table": "yes", "note": "",
               "pairs": "unordered", "mean_relevant": "3.4", "map_text": "15.8", "map_text_lo": "11.8", "best": "text",
               "second": "image", "share_le_0": "0.1"}]
    fused = [{"relation": "director", "n_queries": "209", "in_paper_table": "yes", "subset": "T+I", "n_modalities": "2",
              "uniform_map": "30.3", "learned_map_hi": "34.4"}]
    deltas = [{"relation": "director", "weighting": "learned", "comparison": "T+I+V+A - T", "label": "x",
               "delta": "3.3", "lo": "1.8", "hi": "5.1"}]
    got = {k: (kind, req, src) for k, _, kind, req, src in specs(single, fused, deltas, [])}
    assert got == {
        "relations/audio/recordingOf/composer/n_queries": ("int", "quick", "relations_single.csv"),
        "relations/audio/recordingOf/composer/mean_relevant": ("fixed", "quick", "relations_single.csv"),
        "relations/audio/recordingOf/composer/map_text": ("fixed", "quick", "relations_single.csv"),
        "relations/audio/recordingOf/composer/map_text_lo": ("fixed", "bootstrap", "relations_single.csv"),
        "relations/audio/recordingOf/composer/best": ("exact", "quick", "relations_single.csv"),
        "relations/director/T+I/uniform_map": ("fixed", "quick", "relations_fused.csv"),
        "relations/director/T+I/learned_map_hi": ("fixed", "bootstrap", "relations_fused.csv"),
        "relations-deltas/director/learned/T+I+V+A - T/delta": ("fixed", "quick", "relations_deltas.csv"),
        "relations-deltas/director/learned/T+I+V+A - T/lo": ("fixed", "bootstrap", "relations_deltas.csv"),
        "relations-deltas/director/learned/T+I+V+A - T/hi": ("fixed", "bootstrap", "relations_deltas.csv"),
    }


def test_expected_values_come_from_standardised_fusion():
    """No lift, Appendix B or Section 7.4 value comes from a result of the raw average (eval-v2 folders other than
    the probe, or the first lift tables)."""
    data = json.loads(EXPECTED.read_text(encoding="utf-8"))
    for e in data["values"]:
        if e["step"] in ("lift_movies", "lift_persons", "appendix_b", "seed", "relations"):
            src = e["source"]
            assert not src.startswith(("results/appendix_v2/", "results/w5_v2/")), e["key"]
            if src.startswith(("results/w3_v2/", "results/w4_v2/")):
                assert src.endswith(("/probe_lr.csv", "/probe_lr_deltas.csv")), e["key"]
            assert src not in ("results/w3/lift_movies.csv", "results/w4_person_lift/lift_persons.csv"), e["key"]
