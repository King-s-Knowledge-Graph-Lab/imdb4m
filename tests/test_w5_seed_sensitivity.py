import io
import urllib.error

import numpy as np
import pytest

from scripts.analysis import w5_seed_sensitivity as w5
from scripts.analysis import w5_wikidata as w5wd
from scripts.utils import wikidata as wd

E = "http://www.wikidata.org/entity/"


def test_jsd_bounds_and_symmetry():
    p, q = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert w5.jsd(p, q) == pytest.approx(1.0)
    assert w5.jsd(p, p) == 0.0
    a, b = np.array([3.0, 1, 1]), np.array([1.0, 2, 7])
    assert w5.jsd(a, b) == pytest.approx(w5.jsd(b, a))
    assert w5.jsd(a, b) == pytest.approx(w5.jsd(10 * a, b))


def test_merge_ordered_joins_adjacent_small_classes():
    classes = ["1930s", "1940s", "1950s", "1960s", "2010s", "2020s"]
    expected = np.array([0.1, 1.0, 5.0, 20.0, 50.0, 0.0])
    groups = w5.merge_for_chi2(classes, expected, ordered=True)
    assert groups == [[0, 1, 2], [3], [4, 5]]
    assert all(expected[g].sum() >= w5.MIN_EXPECTED for g in groups)


def test_merge_nominal_joins_other():
    classes = ["A", "B", "C", "Other"]
    groups = w5.merge_for_chi2(classes, np.array([50.0, 3.0, 10.0, 2.0]), ordered=False)
    assert groups == [[0], [2], [1, 3]]
    groups = w5.merge_for_chi2(classes, np.array([50.0, 6.0, 10.0, 1.0]), ordered=False)
    assert groups == [[0], [2], [1, 3]]  # Other below the minimum takes the smallest remaining class


def test_compare_counts_and_chi2_on_identical_distribution():
    rows = w5.onehot(["a"] * 50 + ["b"] * 30 + ["c"] * 20, ["a", "b", "c"])
    res = w5.compare(rows, np.array([500.0, 300, 200]), ["a", "b", "c"], ordered=False, seed=0, n_boot=200)
    assert res["jsd"] == pytest.approx(0.0, abs=1e-12)
    assert res["chi2"] == pytest.approx(0.0, abs=1e-9) and res["p"] == pytest.approx(1.0)
    assert res["df"] == 2 and res["jsd_lo"] >= 0.0


def test_value_rows_are_fractional_and_map_to_other():
    rows = w5.value_rows([{"Q30": "US"}, {"Q30": "US", "Q145": "UK"}, {"Q17": "JP"}], ["Q30", "Q145"])
    assert rows.tolist() == [[1.0, 0, 0], [0.5, 0.5, 0], [0, 0, 1.0]]
    assert rows.sum(axis=1).tolist() == [1.0, 1.0, 1.0]


def test_reference_counts_window_and_fractions():
    def b(year, films, value=None, k=None, label=None):
        out = {"year": {"value": str(year)}, "films": {"value": str(films)}}
        if value:
            out["value"] = {"value": E + value}
            out["k"] = {"value": str(k)}
            if label:
                out["valueLabel"] = {"value": label}
        return out

    snap = {"results": {"bindings": [b(1985, 10), b(1989, 5), b(2021, 7)]}}
    assert w5.reference_counts(snap, (1980, 2020))[0] == {"1980s": 15}
    snap = {"results": {"bindings": [b(1990, 4, "Q30", 1, "US"), b(1990, 6, "Q30", 2, "US"),
                                     b(1990, 6, "Q145", 2), b(2024, 9, "Q30", 1)]}}
    counts, labels = w5.reference_counts(snap, (1980, 2020))
    assert counts == {"Q30": 7.0, "Q145": 3.0} and labels == {"Q30": "US", "Q145": "Q145"}


def test_seed_wikidata_truthy_language_rule():
    pref, norm, dep = w5.PREFERRED, "http://wikiba.se/ontology#NormalRank", w5.DEPRECATED

    def lang(item, q, rank, label):
        return {"item": {"value": E + item}, "lang": {"value": E + q}, "rank": {"value": rank},
                "langLabel": {"value": label}}

    seeds_raw = {"qids": {"tt1": "Q1", "tt2": "Q2"}, "results": {"bindings": [
        {"item": {"value": E + "Q1"}, "prop": {"value": "P577"}, "value": {"value": "1995-05-01T00:00:00Z"}},
        {"item": {"value": E + "Q1"}, "prop": {"value": "P577"}, "value": {"value": "1994-09-01T00:00:00Z"}},
        {"item": {"value": E + "Q1"}, "prop": {"value": "P495"}, "value": {"value": E + "Q30"},
         "valueLabel": {"value": "US"}},
    ]}}
    p364 = {"results": {"bindings": [lang("Q1", "Q1860", pref, "English"), lang("Q1", "Q150", norm, "French"),
                                     lang("Q2", "Q188", norm, "German"), lang("Q2", "Q652", dep, "Italian")]}}
    out = w5.seed_wikidata(seeds_raw, p364)
    assert out["tt1"]["year"] == 1994 and out["tt1"]["P495"] == {"Q30": "US"}
    assert out["tt1"]["P364"] == {"Q1860": "English"}
    assert out["tt2"]["P364"] == {"Q188": "German"} and out["tt2"]["year"] is None


def test_reference_query_falls_back_to_direct_on_timeout(monkeypatch):
    sent = []

    def post(query, ua, timeout):
        sent.append(query)
        if "P279*" in query:
            raise urllib.error.HTTPError(wd.ENDPOINT, 500, "Server Error", {},
                                         io.BytesIO(b"java.util.concurrent.TimeoutException"))
        return {"head": {"vars": ["year", "films"]}, "results": {"bindings": [{"year": {"value": "1990"}}]}}

    snap = w5wd.fetch_reference("decade", "ua", 1.0, post=post, log=lambda m: None)
    assert snap["instance"] == "direct" and [a["status"] for a in snap["attempts"]] == ["timeout", "ok"]
    assert len(sent) == 2 and "contact" not in wd.GENERIC_USER_AGENT and "@" not in wd.GENERIC_USER_AGENT


def test_reference_query_raises_on_client_error():
    def post(query, ua, timeout):
        raise urllib.error.HTTPError(wd.ENDPOINT, 400, "Bad", {}, io.BytesIO(b"parse error"))

    with pytest.raises(urllib.error.HTTPError):
        w5wd.fetch_reference("country", "ua", 1.0, post=post, log=lambda m: None)


def test_queries_have_no_placeholders():
    for a in w5wd.ATTRIBUTES:
        for i in w5wd.INSTANCE:
            q = w5wd.reference_query(a, i)
            assert "%" not in q and w5wd.INSTANCE[i] in q
    assert "wdt:P364" in w5wd.reference_query("language", "direct")
