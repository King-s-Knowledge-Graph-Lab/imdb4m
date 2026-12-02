import io
import urllib.error

import pytest

from scripts.analysis import w3_language_labels as w3
from scripts.utils import wikidata as wd

E = "http://www.wikidata.org/entity/"
NORMAL = "http://wikiba.se/ontology#NormalRank"


def b(item, lang=None, label=None, rank=NORMAL):
    out = {"item": {"type": "uri", "value": E + item}}
    if lang:
        out["lang"] = {"type": "uri", "value": E + lang}
        out["rank"] = {"type": "uri", "value": rank}
        if label:
            out["langLabel"] = {"type": "literal", "value": label}
    return out


def test_batches_and_retry(monkeypatch):
    monkeypatch.setattr(wd.time, "sleep", lambda s: None)
    calls = []

    def post(query, ua, timeout):
        calls.append(query)
        if len(calls) == 1:
            raise urllib.error.HTTPError(wd.ENDPOINT, 429, "Too Many", {"Retry-After": "1"}, io.BytesIO())
        n = query.count("wd:Q")
        return {"head": {"vars": ["item"]}, "results": {"bindings": [{"x": i} for i in range(n)]}}

    qids = [f"Q{i}" for i in range(1, 451)]
    res = wd.sparql_values_batches("SELECT * { VALUES ?item { %VALUES% } }", qids, post=post, log=lambda m: None)
    assert [x["bindings"] for x in res["batches"]] == [200, 200, 50]
    assert len(res["results"]["bindings"]) == 450
    assert len(calls) == 4  # one 429, then three batches
    with pytest.raises(ValueError):
        wd.sparql_values_batches("x", qids, batch_size=201, post=post)


def test_non_retryable_error_raises(monkeypatch):
    def post(query, ua, timeout):
        raise urllib.error.HTTPError(wd.ENDPOINT, 400, "Bad", {}, io.BytesIO())

    with pytest.raises(urllib.error.HTTPError):
        wd.sparql_values_batches("%VALUES%", ["Q1"], post=post, log=lambda m: None)


PREF = "http://wikiba.se/ontology#PreferredRank"


def ov(entity_id, chosen_qid):
    return {"entity_id": entity_id, "chosen_qid": chosen_qid}


def _rule_fixture():
    raw = {"results": {"bindings": [
        b("Q10", "Q1860", "English", rank=PREF), b("Q10", "Q150", "French"),  # exactly one preferred
        b("Q11", "Q1860", "English"),
        b("Q12", "Q150", "French"), b("Q12", "Q188", "German"),  # none preferred: the override decides
        b("Q13", "Q652", "Italian", rank=PREF), b("Q13", "Q5146", "Portuguese", rank=PREF),  # two preferred
        b("Q14"),  # no P364
        b("Q15", "Q1860", "English", rank="http://wikiba.se/ontology#DeprecatedRank"), b("Q15", "Q7737", "Russian"),
        b("Q16", "Q1860", "English"),
    ]}}
    qids = {"tt1": ["Q10"], "tt2": ["Q11"], "tt3": ["Q12"], "tt4": ["Q13"], "tt5": ["Q14"], "tt6": ["Q15"],
            "tt7": ["Q16"]}
    overrides = {"tt1": ov("tt1", "Q150"), "tt3": ov("tt3", "Q188"), "tt4": ov("tt4", "Q5146")}
    return raw, qids, overrides


def test_preferred_rank_else_override():
    raw, qids, overrides = _rule_fixture()
    rows, report = w3.build_rows(qids, raw, overrides)
    chosen = {r[0]: r[6] for r in rows}
    # tt1's override says French; exactly one preferred value (English) wins.
    # tt3 has no preferred value, so the override (German) wins over the more frequent French.
    # tt4 has two preferred values, so the override (Portuguese) wins.
    assert chosen == {"tt1": "English", "tt2": "English", "tt3": "German", "tt4": "Portuguese", "tt5": "",
                      "tt6": "Russian", "tt7": "English"}
    assert [r["entity_id"] for r in report["without_p364"]] == ["tt5"]
    assert [r["entity_id"] for r in report["several_p364"]] == ["tt1", "tt3", "tt4"]
    assert report["deprecated_ignored"] == [{"entity_id": "tt6", "qid": "Q15", "deprecated": ["Q1860"]}]
    assert rows[0][3] == "Q150;Q1860"  # values sorted by QID number


def test_stops_when_several_values_have_no_override_row():
    raw, qids, overrides = _rule_fixture()
    del overrides["tt1"]
    with pytest.raises(w3.LanguageOverrideError, match="tt1: several P364 values and no row"):
        w3.build_rows(qids, raw, overrides)


def test_stops_when_override_qid_is_not_a_p364_value():
    raw, qids, overrides = _rule_fixture()
    overrides["tt3"] = ov("tt3", "Q999")
    with pytest.raises(w3.LanguageOverrideError, match="tt3: chosen_qid Q999 is not one of its P364 values"):
        w3.build_rows(qids, raw, overrides)


def test_language_labels_from_key_top_k():
    from scripts.analysis.lift_table import ep

    labels = {f"tt{i}": {"original_language": l} for i, l in enumerate("AAAABBBCCDEF")}
    labels["tt99"] = {}
    ids = sorted(labels)
    keep, y = ep.language_labels_from_key(ids, labels, key="original_language", top_k=3)
    assert keep.sum() == 12 and not keep[ids.index("tt99")]
    assert sorted(set(y)) == ["A", "B", "C", "Other"]
