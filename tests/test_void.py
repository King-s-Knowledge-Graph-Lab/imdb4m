from scripts.w7 import void_ttl
from _support import requires_files


@requires_files("results/v12_merge/stats/kg_stats_v1.2.json")
def test_committed_void_matches_stats():
    assert void_ttl.check(void_ttl.OUT, void_ttl.expected_values()) == []


@requires_files("results/v12_merge/stats/kg_stats_v1.2.json")
def test_void_render_is_stable(tmp_path):
    out = tmp_path / "void.ttl"
    out.write_text(void_ttl.render(void_ttl.expected_values(), "2026-11-08"), encoding="utf-8")
    assert void_ttl.check(out, void_ttl.expected_values()) == []


@requires_files("results/v12_merge/stats/kg_stats_v1.2.json")
def test_check_catches_a_wrong_count(tmp_path):
    values = void_ttl.expected_values()
    out = tmp_path / "void.ttl"
    out.write_text(void_ttl.render(dict(values, triples=values["triples"] + 1), "2026-11-08"), encoding="utf-8")
    assert any("triples" in p for p in void_ttl.check(out, values))


def test_void_states_the_v12_doi():
    from release.config import ZENODO_V12_VERSION_DOI

    text = void_ttl.OUT.read_text(encoding="utf-8")
    assert f"<https://doi.org/{ZENODO_V12_VERSION_DOI}> a void:Dataset" in text and "PENDING" not in text
