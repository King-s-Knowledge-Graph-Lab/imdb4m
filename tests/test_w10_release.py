"""W10 Parts E–G: the needles of the exclusion checks, the gold mapping, the regeneration helpers, the package
metadata and the edits of the public tree (no network, no real graph)."""
from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import pytest

from release import exclusion_check as ex
from release import make_bundle as mb
from release import text_needles as tn
from scripts.w10 import gold
from scripts.w10 import public_tree as pt
from scripts.w10.regenerate import clear_text_outputs

PUBLIC = Path(__file__).resolve().parents[2] / "imdb4m_public"
ORIGINAL = ("Two sisters inherit an old hotel on the coast and try to save it from ruin, "
            "while their \"friend\" Tom\\Jerry watches\nfrom the cliffs above the bay all summer long.")


@pytest.fixture
def private(tmp_path):
    root = tmp_path / "private"
    root.mkdir()
    (root / "mapping.json").write_text(json.dumps({"entries": [
        {"original": ORIGINAL, "new": "Two siblings receive a hotel...", "in_graph": True},
        {"original": "Short one", "new": "Brief", "in_graph": True}],
        "kept_shared": [{"original": "Official Trailer the movie trailer of the year and the best"}]}))
    (root / "pseudonyms.json").write_text(json.dumps({"entries": [
        {"username": "moviefan42", "label": "IMDb user 1", "language": None, "datatype": ""}]}))
    return root


def test_fragments_avoid_escaped_characters_and_are_spread():
    frags = tn.fragments_of(ORIGINAL)
    assert 1 <= len(frags) <= tn.FRAGMENTS_PER_TEXT and len(set(frags)) == len(frags)
    for f in frags:
        assert len(f) == tn.FRAGMENT_LEN and f in ORIGINAL
        assert not any(ch in f for ch in '"\\\n\t')
    assert tn.fragments_of("too short") == []
    assert len(tn.fragments_of("word " * 100)) == 1          # the evenly spaced windows are equal: kept once


def test_needles_skip_the_kept_shared_strings(private):
    n = tn.load_needles(private)
    assert n["usernames"] == ["moviefan42"]
    assert n["texts"] == 2 and n["texts_without_fragment"] == 1   # "Short one"
    assert not any("Official Trailer" in f for f in n["fragments"])
    assert tn.load_needles(private.parent / "nowhere") is None


def test_needles_skip_the_kept_header_and_the_short_texts(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    header = "Anna Weller. Actress: The Glass Harbour. "
    body = "She was born in Chicago, Illinois, to a family of steel company owners and musicians alike."
    (root / "mapping.json").write_text(json.dumps({"entries": [
        {"original": header + body, "new": header + "Born in Chicago...", "kept_prefix": header}],
        "kept_shared": [], "kept_short": [{"original": "A wonderful wonderful wonderful wonderful film"}]}))
    (root / "pseudonyms.json").write_text(json.dumps({"entries": []}))
    n = tn.load_needles(root)
    assert n["texts"] == 1 and n["fragments"] and all(f in body for f in n["fragments"])


def test_fragments_start_at_words_and_avoid_public_windows():
    text = "Rosa Lindqvist starred in The Harbour of Lanterns, Silver Ridge and Midnight Ferry before she moved away."
    new = "She starred in The Harbour of Lanterns, Silver Ridge and Midnight Ferry, then left."
    public = tn.public_windows([new])
    frags = tn.fragments_of(text, public=public)
    assert frags and all(f not in new for f in frags)
    assert all(text[text.index(f) - 1] == " " or text.index(f) == 0 for f in frags)
    assert tn.fragments_of("The Harbour of Lanterns, Silver Ridge and Midnight Ferry",
                           public=tn.public_windows(["in The Harbour of Lanterns, Silver Ridge and Midnight Ferry"])) == []


def test_build_avoids_graph_literals_and_is_used_by_load(tmp_path, private):
    caption = "Two sisters inherit an old hotel on the coast and try to save it"
    graph = tmp_path / "g.ttl"
    graph.write_text(f'<http://x/a> <http://schema.org/caption> "{caption}" .\n')
    before = tn.load_needles(private)
    assert any(f in caption for f in before["fragments"])
    info = tn.build(graph, private, ex._rg())
    assert info["fragment_count"] >= 1 and "fragments" not in info
    after = tn.load_needles(private)
    assert after["fragments"] and not any(f in caption for f in after["fragments"])
    assert after["graph_sha256"] == tn.file_sha256(graph)
    m = json.loads((private / "mapping.json").read_text())
    m["entries"][1]["new"] = "Brief!"
    (private / "mapping.json").write_text(json.dumps(m))
    assert tn.load_needles(private).get("graph_sha256") is None     # stale needles.json: recomputed


def make_package(root: Path, extra: dict) -> Path:
    (root / "kg").mkdir(parents=True)
    with gzip.open(root / "kg" / "graph.ttl.gz", "wt") as fh:
        fh.write('<https://www.imdb.com/title/tt0000002/> <http://schema.org/name> "Beta Story" .\n')
    (root / "README.md").write_text("A package.\n")
    for name, text in extra.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".gz"):
            with gzip.open(p, "wt") as fh:
                fh.write(text)
        else:
            p.write_text(text)
    return root


def run_ex(pkg, needles):
    return ex.run(pkg, fragments=[], reasoning_fragments=[], text_needles=needles)


def test_exclusion_check_finds_originals_and_usernames_without_printing_them(tmp_path, private):
    needles = tn.load_needles(private)
    assert run_ex(make_package(tmp_path / "clean", {"notes.csv": "user,score\nIMDb user 1,8\n"}), needles)["passed"]
    frag = tn.fragments_of(ORIGINAL)[1]
    turtle = '<x> <http://schema.org/abstract> "' + ORIGINAL.replace("\\", "\\\\").replace('"', '\\"').replace(
        "\n", "\\n") + '" .\n'
    rep = run_ex(make_package(tmp_path / "dirty", {"kg/other.ttl.gz": turtle,
                                                    "gold/answers.csv": "who,said\nmoviefan42,yes\n"}), needles)
    assert not rep["passed"]
    assert {h["file"] for h in rep["hits"]["original_text_fragment"]} == {"kg/other.ttl.gz"}
    assert rep["hits"]["username"] == [{"file": "gold/answers.csv", "match_sha256": tn.digest("moviefan42")}]
    dump = json.dumps(rep)
    assert "moviefan42" not in dump and frag not in dump


def test_usernames_match_whole_tokens_only(tmp_path, private):
    needles = tn.load_needles(private)
    rep = run_ex(make_package(tmp_path / "p", {"a.txt": "xmoviefan42 and moviefan421 are other people\n"}), needles)
    assert rep["passed"], rep["hits"]


def test_reviewed_username_hits_pass(tmp_path, private):
    (private / tn.REVIEWED_FILE).write_text(json.dumps([{"file": "a.txt", "username": "moviefan42"}]))
    rep = run_ex(make_package(tmp_path / "p", {"a.txt": "see moviefan42\n"}), tn.load_needles(private))
    assert rep["passed"] and len(rep["w10_text_needles"]["username_hits_reviewed"]) == 1


def test_exclusion_check_without_the_private_folder_reports_it(tmp_path, monkeypatch):
    monkeypatch.setenv(tn.PRIVATE_ENV, str(tmp_path / "none"))
    rep = ex.run(make_package(tmp_path / "p", {}), fragments=[], reasoning_fragments=[])
    assert rep["passed"] and rep["w10_text_needles"].startswith("not loaded")


def test_tree_hits(tmp_path, private):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "a.md").write_text(tn.fragments_of(ORIGINAL)[0] + " by moviefan42\n")
    (tmp_path / "t" / "b.py").write_text("x = 1\n")
    hits, info = tn.tree_hits(tmp_path / "t", ["a.md", "b.py"], ex._rg(), tn.load_needles(private))
    assert [h["file"] for h in hits["original_text_fragment"]] == ["a.md"]
    assert [h["file"] for h in hits["username"]] == ["a.md"]
    assert info["usernames"] == 1


def test_text_audit_classifies_columns_and_flags_text(tmp_path, private):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.w10.text_audit import audit, value_kind

    assert value_kind("https://www.imdb.com/title/tt0000001/") == "url"
    assert value_kind("tt0000001_synopsis.txt") == "file name"
    assert value_kind("BAAI/bge-large-en-v1.5") == "model id"
    assert value_kind("literal_0123456789abcdef") == "identifier"
    assert value_kind("a sentence with words") == "text"
    ok = tmp_path / "ok.parquet"
    pq.write_table(pa.table({"entity_id": ["tt1", "tt2"], "kg_uri": ["https://x/1", "https://x/2"],
                             "embedding": pa.FixedSizeListArray.from_arrays(pa.array([0.1, 0.2, 0.3, 0.4],
                                                                                     pa.float32()), 2)}), ok)
    bad = tmp_path / "bad.csv"
    bad.write_text("entity_id,comment\ntt1,moviefan42 liked this film a lot\ntt2,ok then\n")
    rep = audit({ok: "package/ok.parquet", bad: "results/bad.csv"}, tn.load_needles(private))
    assert rep["files"]["package/ok.parquet"]["columns"]["embedding"]["kind"] == "vector"
    assert not rep["files"]["package/ok.parquet"]["flagged"]
    assert rep["flagged"] == ["results/bad.csv"]
    assert rep["files"]["results/bad.csv"]["text_columns"] == ["comment"]
    assert rep["files"]["results/bad.csv"]["username"]["hits"] == 1
    assert "moviefan42" not in json.dumps(rep)


# -- gold ---------------------------------------------------------------------------------------------------------

GOLD = {"tt1": {gold.PLOT_Q: ["Plot one in the graph."], "Who directed the movie?": ["A B"]},
        "tt2": {gold.PLOT_Q: ["Plot two not in the graph."]},
        "tt3": {gold.PLOT_Q: ["Official Trailer"], "Who directed the movie?": ["C D"]}}


def test_gold_prepare_and_map():
    prep = gold.prepare(GOLD, {"Plot one in the graph.", "Official Trailer"})
    assert prep["texts"] == ["Plot two not in the graph."] and prep["originals_of_the_graph"] == 2
    new_of = {"Plot one in the graph.": "First plot, new.", "Plot two not in the graph.": "Second plot, new."}
    mapped = gold.map_gold(GOLD, new_of, kept={"Official Trailer"})
    assert mapped["tt1"][gold.PLOT_Q] == ["First plot, new."] and mapped["tt3"][gold.PLOT_Q] == ["Official Trailer"]
    ck = gold.map_checks(GOLD, mapped, set(new_of), {"Official Trailer"})
    assert ck == {"movies": 3, "q6_answers_changed": 2, "q6_answers_left_original": 0,
                  "other_answers_unchanged": True, "same_movies_and_questions": True}
    assert GOLD["tt1"][gold.PLOT_Q] == ["Plot one in the graph."]             # the input is not changed
    with pytest.raises(SystemExit, match="no paraphrase"):
        gold.map_gold(GOLD, {}, kept=set())


# -- regenerate -------------------------------------------------------------------------------------------------

def test_clear_text_outputs_clears_only_the_cells_that_show_text(private):
    needles = tn.load_needles(private)
    frag = tn.fragments_of(ORIGINAL)[0]
    nb = {"cells": [
        {"cell_type": "code", "execution_count": 1, "outputs": [{"output_type": "stream", "text": ["n = 1802289\n"]}]},
        {"cell_type": "code", "execution_count": 2, "outputs": [
            {"output_type": "execute_result", "data": {"text/plain": [f"'{frag}...'"]}}]},
        {"cell_type": "code", "execution_count": 3, "outputs": [{"output_type": "stream", "text": "by moviefan42\n"}]},
        {"cell_type": "markdown", "source": ["# Title"]}]}
    assert clear_text_outputs(nb, needles) == [1, 2]
    assert nb["cells"][0]["outputs"] and not nb["cells"][1]["outputs"] and nb["cells"][1]["execution_count"] is None


# -- package ----------------------------------------------------------------------------------------------------

def test_zenodo_description_has_the_licence_statement():
    d = mb.zenodo_metadata()["metadata"]
    assert f"<p><strong>Licence.</strong> {mb.LICENCE_STATEMENT}</p>" in d["description"]
    assert d["license"] == "cc-by-nc-4.0"
    assert "its free texts are paraphrases generated for IMDB4M" in mb.LICENCE_STATEMENT


LICENCE_FACTS = ("The content of the graph belongs to IMDb and is shared for non-commercial research",
                 "paraphrases generated for IMDB4M, and the review authors are pseudonymised",
                 "trained models, annotations and gold standard", "released under CC BY-NC 4.0, as they are derived "
                 "from IMDb content", "is released under the MIT licence", "Images, videos and recordings are "
                 "referenced by URL and remain the property of their owners", "To request the removal of an entity, "
                 "a text or a link, open an issue")


def test_public_licence_paragraph_states_the_facts_of_the_zenodo_description():
    for text in (mb.LICENCE_STATEMENT, " ".join(pt.LICENCE_PARAGRAPH.split())):
        for fact in LICENCE_FACTS:
            assert fact in " ".join(text.split()), fact
    assert pt.LICENCE_PARAGRAPH.startswith("**Licence.** ") and "(`LICENSE`)" in pt.LICENCE_PARAGRAPH


def test_package_licence_texts():
    from pathlib import Path

    lic = (Path(mb.__file__).parent / "LICENSE_bundle.md").read_text()
    heads = [l for l in lic.splitlines() if l.startswith("## ")]
    assert heads == ["## 1. Ownership", "## 2. Derived material: CC BY-NC 4.0", "## 3. Code: MIT",
                     "## 4. Removal requests", "## 5. Wikidata", "## 6. Media", "## 7. Pre-trained models",
                     "## 8. No warranty"]
    assert "CC0 1.0" in lic and "No image, video or audio file is redistributed" in lic
    readme = (Path(mb.__file__).parent / "README_bundle.md").read_text()
    s7 = readme[readme.index("## 7. Licences"):readme.index("## 8. Citation")]
    assert "released under the MIT licence" in s7 and "CC BY-NC 4.0" in s7 and "pseudonymised" in s7


def test_stats_comparison_skips_runtimes_and_reports_text_lengths():
    from scripts.w10.regenerate import compare_stats

    old = {"a.count": 5, "b.exact": 0.016846106458988454, "b.exact_seconds": 239.0,
           "kg_statistics_raw.corner_cases.long_literals": 266}
    new = {**old, "b.exact": 0.016846106458988482, "b.exact_seconds": 266.0,
           "kg_statistics_raw.corner_cases.long_literals": 276}
    rep = compare_stats(old, new)
    assert rep["ok"] and rep["compared"] == 3 and list(rep["text_length_statistics"]) == [
        "kg_statistics_raw.corner_cases.long_literals"]
    assert not compare_stats(old, {**new, "a.count": 6})["ok"]
    assert not compare_stats(old, {**new, "b.exact": 0.0169})["ok"]


def test_plot_item_count_follows_its_commas(tmp_path):
    gold_q = {"tt1": {gold.PLOT_Q: "A quiet clerk, a stolen map, a long road.", "Who directed it?": "Ada Brink"}}
    pred_q = {"tt1": {gold.PLOT_Q: ["A quiet clerk, a stolen map, a long road."], "Who directed it?": ["Ada Brink"]}}
    gp, pp_ = tmp_path / "g.json", tmp_path / "p.json"
    gp.write_text(json.dumps(gold_q))
    pp_.write_text(json.dumps(pred_q))
    split, one = gold.item_counts(pp_, gp), gold.item_counts(pp_, gp, plot_unsplit=True)
    assert split["plot_gold_items"] == 3 and split["gold_items"] == 4
    assert one["plot_gold_items"] == 1 and one["gold_items"] == 2 and one["f1_exact"] == 1.0


def test_w10_package_files_replace_the_gold_and_the_shacl_run(tmp_path):
    from scripts.w10.package import repo_files

    files = repo_files(tmp_path / "shacl")
    assert files["gold/QA_gold.json"].name == "QA_gold_mapped.json"
    assert files["shapes/summary.csv"] == tmp_path / "shacl" / "summary.csv"
    assert set(files) == set(mb.V12_REPO_FILES)


# -- public tree ------------------------------------------------------------------------------------------------

@pytest.fixture
def public_copy(tmp_path):
    if not (PUBLIC / "reproduce" / "package.py").exists():
        pytest.skip("no public tree next to the repository")
    if pt.OLD_SHA not in (PUBLIC / "reproduce" / "package.py").read_text():
        pytest.skip("the public tree has the W10 edits already (these tests edit the W9 tree)")
    dst = tmp_path / "public"
    for rel in ("README.md", "LICENSE", "reproduce/package.py", "reproduce/README.md", "reproduce/build_expected.py",
                "tests/test_reproduce_compare.py", "release/public_check.py"):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PUBLIC / rel, dst / rel)
    return dst


def test_public_gold_becomes_the_mapped_gold(tmp_path, monkeypatch):
    mapped = tmp_path / "mapped.json"
    mapped.write_text('{"tt1": {"What is the plot of the movie?": "A new text."}}\n')
    monkeypatch.setattr(pt, "MAPPED_GOLD", mapped)
    public = tmp_path / "public"
    assert pt.copy_mapped_gold(public) == "no QA/ in the public tree"
    (public / "QA").mkdir(parents=True)
    (public / pt.PUBLIC_GOLD).write_text('{"tt1": {"What is the plot of the movie?": "The original."}}\n')
    assert pt.copy_mapped_gold(public).startswith("replaced")
    assert (public / pt.PUBLIC_GOLD).read_bytes() == mapped.read_bytes()
    assert pt.copy_mapped_gold(public) == "already the mapped gold"


def test_public_tree_edits_are_exact_and_idempotent(public_copy):
    new = "ab" * 32
    r1 = pt.edit_reproduce(public_copy, new)
    assert r1["reproduce/package.py"] == "graph SHA-256"
    assert f'GRAPH_SHA256 = "{new}"' in (public_copy / "reproduce/package.py").read_text()
    assert 'startswith("abababab")' in (public_copy / "tests/test_reproduce_compare.py").read_text()
    be = (public_copy / "reproduce/build_expected.py").read_text()
    assert pt.NOT_REPRODUCED_PY in be
    compile(be, "build_expected.py", "exec")
    rd = (public_copy / "reproduce/README.md").read_text()
    assert pt.NOT_REPRODUCED_MD in rd and pt.OLD_SHA not in rd
    r2 = pt.edit_reproduce(public_copy, new)
    assert set(r2.values()) == {"already done"}
    assert (public_copy / "reproduce/build_expected.py").read_text() == be

    pt.edit_readme(public_copy)
    readme = (public_copy / "README.md").read_text()
    assert pt.LICENCE_PARAGRAPH in readme and pt.NEW_BADGE in readme and "\nCC BY-NC 4.0\n" not in readme
    pt.edit_readme(public_copy)
    assert (public_copy / "README.md").read_text() == readme

    res = pt.edit_public_check(public_copy)
    assert set(res.values()) == {"edited"}
    src = (public_copy / "release/public_check.py").read_text()
    compile(src, "public_check.py", "exec")
    assert "tree_hits(root, text_files, ex._rg())" in src and '"w10_text_needles": w10_info' in src
    assert set(pt.edit_public_check(public_copy).values()) == {"already done"}


def test_public_new_files_are_numbers_only_results_and_code():
    ok = ("scripts/w10/paraphrase.py", "release/text_needles.py", "tests/test_w10_resume.py",
          "results/w10/paraphrase_stats.csv", "results/w10/README.md", "results/w10/qa/qa_summary.json")
    bad = ("results/w10/run_manifest_paraphrase.json", "results/w10/QA_gold_mapped.json", "results/w10/qa/qa_kg_w10.json",
           "results/w10/pilot/run_manifest.json", "results/w10/text_audit.json", "results/w10/cq/cq_empty_pairs.csv")
    assert all(any(rx.match(f) for rx in pt.PUBLIC_NEW) for f in ok)
    assert not any(any(rx.match(f) for rx in pt.PUBLIC_NEW) for f in bad)


def _fake_check(code: str):
    import sys
    return [sys.executable, "-c", "import json, sys; report = sys.argv[-1]\n" + code]


STALE = {"passed": True, "files": 9, "bytes": 9, "hits": {}}


@pytest.mark.parametrize("code, passed", [
    ("sys.exit(1)", False),
    ("pass", False),
    ("json.dump({'passed': True, 'files': 1, 'bytes': 2, 'hits': {'x': []}}, open(report, 'w')); sys.exit(1)", False),
    ("json.dump({'passed': False, 'files': 1, 'bytes': 2, 'hits': {'x': [1]}}, open(report, 'w'))", False),
    ("json.dump({'passed': True, 'files': 1, 'bytes': 2, 'hits': {'x': []}}, open(report, 'w'))", True),
])
def test_public_check_never_reads_an_earlier_report(tmp_path, code, passed):
    report = tmp_path / "public_check_report.json"
    report.write_text(json.dumps(STALE))
    res = pt.run_public_check(_fake_check(code) + [str(report)], report, tmp_path)
    assert res["passed"] is passed
    assert res.get("files") != STALE["files"]
    if not report.exists():
        assert res["error"] == "release.public_check wrote no report"


def test_check_fails_when_public_check_fails(tmp_path, monkeypatch):
    private = tmp_path / "private"
    monkeypatch.setenv(pt.c.PRIVATE_ENV, str(private))
    monkeypatch.setattr(pt.c, "RESULTS", tmp_path / "results")
    pt.c.write_marker("public_update", {"ok": True}, private)
    pt.c.write_marker("public_check", {"ok": True}, private)
    (private / "public_check_report.json").write_text(json.dumps(STALE))
    real_run = pt.subprocess.run

    def run(cmd, **kw):
        if cmd[1:3] == ["-m", "release.public_check"]:
            return real_run(_fake_check("sys.exit(2)"), **kw)
        if cmd[1:3] == ["-m", "pytest"]:
            return real_run(_fake_check("print('1 passed')"), **kw)
        return real_run(cmd, **kw)

    monkeypatch.setattr(pt.subprocess, "run", run)
    public = tmp_path / "public"
    public.mkdir()
    args = type("A", (), {"public": public, "synopses": tmp_path / "none", "sheet": tmp_path / "none"})()
    assert pt.cmd_check(args, private) == 1
    assert pt.c.read_marker("public_check", private) is None
    saved = json.loads((tmp_path / "results/public_tree.json").read_text())["check"]["public_check"]
    assert saved["exit"] == 2 and saved["passed"] is False
