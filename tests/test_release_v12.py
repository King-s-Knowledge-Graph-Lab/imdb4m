"""The v1.2 Zenodo package: exclusion check (both layouts), embedding file plan, Zenodo metadata."""
from __future__ import annotations

import gzip
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from release import config as cfg
from release import exclusion_check as ex
from release import make_bundle as mb
from release import restore_layout as rl
from _support import requires_files

SYNOPSIS = ("Ex-fighter pilot Ted Striker is a traumatized war veteran turned taxi driver who has been unable to "
            "hold down a responsible job because of his neurotic fear of flying.")
REASONING = ("Candidate 2 is selected as the best match primarily because it is the most popular and widely "
             "recognized version of the piece among the given options.")


@pytest.fixture(autouse=True)
def no_private_text_needles(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("IMDB4M_TEXT_SUBSTITUTION_DIR", str(tmp_path_factory.mktemp("no_w10_private")))


@pytest.fixture
def fragments():
    return ex.synopsis_fragments_from({"tt0080339": SYNOPSIS})


def clean_package(root):
    (root / "kg").mkdir(parents=True)
    with gzip.open(root / "kg/graph.ttl.gz", "wt") as fh:
        fh.write('<https://www.imdb.com/title/tt0080339/> <http://schema.org/name> "Airplane!" .\n')
    (root / "embeddings").mkdir()
    pq.write_table(pa.table({"entity_id": ["tt0080339"], "filename": ["tt0080339_synopsis.txt"],
                             "embedding": [[1.0, 0.0]]}), root / "embeddings/t.parquet")
    (root / "README.md").write_text("See https://www.imdb.com/.\n")
    return root


def test_clean_package_passes(tmp_path, fragments):
    report = ex.run(clean_package(tmp_path), fragments)
    assert report["passed"], report["hits"]


@pytest.mark.parametrize("make,key", [
    (lambda r: (r / "clip.wav").write_bytes(b"RIFF"), "path"),
    (lambda r: (r / "embedding_metadata.ttl").write_text("x"), "path"),
    (lambda r: (r / "best-loss-model.pt").write_bytes(b""), "path"),
    (lambda r: (r / "annotation_kit/_private_do_not_share").mkdir(parents=True)
     or (r / "annotation_kit/_private_do_not_share/a.csv").write_text("a\n1\n"), "path"),
    (lambda r: (r / "cq/__pycache__").mkdir(parents=True) or (r / "cq/__pycache__/x.txt").write_text(""), "path"),
    (lambda r: pq.write_table(pa.table({"entity_id": ["tt1"], "text": ["short"]}), r / "embeddings/x.parquet"),
     "field"),
    (lambda r: (r / "notes.md").write_text("http://imdb4m.org/embedding/x\n"), ex.D18_STRING),
    (lambda r: (r / "x.json").write_text(json.dumps({"plot": SYNOPSIS[10:100]})), "synopsis_fragment"),
    (lambda r: (r / "zenodo_metadata.json").write_text("{}"), "path"),
    (lambda r: (r / "README.md").write_text("## 9. Note for the maintainer\nUpload ...\n"), "upload_note"),
    (lambda r: (r / "annotation_kit__x.csv").write_text("a\n1\n"), "path"),
    (lambda r: (r / "annotator2_tools").mkdir() or (r / "annotator2_tools/controller.py").write_text(""), "path"),
    (lambda r: (r / ".browser_profile").mkdir() or (r / ".browser_profile/Cookies.txt").write_text(""), "path"),
    (lambda r: (r / "C_clips__readme.txt").write_text(""), "path"),
    (lambda r: (r / "listening_ui.md").write_text(""), "path"),
    (lambda r: (r / "W2_annotatorx.csv").write_text("a\n1\n"), "path"),
    (lambda r: (r / "gold/w6").mkdir(parents=True) or (r / "gold/w6/notes.md").write_text("judged by Annotatorx\n"),
     "annotator_name"),
    (lambda r: (r / "gold__w6__notes.md").write_text("judged by annotatorx\n"), "annotator_name"),
    (lambda r: (r / "gold.csv").write_text("track,comments\nx,Reasoning: candidate 2\n"), "llm_reasoning"),
    (lambda r: (r / "gold.csv").write_text(f"track,comments\nx,{REASONING[5:90]}\n"), "llm_reasoning"),
])
def test_forbidden_content_is_found(tmp_path, monkeypatch, fragments, make, key):
    monkeypatch.setenv(ex.ANNOTATOR_NAMES_ENV, "Annotatorx")
    root = clean_package(tmp_path)
    make(root)
    report = ex.run(root, fragments, reasoning_fragments=ex.synopsis_fragments_from({"0": REASONING}))
    assert not report["passed"] and report["hits"][key]


def test_json_text_keys_and_files_without_suffix(tmp_path, fragments):
    root = clean_package(tmp_path)
    (root / "report.json").write_text(json.dumps({"by_source": {"synopsis": {"texts": 368}}}))
    (root / "evaluation").mkdir()
    (root / "evaluation/SHA256SUMS").write_text("abc  t.parquet\n")
    assert ex.run(root, fragments)["passed"]
    (root / "report.json").write_text(json.dumps({"rows": [{"synopsis": "short"}]}))
    assert ex.run(root, fragments)["hits"]["field"] == [{"file": "report.json", "fields": ["synopsis"]}]
    (root / "report.json").unlink()
    (root / "evaluation__SHA256SUMS").write_text(SYNOPSIS + "\n")
    report = ex.run(root, fragments)
    assert not report["hits"]["unscannable"] and report["hits"]["synopsis_fragment"]


def test_w6_files_pass(tmp_path, fragments):
    root = clean_package(tmp_path)
    (root / "gold/w6").mkdir(parents=True)
    (root / "gold/w6/person_audio_listening.csv").write_text("sample_no,annotator1,annotator2\n1,music,music\n")
    (root / "gold/w6/README.md").write_text("Annotator 1 and annotator 2 judged the links.\n")
    report = ex.run(root, fragments, reasoning_fragments=ex.synopsis_fragments_from({"0": REASONING}))
    assert report["passed"], report["hits"]


@requires_files("reports/validation/soundtrack_links.xlsx")
def test_reasoning_fragments_come_from_the_comments_column():
    frags = ex.llm_reasoning_fragments()
    assert frags and all(len(f) == ex.FRAGMENT_LEN for f in frags)
    assert any("Candidate" in f for f in frags)


def test_manifest_must_list_every_file(tmp_path, fragments):
    root = clean_package(tmp_path)
    (root / "MANIFEST.sha256").write_text("# header\n#> 1  README.md\nabc  README.md\n#> 1  gone.csv\nabc  gone.csv\n")
    report = ex.run(root, fragments, content=False)
    assert {(h["file"], h["issue"]) for h in report["hits"]["manifest"]} == {
        ("kg/graph.ttl.gz", "not in MANIFEST.sha256"), ("embeddings/t.parquet", "not in MANIFEST.sha256"),
        ("gone.csv", "listed but missing")}


def _manifest(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    lines = ["# header"]
    for p in files:
        rel = p.relative_to(root).as_posix()
        lines += [f"#> {p.stat().st_size}  {rel}", f"{rl.sha256(p)}  {rl.flat_name(rel)}"]
    (root / rl.MANIFEST).write_text("\n".join(lines) + "\n")
    return files


def test_both_layouts_pass_with_the_manifest(tmp_path, fragments):
    root = clean_package(tmp_path / "folders")
    files = _manifest(root)
    flat = tmp_path / "flat"
    flat.mkdir()
    for p in [*files, root / rl.MANIFEST]:
        (flat / rl.flat_name(p.relative_to(root).as_posix())).write_bytes(p.read_bytes())
    for folder, layout in ((root, "folders"), (flat, "flat")):
        report = ex.run(folder, fragments)
        assert report["passed"] and report["layout"] == layout, report["hits"]
    (flat / "extra.csv").write_text("a\n1\n")
    assert ex.run(flat, fragments)["hits"]["manifest"] == [{"file": "extra.csv", "issue": "not in MANIFEST.sha256"}]


@pytest.mark.parametrize("folder", ["__pycache__", "kg", ".ipynb_checkpoints"])
def test_any_subfolder_fails_the_flat_layout(tmp_path, monkeypatch, fragments, folder, capsys):
    root = clean_package(tmp_path / "folders")
    files = _manifest(root)
    flat = tmp_path / "flat"
    flat.mkdir()
    for p in [*files, root / rl.MANIFEST]:
        (flat / rl.flat_name(p.relative_to(root).as_posix())).write_bytes(p.read_bytes())
    (flat / folder).mkdir()
    report = ex.run(flat, fragments)
    assert report["layout"] == "flat" and not report["passed"]
    assert [h["folder"] for h in report["hits"]["subfolder"]] == [folder]
    assert report["hits"]["manifest"] == []
    assert ex.run(flat, fragments, layout="flat")["hits"]["subfolder"]
    (flat / folder / "x.pyc").write_bytes(b"\0")
    monkeypatch.setattr(ex, "synopsis_fragments", lambda *a, **k: list(fragments))
    assert ex.main([str(flat), "--layout", "flat"]) == 1
    assert f"subfolder in the flat layout: {folder}/" in capsys.readouterr().out
    assert ex.run(root, fragments, layout="folders")["hits"]["subfolder"] == []


@requires_files("results/v12_merge/embeddings_manifest.json")
def test_embedding_plan_matches_the_step6_manifest():
    step6 = json.loads(cfg.V12_EMBED_MANIFEST.read_text())["files"]
    expected = mb.v12_expected_files()
    plan = mb.v12_embedding_plan(cfg.V12_EMBED_DIR)
    assert set(plan.values()) <= set(expected)
    left_out = set(step6) - set(plan.values())
    assert left_out == {"alignment_report.json", "text/embed_progress.json", "text/text_sources.json",
                        "text/text_windows.json"}
    assert sum(v.startswith("embeddings/kg/") for v in plan) == 37
    yearmasked = {k: v for k, v in plan.items() if v.startswith("text_yearmasked/")}
    assert yearmasked == {"embeddings/text_yearmasked/text_embeddings.parquet": "text_yearmasked/text_embeddings.parquet",
                          "embeddings/text_yearmasked/embeddings.h5": "text_yearmasked/embeddings.h5"}
    assert expected["text_yearmasked/text_embeddings.parquet"]["sha256"].startswith("c4134ed4")


def test_package_ships_w6_and_analysis_inputs_v2_but_not_the_reasoning_sheet():
    files = set(mb.V12_REPO_FILES)
    assert "gold/soundtrack_links.xlsx" not in files
    assert sum(f.startswith("gold/w6/") for f in files) == 7
    assert sum(f.startswith("evaluation/analysis_inputs_v2/") for f in files) == 6


@requires_files("results/w6", "results/v12_merge/analysis_inputs_v2")
def test_package_files_exist_in_the_experiment_repository():
    assert all(p.exists() for p in mb.V12_REPO_FILES.values())


def test_zenodo_creators_and_code_repository():
    m = mb.zenodo_metadata()["metadata"]
    kcl = "Department of Informatics, King's College London, United Kingdom"
    assert m["creators"] == [
        {"name": "Reklos, Ioannis", "affiliation": kcl, "orcid": "0000-0002-2747-579X"},
        {"name": "de Berardinis, Jacopo",
         "affiliation": "School of Computer Science and Informatics, University of Liverpool, United Kingdom",
         "orcid": "0000-0001-6770-1969"},
        {"name": "Simperl, Elena", "affiliation": kcl, "orcid": "0000-0003-1722-947X"},
        {"name": "Meroño-Peñuela, Albert", "affiliation": kcl, "orcid": "0000-0003-4646-5842"},
    ]
    assert cfg.GITHUB_REPO == "https://github.com/King-s-Knowledge-Graph-Lab/imdb4m"
    assert {"identifier": cfg.GITHUB_REPO, "relation": "isSupplementTo", "scheme": "url",
            "resource_type": "software"} in m["related_identifiers"]
    assert mb._citation(m).startswith("Ioannis Reklos, Jacopo de Berardinis, Elena Simperl, Albert Meroño-Peñuela.")


def test_zenodo_metadata_is_a_new_version_of_v11():
    m = mb.zenodo_metadata()["metadata"]
    assert m["title"] == cfg.ARTICLE_TITLE and m["version"] == "1.2"
    assert m["doi"] == cfg.ZENODO_V12_VERSION_DOI == "10.5281/zenodo.24309527"
    assert {"identifier": cfg.ZENODO_V11_VERSION_DOI, "relation": "isNewVersionOf", "scheme": "doi",
            "resource_type": "dataset"} in m["related_identifiers"]
