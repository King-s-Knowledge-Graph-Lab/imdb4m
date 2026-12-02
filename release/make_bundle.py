"""Assemble the final release bundle.

Copies the IMDB4M code/KG artefacts into
``release_output/imdb4m-release-v1/`` and emits ``MANIFEST.sha256``
listing every file's SHA-256 digest, filesize, and relative path.  Also
generates a top-level ``README.md`` / ``LICENSE`` for the bundle
(populated from templates under :mod:`release`) and an empty
``embeddings_output/`` directory with a placeholder README that points
to the Zenodo deposit hosting the actual vectors.

The embedding parquet/HDF5 tables are **not** included here — they live on Zenodo at
``10.5281/zenodo.20057840`` and are several orders of magnitude too
large for git/GitHub-Releases distribution.

Layout produced::

    imdb4m-release-v1/
    ├── kg/                       cleaned KG TTL + side-graph of removed media triples
    ├── embeddings_output/        empty; user drops Zenodo files here
    │   └── README.md             instructions pointing at Zenodo
    ├── alignment_report.json
    ├── README.md
    ├── LICENSE.md
    └── MANIFEST.sha256

Source files that are missing on disk are skipped with a warning rather
than aborting the run, so a partially-produced bundle is still useful
for inspection (the manifest will only list what was actually copied).

v1.2 Zenodo package (W7 handover, Section 7)::

    python -m release.make_bundle --v1.2 [--embeddings <dir>] [--package-dir release/v1.2] [--copy]

assembles ``release/v1.2/`` (``kg/``, ``embeddings/``, ``gold/``, ``cq/``,
``shapes/``, ``evaluation/`` and the root files), checks every embedding file
against ``results/v12_merge/embeddings_manifest.json``, writes the Zenodo
metadata to ``release/zenodo_metadata_v1.2.json`` (outside the package), runs
:mod:`release.exclusion_check` and, only if it passes, writes
``MANIFEST.sha256``. Here nothing is skipped: a missing or mismatching input
stops the run. Embedding files are hard-linked from ``--embeddings`` (same
bytes, no extra disk space) unless ``--copy`` is given.

Zenodo keeps no folders, so the upload is ``release/v1.2_flat/``: the same
files hard-linked under flat names (``/`` becomes ``__``, e.g.
``embeddings__image__image_embeddings.parquet``). ``MANIFEST.sha256`` names
each file twice: ``#> <bytes>  <path>`` (a comment for ``sha256sum``) and then
``<sha256>  <flat name>``, so ``sha256sum -c MANIFEST.sha256`` works on the
download as it is and ``restore_layout.py`` (at the package root) moves the
files back into the folder layout. The exclusion check runs on both layouts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from . import config as cfg

logger = logging.getLogger(__name__)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


ZENODO_DOI = cfg.ZENODO_V12_VERSION_DOI
ZENODO_URL = cfg.ZENODO_V12_URL

EMBEDDINGS_OUTPUT_README = f"""# embeddings_output/

This directory is intentionally empty in the IMDB4M release bundle.

The pre-computed embedding tables, the master HDF5 file
(``embeddings.h5``) and the per-variant RotatE training manifests live
on Zenodo:

  {ZENODO_URL}
  (DOI: {ZENODO_DOI})

Download every file of that record into one folder and restore its
folder layout (Zenodo keeps flat file names)::

    pip install zenodo_get
    zenodo_get {ZENODO_DOI} -o imdb4m_v1.2/
    cd imdb4m_v1.2 && python restore_layout.py && python restore_layout.py --check

The project code reads the v1.2 tables from ``embeddings_output/v1.2/``:
copy (or link) the contents of the deposit's ``embeddings/`` folder there
(``embeddings/image/`` becomes ``embeddings_output/v1.2/image/``, and so on).
"""


def _build_plan(bundle_dir: Path) -> List[Tuple[Path, Path]]:
    kg_dir = bundle_dir / "kg"
    doc_dir = bundle_dir

    plan: List[Tuple[Path, Path]] = [
        (cfg.PRUNED_KG, kg_dir / cfg.PRUNED_KG.name),
        (cfg.FAILED_KG, kg_dir / cfg.FAILED_KG.name),
        (cfg.ALIGNMENT_REPORT,    doc_dir / "alignment_report.json"),
        (Path(__file__).parent / "README_bundle.md",  doc_dir / "README.md"),
        (Path(__file__).parent / "LICENSE_bundle.md", doc_dir / "LICENSE.md"),
    ]
    return plan


def _write_embeddings_output_placeholder(bundle_dir: Path) -> Path:
    """Create an empty ``embeddings_output/`` with a Zenodo-pointer README.

    The bundle deliberately ships an empty directory so users have a
    well-known drop-zone for the files they download from Zenodo.
    """
    target = bundle_dir / "embeddings_output"
    target.mkdir(parents=True, exist_ok=True)
    readme = target / "README.md"
    readme.write_text(EMBEDDINGS_OUTPUT_README, encoding="utf-8")
    return readme


def run(
    bundle_dir: Path = cfg.BUNDLE_DIR,
    manifest_path: Path | None = None,
) -> Dict[str, Path]:
    bundle_dir.mkdir(parents=True, exist_ok=True)

    plan = _build_plan(bundle_dir)

    copied: List[Path] = []
    skipped: List[Path] = []
    for src, dst in plan:
        if not src.exists():
            logger.warning("Missing artefact: %s — skipping", src)
            skipped.append(src)
            continue
        _copy(src, dst)
        copied.append(dst)
        logger.info("bundled: %s → %s", src.name, dst.relative_to(bundle_dir))

    placeholder = _write_embeddings_output_placeholder(bundle_dir)
    copied.append(placeholder)
    logger.info(
        "embeddings_output/ placeholder written: %s",
        placeholder.relative_to(bundle_dir),
    )

    manifest_path = manifest_path or (bundle_dir / "MANIFEST.sha256")
    logger.info("Computing SHA-256 manifest → %s", manifest_path)
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("# IMDB4M Release Manifest\n")
        f.write("# <sha256>  <bytes>  <path>\n")
        for p in sorted(copied):
            if p == manifest_path:
                continue
            digest = _sha256(p)
            rel = p.relative_to(bundle_dir)
            f.write(f"{digest}  {p.stat().st_size}  {rel}\n")

    logger.info(
        "Bundle ready at %s (copied=%d, skipped=%d)",
        bundle_dir, len(copied), len(skipped),
    )
    return {"bundle": bundle_dir, "manifest": manifest_path}


# ---------------------------------------------------------------------------
# v1.2 Zenodo package
# ---------------------------------------------------------------------------

V12_MEDIA = {
    "image": ("image_embeddings.parquet", "embeddings.h5"),
    "video": ("video_embeddings.parquet", "embeddings.h5"),
    "audio": ("audio_embeddings.parquet", "embeddings.h5"),
    "text": ("text_embeddings.parquet", "embeddings.h5"),
    "person_audio": ("person_audio_embeddings.parquet", "embeddings.h5"),
}
V12_YEARMASKED = "text_yearmasked"
V12_KG_VARIANTS = ("full", "genre", "rating", "decade", "language", "all-labels", "person-labels")
V12_REPO_FILES = {
    "kg/imdb_kg_v1.2.ttl.gz": cfg.V12_KG_DIR / "imdb_kg_v1.2.ttl.gz",
    "kg/sameas_mappings_v1.2.ttl": cfg.V12_KG_DIR / "sameas_mappings_v1.2.ttl",
    "kg/void.ttl": cfg.PROJECT_ROOT / "void.ttl",
    "gold/QA_gold.json": cfg.PROJECT_ROOT / "QA" / "QA_gold.json",
    **{f"gold/w6/{name}": cfg.V12_W6_DIR / name
       for name in ("README.md", "soundtrack_links_judgements.csv", "context_tier_facts.csv",
                    "person_audio_listening.csv", "gold_error_classes.csv", "agreement.json", "run_manifest.json")},
    "cq/sparql_queries.txt": cfg.PROJECT_ROOT / "QA" / "sparql_queries.txt",
    "cq/questions.txt": cfg.PROJECT_ROOT / "QA" / "questions.txt",
    "cq/expected_counts.csv": cfg.PROJECT_ROOT / "cq_tests" / "expected_counts.csv",
    "cq/conftest.py": cfg.PROJECT_ROOT / "cq_tests" / "conftest.py",
    "cq/cq_queries.py": cfg.PROJECT_ROOT / "cq_tests" / "cq_queries.py",
    "cq/test_cqs.py": cfg.PROJECT_ROOT / "cq_tests" / "test_cqs.py",
    "kg/country_mappings.csv": cfg.PROJECT_ROOT / "results" / "country_rename" / "mapping.csv",
    "shapes/imdb4m_shapes.ttl": cfg.PROJECT_ROOT / "shapes" / "imdb4m_shapes.ttl",
    "shapes/summary.csv": cfg.PROJECT_ROOT / "results" / "shacl" / "2026-11-23" / "summary.csv",
    "shapes/README.md": cfg.PROJECT_ROOT / "results" / "shacl" / "2026-11-23" / "README.md",
    "shapes/validate.py": cfg.PROJECT_ROOT / "scripts" / "shacl" / "validate.py",
    "evaluation/README.md": Path(__file__).parent / "README_evaluation.md",
    "evaluation/movies/pool.csv": cfg.PROJECT_ROOT / "results" / "w3" / "pool.csv",
    "evaluation/movies/labels/wikidata_p364_raw.json": cfg.PROJECT_ROOT / "results/w3/labels/wikidata_p364_raw.json",
    "evaluation/movies/labels/language_labels.csv": cfg.PROJECT_ROOT / "results/w3/labels/language_labels.csv",
    "evaluation/movies/labels/language_overrides.csv": cfg.PROJECT_ROOT / "results/w3/labels/language_overrides.csv",
    "evaluation/persons/pool.csv": cfg.PROJECT_ROOT / "results" / "w4_person_lift" / "pool.csv",
    "evaluation/persons/labels/wikidata_raw.json": cfg.PROJECT_ROOT / "results/w4_person_lift/labels/wikidata_raw.json",
    "evaluation/persons/labels/person_labels.csv": cfg.PROJECT_ROOT / "results/w4_person_lift/labels/person_labels.csv",
    **{f"evaluation/analysis_inputs_v2/{name}": cfg.V12_ANALYSIS_INPUTS_V2 / name
       for name in ("README.md", "seed_movie_embeddings.parquet", "person_embeddings.parquet", "yearmask_report.json",
                    "SHA256SUMS", "run_manifest.json")},
    "LICENSE.md": Path(__file__).parent / "LICENSE_bundle.md",
    "CHANGELOG.md": cfg.PROJECT_ROOT / "CHANGELOG.md",
    "restore_layout.py": Path(__file__).parent / "restore_layout.py",
}
CONTENTS_MARKER = "{{CONTENTS}}"
MANIFEST_HEADER = f"""\
# IMDB4M v1.2 Zenodo package manifest ({cfg.ZENODO_V12_VERSION_DOI})
# sha256sum format: in the folder of the downloaded files, `sha256sum -c MANIFEST.sha256`.
# Each line "<sha256>  <Zenodo file name>" is preceded by "#> <bytes>  <path in the folder layout>";
# `python restore_layout.py` moves every file to that path.
"""

_digests: Dict[Tuple[int, int, int, int], str] = {}


def _sha256_cached(path: Path) -> str:
    """SHA-256 of ``path``, computed once per inode (hard links share it)."""
    st = path.stat()
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in _digests:
        _digests[key] = _sha256(path)
    return _digests[key]


def v12_embedding_plan(embed_dir: Path) -> Dict[str, str]:
    """``{package path: path relative to embed_dir}`` for every embedding file of the package."""
    plan = {f"embeddings/{m}/{name}": f"{m}/{name}" for m, names in V12_MEDIA.items() for name in names}
    suffixes = ["", *(f"_heldout_{v.replace('-', '_')}" for v in V12_KG_VARIANTS[1:])]
    kg_files = [f"kg{s}_embeddings.parquet" for s in suffixes] + [f"kg{s}_pykeen_entities.parquet" for s in suffixes]
    kg_files += [f"kg_rotate_{v.replace('-', '_')}_manifest.json" for v in V12_KG_VARIANTS]
    kg_files += [f"kg_rotate_models/{v}/{f}" for v in V12_KG_VARIANTS
                 for f in ("trained_model_state_dict.pt", "training_summary.json")]
    kg_files += ["kg_rotate_runs.json", "embeddings.h5"]
    plan.update({f"embeddings/kg/{f}": f"kg/{f}" for f in kg_files})
    plan.update({f"embeddings/{V12_YEARMASKED}/{name}": f"{V12_YEARMASKED}/{name}" for name in V12_MEDIA["text"]})
    return plan


def v12_expected_files() -> Dict[str, Dict]:
    """``{path relative to the embeddings folder: {"bytes", "sha256"}}``: the embeddings manifest, plus the
    year-masked text tables as recorded by eval-v2 Part A."""
    expected = dict(json.loads(cfg.V12_EMBED_MANIFEST.read_text())["files"])
    tables = json.loads(cfg.V12_YEARMASK_REPORT.read_text())["tables"]
    for name in V12_MEDIA["text"]:
        expected[f"{V12_YEARMASKED}/{name}"] = {k: tables[name][k] for k in ("bytes", "sha256")}
    return expected


def _place(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _contents_table(package_dir: Path) -> str:
    import pyarrow.parquet as pq

    lines = ["| File | Rows | Dim | Size |", "|---|---:|---:|---:|"]
    for p in sorted(package_dir.glob("embeddings/**/*.parquet")):
        meta = pq.ParquetFile(p)
        dim = meta.schema_arrow.field("embedding").type.list_size
        lines.append(f"| `{p.relative_to(package_dir).as_posix()}` | {meta.metadata.num_rows:,} | {dim} "
                     f"| {p.stat().st_size / 1e6:,.1f} MB |")
    return "\n".join(lines)


def _citation(m: Dict) -> str:
    names = [c["name"].split(", ", 1) for c in m["creators"]]
    authors = ", ".join(f"{first} {last}" for last, first in names)
    return f"{authors}. {m['title']} (version {m['version']}). Zenodo, 2026."


def _fill_readme(readme: str, package_dir: Path) -> str:
    m = zenodo_metadata()["metadata"]
    for marker, value in ((CONTENTS_MARKER, None), ("{{DOI}}", m["doi"]), ("{{CONCEPT_DOI}}", cfg.ZENODO_CONCEPT_DOI),
                          ("{{CITATION}}", _citation(m))):
        if marker not in readme:
            raise SystemExit(f"{marker} not found in README_bundle.md")
        readme = readme.replace(marker, value if value is not None else _contents_table(package_dir))
    return readme


KCL_INFORMATICS = "Department of Informatics, King's College London, United Kingdom"
LICENCE_STATEMENT = (
    "The content of the graph belongs to IMDb and is shared for non-commercial research; its free texts are "
    "paraphrases generated for IMDB4M, and the review authors are pseudonymised. The embeddings, trained models, "
    "annotations and gold standard in this record are released under CC BY-NC 4.0, as they are derived from IMDb "
    "content. The code of IMDB4M (the GitHub repository and the scripts in this record) is released under the MIT "
    "licence. Images, videos and recordings are referenced by URL and remain the property of their owners. To "
    "request the removal of an entity, a text or a link, open an issue in the GitHub repository."
)


def zenodo_metadata() -> Dict:
    """Metadata of the v1.2 deposit (Zenodo deposit-API format), a new version of the v1.1 record."""
    return {
        "metadata": {
            "title": cfg.ARTICLE_TITLE,
            "upload_type": "dataset",
            "doi": cfg.ZENODO_V12_VERSION_DOI,
            "version": "1.2",
            "description": (
                "<p>IMDB4M v1.2: a multimodal knowledge graph of movies (schema.org, 1,802,289 triples) with links "
                "to images, trailers, clips and soundtrack recordings, and pre-computed embeddings: CLIP (image), "
                "X-CLIP (video), CLAP (soundtrack and person audio), BGE (text) and RotatE (graph; full model and six "
                "held-out variants), and a year-masked version of the BGE text vectors. The media themselves are "
                "not redistributed.</p>"
                "<p>Contents: <code>kg/</code> (graph, Wikidata sameAs links, VoID), <code>embeddings/</code> "
                "(Parquet and HDF5 per modality; RotatE models; year-masked text), <code>gold/</code> (QA gold set; "
                "human judgements of the soundtrack links, the context tier and the person audio, and the "
                "classified gold discrepancies), <code>cq/</code> (competency questions and their test suite), "
                "<code>shapes/</code> (SHACL shapes and their run on the graph), <code>evaluation/</code> (pools and "
                "labels of the lift tables; the per-entity analysis inputs with the year-masked text). Zenodo keeps "
                "no folders: each file "
                "is named after its path with / replaced by __, and restore_layout.py recreates the folders. "
                "See README.md and MANIFEST.sha256 in the deposit, and the code at "
                f"<a href=\"{cfg.GITHUB_REPO}\">{cfg.GITHUB_REPO}</a>.</p>"
                f"<p><strong>Licence.</strong> {LICENCE_STATEMENT}</p>"
            ),
            "creators": [
                {"name": "Reklos, Ioannis", "affiliation": KCL_INFORMATICS, "orcid": "0000-0002-2747-579X"},
                {"name": "de Berardinis, Jacopo",
                 "affiliation": "School of Computer Science and Informatics, University of Liverpool, United Kingdom",
                 "orcid": "0000-0001-6770-1969"},
                {"name": "Simperl, Elena", "affiliation": KCL_INFORMATICS, "orcid": "0000-0003-1722-947X"},
                {"name": "Meroño-Peñuela, Albert", "affiliation": KCL_INFORMATICS, "orcid": "0000-0003-4646-5842"},
            ],
            "license": "cc-by-nc-4.0",
            "access_right": "open",
            "keywords": ["Multimodal knowledge graphs", "schema.org", "Linked Data", "multimodal embeddings",
                         "movies", "IMDb", "RDF", "RotatE", "CLIP", "X-CLIP", "CLAP", "BGE"],
            "related_identifiers": [
                {"identifier": cfg.ZENODO_V11_VERSION_DOI, "relation": "isNewVersionOf", "scheme": "doi",
                 "resource_type": "dataset"},
                {"identifier": cfg.GITHUB_REPO, "relation": "isSupplementTo", "scheme": "url",
                 "resource_type": "software"},
            ],
        },
        "_new_version_of": {"record": cfg.ZENODO_V11_RECORD, "version_doi": cfg.ZENODO_V11_VERSION_DOI,
                            "concept_doi": cfg.ZENODO_CONCEPT_DOI},
    }


def _folder_sizes(package_dir: Path) -> Dict[str, Dict]:
    sizes: Dict[str, Dict] = {}
    for p in sorted(package_dir.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(package_dir).parts
        key = "/".join(parts[:2]) if parts[0] == "embeddings" else (parts[0] if len(parts) > 1 else "(root)")
        s = sizes.setdefault(key, {"files": 0, "bytes": 0})
        s["files"] += 1
        s["bytes"] += p.stat().st_size
    return sizes


def run_v12(package_dir: Path = cfg.V12_PACKAGE_DIR, embed_dir: Path = cfg.V12_EMBED_DIR, link: bool = True,
            report_path: Path | None = None, flat_dir: Path = cfg.V12_FLAT_DIR,
            metadata_path: Path = cfg.V12_ZENODO_METADATA, repo_files: Dict[str, Path] | None = None) -> Dict:
    """``repo_files`` replaces ``V12_REPO_FILES`` (W10: the mapped gold and the SHACL run on the new graph)."""
    from . import exclusion_check, restore_layout

    repo_files = V12_REPO_FILES if repo_files is None else repo_files
    if not exclusion_check.annotator_names():
        raise SystemExit(f"set {exclusion_check.ANNOTATOR_NAMES_ENV} (the annotator names, comma-separated) so that "
                         "the exclusion check can scan for them")
    t0 = time.time()
    expected = v12_expected_files()
    plan = v12_embedding_plan(embed_dir)
    missing = [str(embed_dir / s) for s in plan.values() if not (embed_dir / s).exists()]
    missing += [str(s) for s in repo_files.values() if not s.exists()]
    if missing:
        raise SystemExit("missing inputs:\n  " + "\n  ".join(missing))

    logger.info("Checking %d embedding files against %s", len(plan), cfg.V12_EMBED_MANIFEST.name)
    mismatches = []
    for src_rel in plan.values():
        src, exp = embed_dir / src_rel, expected.get(src_rel)
        if exp is None or src.stat().st_size != exp["bytes"] or _sha256_cached(src) != exp["sha256"]:
            mismatches.append(src_rel)
    if mismatches:
        raise SystemExit("embedding files differ from results/v12_merge/embeddings_manifest.json or "
                         "analysis_inputs_v2/yearmask_report.json:\n  " + "\n  ".join(mismatches))

    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)
    for dst, src_rel in plan.items():
        _place(embed_dir / src_rel, package_dir / dst, link)
    for dst, src in repo_files.items():
        _place(src, package_dir / dst, link=False)

    readme = (Path(__file__).parent / "README_bundle.md").read_text(encoding="utf-8")
    (package_dir / "README.md").write_text(_fill_readme(readme, package_dir), encoding="utf-8")
    metadata_path.write_text(json.dumps(zenodo_metadata(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    logger.info("Exclusion check (folder layout)")
    exclusion = exclusion_check.run(package_dir)
    if not exclusion["passed"]:
        print(json.dumps(exclusion["hits"], indent=2))
        raise SystemExit("EXCLUSION CHECK FAIL: MANIFEST.sha256 not written")

    files = sorted(p for p in package_dir.rglob("*") if p.is_file())
    flat = {p.relative_to(package_dir).as_posix(): restore_layout.flat_name(p.relative_to(package_dir).as_posix())
            for p in files}
    if len(set(flat.values())) != len(flat) or any("__" in rel for rel in flat):
        raise SystemExit("flat names are not unique, or a package path contains '__'")
    manifest_path = package_dir / restore_layout.MANIFEST
    logger.info("Computing SHA-256 manifest of %d files", len(files))
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(MANIFEST_HEADER)
        for p in files:
            rel = p.relative_to(package_dir).as_posix()
            f.write(f"{restore_layout.PATH_PREFIX}{p.stat().st_size}  {rel}\n{_sha256_cached(p)}  {flat[rel]}\n")

    if flat_dir.exists():
        shutil.rmtree(flat_dir)
    flat_dir.mkdir(parents=True)
    for p in [*files, manifest_path]:
        os.link(p, flat_dir / flat.get(p.relative_to(package_dir).as_posix(), p.name))

    checks = {}
    for layout, folder in (("folders", package_dir), ("flat", flat_dir)):
        logger.info("Exclusion check (%s layout, with MANIFEST.sha256)", layout)
        checks[layout] = exclusion_check.run(folder, layout=layout)
        if not checks[layout]["passed"]:
            print(json.dumps(checks[layout]["hits"], indent=2))
            raise SystemExit(f"EXCLUSION CHECK FAIL on the {layout} layout")

    sizes = _folder_sizes(package_dir)
    names: Dict[str, List[str]] = {}
    for p in files:
        names.setdefault(p.name, []).append(p.relative_to(package_dir).as_posix())
    flat_files = sorted(flat_dir.iterdir())
    report = {
        "package": str(package_dir),
        "flat_package": str(flat_dir),
        "zenodo_metadata": str(metadata_path),
        "embeddings_source": str(embed_dir),
        "placement": ("hard links to the embedding files, copies of everything else; the flat folder hard-links "
                      "the folder layout") if link else "copies; the flat folder hard-links the folder layout",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t0, 1),
        "files": len(flat_files),
        "bytes": sum(p.stat().st_size for p in flat_files),
        "folders": sizes,
        "flat_files": [{"name": p.name, "bytes": p.stat().st_size} for p in flat_files],
        "flat_names_longer_than_200": [p.name for p in flat_files if len(p.name) > 200],
        "longest_flat_name": max(len(p.name) for p in flat_files),
        "embedding_files_checked_against": [str(p.relative_to(cfg.PROJECT_ROOT))
                                            for p in (cfg.V12_EMBED_MANIFEST, cfg.V12_YEARMASK_REPORT)],
        "graph_sha256": _sha256_cached(package_dir / "kg/imdb_kg_v1.2.ttl.gz"),
        "manifest_sha256": _sha256(manifest_path),
        "file_names_shared_by_several_files": {n: p for n, p in names.items() if len(p) > 1},
        "exclusion_check": {layout: {k: v for k, v in c.items() if k != "package"} for layout, c in checks.items()},
    }
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Package ready at %s and %s: %d files, %.2f GB; exclusion check PASS on both layouts",
                package_dir, flat_dir, report["files"], report["bytes"] / 1e9)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1.2", dest="v12", action="store_true", help="assemble the v1.2 Zenodo package")
    ap.add_argument("--embeddings", type=Path, default=cfg.V12_EMBED_DIR)
    ap.add_argument("--package-dir", type=Path, default=cfg.V12_PACKAGE_DIR)
    ap.add_argument("--copy", action="store_true", help="copy the embedding files instead of hard-linking them")
    ap.add_argument("--flat-dir", type=Path, default=cfg.V12_FLAT_DIR, help="the flat layout for Zenodo (hard links)")
    ap.add_argument("--metadata", type=Path, default=cfg.V12_ZENODO_METADATA, help="Zenodo metadata (not uploaded)")
    ap.add_argument("--report", type=Path, default=cfg.PROJECT_ROOT / "results" / "w7c" / "package_report.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    if not args.v12:
        run()
        return 0
    report = run_v12(args.package_dir.resolve(), args.embeddings.resolve(), link=not args.copy,
                     report_path=args.report, flat_dir=args.flat_dir.resolve(), metadata_path=args.metadata.resolve())
    print(json.dumps({k: report[k] for k in ("files", "bytes", "folders", "flat_names_longer_than_200",
                                             "longest_flat_name")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
