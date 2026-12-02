"""Exclusion check of the public repository, run before every push.

    python -m release.public_check [<tree>] [--synopses <json>] [--soundtrack-sheet <xlsx>] [--report <json>]

The tree is the files git would commit (``git ls-files --cached --others --exclude-standard`` in a git checkout,
otherwise every file outside the git-ignored caches). It fails on

- secrets and private files: ``.env``, keys, tokens, cookie files, browser profiles, the annotation kit, handovers,
  prompts, the upload notes, the Zenodo metadata, internal notes;
- data: media files (except the figures of ``ALLOWED_MEDIA``), the graph files, ``embeddings_output/``, ``data/``
  (except the seed lists ``data/seeds/*.csv``), ``KG/``, and any file larger than ``MAX_BYTES``;
- content: fragments of the synopses (``--synopses``, the synopsis texts of the build) and of the LLM reasoning
  of the soundtrack-link sheet (``--soundtrack-sheet``; the reasoning labels only in data and documentation, since
  the linker code prints them), annotator names (``IMDB4M_ANNOTATOR_NAMES``, comma-separated; the author byline is
  allowed), e-mail addresses, local paths, ``imdb4m.org`` and the upload note. Matches in the files that define a
  needle (``NEEDLE_DEFINITIONS``) are listed separately and do not fail the check;
- structured files with a ``synopsis`` or ``text`` field.
- the W10 needles (``release.text_needles``, from the private W10 folder): fragments of the original texts and
  the usernames of the review authors (whole tokens), reported by a SHA-256 prefix;

Without ``--synopses`` or ``--soundtrack-sheet`` (they are not in the public repository) those scans are reported as
not run, and the check fails unless ``--allow-missing-fragments`` is given.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

from release import exclusion_check as ex

ALLOWED_MEDIA = {"docs/imdb_example.png"}
MAX_BYTES = 10 * 1024 * 1024
FORBIDDEN_PATHS = (
    r"(^|/)\.env$", r"(^|/)\.env\.(?!template$)[^/]+$", r"\.(pem|key|p12|pfx)$", r"(^|/)id_(rsa|ed25519|ecdsa)",
    r"(?i)cookie", r"(?i)token", r"chrome_yt_profile", r"annotator2_tools", r"\.browser_profile",
    r"annotation_kit", r"_private_do_not_share", r"(^|/)docs/handovers/", r"(^|/)docs/prompts/", r"(^|/)docs/release/",
    r"(^|/)WORKFLOW\.md$", r"UPLOAD_v1\.2", r"zenodo_metadata", r"(^|/)embeddings_output/",
    r"(^|/)data/(?!seeds/[^/]+\.csv$)", r"(^|/)KG/", r"(^|/)reports/", r"\.ttl\.gz$", r"\.nt(\.gz)?$", r"(^|/)imdb_kg[^/]*\.ttl$", r"\.(h5|hdf5|pt|ckpt)$",
    r"(^|/)dryrun/", r"(?i)dry_run", r"(?i)(^|/)notes?\.md$", r"run_manifest\.json$", r"(^|/)\.idea/",
)
LOCAL_PATHS = ("/home/ioannis", "/home/albertp", "PycharmProjects")
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
BYLINE = re.compile(r"Reklos, Ioannis|Ioannis Reklos")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "reproduce_out", ".venv", "venv"}
CODE_SUFFIXES = {".py", ".ipynb", ".sh"}
# Files that define the needles of a check (or assert their absence); their matches are listed under "allowed".
NEEDLE_DEFINITIONS = {
    "release/public_check.py": {"local_path", "annotator_name", ex.D18_STRING},
    "release/exclusion_check.py": {ex.D18_STRING, "upload_note"},
    "tests/test_release_v12.py": {ex.D18_STRING, "upload_note"},
    "tests/shacl/test_shapes.py": {ex.D18_STRING},
    "scripts/w7/void_ttl.py": {ex.D18_STRING},
}


def tree_files(root: Path) -> List[str]:
    if (root / ".git").exists():
        out = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                      cwd=root, text=True)
        return sorted(f for f in out.split("\0") if f and (root / f).is_file())
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and not SKIP_DIRS & set(p.relative_to(root).parts))


def rg_fixed(root: Path, files: List[str], needles: List[str]) -> List[Dict]:
    if not needles or not files:
        return []
    with tempfile.TemporaryDirectory(prefix="imdb4m_public_check_") as tmp:
        nf = Path(tmp) / "needles.txt"
        nf.write_text("\n".join(needles) + "\n", encoding="utf-8")
        proc = subprocess.run([ex._rg(), "-F", "-o", "-N", "--no-heading", "--with-filename", "-a", "--no-ignore",
                               "--hidden", "-f", str(nf), "--", *files], cwd=root, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise SystemExit(f"rg failed: {proc.stderr}")
    return [{"file": f, "match": m} for f, _, m in (line.partition(":") for line in proc.stdout.splitlines())]


def rg_regex(root: Path, files: List[str], pattern: str) -> List[Dict]:
    proc = subprocess.run([ex._rg(), "-o", "-n", "--no-heading", "--with-filename", "--no-ignore", "--hidden",
                           "-e", pattern, "--", *files], cwd=root, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise SystemExit(f"rg failed: {proc.stderr}")
    out = []
    for line in proc.stdout.splitlines():
        f, _, rest = line.partition(":")
        n, _, m = rest.partition(":")
        out.append({"file": f, "line": int(n), "match": m})
    return out


def is_text(path: Path) -> bool:
    with open(path, "rb") as fh:
        return b"\0" not in fh.read(8192)


def run(root: Path, synopses: Path | None, sheet: Path | None) -> Dict:
    root = root.resolve()
    files = tree_files(root)
    hits: Dict[str, List[Dict]] = {k: [] for k in ("path", "media", "size", "binary", "field", "synopsis_fragment",
                                                   "llm_reasoning", "annotator_name", "email", "local_path",
                                                   ex.D18_STRING, "upload_note")}
    for f in files:
        p = root / f
        if any(re.search(rx, f) for rx in FORBIDDEN_PATHS):
            hits["path"].append({"file": f})
        if p.suffix.lower() in ex.MEDIA_SUFFIXES and f not in ALLOWED_MEDIA:
            hits["media"].append({"file": f})
        if p.stat().st_size > MAX_BYTES:
            hits["size"].append({"file": f, "bytes": p.stat().st_size})
        if f not in ALLOWED_MEDIA and not is_text(p):
            hits["binary"].append({"file": f})
        if p.suffix.lower() in {".csv", ".tsv", ".json", ".parquet", ".xlsx"}:
            try:
                bad = sorted(set(ex.field_names(p)) & ex.FORBIDDEN_FIELDS)
            except Exception as e:  # unparsable structured file
                bad = [f"unreadable: {e}"]
            if bad:
                hits["field"].append({"file": f, "fields": bad})
    text_files = [f for f in files if f not in ALLOWED_MEDIA]

    fragments = ex.synopsis_fragments(synopses) if synopses else []
    reasoning = ex.llm_reasoning_fragments(sheet) if sheet else []
    for h in rg_fixed(root, text_files, fragments):
        hits["synopsis_fragment"].append(h)
    for h in rg_fixed(root, text_files, reasoning):
        hits["llm_reasoning"].append(h)
    data_files = [f for f in text_files if Path(f).suffix.lower() not in CODE_SUFFIXES]
    for h in rg_fixed(root, data_files, list(ex.LLM_REASONING_MARKERS)):
        hits["llm_reasoning"].append(h)
    for h in rg_fixed(root, text_files, [ex.D18_STRING]):
        hits[ex.D18_STRING].append(h)
    for h in rg_fixed(root, text_files, [ex.UPLOAD_NOTE_STRING]):
        hits["upload_note"].append(h)
    for h in rg_fixed(root, text_files, list(LOCAL_PATHS)):
        hits["local_path"].append(h)
    hits["email"] = rg_regex(root, text_files, EMAIL)
    names = ex.annotator_names()
    for name in names:
        for h in rg_regex(root, text_files, rf"(?i).{{0,20}}{re.escape(name)}.{{0,20}}"):
            if not BYLINE.search(h["match"]):
                hits["annotator_name"].append(h)
    from release.text_needles import tree_hits

    w10_hits, w10_info = tree_hits(root, text_files, ex._rg())
    hits.update(w10_hits)
    allowed: Dict[str, List[Dict]] = {}
    for kind in list(hits):
        keep = []
        for h in hits[kind]:
            if kind in NEEDLE_DEFINITIONS.get(h["file"], set()):
                allowed.setdefault(kind, []).append(h)
            else:
                keep.append(h)
        hits[kind] = keep
    return {"tree": str(root), "files": len(files), "bytes": sum((root / f).stat().st_size for f in files),
            "synopsis_fragments": len(fragments), "llm_reasoning_needles": len(reasoning) + len(ex.LLM_REASONING_MARKERS),
            "annotator_names_checked": len(names), "synopses_source": str(synopses) if synopses else None,
            "soundtrack_sheet": str(sheet) if sheet else None, "hits": hits,
            "allowed_needle_definitions": allowed, "w10_text_needles": w10_info,
            "passed": not any(hits.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    ap.add_argument("--synopses", type=Path, help="JSON {movie: synopsis} of the build (not in this repository)")
    ap.add_argument("--soundtrack-sheet", type=Path, help="the soundtrack-link sheet with the LLM reasoning")
    ap.add_argument("--allow-missing-fragments", action="store_true")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)
    report = run(args.tree, args.synopses, args.soundtrack_sheet)
    missing = [n for n, v in (("--synopses", args.synopses), ("--soundtrack-sheet", args.soundtrack_sheet),
                              (ex.ANNOTATOR_NAMES_ENV, ex.annotator_names()),
                              ("IMDB4M_TEXT_SUBSTITUTION_DIR", report["w10_text_needles"])) if not v]
    report["scans_not_run"] = missing
    if missing and not args.allow_missing_fragments:
        report["passed"] = False
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text)
    print("PUBLIC CHECK PASS" if report["passed"] else "PUBLIC CHECK FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
