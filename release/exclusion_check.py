"""Exclusion check of the v1.2 Zenodo package (W7 handover, Section 7 item 3).

    python -m release.exclusion_check release/v1.2        # folder layout
    python -m release.exclusion_check release/v1.2_flat   # flat layout uploaded to Zenodo (``/`` -> ``__``)

Fails (exit 1) if the package contains any of:

* synopsis text (D17): a ``text`` column or field in any table, or a fragment of any synopsis of
  ``data/text/synopses/synopsis.json`` in the strings of any file;
* raw media, WAVs, MP3s or the listening clips (by extension and name);
* ``embedding_metadata.ttl`` or the string ``imdb4m.org`` (D18);
* ``best-loss-model.pt`` files;
* anything from ``annotation_kit/_private_do_not_share/``;
* the maintainer's upload instructions (the string ``Note for the maintainer``) or a ``zenodo_metadata`` file;
* the W6 exclusions (``HANDOVER_W7d_final_package.md``, Part 2): annotator names (in the file names, and in the
  strings of the ``gold/w6/`` files, where the annotators appear as annotator 1 and annotator 2), annotator 2's
  tools (``annotator2_tools/``) and their browser profile, the MP3 clips (``C_clips/``), and the LLM reasoning
  of the soundtrack-link sheet (its markers ``Reasoning:``, ``Concerns:``, ``LLM analysis`` and fragments of
  its ``comments`` column, ``reports/validation/soundtrack_links.xlsx``);
* the W10 exclusions (``HANDOVER_W10_text_substitution.md``, Part E4, :mod:`release.text_needles`): fragments of
  the original texts that W10 replaced, and the usernames of the review authors as whole tokens (hits listed as
  reviewed in the private folder are reported, not failed); both are read from the private W10 folder;
* cache files (``__pycache__``, ``.pytest_cache``, ``.ipynb_checkpoints``), symbolic links, files of a type the
  string scan cannot read, and, when ``MANIFEST.sha256`` exists, any file it does not list (by folder path in the
  folder layout, by flat name in the flat layout) and any file it lists that is missing;
* any subfolder in the flat layout (the layout is recognised by the flat names at its root, ``--layout`` sets it).

Forbidden folder names are matched anywhere in the path, so they are also found in flat names.

A forbidden field is a column of a table, a dataset of an HDF5 file, or a JSON key whose value is text (a JSON key
that names a source, such as the per-source counts of ``yearmask_report.json``, is not a text field).

Strings are taken from every file: text files (and ``LICENSE``, ``SHA256SUMS``) as they are, ``.gz`` decompressed, every string column of every
Parquet table, every string dataset and attribute of every HDF5 file, every cell of every ``.xlsx`` sheet, and the
pickle of every PyTorch ``.pt`` archive. The synopsis fragments are searched with ripgrep (``rg -F``).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

from . import config as cfg

MEDIA_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".webm", ".mkv", ".avi",
                  ".mov", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
FORBIDDEN_NAMES = {"embedding_metadata.ttl", "best-loss-model.pt"}
FORBIDDEN_PATH_PARTS = {"_private_do_not_share", "annotation_kit", "__pycache__", ".pytest_cache",
                        ".ipynb_checkpoints", "annotator2_tools", ".browser_profile", "C_clips"}
# The W6 listening judgements (no audio); every other file named after the listening is excluded.
ALLOWED_LISTENING_NAMES = {"person_audio_listening.csv"}
# Annotator names are not written into the repository: the check reads them from IMDB4M_ANNOTATOR_NAMES
# (comma-separated) at run time.
ANNOTATOR_NAMES_ENV = "IMDB4M_ANNOTATOR_NAMES"


def annotator_names() -> Tuple[str, ...]:
    return tuple(n.strip() for n in os.environ.get(ANNOTATOR_NAMES_ENV, "").split(",") if n.strip())

W6_PREFIXES = ("gold/w6/", "gold__w6__")
LLM_REASONING_MARKERS = ("Reasoning:", "Concerns:", "LLM analysis")
SOUNDTRACK_SHEET = cfg.PROJECT_ROOT / "reports" / "validation" / "soundtrack_links.xlsx"
FORBIDDEN_FIELDS = {"text", "synopsis"}
TEXT_NAMES = ("LICENSE", "SHA256SUMS")
TEXT_SUFFIXES = {".ttl", ".json", ".csv", ".tsv", ".md", ".txt", ".py", ".sha256", ".nt", ".ipynb"}
SCANNED_SUFFIXES = TEXT_SUFFIXES | {".gz", ".parquet", ".h5", ".hdf5", ".xlsx", ".pt"}
D18_STRING = "imdb4m.org"
UPLOAD_NOTE_STRING = "Note for the maintainer"
FRAGMENT_LEN = 60
FRAGMENTS_PER_SYNOPSIS = 5
H5_CHUNK = 200_000


def synopsis_fragments(path: Path = cfg.V12_SYNOPSES) -> List[str]:
    return synopsis_fragments_from(json.loads(path.read_text(encoding="utf-8")))


def synopsis_fragments_from(synopses: Dict[str, str]) -> List[str]:
    """``FRAGMENTS_PER_SYNOPSIS`` evenly spaced, single-line windows of ``FRAGMENT_LEN`` characters per synopsis."""
    out = set()
    for text in synopses.values():
        text = " ".join(str(text).split())
        if len(text) < FRAGMENT_LEN:
            continue
        step = (len(text) - FRAGMENT_LEN) / max(FRAGMENTS_PER_SYNOPSIS - 1, 1)
        out.update(text[round(i * step):round(i * step) + FRAGMENT_LEN] for i in range(FRAGMENTS_PER_SYNOPSIS))
    return sorted(out)


def is_text_name(name: str) -> bool:
    """Text files without a suffix, in either layout (``SHA256SUMS`` or ``<folder>__SHA256SUMS``)."""
    return any(name == n or name.endswith("__" + n) for n in TEXT_NAMES)


def llm_reasoning_fragments(path: Path = SOUNDTRACK_SHEET) -> List[str]:
    """Fragments of the LLM reasoning (``comments`` column) of the soundtrack-link sheet, as for the synopses."""
    import openpyxl

    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    col = [str(h).strip().lower() for h in next(rows)].index("comments")
    return synopsis_fragments_from({str(i): r[col] for i, r in enumerate(rows) if r[col]})


def _parquet_strings(path: Path) -> Iterator[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = [f.name for f in pf.schema_arrow if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    for batch in pf.iter_batches(columns=names, batch_size=H5_CHUNK):
        for col in batch.columns:
            yield "\n".join(v for v in col.to_pylist() if v)


def _h5_strings(path: Path) -> Iterator[str]:
    import h5py

    with h5py.File(path, "r") as hf:
        items: List = []
        hf.visititems(lambda name, obj: items.append(obj))
        for obj in [hf, *items]:
            yield "\n".join(f"{k}={v!r}" for k, v in obj.attrs.items())
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "OSU":
                for start in range(0, obj.shape[0], H5_CHUNK):
                    values = obj.asstr()[start:start + H5_CHUNK] if obj.dtype.kind != "U" else obj[start:start + H5_CHUNK]
                    yield "\n".join(str(v) for v in values)


def _xlsx_strings(path: Path) -> Iterator[str]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True)
    for ws in wb.worksheets:
        yield "\n".join("\t".join("" if v is None else str(v) for v in row) for row in ws.iter_rows(values_only=True))


def _pt_strings(path: Path) -> Iterator[str]:
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            yield name
            if name.endswith(".pkl"):
                yield zf.read(name).decode("latin-1")


def file_strings(path: Path) -> Iterator[str]:
    suffix = path.suffix.lower()
    if suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            while chunk := fh.read(1 << 24):
                yield chunk
    elif suffix == ".parquet":
        yield from _parquet_strings(path)
    elif suffix in {".h5", ".hdf5"}:
        yield from _h5_strings(path)
    elif suffix == ".xlsx":
        yield from _xlsx_strings(path)
    elif suffix == ".pt":
        yield from _pt_strings(path)
    elif suffix in TEXT_SUFFIXES or is_text_name(path.name):
        yield path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"no string extractor for {path.name}")


def field_names(path: Path) -> List[str]:
    """Column, dataset and key names of a structured file (lower-cased leaf names)."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return [n.lower() for n in pq.read_schema(path).names]
    if suffix in {".h5", ".hdf5"}:
        import h5py

        names: List[str] = []
        with h5py.File(path, "r") as hf:
            hf.visititems(lambda name, obj: names.append(name.rsplit("/", 1)[-1].lower())
                          if isinstance(obj, h5py.Dataset) else None)
        return names
    if suffix in {".csv", ".tsv"}:
        with open(path, encoding="utf-8") as fh:
            header = next((line for line in fh if not line.startswith("#")), "")
        return [h.strip().strip('"').lower() for h in header.replace("\t", ",").split(",")]
    if suffix == ".xlsx":
        import openpyxl

        ws = openpyxl.load_workbook(path, read_only=True).worksheets
        return [str(v).strip().lower() for s in ws for v in next(s.iter_rows(values_only=True), ()) if v is not None]
    if suffix == ".json":
        keys: List[str] = []

        def holds_text(v) -> bool:
            return isinstance(v, str) or (isinstance(v, list) and any(isinstance(e, str) for e in v))

        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if holds_text(v):
                        keys.append(str(k).lower())
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(json.loads(path.read_text(encoding="utf-8")))
        return keys
    return []


def _rg() -> str:
    for candidate in (os.environ.get("RG"), shutil.which("rg"),
                      "/usr/share/cursor/resources/app/node_modules/@vscode/ripgrep/bin/rg"):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("ripgrep (rg) not found; set RG=/path/to/rg")


def manifest_paths(package: Path, flat: bool = False) -> List[str]:
    """The files ``MANIFEST.sha256`` lists: folder paths (``#> <bytes>  <path>`` lines) or, with ``flat``, the
    flat names of its ``<sha256>  <name>`` lines."""
    lines = (package / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    if flat:
        return [line.split("  ", 1)[1] for line in lines if line and not line.startswith("#")]
    return [line[3:].split("  ", 1)[1] for line in lines if line.startswith("#> ")]


def detect_layout(package: Path) -> str:
    """``flat`` if the package root holds a flat name (``a__b``) or, without ``MANIFEST.sha256``, if it has no
    subfolder; so a flat package with a stray subfolder is still recognised as flat."""
    if (package / "MANIFEST.sha256").exists():
        names = [n for n in manifest_paths(package, flat=True) if "__" in n]
        if any((package / n).is_file() for n in names):
            return "flat"
        if names:
            return "folders"
    return "folders" if any(p.is_dir() for p in package.iterdir()) else "flat"


def scan_strings(files: Dict[Path, str], fragments: List[str],
                 extra: Dict[str, str] | None = None,
                 word_needles: List[str] | None = None) -> Tuple[List[Dict], int]:
    """``[{"file", "match"}]`` for every occurrence of a fragment, of ``imdb4m.org``, of the upload note or of an
    ``extra`` needle, and the bytes scanned. ``word_needles`` are matched as whole tokens; their hits have
    ``"word": True``."""
    rg = _rg()
    found: List[Dict] = []
    with tempfile.TemporaryDirectory(prefix="imdb4m_exclusion_") as tmp:
        tmp = Path(tmp)
        needles = tmp / "fragments.txt"
        needles.write_text("\n".join([*fragments, D18_STRING, UPLOAD_NOTE_STRING, *(extra or {})]) + "\n",
                           encoding="utf-8")
        dumps: Dict[Path, str] = {}
        for i, (p, name) in enumerate(files.items()):
            dump = tmp / f"{i:04d}.txt"
            with open(dump, "w", encoding="utf-8", errors="replace") as fh:
                for s in file_strings(p):
                    fh.write(s)
                    fh.write("\n")
            dumps[dump] = name
        proc = subprocess.run([rg, "-F", "-o", "-N", "--no-heading", "--with-filename", "-f", str(needles),
                               *map(str, dumps)], capture_output=True, text=True)
        if proc.returncode not in (0, 1):
            raise SystemExit(f"rg failed: {proc.stderr}")
        for line in proc.stdout.splitlines():
            dump, _, match = line.partition(":")
            found.append({"file": dumps[Path(dump)], "match": match})
        if word_needles:
            from .text_needles import rg_hits

            found += [{"file": dumps[Path(d)], "match": m, "word": True}
                      for d, m in rg_hits(rg, word_needles, list(map(str, dumps)), words=True)]
        return found, sum(d.stat().st_size for d in dumps)


def _digest(s: str) -> str:
    from .text_needles import digest

    return digest(s)


def run(package: Path, fragments: Iterable[str] | None = None, content: bool = True,
        reasoning_fragments: Iterable[str] | None = None, text_needles: Dict | None | bool = True,
        layout: str | None = None) -> Dict:
    """``layout``: ``flat`` or ``folders`` (default: :func:`detect_layout`); a flat layout fails on any subfolder.
    ``content=False``: names, fields and the manifest only (no string scan). ``reasoning_fragments`` default to
    those of the soundtrack-link sheet, if the repository has it. ``text_needles`` (W10): ``True`` loads them
    from the private folder (``release.text_needles``; skipped, and reported so, when it has no mapping), a dict
    gives them, ``None`` or ``False`` skips them. Their hits are reported by a SHA-256 prefix of the match, never
    by the text."""
    package = package.resolve()
    layout = layout or detect_layout(package)
    files = sorted(p for p in package.rglob("*") if p.is_file() or p.is_symlink())
    rel = {p: p.relative_to(package).as_posix() for p in files}
    hits: Dict[str, List[Dict]] = {k: [] for k in ("subfolder", "path", "unscannable", "field", D18_STRING,
                                                   "upload_note", "synopsis_fragment", "llm_reasoning",
                                                   "annotator_name", "original_text_fragment", "username",
                                                   "manifest")}
    if layout == "flat":
        hits["subfolder"] = [{"folder": p.relative_to(package).as_posix(),
                              "issue": "a flat layout has no subfolders (Zenodo keeps no folders)"}
                             for p in sorted(package.rglob("*")) if p.is_dir() and not p.is_symlink()]
    if text_needles is True:
        from .text_needles import load_needles

        text_needles = load_needles()
    text_needles = text_needles or None
    reviewed: List[Dict] = []

    scannable: Dict[Path, str] = {}
    for p in files:
        if (p.suffix.lower() in MEDIA_SUFFIXES or any(p.name.endswith(n) for n in FORBIDDEN_NAMES)
                or "best-loss-model" in p.name
                or ("listening" in p.name.lower() and not any(p.name.endswith(n) for n in ALLOWED_LISTENING_NAMES))
                or any(n.lower() in p.name.lower() for n in annotator_names())
                or "zenodo_metadata" in p.name.lower() or any(f in rel[p] for f in FORBIDDEN_PATH_PARTS)
                or p.is_symlink()):
            hits["path"].append({"file": rel[p]})
            continue
        if p.suffix.lower() not in SCANNED_SUFFIXES and not is_text_name(p.name):
            hits["unscannable"].append({"file": rel[p]})
            continue
        bad = sorted(set(field_names(p)) & FORBIDDEN_FIELDS)
        if bad:
            hits["field"].append({"file": rel[p], "fields": bad})
        if rel[p] != "MANIFEST.sha256":
            scannable[p] = rel[p]

    fragments = sorted(fragments if fragments is not None else synopsis_fragments())
    if reasoning_fragments is None:
        reasoning_fragments = llm_reasoning_fragments() if SOUNDTRACK_SHEET.exists() else []
    extra = {s: "llm_reasoning" for s in [*LLM_REASONING_MARKERS, *reasoning_fragments]}
    text_frags = {s: "original_text_fragment" for s in (text_needles or {}).get("fragments", [])}
    usernames = (text_needles or {}).get("usernames", [])
    allowed = (text_needles or {}).get("reviewed", set())
    scanned = 0
    if content:
        found, scanned = scan_strings(scannable, fragments, {**extra, **text_frags}, usernames)
        for h in found:
            if h.pop("word", False):
                entry = {"file": h["file"], "match_sha256": _digest(h["match"])}
                (reviewed if (h["file"], h["match"]) in allowed else hits["username"]).append(entry)
                continue
            key = {D18_STRING: D18_STRING, UPLOAD_NOTE_STRING: "upload_note", **text_frags, **extra}.get(
                h["match"], "synopsis_fragment")
            if key == "original_text_fragment":
                h = {"file": h["file"], "match_sha256": _digest(h["match"])}
            hits[key].append(h)
        for p, name in scannable.items():
            if name.startswith(W6_PREFIXES):
                text = "\n".join(file_strings(p)).lower()
                hits["annotator_name"] += [{"file": name, "match": n} for n in annotator_names() if n.lower() in text]

    if (package / "MANIFEST.sha256").exists():
        listed = set(manifest_paths(package, flat=layout == "flat"))
        present = {r for r in rel.values() if r != "MANIFEST.sha256"}
        hits["manifest"] += [{"file": f, "issue": "not in MANIFEST.sha256"} for f in sorted(present - listed)]
        hits["manifest"] += [{"file": f, "issue": "listed but missing"} for f in sorted(listed - present)]

    return {
        "package": str(package),
        "layout": layout,
        "files": len(files),
        "synopsis_fragments": len(fragments),
        "llm_reasoning_needles": len(extra),
        "fragment_length": FRAGMENT_LEN,
        "annotator_names": len(annotator_names()) or f"not set ({ANNOTATOR_NAMES_ENV}): names not scanned",
        "w10_text_needles": ({"original_text_fragments": len(text_frags), "usernames": len(usernames),
                              "texts_without_fragment": text_needles.get("texts_without_fragment"),
                              "username_hits_reviewed": reviewed}
                             if text_needles else "not loaded (no private W10 mapping)"),
        "strings_scanned": content,
        "bytes_of_strings_scanned": scanned,
        "hits": hits,
        "passed": not any(hits.values()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, nargs="?", default=cfg.V12_PACKAGE_DIR)
    ap.add_argument("--report", type=Path, help="write the JSON report here")
    ap.add_argument("--layout", choices=("flat", "folders"), help="default: detected from MANIFEST.sha256")
    args = ap.parse_args(argv)
    report = run(args.package, layout=args.layout)
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text)
    for h in report["hits"]["subfolder"]:
        print(f"subfolder in the flat layout: {h['folder']}/ (Zenodo keeps no folders; remove it)")
    print("EXCLUSION CHECK PASS" if report["passed"] else "EXCLUSION CHECK FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
