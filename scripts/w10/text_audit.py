#!/usr/bin/env python3
"""W10 Part D3: check that no released embedding table, analysis input or results file holds an original text or
a username. Report only; nothing is changed.

    python -m scripts.w10.text_audit [--package ../imdb4m_w7c/release/v1.2] [--results results]

Needs the markers ``mapping`` and ``pseudonymise`` (the needles of ``release.text_needles``). Scans

* every file of the current package except the graph files ``kg/*.ttl*`` (rewritten in Part D1) and the gold
  ``gold/QA_gold.json`` (mapped in Part E1), which are listed as expected;
* every file under ``results/`` of the repository, except ``results/w10/`` (numbers only, written by W10).

For every file: the hits of the original-text fragments and of the usernames (whole tokens), by a SHA-256 prefix of
the match; for every column of a table (Parquet, CSV, TSV, and the string datasets of HDF5): its kind, one of
``vector``, ``number``, ``boolean``, ``identifier``, ``url``, ``file name``, ``model id``, ``empty`` or ``text``. A
column of kind ``text``, or a file with a hit, is reported under ``flagged``; the handover says not to change such a
file without asking. Writes ``results/w10/text_audit.json`` and the marker ``text_audit``.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from release import exclusion_check as ex  # noqa: E402
from release import text_needles as tn  # noqa: E402
from scripts.w10 import common as c  # noqa: E402

DEFAULT_PACKAGE = REPO.parent / "imdb4m_w7c" / "release" / "v1.2"
EXPECTED_TEXT = (re.compile(r"^kg/[^/]*\.ttl(\.gz)?$"), re.compile(r"^gold/QA_gold\.json$"))
SAMPLE = 2000
URL = re.compile(r"^(https?|ftp)://\S+$")
FILE_NAME = re.compile(r"^[\w.\-/:]+\.(txt|wav|mp3|mp4|webm|jpg|jpeg|png|json|parquet|csv|ttl|pt|npy|h5)$", re.I)
MODEL_ID = re.compile(r"^[\w.\-]+/[\w.\-]+$")
IDENTIFIER = re.compile(r"^[\w:#.\-/@+=]+$")


def value_kind(v: str) -> str:
    v = v.strip()
    if not v:
        return "empty"
    if URL.match(v):
        return "url"
    if FILE_NAME.match(v) or v.startswith("kg_entity:"):
        return "file name"
    if MODEL_ID.match(v) and not v.startswith("/"):
        return "model id"
    if IDENTIFIER.match(v):
        return "identifier"
    return "text"


def column_kind(values: Iterable) -> Dict:
    """The kind of a string column from a sample of its values: ``text`` if more than 1 % of the non-empty values
    look like prose (whitespace inside a value that is not an identifier, URL or file name)."""
    kinds = Counter(value_kind(str(v)) for v in values if v is not None)
    filled = {k: n for k, n in kinds.items() if k != "empty"}
    if not filled:
        return {"kind": "empty", "sample": dict(kinds)}
    total = sum(filled.values())
    if filled.get("text", 0) > 0.01 * total:
        return {"kind": "text", "sample": dict(kinds)}
    return {"kind": max(filled, key=filled.get), "sample": dict(kinds)}


def table_columns(path: Path) -> Dict[str, Dict]:
    suffix = path.suffix.lower()
    out: Dict[str, Dict] = {}
    if suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        batch = next(pf.iter_batches(batch_size=SAMPLE), None)
        for field in pf.schema_arrow:
            t = field.type
            if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
                out[field.name] = {"kind": "vector"}
            elif pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
                out[field.name] = {"kind": "number"}
            elif pa.types.is_boolean(t):
                out[field.name] = {"kind": "boolean"}
            elif pa.types.is_string(t) or pa.types.is_large_string(t):
                out[field.name] = column_kind(batch.column(field.name).to_pylist() if batch is not None else [])
            else:
                out[field.name] = {"kind": str(t)}
    elif suffix in {".csv", ".tsv"}:
        import pandas as pd

        df = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", comment=None, nrows=SAMPLE, dtype=str,
                         keep_default_na=False)
        for col in df.columns:
            vals = df[col].tolist()
            if all(re.fullmatch(r"-?[\d.eE+\-]*|nan|NaN|True|False|true|false", v or "") for v in vals):
                out[col] = {"kind": "number"}
            else:
                out[col] = column_kind(vals)
    elif suffix in {".h5", ".hdf5"}:
        import h5py

        with h5py.File(path, "r") as hf:
            items: List = []
            hf.visititems(lambda name, obj: items.append((name, obj)) if isinstance(obj, h5py.Dataset) else None)
            for name, obj in items:
                if obj.dtype.kind in "OSU":
                    vals = obj.asstr()[:SAMPLE] if obj.dtype.kind != "U" else obj[:SAMPLE]
                    out[name] = column_kind([str(v) for v in vals])
                elif obj.ndim == 2:
                    out[name] = {"kind": "vector"}
                else:
                    out[name] = {"kind": "number"}
    return out


def audit(files: Dict[Path, str], needles: Dict) -> Dict:
    scannable = {p: n for p, n in files.items()
                 if p.suffix.lower() in ex.SCANNED_SUFFIXES or ex.is_text_name(p.name)}
    found, scanned = ex.scan_strings(scannable, needles["fragments"], {}, needles["usernames"])
    frag_set = set(needles["fragments"])
    per_file: Dict[str, Dict] = {n: {"original_text_fragment": [], "username": [], "username_reviewed": []}
                                 for n in files.values()}
    for h in found:
        if h.get("word"):
            key = "username_reviewed" if (h["file"], h["match"]) in needles.get("reviewed", set()) else "username"
        elif h["match"] in frag_set:
            key = "original_text_fragment"
        else:
            continue
        per_file[h["file"]][key].append(tn.digest(h["match"]))
    report: Dict = {"files": {}, "bytes_of_strings_scanned": scanned}
    for p, name in sorted(files.items(), key=lambda x: x[1]):
        entry: Dict = {}
        try:
            cols = table_columns(p)
        except Exception as e:  # unreadable table: report it
            cols = {"<unreadable>": {"kind": "text", "error": str(e)}}
        if cols:
            entry["columns"] = cols
        for k, v in per_file[name].items():
            if v:
                entry[k] = {"hits": len(v), "distinct_match_sha256": sorted(set(v))}
        entry["text_columns"] = sorted(k for k, v in cols.items() if v["kind"] == "text")
        entry["expected_text"] = any(rx.match(name) for rx in EXPECTED_TEXT)
        entry["flagged"] = bool(entry["text_columns"] or per_file[name]["original_text_fragment"]
                                or per_file[name]["username"])
        report["files"][name] = entry
    report["flagged"] = sorted(n for n, e in report["files"].items() if e["flagged"] and not e["expected_text"])
    report["expected_text_files"] = sorted(n for n, e in report["files"].items() if e["expected_text"])
    return report


def collect(package: Optional[Path], results: Optional[Path]) -> Dict[Path, str]:
    files: Dict[Path, str] = {}
    if package and package.exists():
        for p in sorted(package.rglob("*")):
            if p.is_file():
                name = "package/" + p.relative_to(package).as_posix()
                if not any(rx.match(p.relative_to(package).as_posix()) for rx in EXPECTED_TEXT[:1]):
                    files[p] = name
    if results and results.exists():
        for p in sorted(results.rglob("*")):
            rel = p.relative_to(results).as_posix()
            if p.is_file() and not rel.startswith("w10/") and "__pycache__" not in rel:
                files[p] = "results/" + rel
    return files


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    args = ap.parse_args(argv)
    root = c.private_dir()
    c.require_marker("mapping", root)
    c.require_marker("pseudonymise", root)
    needles = tn.load_needles(root)
    if not needles:
        raise SystemExit(f"no needles in {root}")
    files = collect(args.package.resolve(), args.results.resolve())
    print(f"scanning {len(files)} files with {len(needles['fragments'])} fragments and "
          f"{len(needles['usernames'])} usernames", flush=True)
    report = audit(files, needles)
    report.update({"package": c.rel(args.package.resolve()), "needles": {k: needles[k] for k in (
        "texts", "texts_without_fragment", "fragment_length", "fragments_per_text")}, "fragments": len(
        needles["fragments"]), "usernames": len(needles["usernames"]), "git_commit": c.git_commit(),
        "created": c.now()})
    c.atomic_write_json(args.out_dir / "text_audit.json", report)
    c.write_marker("text_audit", {"flagged": report["flagged"]}, root)
    print(f"{len(files)} files; flagged (not expected): {len(report['flagged'])}")
    for n in report["flagged"]:
        e = report["files"][n]
        print(f"  {n}: text columns {e['text_columns']}, fragment hits "
              f"{e.get('original_text_fragment', {}).get('hits', 0)}, username hits {e.get('username', {}).get('hits', 0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
