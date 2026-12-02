"""Step 6 checks on the v1.2 embedding tables (``embeddings_output/v1.2/``).

- every Parquet table has exactly the v1.1 columns (no ``text`` column) and
  every HDF5 group only the v1.1 datasets;
- every ``tt``/``nm`` ``entity_id`` is a bare IMDb ID (no hash suffix) equal to
  the last path segment of its ``kg_uri``, and every IMDb ``kg_uri`` is canonical;
- image / video / audio keep the v1.1 row counts and the alignment report is ok;
- text: rows and movies per source, the v1.2 row names, the ``source_url`` rule,
  no synopsis text in any string column, and the token windows per synopsis;
- no file under the directory contains the v1.1 embedding namespace (D18).

    python -m scripts.v12.check_embeddings_v12 --dir embeddings_output/v1.2 \
        --out-dir results/v12_merge/embeddings [--smoke]

``--smoke`` checks only what the laptop run produces (media alignment and the
text scan, no text vectors). Exit code 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from embeddings.text_scanner import text_source_from_filename  # noqa: E402
from scripts.utils.imdb_iri import is_canonical_imdb_iri  # noqa: E402

URI_COLUMNS = ["entity_id", "kg_uri", "source_url", "filename", "model_id", "embedding"]
EXHAUSTIVE_COLUMNS = ["entity_id", "kg_uri", "source_url", "filename", "model_id", "node_kind", "pykeen_label", "embedding"]
H5_DATASETS = {"embeddings", "entity_id", "filename", "kg_uri", "source_url"}
H5_DATASETS_EXHAUSTIVE = H5_DATASETS | {"node_kind", "pykeen_label"}
# An IMDb entity IRI in either v1.1 form (with or without the trailing slash); sub-pages do not match.
IMDB_ENTITY_RE = re.compile(r"^https?://www\.imdb\.com/(title|name|video|company)/(tt|nm|vi|co)\d+/?$")
BARE_ID_RE = re.compile(r"^(tt|nm)\d+$")
V12_TEXT_NAME_RE = re.compile(
    r"^(tt\d+_(abstract|synopsis)|tt\d+_review_\d+|tt\d+_caption_(rm\d+|\d+)|nm\d+_bio)\.txt$"
)

EXPECTED_MEDIA_ROWS = {"image": 33247, "video": 4350, "audio": 4034}
# Movies per text source: abstract and synopsis from Section 9 / Step 6; reviewBody
# and caption as in v1.1 (563 and 2,599 rows over 376 movies each); bio = person tier.
EXPECTED_TEXT_ENTITIES = {"abstract": 376, "synopsis": 368, "reviewBody": 376, "caption": 376, "bio": 5484}


def check(name: str, ok: bool, detail) -> dict:
    return {"check": name, "ok": bool(ok), "detail": detail}


def parquet_checks(path: Path) -> List[dict]:
    schema = pq.read_schema(path)
    exhaustive = path.name.endswith("_pykeen_entities.parquet")
    expected = EXHAUSTIVE_COLUMNS if exhaustive else URI_COLUMNS
    out = [check(f"{path.name}: columns", schema.names == expected, schema.names)]
    t = pq.read_table(path, columns=["entity_id", "kg_uri"]).to_pandas()
    imdb = t[t.entity_id.str[:2].isin(["tt", "nm"]) & t.kg_uri.str.match(r"https?://www\.imdb\.com/(title|name)/")]
    hashed = imdb[~imdb.entity_id.str.match(BARE_ID_RE)]
    mismatch = imdb[imdb.kg_uri.str.rstrip("/").str.rsplit("/", n=1).str[-1] != imdb.entity_id]
    non_canonical = sorted({u for u in t.kg_uri if IMDB_ENTITY_RE.match(u) and not is_canonical_imdb_iri(u)})
    out.append(check(f"{path.name}: tt/nm entity_id bare and equal to the kg_uri segment",
                     hashed.empty and mismatch.empty,
                     {"hash_suffix": hashed.entity_id.head(5).tolist(), "mismatch": mismatch.entity_id.head(5).tolist()}))
    out.append(check(f"{path.name}: IMDb kg_uri canonical", not non_canonical, non_canonical[:5]))
    return out


def hdf5_checks(path: Path) -> List[dict]:
    import h5py

    out = []
    with h5py.File(str(path), "r") as hf:
        for group in hf:
            datasets = set(hf[group])
            expected = H5_DATASETS_EXHAUSTIVE if group.endswith("pykeen_entities") else H5_DATASETS
            out.append(check(f"{path.relative_to(path.parents[1])}:/{group} datasets", datasets == expected, sorted(datasets)))
    return out


def text_checks(text_dir: Path, synopsis_path: Path) -> List[dict]:
    out = []
    t = pq.read_table(text_dir / "text_embeddings.parquet",
                      columns=["entity_id", "kg_uri", "source_url", "filename"]).to_pandas()
    t["source"] = t.filename.map(text_source_from_filename)
    rows = t.groupby("source").size().to_dict()
    entities = t.groupby("source").entity_id.nunique().to_dict()
    out.append(check("text: entities per source", entities == EXPECTED_TEXT_ENTITIES,
                     {"found": entities, "expected": EXPECTED_TEXT_ENTITIES, "rows": rows}))
    bad_names = t[~t.filename.str.match(V12_TEXT_NAME_RE)].filename.head(5).tolist()
    out.append(check("text: v1.2 row names", not bad_names, bad_names))

    expected_url = {
        "abstract": t.kg_uri, "reviewBody": t.kg_uri, "bio": t.kg_uri,
        "synopsis": t.kg_uri + "plotsummary/",
    }
    wrong = []
    for source, sub in t.groupby("source"):
        if source == "caption":
            bad = sub[~sub.source_url.str.contains("/mediaviewer/rm")]
        else:
            bad = sub[sub.source_url != expected_url[source][sub.index]]
        wrong.extend(bad.filename.head(3).tolist())
    out.append(check("text: source_url rule", not wrong, wrong))

    sources_report = json.loads((text_dir / "text_sources.json").read_text(encoding="utf-8"))
    scanned = sum(v["rows"] for v in sources_report["per_source"].values())
    out.append(check("text: every scanned row embedded", scanned == len(t), {"scanned": scanned, "embedded": len(t)}))

    synopses = json.loads(synopsis_path.read_text(encoding="utf-8"))
    probes = [s.strip()[:80] for s in synopses.values()]
    leaked = [c for c in ("entity_id", "kg_uri", "source_url", "filename")
              if any(p in v for v in t[c] for p in probes[:20])]
    out.append(check("text: no synopsis text in string columns", not leaked, leaked))

    windows_path = text_dir / "text_windows.json"
    if windows_path.exists():
        windows = json.loads(windows_path.read_text(encoding="utf-8"))["per_source"]
        out.append(check("text: token windows per synopsis (min/median/max)", "synopsis" in windows,
                         windows.get("synopsis")))
    else:
        out.append(check("text: token windows per synopsis (min/median/max)", False, "text_windows.json missing"))
    return out


def scan_checks(stats_path: Path) -> List[dict]:
    stats = json.loads(stats_path.read_text(encoding="utf-8"))["per_source"]
    entities = {k: v["entities"] for k, v in stats.items()}
    return [check("text scan: entities per source", entities == EXPECTED_TEXT_ENTITIES,
                  {"found": entities, "expected": EXPECTED_TEXT_ENTITIES,
                   "rows": {k: v["rows"] for k, v in stats.items()}})]


V11_NAMESPACE = b"imdb4m" + b".org"


def contains(path: Path, needle: bytes, chunk: int = 1 << 26) -> bool:
    tail = b""
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            if needle in tail + block:
                return True
            tail = block[-(len(needle) - 1):]
    return False


def namespace_check(root: Path) -> dict:
    hits = [str(p.relative_to(root)) for p in sorted(root.rglob("*"))
            if p.is_file() and contains(p, V11_NAMESPACE)]
    return check("no file contains the v1.1 embedding namespace", not hits, hits)


def to_markdown(results: List[dict], title: str) -> str:
    lines = [f"# {title}", "", "| Check | Result | Detail |", "|---|---|---|"]
    for r in results:
        detail = json.dumps(r["detail"], ensure_ascii=False)
        if len(detail) > 300:
            detail = detail[:300] + " ..."
        lines.append(f"| {r['check']} | {'pass' if r['ok'] else '**FAIL**'} | `{detail}` |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, default=Path("embeddings_output/v1.2"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/v12_merge/embeddings"))
    ap.add_argument("--synopsis", type=Path, default=Path("data/text/synopses/synopsis.json"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    results: List[dict] = []
    alignment = json.loads((args.dir / "alignment_report.json").read_text(encoding="utf-8"))
    results.append(check("media alignment report ok", alignment["ok"],
                         {m: {k: v for k, v in r.items() if not isinstance(v, list) or v}
                          for m, r in alignment["modalities"].items()}))
    rows = {m: r["rows"] for m, r in alignment["modalities"].items()}
    results.append(check("media rows as in v1.1", rows == EXPECTED_MEDIA_ROWS, rows))
    image_urls = pq.read_table(args.dir / "image" / "image_embeddings.parquet", columns=["source_url"]).column(0).to_pylist()
    results.append(check("image: every row has its KG image node as source_url",
                         all(image_urls) and not alignment["modalities"]["image"]["image_source_url"]["rows_without_image_node"],
                         alignment["modalities"]["image"]["image_source_url"] | {"empty": sum(1 for u in image_urls if not u)}))
    for modality in ("image", "video", "audio"):
        results.extend(parquet_checks(args.dir / modality / f"{modality}_embeddings.parquet"))
        h5 = args.dir / modality / "embeddings.h5"
        if h5.exists():
            results.extend(hdf5_checks(h5))

    if args.smoke:
        results.extend(scan_checks(args.dir / "text" / "text_sources.json"))
    else:
        results.extend(parquet_checks(args.dir / "text" / "text_embeddings.parquet"))
        results.extend(hdf5_checks(args.dir / "text" / "embeddings.h5"))
        results.extend(text_checks(args.dir / "text", args.synopsis))
        for path in sorted((args.dir / "kg").glob("*.parquet")):
            results.extend(parquet_checks(path))
        if (args.dir / "kg" / "embeddings.h5").exists():
            results.extend(hdf5_checks(args.dir / "kg" / "embeddings.h5"))
    results.append(namespace_check(args.dir))

    suffix = "_smoke" if args.smoke else ""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"dir": str(args.dir), "smoke": args.smoke, "all_checks_pass": all(r["ok"] for r in results),
               "checks": results}
    (args.out_dir / f"checks{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / f"checks{suffix}.md").write_text(
        to_markdown(results, f"Step 6 embedding checks{' (smoke)' if args.smoke else ''}"), encoding="utf-8")
    for r in results:
        print(("PASS " if r["ok"] else "FAIL ") + r["check"])
    return 0 if summary["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
