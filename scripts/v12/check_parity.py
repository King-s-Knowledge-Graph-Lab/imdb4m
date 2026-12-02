#!/usr/bin/env python3
"""Step 6 parity (merge handover, Section 8b, item 5): does Step 6 on the laptop reproduce the first run?

Builds the media and text columns of the analysis inputs from a parity run of ``v12_embeddings.sh parity``
(aggregated per entity exactly as ``export_analysis_inputs.py`` does) and compares them with the first run's
``seed_movie_embeddings.parquet`` and ``person_embeddings.parquet`` (commit e977872, workstation):

- same rows (same ``entity_id`` values, same order) and the same nulls in every compared column;
- ``image``, ``video``, ``audio``: identical vectors (bit for bit);
- ``text_*``: cosine >= 0.9999 per row (BGE in fp16 on another GPU rounds differently).

The RotatE columns are not compared (no RotatE in the parity run).

    python -m scripts.v12.check_parity --dir embeddings_output/v1.2_parity --kg data/kg/v1.2/imdb_kg_v1.2.ttl \
        --reference-dir <dir with the two e977872 tables> --out results/v12_merge/parity/parity_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.v12.build_kg_v12 import sha256  # noqa: E402
from scripts.v12.export_analysis_inputs import (  # noqa: E402
    TEXT_SOURCES,
    per_entity,
    seed_and_person_ids,
    table_paths,
    text_per_source,
)

COSINE_MIN = 0.9999
MEDIA = ("image", "video", "audio")
MOVIE_TEXT = tuple(f"text_{s}" for s in TEXT_SOURCES["v1.2"]) + ("text_avg",)
PERSON_COLUMNS = ("image", "video", "text_bio")


def reference_column(table, name: str) -> List[Optional[np.ndarray]]:
    return [None if v is None else np.asarray(v, dtype=np.float32) for v in table.column(name).to_pylist()]


def compare(name: str, ids: List[str], ref: List[Optional[np.ndarray]], new: Dict[str, np.ndarray]) -> dict:
    ref_null = {eid for eid, v in zip(ids, ref) if v is None}
    new_null = {eid for eid in ids if eid not in new}
    res = {
        "column": name,
        "rows_non_null": len(ids) - len(ref_null),
        "null_pattern_identical": ref_null == new_null,
        "only_null_in_reference": sorted(ref_null - new_null)[:10],
        "only_null_in_parity": sorted(new_null - ref_null)[:10],
    }
    pairs = [(eid, r, new[eid]) for eid, r in zip(ids, ref) if r is not None and eid in new]
    if not pairs:
        res.update({"identical_rows": 0, "ok": res["null_pattern_identical"]})
        return res
    R = np.stack([r for _, r, _ in pairs])
    N = np.stack([n for _, _, n in pairs]).astype(np.float32)
    identical = (R == N).all(axis=1)
    cos = (R.astype(np.float64) * N).sum(1) / (np.linalg.norm(R, axis=1) * np.linalg.norm(N, axis=1))
    worst = int(np.argmin(cos))
    res.update({
        "identical_rows": int(identical.sum()),
        "max_abs_difference": float(np.abs(R - N).max()),
        "min_cosine": float(cos.min()),
        "min_cosine_entity": pairs[worst][0],
        "rows_below_cosine_min": int((cos < COSINE_MIN).sum()),
    })
    if name in MEDIA:
        res["criterion"] = "identical"
        res["ok"] = bool(res["null_pattern_identical"] and identical.all())
    else:
        res["criterion"] = f"cosine >= {COSINE_MIN}"
        res["ok"] = bool(res["null_pattern_identical"] and cos.min() >= COSINE_MIN)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("embeddings_output/v1.2_parity"))
    ap.add_argument("--kg", type=Path, default=Path("data/kg/v1.2/imdb_kg_v1.2.ttl"))
    ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--reference-commit", default="e977872")
    ap.add_argument("--out", type=Path, default=Path("results/v12_merge/parity/parity_report.json"))
    args = ap.parse_args(argv)

    paths = table_paths(args.dir, "v1.2")
    seeds, persons = seed_and_person_ids(args.kg)
    media = {m: per_entity(paths[m]) for m in MEDIA}
    text = text_per_source(paths["text"], (*TEXT_SOURCES["v1.2"], "bio"))

    report = {
        "parity_dir": str(args.dir),
        "reference_commit": args.reference_commit,
        "kg": {"path": str(args.kg), "sha256": sha256(args.kg)},
        "cosine_min": COSINE_MIN,
        "tables": {},
    }
    ref_manifest = args.reference_dir / "run_manifest.json"
    if ref_manifest.is_file():
        ref_kg = [i for i in json.loads(ref_manifest.read_text())["inputs"] if i["path"].endswith(".ttl.gz")]
        report["reference_kg_gz"] = ref_kg
    ok = True
    for table_name, ids, columns in (
        ("seed_movie_embeddings.parquet", seeds, MEDIA + MOVIE_TEXT),
        ("person_embeddings.parquet", persons, PERSON_COLUMNS),
    ):
        ref = pq.read_table(args.reference_dir / table_name)
        ref_ids = ref.column("entity_id").to_pylist()
        same_rows = ref_ids == ids
        results = []
        if same_rows:
            for col in columns:
                new = media[col] if col in MEDIA else text[col]
                results.append(compare(col, ids, reference_column(ref, col), new))
        table_ok = same_rows and all(r["ok"] for r in results)
        ok = ok and table_ok
        report["tables"][table_name] = {
            "rows_reference": len(ref_ids),
            "rows_parity": len(ids),
            "same_entity_ids_in_same_order": same_rows,
            "only_in_reference": sorted(set(ref_ids) - set(ids))[:10],
            "only_in_parity": sorted(set(ids) - set(ref_ids))[:10],
            "columns": results,
            "ok": table_ok,
        }
    report["all_checks_pass"] = ok
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for table_name, t in report["tables"].items():
        print(f"{table_name}: rows {t['rows_parity']} vs {t['rows_reference']}, same ids {t['same_entity_ids_in_same_order']}")
        for r in t["columns"]:
            print(f"  {'pass' if r['ok'] else 'FAIL'}  {r['column']:16s} non-null {r['rows_non_null']:5d}  "
                  f"identical {r.get('identical_rows', 0):5d}  min cosine {r.get('min_cosine', float('nan')):.8f}  "
                  f"max |diff| {r.get('max_abs_difference', float('nan')):.2e}  nulls same {r['null_pattern_identical']}")
    print("PARITY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
