#!/usr/bin/env python3
"""W2 Step 5: person-tier coverage with audio, and the per-person audio table for W4 (HANDOVER_W2, Section 7).

    python -m scripts.w2.coverage --table embeddings_output/v1.2/person_audio/person_audio_embeddings.parquet \
        --kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz

Person tier: persons with a ``schema:description`` literal (5,484). Text, image and video counts use the
definitions of ``scripts/analysis/modality_count_from_cleaned_kg.py`` (v1.1 reference: 100 / 77.53 / 72.52%,
all three 66.56%); audio = at least one row in the person-audio table. ``analysis_inputs/person_audio.parquet``:
one row per person with an ``ok`` audio row, column ``audio`` = L2-normalise rows, average per person,
re-normalise (``aggregate_per_entity`` of ``plots/embedding_projections.py``), float32.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

from scripts.w2 import common as c

V11_REFERENCE = {"text": 100.0, "images": 77.53, "videos": 72.52, "all_three": 66.56, "persons": 5484}


def person_tier_counts(kg_path: Path) -> Dict[str, Dict[str, int]]:
    from rdflib import Literal, URIRef

    from scripts.analysis import modality_count_from_cleaned_kg as mc
    from scripts.utils.kg_io import load_kg

    g = load_kg(kg_path)
    S = "http://schema.org/"
    persons = sorted({str(s) for s in g.subjects(URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"), URIRef(S + "Person"))
                      if re.match(r"^https://www\.imdb\.com/name/nm\d+/$", str(s))
                      and any(isinstance(o, Literal) for o in g.objects(s, URIRef(S + "description")))})
    spo, ops, types = mc.build_indexes(g)
    out = {}
    for iri in persons:
        t, i, v, _ = mc.count_modalities([URIRef(iri)], spo, ops, types, include_audio=False, include_inverse_actor=True)
        out[iri.rstrip("/").rsplit("/", 1)[1]] = {"text": t, "images": i, "videos": v}
    return out


def audio_rows(table: Path):
    import pyarrow.parquet as pq

    t = pq.read_table(table)
    ids = np.asarray(t.column("entity_id").to_pylist(), dtype=object)
    flags = np.asarray(t.column("flag").to_pylist(), dtype=object)
    emb = t.column("embedding").combine_chunks()
    X = emb.flatten().to_numpy(zero_copy_only=False).reshape(len(ids), -1).astype(np.float32)
    return ids, flags, X


def coverage(tier: Dict[str, Dict[str, int]], ids: np.ndarray, flags: np.ndarray) -> Dict:
    n = len(tier)
    ok = set(ids[flags == "ok"])
    ok_or_silent = set(ids[np.isin(flags, list(c.WITH_AUDIO))])
    not_in_tier = sorted(set(ids) - set(tier))
    has = {p: {"text": d["text"] > 0, "images": d["images"] > 0, "videos": d["videos"] > 0, "audio": p in ok}
           for p, d in tier.items()}
    pct = lambda k: 100 * k / n if n else 0.0  # noqa: E731
    count = lambda m: sum(1 for h in has.values() if h[m])  # noqa: E731
    all3 = sum(1 for h in has.values() if h["text"] and h["images"] and h["videos"])
    all4 = sum(1 for h in has.values() if all(h.values()))
    dist = Counter(sum(h.values()) for h in has.values())
    return {
        "person_tier": n,
        "persons_with_audio_ok": len(ok & set(tier)), "persons_with_audio_ok_pct": pct(len(ok & set(tier))),
        "persons_with_audio_ok_or_silent": len(ok_or_silent & set(tier)),
        "persons_with_audio_ok_or_silent_pct": pct(len(ok_or_silent & set(tier))),
        "audio_persons_outside_tier": len(not_in_tier), "audio_persons_outside_tier_list": not_in_tier[:50],
        "persons": {m: count(m) for m in ("text", "images", "videos", "audio")},
        "coverage_pct": {m: pct(count(m)) for m in ("text", "images", "videos", "audio")},
        "all_three_text_images_videos": all3, "all_three_pct": pct(all3),
        "all_four": all4, "all_four_pct": pct(all4),
        "modalities_per_person": {str(k): dist.get(k, 0) for k in range(5)},
        "audio_definition": "at least one row with flag ok (silent rows excluded); the ok-or-silent counts are above",
        "v1.1_reference_pct": V11_REFERENCE,
    }


def write_analysis_input(ids: np.ndarray, flags: np.ndarray, X: np.ndarray, out: Path) -> Dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.v12.export_analysis_inputs import ep

    mask = flags == "ok"
    agg_ids, agg_X = ep.aggregate_per_entity(ids[mask], X[mask])
    order = np.argsort(agg_ids.astype(str))
    agg_ids, agg_X = agg_ids[order], agg_X[order].astype(np.float32)
    dim = agg_X.shape[1] if agg_X.size else X.shape[1]
    offsets = pa.array(np.arange(0, (len(agg_ids) + 1) * dim, dim, dtype=np.int32))
    col = pa.ListArray.from_arrays(offsets, pa.array(agg_X.reshape(-1), type=pa.float32()))
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"entity_id": pa.array(agg_ids.tolist(), type=pa.string()), "audio": col}), str(out),
                   compression="zstd")
    norms = np.linalg.norm(agg_X, axis=1) if len(agg_X) else np.array([1.0])
    return {"path": c.rel(out), "rows": int(len(agg_ids)), "dim": int(dim), "bytes": out.stat().st_size,
            "norm_range": [float(norms.min()), float(norms.max())]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=c.REPO / "embeddings_output/v1.2/person_audio/person_audio_embeddings.parquet")
    ap.add_argument("--kg", type=Path, default=c.REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    args = ap.parse_args(argv)
    t0 = time.time()

    ids, flags, X = audio_rows(args.table)
    tier = person_tier_counts(args.kg)
    cov = coverage(tier, ids, flags)
    ai = write_analysis_input(ids, flags, X, args.out_dir / "analysis_inputs" / "person_audio.parquet")
    cov["analysis_input"] = ai
    c.json_dump(args.out_dir / "coverage.json", cov)
    outputs = [args.out_dir / "coverage.json", args.out_dir / "analysis_inputs" / "person_audio.parquet"]
    c.write_manifest(args.out_dir / "run_manifest_coverage.json", "w2 step 5: coverage and analysis input",
                     ["python -m scripts.w2.coverage", *(argv if argv is not None else sys.argv[1:])],
                     [args.table, args.kg], outputs, t0, seed=0)
    c.write_manifest(args.out_dir / "analysis_inputs" / "run_manifest.json", "w2 step 5: person_audio.parquet (W4)",
                     ["python -m scripts.w2.coverage", *(argv if argv is not None else sys.argv[1:])],
                     [args.table, args.kg], outputs[1:], t0, seed=0)
    print(f"person tier {cov['person_tier']}: coverage {', '.join(f'{k} {v:.2f}%' for k, v in cov['coverage_pct'].items())}; "
          f"all four {cov['all_four_pct']:.2f}%; analysis input {ai['rows']} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
