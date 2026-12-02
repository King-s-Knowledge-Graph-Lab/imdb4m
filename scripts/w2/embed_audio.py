#!/usr/bin/env python3
"""W2 Step 3: CLAP embeddings of the person audio (HANDOVER_W2_person_audio.md, Section 5).

    python -m scripts.w2.embed_audio --media-dir output --video-table embeddings_output/video_embeddings.parquet \
        --cache output/entity_cache.json --out-dir embeddings_output/v1.2/person_audio --device cuda

Encodes every WAV of ``extraction_rows.csv`` with flag ``ok`` or ``silent`` with the unchanged
``embeddings.audio_embedder.AudioEmbedder`` (laion/larger_clap_music_and_speech, 48 kHz mono, 10 s chunks,
mean-pooled, L2-normalised). Identical WAVs (a video shared by several persons) are encoded once and the vector
is copied, so shared videos get identical vectors. Writes ``person_audio_embeddings.parquet`` and the group
``/person_audio`` of ``embeddings.h5`` (columns entity_id, kg_uri, source_url, filename, model_id, embedding,
flag), then the mirror check against the person rows of the video table and ``embedding_report.json``.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.utils.imdb_iri import canonical_if_imdb, canonical_imdb_iri
from scripts.w2 import common as c

COLUMNS = ("entity_id", "kg_uri", "source_url", "filename", "model_id", "embedding", "flag")
GROUP = "person_audio"


def build_items(rows: Sequence[Dict[str, str]], media_dir: Path):
    """MediaItems for the ok/silent rows, sorted by (entity_id, source_url); and the flag of each."""
    from embeddings.scanner import MediaItem

    items, flags = [], {}
    for r in sorted((r for r in rows if r["flag"] in c.WITH_AUDIO), key=lambda r: (r["entity_id"], r["video_iri"])):
        fp = media_dir / r["wav_file"]
        it = MediaItem(entity_id=r["entity_id"], kg_uri=canonical_imdb_iri(r["entity_id"]),
                       source_url=canonical_if_imdb(r["video_iri"]), modality="audio", filepath=str(fp),
                       filename=fp.name)
        items.append(it)
        flags[it] = r["flag"]
    return items, flags


def encode(items: Sequence, embedder) -> Tuple[Dict[str, np.ndarray], Dict[str, str], Dict[str, List], List]:
    """Encode each distinct WAV (by SHA-256) once. Returns vectors by item filepath, hash by filepath, groups, failures."""
    by_hash: Dict[str, List] = defaultdict(list)
    digest = {}
    for it in items:
        digest[it.filepath] = c.sha256(Path(it.filepath))
        by_hash[digest[it.filepath]].append(it)
    reps = [group[0] for _, group in sorted(by_hash.items(), key=lambda kv: kv[1][0].filepath)]
    vec_by_hash = {}
    for it, emb in embedder.embed(reps):
        vec_by_hash[digest[it.filepath]] = np.asarray(emb, dtype=np.float32)
    vectors = {it.filepath: vec_by_hash[digest[it.filepath]] for it in items if digest[it.filepath] in vec_by_hash}
    return vectors, digest, by_hash, list(embedder.failures)


def write_tables(items: Sequence, flags: Dict, vectors: Dict[str, np.ndarray], model_id: str, out_dir: Path) -> List[Path]:
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq

    kept = [it for it in items if it.filepath in vectors]
    X = np.vstack([vectors[it.filepath] for it in kept]).astype(np.float32) if kept else np.zeros((0, 512), np.float32)
    dim = X.shape[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = {
        "entity_id": [it.entity_id for it in kept], "kg_uri": [it.kg_uri for it in kept],
        "source_url": [it.source_url for it in kept], "filename": [it.filename for it in kept],
        "model_id": [model_id] * len(kept),
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1), type=pa.float32()), dim),
        "flag": [flags[it] for it in kept],
    }
    pq_path = out_dir / "person_audio_embeddings.parquet"
    pq.write_table(pa.table(cols), str(pq_path), compression="zstd")
    h5_path = out_dir / "embeddings.h5"
    with h5py.File(str(h5_path), "a") as hf:
        if GROUP in hf:
            del hf[GROUP]
        g = hf.create_group(GROUP)
        g.create_dataset("embeddings", data=X, dtype="float32")
        sdt = h5py.string_dtype(encoding="utf-8")
        for k in ("entity_id", "kg_uri", "source_url", "filename", "flag"):
            g.create_dataset(k, data=cols[k], dtype=sdt)
        g.attrs.update(model_id=model_id, embed_dim=dim, count=len(kept),
                       created_at=datetime.now(timezone.utc).isoformat())
    return [pq_path, h5_path]


def mirror_check(video_table: Path, rows: Sequence[Dict[str, str]], out_pairs: set) -> Dict:
    """Every person row of the video table has exactly one audio row (same entity_id and source_url), unless its
    video is ``no_audio_stream`` / ``failed``."""
    import pyarrow.parquet as pq

    t = pq.read_table(video_table, columns=["entity_id", "source_url"]).to_pydict()
    video_rows = [(e, canonical_if_imdb(u)) for e, u in zip(t["entity_id"], t["source_url"]) if str(e).startswith("nm")]
    flag = {(r["entity_id"], canonical_if_imdb(r["video_iri"])): r["flag"] for r in rows}
    expected = {p for p in video_rows if flag.get(p) not in ("no_audio_stream", "failed")}
    excused = sorted(p for p in set(video_rows) if flag.get(p) in ("no_audio_stream", "failed"))
    missing, extra = sorted(expected - out_pairs), sorted(out_pairs - expected)
    return {"video_table": c.rel(video_table), "video_person_rows": len(video_rows),
            "video_person_rows_distinct": len(set(video_rows)),
            "excused_no_audio_or_failed": len(excused), "expected_audio_rows": len(expected),
            "missing": len(missing), "extra": len(extra),
            "missing_list": [list(x) for x in missing[:100]], "extra_list": [list(x) for x in extra[:100]],
            "video_rows_without_extraction_row": sum(1 for p in set(video_rows) if p not in flag),
            "ok": not missing and not extra}


def scanner_check(media_dir: Path, cache: Optional[Path], items: Sequence) -> Dict:
    """The generic scanner (embeddings/scanner.py) must yield the same person-audio items."""
    if cache is None or not cache.is_file():
        return {"checked": False, "reason": "no entity cache"}
    from embeddings.scanner import MediaScanner

    want = {(it.entity_id, it.kg_uri, it.source_url, it.filename) for it in items}
    got = {(it.entity_id, it.kg_uri, it.source_url, it.filename)
           for it in MediaScanner(str(media_dir), str(cache)).scan(["audio"]) if it.entity_id.startswith("nm")}
    return {"checked": True, "items": len(want), "scanner_items": len(got), "only_here": len(want - got),
            "only_scanner": len(got - want), "examples": [list(x) for x in sorted(want ^ got)[:10]],
            "ok": want == got}


def run(media_dir: Path, rows_path: Path, video_table: Path, out_dir: Path, report_dir: Path, embedder,
        cache: Optional[Path] = None, argv: Sequence[str] = ()) -> Dict:
    t0 = time.time()
    rows = c.read_rows(rows_path)
    items, flags = build_items(rows, media_dir)
    missing_files = [it.filepath for it in items if not Path(it.filepath).is_file()]
    if missing_files:
        raise FileNotFoundError(f"{len(missing_files)} WAVs listed in {rows_path} are missing, e.g. {missing_files[:3]}")
    frames = {it.filepath: c.wav_stats(Path(it.filepath))["frames"] for it in items}
    t_enc = time.time()
    vectors, digest, by_hash, failures = encode(items, embedder)
    enc_seconds = time.time() - t_enc
    outputs = write_tables(items, flags, vectors, embedder.model_id, out_dir)

    shared = defaultdict(set)
    rows_per_video = defaultdict(int)
    for it in items:
        shared[it.source_url].add(digest[it.filepath])
        rows_per_video[it.source_url] += 1
    rep_chunks = [c.n_chunks(frames[g[0].filepath]) for g in by_hash.values()]
    out_pairs = {(it.entity_id, it.source_url) for it in items if it.filepath in vectors}
    norms = np.array([np.linalg.norm(v) for v in vectors.values()]) if vectors else np.array([1.0])
    report = {
        "model_id": embedder.model_id,
        "precision": "fp32 (AudioEmbedder always loads CLAP in fp32: its BatchNorm layers do not support fp16)",
        "device": getattr(embedder, "device", None),
        "gpu": c.gpu_name(),
        "rows_in": len(items),
        "rows_by_flag": {f: sum(1 for it in items if flags[it] == f) for f in c.WITH_AUDIO},
        "rows_written": len(out_pairs),
        "distinct_wavs_encoded": len(by_hash),
        "shared_videos": sum(1 for n in rows_per_video.values() if n > 1),
        "shared_videos_with_different_wav_content": sorted(u for u, h in shared.items() if len(h) > 1),
        "failures": [{"file": f, "reason": r} for f, r in failures],
        "chunks_per_clip": c.distribution(rep_chunks) | {"total": int(sum(rep_chunks))},
        "embedding_norm_range": [float(norms.min()), float(norms.max())],
        "encode_seconds": round(enc_seconds, 1),
        "wall_clock_seconds": round(time.time() - t0, 1),
        "outputs": [{"path": c.rel(p), "sha256": c.sha256(p), "bytes": p.stat().st_size} for p in outputs],
        "mirror_check": mirror_check(video_table, rows, out_pairs),
        "scanner_check": scanner_check(media_dir, cache, items),
    }
    report["chunks_per_clip"].pop("total_hours", None)
    c.json_dump(report_dir / "embedding_report.json", report)
    c.write_manifest(report_dir / "run_manifest_embedding.json", "w2 step 3: CLAP person audio",
                     ["python -m scripts.w2.embed_audio", *argv], [rows_path, video_table, *([cache] if cache else [])],
                     outputs + [report_dir / "embedding_report.json"], t0, seed=0,
                     extra_libs=("torch", "transformers", "librosa", "h5py"))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--media-dir", type=Path, required=True)
    ap.add_argument("--rows", type=Path, default=c.RESULTS / "extraction_rows.csv")
    ap.add_argument("--video-table", type=Path, required=True, help="v1.1 video_embeddings.parquet (person rows)")
    ap.add_argument("--cache", type=Path, default=None, help="entity_cache.json, for the scanner cross-check")
    ap.add_argument("--out-dir", type=Path, default=c.REPO / "embeddings_output/v1.2/person_audio")
    ap.add_argument("--report-dir", type=Path, default=c.RESULTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args(argv)

    from embeddings.audio_embedder import AudioEmbedder
    from embeddings.config import AUDIO_BATCH_SIZE

    embedder = AudioEmbedder(device=args.device, batch_size=args.batch_size or AUDIO_BATCH_SIZE)
    r = run(args.media_dir, args.rows, args.video_table, args.out_dir, args.report_dir, embedder, args.cache,
            argv if argv is not None else sys.argv[1:])
    ok = r["mirror_check"]["ok"] and not r["failures"] and r["scanner_check"].get("ok", True)
    print(f"rows {r['rows_written']} (distinct WAVs {r['distinct_wavs_encoded']}); failures {len(r['failures'])}; "
          f"mirror missing {r['mirror_check']['missing']} extra {r['mirror_check']['extra']}; "
          f"chunks median {r['chunks_per_clip'].get('median')}; {r['wall_clock_seconds']:.0f} s")
    print("EMBEDDING CHECKS:", "PASS" if ok else "FAIL (stop and inspect the checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
