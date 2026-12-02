#!/usr/bin/env python3
"""W2 Step 1: read-only inventory of the person videos (HANDOVER_W2_person_audio.md, Section 3).

    python -m scripts.w2.inventory --media-dir output --embed-dir embeddings_output \
        --kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz --out-dir results/w2_person_audio

Reports (``inventory.json``): the ``nm`` rows of the v1.1 video / image / text tables; the person video files on
disk and their match with the video table and the KG links; an ffprobe summary of every file (audio stream,
duration, codec, sample rate). ``inventory_files.csv`` lists every file. Exit code 1 if the three sources disagree
by more than ``--tolerance`` (person, video) pairs, or if a person already has an ``audio/`` folder.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from scripts.w2 import common as c


def table_person_rows(path: Path) -> Dict:
    """``nm`` rows of an embedding table: counts and the (entity_id, vi) pairs (vi from filename, else source_url)."""
    import pyarrow.parquet as pq

    cols = [n for n in ("entity_id", "source_url", "filename") if n in pq.read_schema(path).names]
    t = pq.read_table(path, columns=cols).to_pydict()
    rows = [i for i, e in enumerate(t["entity_id"]) if str(e).startswith("nm")]
    out = {"path": c.rel(path), "rows_total": len(t["entity_id"]), "nm_rows": len(rows),
           "nm_entities": len({t["entity_id"][i] for i in rows})}
    if "source_url" in t:
        out["nm_distinct_source_url"] = len({t["source_url"][i] for i in rows})
    pairs = []
    for i in rows:
        fn = t.get("filename", [None] * len(t["entity_id"]))[i] or ""
        m = c.VIDEO_FILE_RE.match(fn)
        vi = m.group(1) if m else c.vi_from_iri(t.get("source_url", [""] * len(t["entity_id"]))[i])
        pairs.append((t["entity_id"][i], vi))
    return {"summary": out, "pairs": pairs,
            "source_urls": {t["source_url"][i] for i in rows} if "source_url" in t else set()}


def compare(name_a: str, a: set, name_b: str, b: set, limit: int = 50) -> Dict:
    only_a, only_b = sorted(a - b), sorted(b - a)
    return {f"only_in_{name_a}": len(only_a), f"only_in_{name_b}": len(only_b),
            f"only_in_{name_a}_list": [list(x) for x in only_a[:limit]],
            f"only_in_{name_b}_list": [list(x) for x in only_b[:limit]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--media-dir", type=Path, required=True)
    ap.add_argument("--embed-dir", type=Path, required=True, help="v1.1 {video,image,text}_embeddings.parquet")
    ap.add_argument("--kg", type=Path, default=c.REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tolerance", type=int, default=10, help="'within a handful' (Section 3)")
    args = ap.parse_args(argv)
    t0 = time.time()
    c.require_tools()

    report: Dict = {"media_dir": str(args.media_dir.resolve())}
    tables = {}
    for mod in ("video", "image", "text"):
        p = args.embed_dir / f"{mod}_embeddings.parquet"
        tables[mod] = table_person_rows(p)
        report[f"{mod}_table"] = tables[mod]["summary"]
    report["person_level_xclip_embeddings_exist"] = tables["video"]["summary"]["nm_rows"] > 0
    report["person_level_text_embeddings_exist"] = tables["text"]["summary"]["nm_rows"] > 0

    files = c.person_videos(args.media_dir)
    bad_names = [f["rel"] for f in files if f["vi_id"] is None]
    file_pairs = {(f["entity_id"], f["vi_id"]) for f in files if f["vi_id"]}
    report["files"] = {
        "person_video_files": len(files), "persons_with_files": len({f["entity_id"] for f in files}),
        "distinct_vi_ids": len({f["vi_id"] for f in files if f["vi_id"]}),
        "unparsed_file_names": bad_names[:50], "unparsed_file_names_count": len(bad_names),
        "persons_with_several_files": sum(1 for k in Counter(f["entity_id"] for f in files).values() if k > 1),
    }
    report["existing_person_audio_dirs"] = c.existing_person_audio_dirs(args.media_dir)

    _, kg_links, _ = c.kg_person_video_links(args.kg)
    report["kg"] = {"path": c.rel(args.kg), "person_video_links": len(kg_links),
                    "persons_with_video": len({p for p, _ in kg_links}),
                    "distinct_videos": len({v for _, v in kg_links}),
                    "videos_shared_by_several_persons": sum(1 for k in Counter(v for _, v in kg_links).values() if k > 1)}

    table_pairs = set(tables["video"]["pairs"])
    report["match"] = {
        "files_vs_video_table": compare("files", file_pairs, "video_table", table_pairs),
        "files_vs_kg": compare("files", file_pairs, "kg", kg_links),
        "video_table_vs_kg": compare("video_table", table_pairs, "kg", kg_links),
        "video_table_duplicate_pairs": len(tables["video"]["pairs"]) - len(table_pairs),
    }

    print(f"ffprobe on {len(files)} files ({args.workers} workers) ...", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        probes = list(ex.map(lambda f: c.probe(f["path"]), files))
    rows = []
    for f, p in zip(files, probes):
        rows.append((f["entity_id"], f["vi_id"] or "", f["rel"], int(p.get("audio_streams", 0) > 0) if p["ok"] else "",
                     "" if p.get("duration_s") is None else round(p["duration_s"], 3), p.get("codec") or "",
                     p.get("sample_rate") or "", p.get("channels") or "", "" if p["ok"] else p["error"]))
    c.write_csv(args.out_dir / "inventory_files.csv",
                ("entity_id", "vi_id", "video_file", "has_audio_stream", "duration_s", "audio_codec",
                 "sample_rate", "channels", "probe_error"), rows)
    ok = [p for p in probes if p["ok"]]
    with_audio = [p for p in ok if p["audio_streams"] > 0]
    report["probe"] = {
        "probed": len(probes), "probe_errors": len(probes) - len(ok),
        "with_audio_stream": len(with_audio), "without_audio_stream": len(ok) - len(with_audio),
        "audio_codecs": dict(Counter(p["codec"] for p in with_audio).most_common()),
        "sample_rates": {str(k): v for k, v in Counter(p["sample_rate"] for p in with_audio).most_common()},
        "channels": {str(k): v for k, v in Counter(p["channels"] for p in with_audio).most_common()},
        "duration_s_all_files": c.distribution([p["duration_s"] for p in ok if p["duration_s"] is not None]),
        "duration_s_files_with_audio": c.distribution([p["duration_s"] for p in with_audio if p["duration_s"] is not None]),
    }
    secs = sum(p["duration_s"] or 0 for p in with_audio)
    report["estimated_wav_bytes"] = int(secs * c.SAMPLE_RATE * 2)

    m = report["match"]
    worst = max(m["files_vs_video_table"]["only_in_files"], m["files_vs_video_table"]["only_in_video_table"],
                m["files_vs_kg"]["only_in_files"], m["files_vs_kg"]["only_in_kg"])
    report["check"] = {"tolerance": args.tolerance, "largest_disagreement": worst,
                       "sources_agree_within_tolerance": worst <= args.tolerance,
                       "no_existing_audio_dirs": not report["existing_person_audio_dirs"]}
    report["runtime_seconds"] = round(time.time() - t0, 1)
    c.json_dump(args.out_dir / "inventory.json", report)
    c.write_manifest(args.out_dir / "run_manifest_inventory.json", "w2 step 1: inventory",
                     ["python -m scripts.w2.inventory", *(argv if argv is not None else sys.argv[1:])],
                     [args.kg, *(args.embed_dir / f"{m}_embeddings.parquet" for m in ("video", "image", "text"))],
                     [args.out_dir / "inventory.json", args.out_dir / "inventory_files.csv"], t0)
    print(f"files {len(files)}, video-table nm rows {report['video_table']['nm_rows']}, KG links {len(kg_links)}; "
          f"largest disagreement {worst}; without audio stream {report['probe']['without_audio_stream']}; "
          f"existing audio dirs {len(report['existing_person_audio_dirs'])}")
    good = report["check"]["sources_agree_within_tolerance"] and report["check"]["no_existing_audio_dirs"]
    print("INVENTORY CHECK:", "PASS" if good else "FAIL (stop and inspect the inventory)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
