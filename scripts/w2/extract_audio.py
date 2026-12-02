#!/usr/bin/env python3
"""W2 Step 2: extract the audio track of every person video (HANDOVER_W2_person_audio.md, Section 4).

    python -m scripts.w2.extract_audio --media-dir output --out-dir results/w2_person_audio

For each ``<media_dir>/nm*/videos/vi<id>_*.mp4``: ``ffmpeg -i <video> -vn -ac 1 -ar 48000 -c:a pcm_s16le``
into ``<media_dir>/<nm>/audio/<nm>_audio_<vi>.wav``, as is (no filtering, normalisation or separation).
Flags: ``no_audio_stream`` (no WAV), ``failed`` (ffmpeg error, no WAV), ``silent`` (RMS below -60 dBFS over the
whole clip; WAV kept), ``ok``. Nothing is deleted.

Refuses to start if any person folder already has an ``audio/`` entry, unless ``--resume`` is given, in which
case only WAVs written by this script (``<nm>_audio_<vi>.wav``) may be present and they are re-used.
Exit code 3 if more than 5% of the videos have no audio stream or fail (stop for a manual check).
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

MAX_UNUSABLE_SHARE = 0.05


def extract_one(f: Dict, media_dir: Path, resume: bool) -> Dict:
    nm, vi = f["entity_id"], f["vi_id"]
    adir = media_dir / nm / "audio"
    wav = adir / c.wav_name(nm, vi)
    row = {"entity_id": nm, "video_iri": c.video_iri(vi), "video_file": f["rel"], "wav_file": "",
           "duration_s": "", "flag": "", "rms_dbfs": None, "error": None}
    p = c.probe(f["path"])
    if not p["ok"]:
        row.update(flag="failed", error="ffprobe: " + p["error"])
        return row
    if p["audio_streams"] == 0:
        row.update(flag="no_audio_stream",
                   duration_s="" if p["duration_s"] is None else round(p["duration_s"], 3))
        return row
    if not (resume and wav.is_file()):
        adir.mkdir(exist_ok=True)
        err = c.extract_wav(f["path"], wav)
        if err:
            row.update(flag="failed", error="ffmpeg: " + err)
            return row
    try:
        s = c.wav_stats(wav)
    except Exception as e:  # unreadable output: record, keep the file for inspection
        row.update(flag="failed", error=f"wav read: {e}", wav_file=str(wav.relative_to(media_dir)))
        return row
    if s["sample_rate"] != c.SAMPLE_RATE or s["channels"] != 1:
        row.update(flag="failed", error=f"unexpected WAV format {s['sample_rate']} Hz x {s['channels']}")
    else:
        row["flag"] = "silent" if s["rms_dbfs"] < c.SILENCE_DBFS else "ok"
    row.update(wav_file=str(wav.relative_to(media_dir)), duration_s=round(s["duration_s"], 3),
               rms_dbfs=s["rms_dbfs"], wav_bytes=wav.stat().st_size, frames=s["frames"])
    return row


def check_preconditions(media_dir: Path, resume: bool) -> List[str]:
    """Problems that must stop the run (Section 4.2)."""
    existing = c.existing_person_audio_dirs(media_dir)
    if not existing:
        return []
    if not resume:
        return [f"{len(existing)} person folder(s) already have audio/ (e.g. {existing[:5]}); "
                "stop and check the inventory (or pass --resume to continue an interrupted run of this script)"]
    foreign = []
    for nm in existing:
        a = media_dir / nm / "audio"
        if not a.is_dir():
            foreign.append(str(a))
            continue
        for x in a.iterdir():
            m = c.WAV_FILE_RE.match(x.name)
            if not (m and m.group(1) == nm) and not x.name.endswith(".wav.part"):
                foreign.append(str(x.relative_to(media_dir)))
    return [f"audio/ folders hold files this script did not write: {foreign[:10]}"] if foreign else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--media-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    c.require_tools()

    problems = check_preconditions(args.media_dir, args.resume)
    if problems:
        for p in problems:
            print("ERROR:", p, file=sys.stderr)
        return 2
    files = c.person_videos(args.media_dir)
    unnamed = [f["rel"] for f in files if f["vi_id"] is None]
    if unnamed:
        print(f"ERROR: {len(unnamed)} video files without a vi ID in the name, e.g. {unnamed[:5]}", file=sys.stderr)
        return 2
    for p in args.media_dir.glob("nm*/audio/*.wav.part"):
        p.unlink()

    print(f"extracting {len(files)} person videos with {args.workers} workers ...", flush=True)
    rows: List[Dict] = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(lambda f: extract_one(f, args.media_dir, args.resume), files), 1):
            rows.append(r)
            if i % 250 == 0 or i == len(files):
                print(f"  {i}/{len(files)} ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["entity_id"], r["video_iri"]))

    c.write_csv(args.out_dir / "extraction_rows.csv", c.ROW_FIELDS, ([r[k] for k in c.ROW_FIELDS] for r in rows))
    flags = Counter(r["flag"] for r in rows)
    wav_rows = [r for r in rows if r["flag"] in c.WITH_AUDIO]
    distinct = {r["video_iri"]: r["flag"] for r in rows}
    unusable = flags["no_audio_stream"] + flags["failed"]
    share = unusable / len(rows) if rows else 0.0
    report = {
        "rows": len(rows),
        "persons": len({r["entity_id"] for r in rows}),
        "distinct_videos": len(distinct),
        "flags": {f: flags.get(f, 0) for f in c.FLAGS},
        "flags_distinct_videos": {f: sum(1 for v in distinct.values() if v == f) for f in c.FLAGS},
        "silence_threshold_dbfs": c.SILENCE_DBFS,
        "wav_duration_s": c.distribution([float(r["duration_s"]) for r in wav_rows]),
        "wav_duration_s_distinct_videos": c.distribution(
            [float(r["duration_s"]) for r in {r["video_iri"]: r for r in wav_rows}.values()]),
        "wav_bytes_total": int(sum(r.get("wav_bytes", 0) for r in wav_rows)),
        "rms_dbfs": c.distribution([r["rms_dbfs"] for r in wav_rows if r["rms_dbfs"] not in (None, float("-inf"))]),
        "digital_silence": sum(1 for r in wav_rows if r["rms_dbfs"] == float("-inf")),
        "flagged_rows": [{k: r[k] for k in ("entity_id", "video_iri", "video_file", "flag", "rms_dbfs", "error")}
                         for r in rows if r["flag"] != "ok"],
        "no_audio_or_failed_share": share,
        "above_5_percent": share > MAX_UNUSABLE_SHARE,
        "ffmpeg_command": "ffmpeg -i <video> -vn -ac 1 -ar 48000 -c:a pcm_s16le <wav>",
        "ffmpeg": c.ffmpeg_version(),
        "workers": args.workers,
        "resumed": args.resume,
        "wall_clock_seconds": round(time.time() - t0, 1),
    }
    report["rms_dbfs"].pop("total_hours", None)
    c.json_dump(args.out_dir / "extraction_report.json", report)
    c.write_manifest(args.out_dir / "run_manifest_extraction.json", "w2 step 2: audio extraction",
                     ["python -m scripts.w2.extract_audio", *(argv if argv is not None else sys.argv[1:])],
                     [args.media_dir], [args.out_dir / "extraction_rows.csv", args.out_dir / "extraction_report.json"],
                     t0, hash_inputs=False)
    print(f"rows {len(rows)}: {dict(flags)}; WAV hours {report['wav_duration_s'].get('total_hours', 0):.1f}; "
          f"{report['wall_clock_seconds']:.0f} s")
    if report["above_5_percent"]:
        print(f"WARNING: {share:.1%} of the videos have no audio stream or failed (> 5%): check before continuing")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
