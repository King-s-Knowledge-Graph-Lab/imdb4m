#!/usr/bin/env python3
"""W2 Step 4.1-4.2: draw the 50-clip listening sample and write the sheet (HANDOVER_W2_person_audio.md, Section 6).

    python -m scripts.w2.listening_sheet --kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz \
        [--media-dir output --copy-to listening_clips --format mp3]

Samples 50 distinct ``video_iri`` values of ``extraction_rows.csv`` uniformly at random (numpy
``default_rng(0)``), flagged rows included; a video shared by several persons is one clip, and its row lists
all of them (``;``-separated). Sorted by sample order. ``category``, ``music_present`` and ``notes`` are left
empty for the annotator. ``--copy-to`` copies (or transcodes to MP3) the sampled WAVs to a git-ignored folder for
listening; no audio is ever committed.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from scripts.w2 import common as c

SHEET_FIELDS = ("sample_no", "entity_id", "person_name", "video_iri", "video_name", "duration_s", "wav_path", "flag",
                "category", "music_present", "notes")
CATEGORIES = ("own_voice", "other_speech", "music_only", "no_usable_audio")


def sample_videos(rows: Sequence[Dict[str, str]], n: int, seed: int) -> List[str]:
    videos = sorted({r["video_iri"] for r in rows}, key=lambda v: (int(c.vi_from_iri(v)[2:]), v))
    if n > len(videos):
        raise ValueError(f"cannot sample {n} of {len(videos)} videos")
    idx = np.random.default_rng(seed).choice(len(videos), size=n, replace=False)
    return [videos[i] for i in idx]


def kg_names(kg_path: Path, iris: set) -> Dict[str, str]:
    from rdflib import URIRef

    from scripts.utils.kg_io import load_kg

    g = load_kg(kg_path)
    name = URIRef("http://schema.org/name")
    out = {}
    for iri in iris:
        vals = sorted(str(o) for o in g.objects(URIRef(iri), name))
        out[iri] = " | ".join(vals)
    return out


def sheet_rows(rows: Sequence[Dict[str, str]], sample: Sequence[str], names: Dict[str, str]) -> List[List]:
    by_video = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["entity_id"]):
        by_video[r["video_iri"]].append(r)
    out = []
    for k, v in enumerate(sample, 1):
        rs = by_video[v]
        first = next((r for r in rs if r["wav_file"]), rs[0])
        flags = sorted({r["flag"] for r in rs})
        out.append([k, ";".join(r["entity_id"] for r in rs),
                    ";".join(names.get(c.person_iri(r["entity_id"]), "") for r in rs),
                    v, names.get(v, ""), first["duration_s"], first["wav_file"], ";".join(flags), "", "", ""])
    return out


def copy_clips(sheet: Sequence[Sequence], media_dir: Path, dest: Path, fmt: str) -> List[str]:
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for row in sheet:
        wav = row[6]
        if not wav:
            continue
        src = media_dir / wav
        name = f"{int(row[0]):02d}_{Path(wav).stem}"
        if fmt == "wav":
            target = dest / f"{name}.wav"
            shutil.copy2(src, target)
        else:
            target = dest / f"{name}.mp3"
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "libmp3lame",
                            "-q:a", "2", str(target)], check=True)
        written.append(target.name)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=c.RESULTS / "extraction_rows.csv")
    ap.add_argument("--kg", type=Path, default=c.REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--out", type=Path, default=c.RESULTS / "listening_sheet.csv")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--media-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None, help="git-ignored folder for the sampled clips")
    ap.add_argument("--format", choices=("wav", "mp3"), default="wav")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet (it may already be filled in)")
    args = ap.parse_args(argv)
    t0 = time.time()

    if args.out.exists() and not args.force:
        print(f"ERROR: {args.out} exists (it may hold the annotator's answers); use --force to overwrite", file=sys.stderr)
        return 2
    rows = c.read_rows(args.rows)
    sample = sample_videos(rows, args.n, args.seed)
    persons = {c.person_iri(r["entity_id"]) for r in rows if r["video_iri"] in set(sample)}
    names = kg_names(args.kg, set(sample) | persons)
    sheet = sheet_rows(rows, sample, names)
    c.write_csv(args.out, SHEET_FIELDS, sheet)
    copied = []
    if args.copy_to:
        if args.media_dir is None:
            print("ERROR: --copy-to needs --media-dir", file=sys.stderr)
            return 2
        copied = copy_clips(sheet, args.media_dir, args.copy_to, args.format)
    c.write_manifest(args.out.parent / "run_manifest_listening_sheet.json", "w2 step 4: listening sample",
                     ["python -m scripts.w2.listening_sheet", *(argv if argv is not None else sys.argv[1:])],
                     [args.rows, args.kg], [args.out], t0, seed=args.seed,
                     sample=dict(n=args.n, rng="numpy.random.default_rng(seed).choice(distinct videos, n, replace=False)",
                                 population_distinct_videos=len({r["video_iri"] for r in rows}),
                                 categories=list(CATEGORIES), clips_copied=len(copied)))
    print(f"sheet {args.out}: {len(sheet)} clips; flags {sorted({x for r in sheet for x in r[7].split(';')})}; "
          f"copied {len(copied)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
