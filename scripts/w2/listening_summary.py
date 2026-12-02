#!/usr/bin/env python3
"""W2 Step 4.5-4.6: summarise the filled listening sheet (HANDOVER_W2_person_audio.md, Section 6).

    python -m scripts.w2.listening_summary

Reads ``results/w2_person_audio/listening_sheet.csv`` (filled by the annotator) and writes ``listening_summary.json``:
count and share per category with 95% Wilson intervals, the share with ``music_present``, the agreement between
the automatic ``silent`` flag and ``no_usable_audio``, and the go/no-go by the agreed rule (#15): release the
person audio unless more than 20% of the sample (10 of 50) is ``no_usable_audio``.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from scripts.w2 import common as c
from scripts.w2.listening_sheet import CATEGORIES

Z95 = 1.959963984540054
NO_GO_SHARE = 0.20


def wilson(k: int, n: int, z: float = Z95) -> List[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def proportion(k: int, n: int) -> Dict:
    return {"count": k, "share": k / n if n else 0.0, "wilson_95": wilson(k, n)}


def summarise(rows: List[Dict[str, str]]) -> Dict:
    n = len(rows)
    bad = [(r["sample_no"], r["category"], r["music_present"]) for r in rows
           if r["category"] not in CATEGORIES or r["music_present"] not in ("yes", "no")]
    if bad:
        raise ValueError(f"unfilled or invalid labels (sample_no, category, music_present): {bad[:10]}")

    silent = [r["flag"] == "silent" for r in rows]
    unusable = [r["category"] == "no_usable_audio" for r in rows]
    table = {
        "silent_and_no_usable_audio": sum(s and u for s, u in zip(silent, unusable)),
        "silent_but_usable": sum(s and not u for s, u in zip(silent, unusable)),
        "not_silent_but_no_usable_audio": sum(u and not s for s, u in zip(silent, unusable)),
        "not_silent_and_usable": sum(not s and not u for s, u in zip(silent, unusable)),
    }
    n_silent = sum(silent)
    agreement = {
        "silent_clips_in_sample": n_silent,
        "no_usable_audio_in_sample": sum(unusable),
        **table,
        "agreement": (table["silent_and_no_usable_audio"] + table["not_silent_and_usable"]) / n if n else None,
    }
    if n_silent == 0:
        agreement["note"] = ("no clip flagged silent is in the sample, so the sample cannot test whether the flag "
                             "catches unusable audio; it only shows that no unflagged clip was unusable")

    k_unusable = sum(unusable)
    limit = NO_GO_SHARE * n
    return {
        "clips": n,
        "sample": "50 distinct video IRIs, uniform, seed 0 (listening_sheet.csv)",
        "categories": {cat: proportion(sum(r["category"] == cat for r in rows), n) for cat in CATEGORIES},
        "music_present": proportion(sum(r["music_present"] == "yes" for r in rows), n),
        "silent_flag_vs_no_usable_audio": agreement,
        "go_no_go": {
            "rule": f"go unless no_usable_audio > {NO_GO_SHARE:.0%} of the sample (#15)",
            "no_usable_audio": k_unusable,
            "limit": limit,
            "decision": "go" if k_unusable <= limit else "no-go",
        },
        "interval": "Wilson score, 95%",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=c.RESULTS / "listening_sheet.csv")
    ap.add_argument("--out", type=Path, default=c.RESULTS / "listening_summary.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    with open(args.sheet, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = summarise(rows)
    c.json_dump(args.out, summary)
    c.write_manifest(args.out.parent / "run_manifest_listening_summary.json", "w2 step 4.5: listening summary",
                     ["python -m scripts.w2.listening_summary", *(argv if argv is not None else sys.argv[1:])],
                     [args.sheet], [args.out], t0)
    cats = ", ".join(f"{k} {v['count']}" for k, v in summary["categories"].items())
    print(f"{summary['clips']} clips: {cats}; music present {summary['music_present']['count']}; "
          f"silent in sample {summary['silent_flag_vs_no_usable_audio']['silent_clips_in_sample']}; "
          f"decision: {summary['go_no_go']['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
