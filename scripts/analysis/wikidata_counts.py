#!/usr/bin/env python3
"""Wikidata film counts for Section 2 and the positioning table (HANDOVER_small_jobs, J3).

One aggregated query per count against the public endpoint, with the generic User-Agent (no e-mail), each sent
once (a retry only on HTTP 429/503, as in ``scripts/utils/wikidata.py``). Films are direct instances
(``wdt:P31 wd:Q11424``); the "films" and "IMDb ID" counts are repeated with subclasses
(``wdt:P31/wdt:P279*``). A timeout is recorded, not retried or split. Writes ``counts.json`` (date, query text,
result or error per count), ``counts.csv`` and ``run_manifest.json`` to ``results/wikidata_counts/``.

    python3 -m scripts.analysis.wikidata_counts
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis.w5_wikidata import failure_kind  # noqa: E402
from scripts.utils import wikidata as wd  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit  # noqa: E402

PREFIXES = "PREFIX wd: <http://www.wikidata.org/entity/>\nPREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
DIRECT, SUBCLASSES = "wdt:P31 wd:Q11424", "wdt:P31/wdt:P279* wd:Q11424"
FILMS = "SELECT (COUNT(DISTINCT ?f) AS ?n) WHERE { ?f %s%s . }"
TRUTHY = 'FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))'

COUNTS = [
    ("films", "direct", FILMS % (DIRECT, "")),
    ("imdb_id", "direct", FILMS % (DIRECT, " ; wdt:P345 []")),
    ("image", "direct", FILMS % (DIRECT, " ; wdt:P18 []")),
    ("video", "direct", FILMS % (DIRECT, " ; wdt:P10 []")),
    ("youtube_video_id", "direct", FILMS % (DIRECT, " ; wdt:P1651 []")),
    ("audio", "direct", FILMS % (DIRECT, " ; wdt:P51 []")),
    ("relation_types", "direct",
     "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?f %s ; ?p ?o . %s }" % (DIRECT, TRUTHY)),
    ("statements", "direct", "SELECT (COUNT(*) AS ?n) WHERE { ?f %s ; ?p ?o . %s }" % (DIRECT, TRUTHY)),
    ("films", "subclasses", FILMS % (SUBCLASSES, "")),
    ("imdb_id", "subclasses", FILMS % (SUBCLASSES, " ; wdt:P345 []")),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/wikidata_counts")
    ap.add_argument("--timeout", type=float, default=90.0, help="client timeout (the server limit is 60 s)")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between queries")
    args = ap.parse_args(argv)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    snaps = []
    for i, (name, instance, query) in enumerate(COUNTS):
        if i:
            time.sleep(args.pause)
        query = PREFIXES + query
        retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
        t = time.time()
        snap = {"count": name, "instance": instance, "retrieved": retrieved, "query": query}
        try:
            res = wd.sparql_query(query, user_agent=wd.GENERIC_USER_AGENT, timeout=args.timeout)
            snap.update(status="ok", value=int(res["results"]["bindings"][0]["n"]["value"]), result=res)
        except Exception as exc:  # noqa: BLE001
            snap.update(status=failure_kind(exc), value=None, error=repr(exc)[:300])
        snap["seconds"] = round(time.time() - t, 1)
        print(f"{name} ({instance}): {snap['status']} {snap['value']} in {snap['seconds']} s", flush=True)
        snaps.append(snap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "counts.json").write_text(json.dumps(
        {"endpoint": wd.ENDPOINT, "user_agent": wd.GENERIC_USER_AGENT, "counts": snaps}, indent=2) + "\n")
    with open(args.out_dir / "counts.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("count", "instance", "value", "status", "seconds", "retrieved"))
        w.writerows((s["count"], s["instance"], s["value"], s["status"], s["seconds"], s["retrieved"]) for s in snaps)
    manifest_path = args.out_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"task": "small-jobs", "runs": {}}
    manifest["runs"]["wikidata_counts"] = {
        "git_commit": git_commit(),
        "command": "python3 -m scripts.analysis.wikidata_counts " + " ".join(argv or sys.argv[1:]),
        "inputs": [{"endpoint": wd.ENDPOINT}],
        "outputs": ["results/wikidata_counts/counts.json", "results/wikidata_counts/counts.csv"],
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
