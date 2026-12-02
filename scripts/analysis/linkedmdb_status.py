#!/usr/bin/env python3
"""LinkedMDB endpoint status (HANDOVER_small_jobs, J4).

One HTTP GET each to the LinkedMDB SPARQL endpoint and home page, redirects followed, 30 s timeout, the generic
User-Agent; no retry. Records the final URL, the status code (or the error) and the date in
``results/wikidata_counts/linkedmdb_status.json``.

    python3 -m scripts.analysis.linkedmdb_status
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils.wikidata import GENERIC_USER_AGENT  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit  # noqa: E402

URLS = ("http://data.linkedmdb.org/sparql", "http://www.linkedmdb.org/")


def probe(url: str, timeout: float) -> dict:
    out = {"url": url, "requested": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    req = urllib.request.Request(url, headers={"User-Agent": GENERIC_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(2048)
            out.update(status=resp.status, final_url=resp.geturl(), content_type=resp.headers.get("Content-Type"),
                       body_start=body.decode("utf-8", "replace")[:300])
    except urllib.error.HTTPError as e:
        out.update(status=e.code, final_url=e.geturl(), error=f"HTTPError {e.code} {e.reason}")
    except Exception as e:  # noqa: BLE001
        reason = getattr(e, "reason", None)
        out.update(status=None, error=f"{type(e).__name__}: {reason if reason is not None else e}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "results/wikidata_counts/linkedmdb_status.json")
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args(argv)
    results = [probe(u, args.timeout) for u in URLS]
    for r in results:
        print(r["url"], r.get("status"), r.get("final_url", ""), r.get("error", ""))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "git_commit": git_commit(),
        "command": "python3 -m scripts.analysis.linkedmdb_status " + " ".join(argv or sys.argv[1:]),
        "user_agent": GENERIC_USER_AGENT, "timeout_seconds": args.timeout, "redirects": "followed",
        "machine": "laptop", "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
