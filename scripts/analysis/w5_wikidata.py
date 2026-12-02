#!/usr/bin/env python3
"""W5 (a): Wikidata snapshots for the representativeness comparison (HANDOVER_W5_seed_sensitivity, Section 2.2).

    python -m scripts.analysis.w5_wikidata --out-dir results/w5/dryrun/labels

One aggregated query per attribute (decade, country of origin, original language) over Wikidata films with an
IMDb ID, and one query for P577 / P495 (plus P31 and P345 as checks) of the 376 seed QIDs. Each reference query
first tries instances of film including subclasses (``wdt:P31/wdt:P279* wd:Q11424``); on a timeout (or another
server error) it falls back
to direct instances (``wdt:P31 wd:Q11424``). Both attempts are recorded in the snapshot. Counts are grouped by
the film's earliest P577 year (1980-2025), so any year window inside that range can be cut from the snapshot; the
country and language queries also group by ``k``, the film's number of distinct values, for fractional counting.
Seed P364 is not queried again: it is in ``results/w3/labels/wikidata_p364_raw.json``.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils import wikidata as wd  # noqa: E402

YEAR_MIN, YEAR_MAX = 1980, 2025
INSTANCE = {
    "subclasses": "wdt:P31/wdt:P279* wd:Q11424",
    "direct": "wdt:P31 wd:Q11424",
}
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
"""
FILM_YEAR = """      ?film %INSTANCE% ;
            wdt:P345 ?imdb ;
            wdt:P577 ?date .
      FILTER(STRSTARTS(?imdb, "tt"))
      FILTER(DATATYPE(?date) = xsd:dateTime)"""

DECADE_QUERY = PREFIXES + """SELECT ?year (COUNT(?film) AS ?films) WHERE {
  { SELECT ?film (MIN(YEAR(?date)) AS ?year) WHERE {
""" + FILM_YEAR + """
    } GROUP BY ?film }
  FILTER(?year >= %YMIN% && ?year <= %YMAX%)
} GROUP BY ?year ORDER BY ?year"""

VALUE_QUERY = PREFIXES + """SELECT ?year ?k ?value ?valueLabel ?films WHERE {
  { SELECT ?year ?k ?value (COUNT(?film) AS ?films) WHERE {
      { SELECT ?film (MIN(YEAR(?date)) AS ?year) (COUNT(DISTINCT ?v) AS ?k) WHERE {
""" + FILM_YEAR.replace("      ", "          ") + """
          ?film wdt:%PROP% ?v .
          FILTER(isIRI(?v))
        } GROUP BY ?film }
      FILTER(?year >= %YMIN% && ?year <= %YMAX%)
      ?film wdt:%PROP% ?value .
      FILTER(isIRI(?value))
    } GROUP BY ?year ?k ?value }
  OPTIONAL { ?value rdfs:label ?valueLabel . FILTER(LANG(?valueLabel) = "en") }
}"""

SEED_QUERY = PREFIXES + """SELECT ?item ?prop ?value ?valueLabel WHERE {
  VALUES ?item { %VALUES% }
  { ?item wdt:P577 ?value . BIND("P577" AS ?prop) }
  UNION { ?item wdt:P495 ?value . BIND("P495" AS ?prop) }
  UNION { ?item wdt:P31 ?value . BIND("P31" AS ?prop) }
  UNION { ?item wdt:P345 ?value . BIND("P345" AS ?prop) }
  UNION { ?item owl:sameAs ?value . BIND("redirect" AS ?prop) }
  OPTIONAL { ?value rdfs:label ?valueLabel . FILTER(LANG(?valueLabel) = "en") }
}"""

ATTRIBUTES = {"decade": None, "country": "P495", "language": "P364"}


def reference_query(attribute: str, instance: str) -> str:
    q = DECADE_QUERY if ATTRIBUTES[attribute] is None else VALUE_QUERY.replace("%PROP%", ATTRIBUTES[attribute])
    return q.replace("%INSTANCE%", INSTANCE[instance]).replace("%YMIN%", str(YEAR_MIN)).replace("%YMAX%", str(YEAR_MAX))


def failure_kind(exc: Exception) -> str:
    """``timeout`` (server or client), ``server_error`` (other 5xx) or ``other``."""
    if isinstance(exc, urllib.error.HTTPError):
        body = exc.read().decode("utf-8", "replace") if exc.fp else ""
        if exc.code >= 500:
            return "timeout" if ("Timeout" in body or exc.code in (502, 504)) else "server_error"
        return "other"
    if isinstance(exc, (socket.timeout, TimeoutError)) or (
            isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (socket.timeout, TimeoutError))):
        return "timeout"
    return "other"


def fetch_reference(attribute: str, user_agent: str, timeout: float, post=None, log=print) -> Dict:
    attempts: List[Dict] = []
    for instance in ("subclasses", "direct"):
        query = reference_query(attribute, instance)
        retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
        t0 = time.time()
        try:
            res = wd.sparql_query(query, user_agent=user_agent, timeout=timeout, post=post, log=log)
        except Exception as exc:  # noqa: BLE001
            kind = failure_kind(exc)
            if kind == "other" or instance == "direct":
                raise
            attempts.append({"instance": instance, "query": query, "retrieved": retrieved, "status": kind,
                             "seconds": round(time.time() - t0, 1), "error": repr(exc)[:300]})
            log(f"{attribute}: {instance} failed ({kind}) after {time.time() - t0:.0f} s")
            continue
        attempts.append({"instance": instance, "query": query, "retrieved": retrieved, "status": "ok",
                         "seconds": round(time.time() - t0, 1), "rows": len(res["results"]["bindings"])})
        log(f"{attribute}: {instance} ok, {len(res['results']['bindings'])} rows in {time.time() - t0:.0f} s")
        return {"attribute": attribute, "endpoint": wd.ENDPOINT, "user_agent": user_agent,
                "instance": instance, "instance_pattern": INSTANCE[instance], "year_min": YEAR_MIN,
                "year_max": YEAR_MAX, "retrieved": retrieved, "query": query, "attempts": attempts, **res}
    raise AssertionError("unreachable")


README = """# Wikidata snapshots (W5 representativeness, {label})

For part (a) of `docs/handovers/HANDOVER_W5_seed_sensitivity.md` (Section 2.2). Aggregated counts only; every
query was sent once from the laptop to `{endpoint}` with the User-Agent `{user_agent}`.

| File | Query | Retrieved (UTC) | Instance rule | Rows |
|---|---|---|---|---|
{table}

- **Reference population:** Wikidata items that are instances of film (Q11424; see the instance rule per file)
  and have an IMDb ID (P345 starting with `tt`), with at least one P577 (publication date) value. A film's year is
  the earliest year of its truthy P577 values; counts are grouped by that year ({ymin}-{ymax}), so the analysis
  can cut any window inside it. For country of origin (P495) and original language (P364), the counts are
  grouped by (year, `k`, value), where `k` is the film's number of distinct truthy values: a film with `k` values
  contributes `1/k` to each (fractional counting). Truthy (`wdt:`) values are the preferred-rank values if a
  statement has any, otherwise the normal-rank values; deprecated values are excluded.
- **Instance rule:** each reference query first tried instances of film including subclasses
  (`wdt:P31/wdt:P279* wd:Q11424`), and fell back to direct instances (`wdt:P31 wd:Q11424`) on a timeout or another
  server error; every
  attempt is listed in the file's `attempts`.
- **Seeds:** `wikidata_seeds_raw.json` holds the truthy P577, P495, P31 and P345 values (and redirects) of the 376
  seed QIDs from `data/kg/v1.2/sameas_mappings_v1.2.ttl` (sha256 `{sameas_sha}`), sent in {n_batches} batches with
  `VALUES`. Seed P364 comes from the W3 snapshot (`results/w3/labels/wikidata_p364_raw.json`, retrieved
  {w3_retrieved}), with the same truthy rule.

## Queries
{queries}
"""


def write_readme(out_dir: Path, snaps: Dict[str, Dict], seeds: Dict, label: str) -> None:
    rows, queries = [], []
    for name, s in snaps.items():
        rows.append(f"| `wikidata_reference_{name}.json` | {name} | {s['retrieved']} | {s['instance']} "
                    f"(`{s['instance_pattern']}`) | {len(s['results']['bindings'])} |")
        for a in s["attempts"]:
            queries.append(f"\n### {name}, {a['instance']} ({a['status']}, {a['seconds']} s, {a['retrieved']})\n\n"
                           f"```sparql\n{a['query']}\n```")
    rows.append(f"| `wikidata_seeds_raw.json` | seed P577, P495, P31, P345 | {seeds['retrieved']} | - | "
                f"{len(seeds['results']['bindings'])} |")
    queries.append(f"\n### seeds (`%VALUES%` is replaced by the batch's QIDs)\n\n```sparql\n{SEED_QUERY}\n```")
    w3 = json.loads((REPO / "results/w3/labels/wikidata_p364_raw.json").read_text(encoding="utf-8"))
    (out_dir / "README.md").write_text(README.format(
        label=label, endpoint=wd.ENDPOINT, user_agent=seeds["user_agent"], table="\n".join(rows), ymin=YEAR_MIN,
        ymax=YEAR_MAX, sameas_sha=seeds["sameas"]["sha256"], n_batches=len(seeds["batches"]),
        w3_retrieved=w3["retrieved"], queries="\n".join(queries)), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w5/dryrun/labels")
    ap.add_argument("--sameas", type=Path, default=REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl")
    ap.add_argument("--timeout", type=float, default=90.0, help="client timeout per query (the server stops at 60 s)")
    ap.add_argument("--readme-only", action="store_true", help="rewrite README.md from the existing snapshots")
    ap.add_argument("--label", default="dry run")
    args = ap.parse_args(argv)

    from scripts.v12.build_kg_v12 import sha256

    out = args.out_dir
    if args.readme_only:
        snaps = {a: json.loads((out / f"wikidata_reference_{a}.json").read_text(encoding="utf-8")) for a in ATTRIBUTES}
        write_readme(out, snaps, json.loads((out / "wikidata_seeds_raw.json").read_text(encoding="utf-8")), args.label)
        return 0
    existing = [p.name for p in out.glob("wikidata_*.json")] if out.exists() else []
    if existing:
        print(f"ERROR: snapshots already exist in {out} ({existing}); the queries are sent once", file=sys.stderr)
        return 2
    qids = wd.sameas_qids(args.sameas, "title")
    multi = {k: v for k, v in qids.items() if len(v) != 1}
    if len(qids) != 376 or multi:
        print(f"ERROR: expected 376 seed movies with one QID each; got {len(qids)}, multi {multi}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    ua = wd.GENERIC_USER_AGENT

    retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    item_qids = sorted({v[0] for v in qids.values()}, key=wd.qid_key)
    res = wd.sparql_values_batches(SEED_QUERY, item_qids, user_agent=ua)
    seeds = {"retrieved": retrieved, "endpoint": wd.ENDPOINT, "user_agent": ua, "query": SEED_QUERY,
             "sameas": {"path": str(args.sameas.relative_to(REPO)), "sha256": sha256(args.sameas)},
             "qids": {tt: v[0] for tt, v in qids.items()}, **res}
    (out / "wikidata_seeds_raw.json").write_text(json.dumps(seeds, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    snaps = {}
    for attribute in ATTRIBUTES:
        time.sleep(2.0)
        snaps[attribute] = fetch_reference(attribute, ua, args.timeout)
        (out / f"wikidata_reference_{attribute}.json").write_text(
            json.dumps(snaps[attribute], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_readme(out, snaps, seeds, args.label)
    for a, s in snaps.items():
        print(a, s["instance"], len(s["results"]["bindings"]), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
