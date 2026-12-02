#!/usr/bin/env python3
"""W3: original-language labels of the seed movies from Wikidata P364 (HANDOVER_W3, Section 3.1, revised 30 Oct).

    python -m scripts.analysis.w3_language_labels              # query Wikidata once, write the snapshot
    python -m scripts.analysis.w3_language_labels --from-raw   # rebuild language_labels.csv from the snapshot

QIDs come from ``data/kg/v1.2/sameas_mappings_v1.2.ttl``. The query reads every P364 statement with its rank;
deprecated statements are ignored. A movie with several values takes the value that has preferred rank when
exactly one value has it, and otherwise the ``chosen_qid`` in ``language_overrides.csv``. The script stops if
a movie with several values has no row, or if a row's ``chosen_qid`` is not one of that movie's P364 values.
The top-5 / "Other" mapping is applied later, on the pool (``language_labels_from_key`` in
``plots/embedding_projections.py``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils import wikidata as wd  # noqa: E402

DEPRECATED = "http://wikiba.se/ontology#DeprecatedRank"

QUERY = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
SELECT ?item ?redirect ?lang ?langLabel ?rank WHERE {
  VALUES ?item { %VALUES% }
  OPTIONAL { ?item owl:sameAs ?redirect . }
  OPTIONAL {
    ?item p:P364 ?st .
    ?st ps:P364 ?lang ;
        wikibase:rank ?rank .
    OPTIONAL { ?lang rdfs:label ?langLabel . FILTER(LANG(?langLabel) = "en") }
  }
}"""

CSV_HEADER = ("entity_id", "qid", "n_p364", "p364_qids", "p364_labels", "chosen_qid", "chosen_label")


def movie_values(bindings: List[dict]) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, dict]]:
    """``movie QID -> [(language QID, English label)]`` (non-deprecated, sorted by QID) and per-movie notes."""
    vals: Dict[str, Dict[str, str]] = {}
    notes: Dict[str, dict] = {}
    for b in bindings:
        item = wd.entity_qid(wd.binding_value(b, "item"))
        vals.setdefault(item, {})
        n = notes.setdefault(item, {"redirect": None, "deprecated": [], "non_item_values": 0, "preferred": []})
        if wd.binding_value(b, "redirect"):
            n["redirect"] = wd.entity_qid(wd.binding_value(b, "redirect"))
        lang_iri = wd.binding_value(b, "lang")
        if lang_iri is None:
            continue
        lang = wd.entity_qid(lang_iri)
        if lang is None:
            n["non_item_values"] += 1
            continue
        rank = wd.binding_value(b, "rank")
        if rank == DEPRECATED:
            n["deprecated"].append(lang)
            continue
        if rank and rank.endswith("PreferredRank"):
            n["preferred"].append(lang)
        vals[item][lang] = wd.binding_value(b, "langLabel") or lang
    out = {q: sorted(v.items(), key=lambda kv: wd.qid_key(kv[0])) for q, v in vals.items()}
    return out, notes


class LanguageOverrideError(Exception):
    """A several-P364 movie has no override row, or a row's chosen_qid is not one of its P364 values."""


def load_overrides(path: Path) -> Dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["entity_id"]: r for r in csv.DictReader(fh)}


def choose_language(entity_id: str, values: List[Tuple[str, str]], preferred: set,
                    override: dict) -> Tuple[str, str]:
    """One language for a movie that has several P364 values.

    Preferred rank wins when exactly one value has it. Otherwise the override row's ``chosen_qid``.
    ``values`` is non-empty. Raises ``LanguageOverrideError`` for a missing row or a chosen_qid that
    is not one of this movie's P364 values.
    """
    qids = {q for q, _ in values}
    if override is None:
        raise LanguageOverrideError(f"{entity_id}: several P364 values and no row in language_overrides.csv")
    if override["chosen_qid"] not in qids:
        raise LanguageOverrideError(
            f"{entity_id}: chosen_qid {override['chosen_qid']} is not one of its P364 values")
    labels = dict(values)
    pref = [q for q, _ in values if q in preferred]
    if len(pref) == 1:
        return pref[0], labels[pref[0]]
    return override["chosen_qid"], labels[override["chosen_qid"]]


def build_rows(qids: Dict[str, List[str]], raw: dict, overrides: Dict[str, dict]) -> Tuple[List[Tuple], dict]:
    values, notes = movie_values(raw["results"]["bindings"])
    for tt, row in overrides.items():
        v = values.get(qids.get(tt, [None])[0], []) if tt in qids else []
        if row["chosen_qid"] not in {q for q, _ in v}:
            raise LanguageOverrideError(
                f"{tt}: chosen_qid {row['chosen_qid']} is not one of its P364 values")
    rows, report = [], {"without_p364": [], "several_p364": [], "redirects": [], "deprecated_ignored": [],
                        "preferred_rank_differs_from_choice": []}
    for tt, qs in qids.items():
        q = qs[0]
        v = values.get(q, [])
        n = notes.get(q, {})
        preferred = set(n.get("preferred") or [])
        if len(v) > 1:
            c = choose_language(tt, v, preferred, overrides.get(tt))
        else:
            c = v[0] if v else None
        rows.append((tt, q, len(v), ";".join(x for x, _ in v), ";".join(lbl for _, lbl in v),
                     c[0] if c else "", c[1] if c else ""))
        if not v:
            report["without_p364"].append({"entity_id": tt, "qid": q})
        if len(v) > 1:
            report["several_p364"].append({"entity_id": tt, "qid": q, "values": [f"{lbl} ({x})" for x, lbl in v],
                                           "chosen": f"{c[1]} ({c[0]})"})
        if n.get("redirect"):
            report["redirects"].append({"entity_id": tt, "qid": q, "redirect": n["redirect"]})
        if n.get("deprecated"):
            report["deprecated_ignored"].append({"entity_id": tt, "qid": q, "deprecated": n["deprecated"]})
        if preferred and c and c[0] not in preferred:
            report["preferred_rank_differs_from_choice"].append(
                {"entity_id": tt, "qid": q, "preferred": sorted(preferred), "chosen": c[0]})
    freq = Counter(lang for v in values.values() for lang in {qid for qid, _ in v})
    report["seed_frequency"] = {f"{dict(sum(values.values(), [])).get(q, q)} ({q})": k
                                for q, k in sorted(freq.items(), key=lambda kv: (-kv[1], wd.qid_key(kv[0])))}
    report["chosen_distribution_seed"] = dict(Counter(r[6] for r in rows if r[6]).most_common())
    return rows, report


README = """# Wikidata P364 snapshot (W3 language labels)

Original language of each of the 376 seed movies, from Wikidata property P364 ("original language of film or TV
show"), for the v1.2 language target of the movie lift table (`docs/handovers/HANDOVER_W3_movie_lift_table.md`,
Section 3.1, revised 30 Oct).

- **Retrieved:** {retrieved} from `{endpoint}` (one run from the laptop; User-Agent `{user_agent}`).
- **QIDs:** the `owl:sameAs` objects of the 376 `title/tt…/` subjects of `data/kg/v1.2/sameas_mappings_v1.2.ttl`
  (sha256 `{sameas_sha}`), one QID per movie; sent in {n_batches} batches of at most {batch_size} with `VALUES`.
- **Files:** `wikidata_p364_raw.json` (every binding of every batch, unmodified, plus the batch list),
  `language_overrides.csv` (one row for each of the 78 seed movies with several P364 values),
  `language_labels.csv` (derived from the raw file by `python -m scripts.analysis.w3_language_labels --from-raw`),
  `language_labels_report.json` (movies without P364, with several values, redirects, ranks).
- **Overrides:** copied from `docs/handovers/w3_language_overrides_proposed.csv`. All 78 rows were confirmed manually
  on 30 Oct 2026.
- **Rule:** deprecated statements are ignored; all other P364 values are listed in `p364_qids` / `p364_labels`
  (sorted by QID). With several values, `chosen_*` is the value with preferred rank when exactly one value has
  it, and otherwise the `chosen_qid` in `language_overrides.csv`. The script stops if a movie with several values
  has no row, or if a row's `chosen_qid` is not one of that movie's P364 values. The lift table then keeps the 5
  most frequent chosen labels within the pool and maps the rest to "Other". Movies without P364 have no language
  label (excluded from the language target only).

## Query

`%VALUES%` is replaced by the batch's QIDs (`wd:Q… wd:Q…`).

```sparql
{query}
```
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sameas", type=Path, default=REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w3/labels")
    ap.add_argument("--from-raw", action="store_true", help="do not query; rebuild the CSV from the raw snapshot")
    ap.add_argument("--batch-size", type=int, default=wd.MAX_BATCH)
    args = ap.parse_args(argv)

    from scripts.v12.build_kg_v12 import sha256

    qids = wd.sameas_qids(args.sameas, "title")
    multi = {k: v for k, v in qids.items() if len(v) != 1}
    if len(qids) != 376 or multi:
        print(f"ERROR: expected 376 seed movies with one QID each; got {len(qids)}, multi {multi}", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "wikidata_p364_raw.json"
    if args.from_raw:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
        item_qids = sorted({v[0] for v in qids.values()}, key=wd.qid_key)
        res = wd.sparql_values_batches(QUERY, item_qids, batch_size=args.batch_size)
        raw = {"retrieved": retrieved, "endpoint": wd.ENDPOINT, "user_agent": wd.USER_AGENT, "query": QUERY,
               "sameas": {"path": str(args.sameas.relative_to(REPO)), "sha256": sha256(args.sameas)},
               "batch_size": args.batch_size, **res}
        raw_path.write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out_dir / "README.md").write_text(README.format(
            retrieved=retrieved, endpoint=wd.ENDPOINT, user_agent=wd.USER_AGENT, sameas_sha=raw["sameas"]["sha256"],
            n_batches=len(res["batches"]), batch_size=args.batch_size, query=QUERY), encoding="utf-8")

    overrides_path = args.out_dir / "language_overrides.csv"
    if not overrides_path.exists():
        print(f"ERROR: {overrides_path} is missing", file=sys.stderr)
        return 2
    try:
        rows, report = build_rows(qids, raw, load_overrides(overrides_path))
    except LanguageOverrideError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    with open(args.out_dir / "language_labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    (args.out_dir / "language_labels_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"seed movies {len(rows)}; without P364 {len(report['without_p364'])}; "
          f"several P364 {len(report['several_p364'])}; redirects {len(report['redirects'])}")
    print(json.dumps(report["chosen_distribution_seed"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
