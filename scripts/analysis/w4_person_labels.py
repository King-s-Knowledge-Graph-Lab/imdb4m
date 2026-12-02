#!/usr/bin/env python3
"""W4: birth-decade and citizenship labels of the person tier from Wikidata (HANDOVER_W4, Section 3).

    python -m scripts.analysis.w4_person_labels              # query Wikidata once, write the snapshot
    python -m scripts.analysis.w4_person_labels --from-raw   # rebuild the CSVs from the snapshot

Person tier: ``name/nm…/`` subjects typed ``schema:Person`` with a ``schema:description`` in the v1.2 KG.
QIDs come from ``data/kg/v1.2/sameas_mappings_v1.2.ttl``; persons with more than one QID are dropped and listed.
The query reads P569 (with its precision) and P27 (with an English label) only; deprecated statements are
ignored. Gender and occupation are not queried, stored or derived (HANDOVER_W4, Section 0).

A P569 year before 1850 counts as missing (implausible for this cast) and those persons are listed in the labels
report. The labels written here are unmerged: the birth-decade tail merge (every class >= 50 persons in the pool)
and the top-5 / "Other" citizenship mapping are applied later, on the pool.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils import wikidata as wd  # noqa: E402

DEPRECATED = "http://wikiba.se/ontology#DeprecatedRank"
YEAR_PRECISION = 9
MIN_BIRTH_YEAR = 1850
HISTORICAL_COUNTRY = "Q3024240"
FORBIDDEN = ("P21", "P106", "gender", "occupation")

QUERY = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX psv: <http://www.wikidata.org/prop/statement/value/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
SELECT ?item ?redirect ?prop ?st ?rank ?time ?precision ?country ?countryLabel ?historical WHERE {
  VALUES ?item { %VALUES% }
  {
    ?item owl:sameAs ?redirect .
  } UNION {
    ?item p:P569 ?st .
    ?st wikibase:rank ?rank .
    BIND("P569" AS ?prop)
    OPTIONAL { ?st psv:P569 ?tv . ?tv wikibase:timeValue ?time ; wikibase:timePrecision ?precision . }
  } UNION {
    ?item p:P27 ?st .
    ?st wikibase:rank ?rank ;
        ps:P27 ?country .
    BIND("P27" AS ?prop)
    OPTIONAL { ?country rdfs:label ?countryLabel . FILTER(LANG(?countryLabel) = "en") }
    BIND(EXISTS { ?country wdt:P31 wd:Q3024240 } AS ?historical)
  }
}"""

CSV_HEADER = ("entity_id", "qid", "birth_decade", "citizenship", "citizenship_qid", "n_p569", "p569_values",
              "n_p27", "p27_qids", "p27_labels", "p27_historical")
_YEAR_RE = re.compile(r"^([+-]?\d+)-")


def person_tier(kg_path: Path) -> List[str]:
    from rdflib import RDF, URIRef
    from scripts.utils.kg_io import load_kg

    g = load_kg(kg_path)
    persons = {str(s) for s in g.subjects(RDF.type, URIRef("http://schema.org/Person"))}
    described = {str(s) for s in g.subjects(URIRef("http://schema.org/description"), None)}
    ids = (re.fullmatch(r"https://www\.imdb\.com/name/(nm\d+)/", p) for p in persons & described)
    return sorted(m.group(1) for m in ids if m)


def statements(bindings: List[dict]) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """Per person QID: non-deprecated P569 ``(time, precision)`` and P27 ``country -> (label, historical)``."""
    vals: Dict[str, dict] = {}
    notes: Dict[str, dict] = {}
    seen = set()
    for b in bindings:
        item = wd.entity_qid(wd.binding_value(b, "item"))
        v = vals.setdefault(item, {"P569": [], "P27": {}})
        n = notes.setdefault(item, {"redirect": None, "deprecated": 0, "p569_without_value": 0})
        if wd.binding_value(b, "redirect"):
            n["redirect"] = wd.entity_qid(wd.binding_value(b, "redirect"))
            continue
        prop, st = wd.binding_value(b, "prop"), wd.binding_value(b, "st")
        if (prop, st) in seen:
            continue
        seen.add((prop, st))
        if wd.binding_value(b, "rank") == DEPRECATED:
            n["deprecated"] += 1
        elif prop == "P569":
            time, precision = wd.binding_value(b, "time"), wd.binding_value(b, "precision")
            if time is None or precision is None:
                n["p569_without_value"] += 1
            else:
                v["P569"].append((time, int(precision)))
        elif prop == "P27":
            c = wd.entity_qid(wd.binding_value(b, "country"))
            if c:
                v["P27"][c] = (wd.binding_value(b, "countryLabel") or c,
                               wd.binding_value(b, "historical") in ("true", "1"))
    for v in vals.values():
        v["P569"].sort()
    return vals, notes


def p569_years(p569: List[Tuple[str, int]]) -> List[int]:
    """Years of the statements whose precision is a year or finer."""
    return [int(_YEAR_RE.match(t).group(1)) for t, prec in p569 if prec >= YEAR_PRECISION]


def birth_decade(p569: List[Tuple[str, int]]) -> Tuple[Optional[int], str]:
    """Decade from the values with precision >= year; ``(None, reason)`` if there is none or they disagree.

    A year before 1850 counts as missing. If every year-precision value is before 1850, the decade is missing;
    any later year-precision values still have to agree on the decade.
    """
    if not p569:
        return None, "no_p569"
    years = p569_years(p569)
    if not years:
        return None, "precision_coarser_than_year"
    usable = [y for y in years if y >= MIN_BIRTH_YEAR]
    if not usable:
        return None, "year_before_1850"
    decades = {y // 10 * 10 for y in usable}
    if len(decades) > 1:
        return None, "values_disagree_on_decade"
    return decades.pop(), "ok"


def choose_country(p27: Dict[str, Tuple[str, bool]], freq: Counter) -> Optional[str]:
    """The person's country that is most frequent in the person tier; ties by ascending QID number."""
    return min(p27, key=lambda c: (-freq[c], wd.qid_key(c))) if p27 else None


def build(tier: List[str], qids: Dict[str, List[str]], raw: dict) -> Tuple[List[Tuple], dict, List[Tuple]]:
    vals, notes = statements(raw["results"]["bindings"])
    single = {nm: qids[nm][0] for nm in tier if len(qids.get(nm, [])) == 1}
    freq = Counter(c for q in single.values() for c in vals.get(q, {}).get("P27", {}))
    rows, reasons, chosen_hist, any_hist, several_p27 = [], Counter(), Counter(), 0, 0
    coarse_ignored, hist_countries = 0, {}
    year_before_1850 = []
    for nm in tier:
        q = single.get(nm)
        if q is None:
            rows.append((nm, "", "", "", "", "", "", "", "", "", ""))
            continue
        v = vals.get(q, {"P569": [], "P27": {}})
        dec, why = birth_decade(v["P569"])
        reasons[why] += 1
        early = [y for y in p569_years(v["P569"]) if y < MIN_BIRTH_YEAR]
        if early:
            year_before_1850.append(f"{nm} ({';'.join(str(y) for y in early)})")
        if dec is not None and any(p < YEAR_PRECISION for _, p in v["P569"]):
            coarse_ignored += 1
        p27 = sorted(v["P27"].items(), key=lambda kv: wd.qid_key(kv[0]))
        c = choose_country(v["P27"], freq)
        several_p27 += len(p27) > 1
        any_hist += any(h for _, (_, h) in p27)
        for cq, (lbl, h) in p27:
            if h:
                hist_countries[cq] = lbl
        if c and v["P27"][c][1]:
            chosen_hist[f"{v['P27'][c][0]} ({c})"] += 1
        rows.append((nm, q, "" if dec is None else dec, v["P27"][c][0] if c else "", c or "",
                     len(v["P569"]), ";".join(f"{t}@{p}" for t, p in v["P569"]),
                     len(p27), ";".join(cq for cq, _ in p27), ";".join(lbl for _, (lbl, _) in p27),
                     ";".join(str(int(h)) for _, (_, h) in p27)))

    n_q = len(single)
    with_country = sum(1 for r in rows if r[4])
    report = {
        "person_tier": len(tier),
        "qids_per_person": {str(k): v for k, v in sorted(Counter(len(qids.get(nm, [])) for nm in tier).items())},
        "dropped_several_qids": sorted(nm for nm in tier if len(qids.get(nm, [])) > 1),
        "persons_with_one_qid": n_q,
        "persons_returned_by_wikidata": sum(1 for q in single.values() if q in vals),
        "persons_without_any_binding": sorted(f"{nm} ({q})" for nm, q in single.items() if q not in vals),
        "redirects": sorted({nm: notes[q]["redirect"] for nm, q in single.items()
                             if notes.get(q, {}).get("redirect")}.items()),
        "deprecated_statements_ignored": sum(n["deprecated"] for n in notes.values()),
        "birth_decade": {
            "labelled": reasons["ok"],
            "missing": {k: reasons[k] for k in ("no_p569", "precision_coarser_than_year",
                                                "values_disagree_on_decade", "year_before_1850")},
            "persons_year_before_1850": year_before_1850,
            "p569_unknown_value_statements": sum(n["p569_without_value"] for n in notes.values()),
            "labelled_with_coarser_values_ignored": coarse_ignored,
        },
        "citizenship": {
            "labelled": with_country,
            "missing_no_p27": n_q - with_country,
            "several_p27": several_p27,
            "several_p27_share_of_labelled": round(several_p27 / with_country, 4) if with_country else None,
            "persons_with_a_historical_state": any_hist,
            "persons_whose_chosen_country_is_historical": sum(chosen_hist.values()),
            "chosen_historical_states": dict(chosen_hist.most_common()),
            "historical_states_seen": {f"{lbl} ({cq})": freq[cq] for cq, lbl in
                                       sorted(hist_countries.items(), key=lambda kv: -freq[kv[0]])},
            "historical_rule": f"country is an instance (wdt:P31) of historical country ({HISTORICAL_COUNTRY})",
        },
    }
    dist = []
    for target, col in (("birth_decade", 2), ("citizenship", 3)):
        counts = Counter(r[col] for r in rows if r[1] and r[col] != "")
        total = sum(counts.values())
        keys = sorted(counts) if target == "birth_decade" else [k for k, _ in counts.most_common()]
        dist += [("person_tier", target, k, counts[k], round(counts[k] / total, 4)) for k in keys]
        dist.append(("person_tier", target, "(missing)", n_q - total, ""))
    return rows, report, dist


README = """# Wikidata person snapshot (W4 labels)

Date of birth (P569, with its precision) and country of citizenship (P27) of the person tier of IMDB4M v1.2, for
the person lift table (`docs/handovers/HANDOVER_W4_person_lift_table.md`, Section 3). Gender and occupation are
not queried, stored or derived.

- **Retrieved:** {retrieved} from `{endpoint}` (one run from the laptop; User-Agent `{user_agent}`).
- **Person tier:** {tier} `name/nm…/` persons with `schema:description` in `data/kg/v1.2/imdb_kg_v1.2.ttl.gz`.
- **QIDs:** the `owl:sameAs` objects of `data/kg/v1.2/sameas_mappings_v1.2.ttl` (sha256 `{sameas_sha}`); persons
  with exactly one QID ({n_qids}) were sent in {n_batches} batches of at most {batch_size} with `VALUES`.
- **Files:** `wikidata_raw.json` (every binding of every batch, unmodified, plus the batch list),
  `person_labels.csv` and `labels_report.json` (derived from the raw file by
  `python -m scripts.analysis.w4_person_labels --from-raw`); `../class_distribution.csv` (person tier).
- **Rules:** deprecated statements are ignored. Birth decade = floor(year / 10) * 10 from the P569 values with
  precision 9 (year) or finer; if there is none, or they disagree on the decade, the decade is missing. A year
  before 1850 counts as missing (decided 30 Oct) and those persons are listed in `labels_report.json`. Citizenship:
  of the person's P27 values, the one most frequent in the person tier (ties by ascending QID number); historical
  states are kept as they are (`p27_historical` = instance of Q3024240). The labels are unmerged: the decade tail
  merge and the top-5 / `Other` citizenship mapping are applied on the pool by the lift table.

## Query

`%VALUES%` is replaced by the batch's QIDs (`wd:Q… wd:Q…`).

```sparql
{query}
```
"""


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--sameas", type=Path, default=REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w4_person_lift")
    ap.add_argument("--from-raw", action="store_true", help="do not query; rebuild the CSVs from the raw snapshot")
    ap.add_argument("--batch-size", type=int, default=wd.MAX_BATCH)
    args = ap.parse_args(argv)
    t0, started = time.time(), datetime.now(timezone.utc).isoformat(timespec="seconds")

    from scripts.v12.build_kg_v12 import sha256

    if any(f in QUERY for f in FORBIDDEN):
        raise AssertionError("the query must not touch gender or occupation")
    tier = person_tier(args.kg)
    qids = wd.sameas_qids(args.sameas, "name")
    labels_dir = args.out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    raw_path = labels_dir / "wikidata_raw.json"
    if args.from_raw:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        if raw_path.exists():
            print(f"ERROR: {raw_path} exists; a re-query is a new snapshot (move the old one first)", file=sys.stderr)
            return 2
        retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
        item_qids = sorted({qids[nm][0] for nm in tier if len(qids.get(nm, [])) == 1}, key=wd.qid_key)
        res = wd.sparql_values_batches(QUERY, item_qids, batch_size=args.batch_size)
        raw = {"retrieved": retrieved, "endpoint": wd.ENDPOINT, "user_agent": wd.USER_AGENT, "query": QUERY,
               "sameas": {"path": str(args.sameas.relative_to(REPO)), "sha256": sha256(args.sameas)},
               "kg": {"path": str(args.kg.relative_to(REPO)), "sha256": sha256(args.kg)},
               "batch_size": args.batch_size, **res}
        raw_path.write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (labels_dir / "README.md").write_text(README.format(
            retrieved=retrieved, endpoint=wd.ENDPOINT, user_agent=wd.USER_AGENT, tier=len(tier),
            sameas_sha=raw["sameas"]["sha256"], n_qids=len(item_qids), n_batches=len(res["batches"]),
            batch_size=args.batch_size, query=QUERY), encoding="utf-8")

    rows, report, dist = build(tier, qids, raw)
    write_csv(labels_dir / "person_labels.csv", CSV_HEADER, rows)
    write_csv(args.out_dir / "class_distribution.csv", ("scope", "target", "class", "n", "share"), dist)
    (labels_dir / "labels_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    import platform
    import rdflib
    from scripts.v12.build_kg_v12 import git_commit
    manifest = {
        "task": "w4-person-lift (labels)", "git_commit": git_commit(),
        "command": " ".join(["python3", "-m", "scripts.analysis.w4_person_labels", *sys.argv[1:]]),
        "mode": "rebuild from raw snapshot" if args.from_raw else "Wikidata query",
        "wikidata_retrieved": raw["retrieved"],
        "inputs": [{"path": str(p.relative_to(REPO)), "sha256": sha256(p)} for p in (args.kg, args.sameas, raw_path)],
        "outputs": [str(p.relative_to(REPO)) for p in (labels_dir / "person_labels.csv",
                                                     labels_dir / "labels_report.json",
                                                     args.out_dir / "class_distribution.csv")],
        "seeds": {"global": 0}, "machine": "laptop", "gpu": "none", "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "rdflib": rdflib.__version__},
    }
    (labels_dir / "run_manifest_labels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("person_tier", "qids_per_person", "persons_returned_by_wikidata",
                                             "birth_decade", "citizenship")}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
