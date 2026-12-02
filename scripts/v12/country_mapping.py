#!/usr/bin/env python3
"""Country rename, Section 2: map the 27 IMDb country-of-origin search pages to Wikidata items (decision #33).

``--fetch`` sends the handover's query (ISO 3166-1 alpha-2 P297 or ISO 3166-3 P773 code -> item) and one
label query for the hand-mapped West Germany (``XWG``, no ISO code) to the public endpoint, once each, and
snapshots both in ``results/country_rename/wikidata_countries.json``. Without ``--fetch`` the snapshot is
read, so the outputs can be rebuilt offline.

Writes ``manual_mappings.csv`` (XWG), ``mapping.csv`` (code, old_iri, new_iri, label, n_seed_movies) and
``p495_agreement.csv`` / ``.json`` (the mapped country against the seeds' P495 in the W5 snapshot; report
only). Exit code 1 if a code has zero or several Wikidata rows, or a count differs from the handover.

    python -m scripts.v12.country_mapping --fetch
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils import wikidata as wd  # noqa: E402

OUT = REPO / "results/country_rename"
KG_GZ = REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz"
W5_SEEDS = REPO / "results/w5/labels/wikidata_seeds_raw.json"
COUNTRY = "http://schema.org/countryOfOrigin"
OLD_IRI = "https://www.imdb.com/search/title/?country_of_origin={code}&ref_=tt_dt_cnt"
OLD_IRI_RE = re.compile(r"^https://www\.imdb\.com/search/title/\?country_of_origin=([A-Za-z0-9]+)&ref_=tt_dt_cnt$")
WD_ENTITY = "http://www.wikidata.org/entity/"

ISO_CODES = ["US", "GB", "IN", "JP", "FR", "HK", "KR", "ES", "CA", "DE", "NZ", "IE", "DK",
             "AU", "IT", "AR", "BR", "MX", "CN", "LB", "TR", "CZ", "ID", "IR", "ZA", "SUHH"]
QUERY = """SELECT ?code ?country ?countryLabel WHERE {
  VALUES ?code { "US" "GB" "IN" "JP" "FR" "HK" "KR" "ES" "CA" "DE" "NZ" "IE" "DK"
                 "AU" "IT" "AR" "BR" "MX" "CN" "LB" "TR" "CZ" "ID" "IR" "ZA" "SUHH" }
  { ?country wdt:P297 ?code . } UNION { ?country wdt:P773 ?code . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
ORDER BY ?code"""

MANUAL = {"XWG": {"qid": "Q713750",
                  "reason": "IMDb's own code for West Germany; no ISO 3166 code, so mapped by hand (handover Section 2.2)"}}
MANUAL_QUERY = """SELECT ?item ?label WHERE {
  VALUES ?item { wd:Q713750 }
  ?item rdfs:label ?label . FILTER(LANG(?label) = "en")
}"""

EXPECTED_TOTAL = 376
EXPECTED_COUNTS = {"US": 235, "GB": 41, "IN": 17, "JP": 15, "FR": 13, "HK": 5}
EXPECTED_SMALL_MAX = 4


def fetch() -> dict:
    retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ua = wd.GENERIC_USER_AGENT
    main = wd.sparql_query(QUERY, user_agent=ua)
    manual = wd.sparql_query(MANUAL_QUERY, user_agent=ua)
    return {"retrieved": retrieved, "endpoint": wd.ENDPOINT, "user_agent": ua,
            "query": QUERY, "result": main,
            "manual_label_check": {"code": "XWG", "query": MANUAL_QUERY, "result": manual}}


def seed_country_counts(kg: Path) -> tuple[dict, dict]:
    """``(code -> n subjects, tt -> code)`` for every ``schema:countryOfOrigin`` triple of the graph."""
    from cq_tests.cq_queries import load_store
    import pyoxigraph as ox

    store = load_store(kg)
    by_movie: dict = defaultdict(set)
    other_objects = []
    for q in store.quads_for_pattern(None, ox.NamedNode(COUNTRY), None):
        m = OLD_IRI_RE.match(q.object.value) if isinstance(q.object, ox.NamedNode) else None
        if not m:
            other_objects.append(str(q.object))
            continue
        tt = re.fullmatch(r"https://www\.imdb\.com/title/(tt\d+)/", q.subject.value)
        by_movie[tt.group(1) if tt else q.subject.value].add(m.group(1))
    if other_objects:
        raise SystemExit(f"countryOfOrigin objects that are not IMDb search pages: {other_objects[:5]}")
    several = {k: sorted(v) for k, v in by_movie.items() if len(v) != 1}
    if several:
        raise SystemExit(f"movies with several countries: {several}")
    movie_code = {k: next(iter(v)) for k, v in by_movie.items()}
    return dict(Counter(movie_code.values())), movie_code


def p495_agreement(movie_code: dict, new_qid: dict) -> tuple[list, dict]:
    raw = json.loads(W5_SEEDS.read_text())
    p495: dict = defaultdict(set)
    labels: dict = {}
    for b in raw["results"]["bindings"]:
        if wd.binding_value(b, "prop") != "P495":
            continue
        item, value = wd.entity_qid(wd.binding_value(b, "item")), wd.entity_qid(wd.binding_value(b, "value"))
        p495[item].add(value)
        labels[value] = wd.binding_value(b, "valueLabel")
    rows = []
    for tt in sorted(movie_code):
        code = movie_code[tt]
        item = raw["qids"].get(tt)
        values = sorted(p495.get(item, ()), key=wd.qid_key)
        mapped = new_qid[code]
        status = "no_qid" if not item else ("no_p495" if not values else ("agree" if mapped in values else "differ"))
        rows.append((tt, item or "", code, mapped, ";".join(values), ";".join(labels.get(v, "") for v in values), status))
    summary = {
        "w5_snapshot": str(W5_SEEDS.relative_to(REPO)),
        "w5_retrieved": raw["retrieved"],
        "seed_movies": len(rows),
        **{k: sum(1 for r in rows if r[6] == k) for k in ("agree", "differ", "no_p495", "no_qid")},
        "not_agreeing": [dict(zip(("movie", "qid", "code", "mapped_qid", "p495", "p495_labels", "status"), r))
                         for r in rows if r[6] != "agree"],
    }
    return rows, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="query Wikidata (once) and overwrite the snapshot")
    ap.add_argument("--kg", type=Path, default=KG_GZ, help="the graph before the rename")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = args.out_dir / "wikidata_countries.json"
    if args.fetch:
        snap_path.write_text(json.dumps(fetch(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    snap = json.loads(snap_path.read_text(encoding="utf-8"))

    problems = []
    rows_by_code: dict = defaultdict(list)
    for b in snap["result"]["results"]["bindings"]:
        rows_by_code[wd.binding_value(b, "code")].append(
            (wd.entity_qid(wd.binding_value(b, "country")), wd.binding_value(b, "countryLabel")))
    for code in ISO_CODES:
        if len(rows_by_code.get(code, [])) != 1:
            problems.append(f"{code}: {len(rows_by_code.get(code, []))} Wikidata rows {rows_by_code.get(code, [])}")
    extra = sorted(set(rows_by_code) - set(ISO_CODES))
    if extra:
        problems.append(f"unexpected codes in the result: {extra}")
    n_rows = len(snap["result"]["results"]["bindings"])
    if n_rows != len(ISO_CODES):
        problems.append(f"{n_rows} rows, expected {len(ISO_CODES)}")

    manual_bindings = snap["manual_label_check"]["result"]["results"]["bindings"]
    manual_labels = {wd.entity_qid(wd.binding_value(b, "item")): wd.binding_value(b, "label") for b in manual_bindings}
    if len(manual_bindings) != 1 or MANUAL["XWG"]["qid"] not in manual_labels:
        problems.append(f"XWG label check: {manual_bindings}")

    new = {code: rows_by_code[code][0] for code in ISO_CODES if len(rows_by_code.get(code, [])) == 1}
    new["XWG"] = (MANUAL["XWG"]["qid"], manual_labels.get(MANUAL["XWG"]["qid"], ""))
    with open(args.out_dir / "manual_mappings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("code", "qid", "label", "reason"))
        for code, m in MANUAL.items():
            w.writerow((code, m["qid"], new[code][1], m["reason"]))

    counts, movie_code = seed_country_counts(args.kg)
    codes = sorted(counts, key=lambda c: (-counts[c], c))
    if set(codes) != set(ISO_CODES) | set(MANUAL):
        problems.append(f"graph codes {sorted(codes)} differ from the query codes plus XWG")
    if sum(counts.values()) != EXPECTED_TOTAL:
        problems.append(f"n_seed_movies sums to {sum(counts.values())}, expected {EXPECTED_TOTAL}")
    for code, n in EXPECTED_COUNTS.items():
        if counts.get(code) != n:
            problems.append(f"{code}: {counts.get(code)} seed movies, expected {n}")
    small = {c: n for c, n in counts.items() if c not in EXPECTED_COUNTS}
    if len(small) != 21 or max(small.values()) > EXPECTED_SMALL_MAX:
        problems.append(f"other codes: {len(small)} codes, max {max(small.values())} movies (expected 21, <= 4)")
    qids = [new[c][0] for c in codes if c in new]
    if len(set(qids)) != len(qids):
        problems.append("two codes map to the same QID")

    with open(args.out_dir / "mapping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("code", "old_iri", "new_iri", "label", "n_seed_movies"))
        for code in codes:
            qid, label = new.get(code, ("", ""))
            w.writerow((code, OLD_IRI.format(code=code), WD_ENTITY + qid if qid else "", label, counts[code]))

    rows, summary = p495_agreement(movie_code, {c: q for c, (q, _) in new.items()})
    with open(args.out_dir / "p495_agreement.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("movie", "qid", "code", "mapped_qid", "p495", "p495_labels", "status"))
        w.writerows(rows)
    (args.out_dir / "p495_agreement.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                       encoding="utf-8")

    print(f"{len(codes)} codes, {sum(counts.values())} seed movies; XWG -> {new['XWG']}")
    for code in codes:
        print(f"  {code:5s} {counts[code]:4d}  {new.get(code)}")
    print(f"P495: {summary['agree']} agree, {summary['differ']} differ, {summary['no_p495']} without P495, "
          f"{summary['no_qid']} without QID")
    for p in problems:
        print("STOP:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
