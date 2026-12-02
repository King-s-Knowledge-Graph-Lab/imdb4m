#!/usr/bin/env python3
"""W5: seed sensitivity (docs/handovers/HANDOVER_W5_seed_sensitivity.md), parts (a) and (c).

    python -m scripts.analysis.w5_seed_sensitivity --out-dir results/w5/dryrun --dry-run

(a) Representativeness: the seed movies against the context tier (decade, from the KG) and against films on
Wikidata (decade, country of origin, original language; snapshots of ``scripts/analysis/w5_wikidata.py`` in
``<out-dir>/labels/``), with the Jensen-Shannon divergence (base 2, bootstrap over the seeds) and a chi-squared
test of the seed counts against the reference proportions; and the seeds' IMDb vote counts (descriptive).

(c) Result stability: for R stratified split halves of each W3 target pool, the W3 protocol (leave-one-out nearest
centroid) for the single-modality rows and ``late_all`` on each half; the spread over the 2R half-runs and the
rank agreement of the five single modalities between the two halves of each split.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import lift_table as lt  # noqa: E402

log = logging.getLogger("w5_seed_sensitivity")

SEED_CSV_DIR = REPO / "data/seeds"
SEED_CSV_GLOB = "Movie, Release date between *.csv"
TITLE_RE = re.compile(r"^https://www\.imdb\.com/title/(tt\d+)/$")
ENTITY_RE = re.compile(r"^http://www\.wikidata\.org/entity/(Q\d+)$")
PREFERRED = "http://wikiba.se/ontology#PreferredRank"
DEPRECATED = "http://wikiba.se/ontology#DeprecatedRank"
TOP_VALUES = 15
MIN_EXPECTED = 5.0
WINDOWS = {"wikidata_1980_2020": (1980, 2020), "wikidata_1980_2025": (1980, 2025)}
PRIMARY_WINDOW = "wikidata_1980_2020"
STABILITY_ROWS = tuple(r for r in lt.MOVIE_ROWS if r.row_id in (*lt.SINGLE_ROWS, "late_all"))
VOTE_THRESHOLD = 100_000


# ---------------------------------------------------------------------------
# Distributions, divergence, tests
# ---------------------------------------------------------------------------

def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence, base 2, of two distributions over the same classes (in [0, 1])."""
    p = np.asarray(p, dtype=float) / np.sum(p)
    q = np.asarray(q, dtype=float) / np.sum(q)
    m = (p + q) / 2

    def kl(a):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / m[nz])))

    return max(0.0, (kl(p) + kl(q)) / 2)


def merge_for_chi2(classes: Sequence[str], expected: np.ndarray, ordered: bool) -> List[List[int]]:
    """Groups of class indices such that every group's expected count is at least ``MIN_EXPECTED``.

    Ordered classes (decades): the group with the smallest expected count is merged with its smaller adjacent
    neighbour until all groups reach the minimum. Nominal classes: every class below the minimum joins the last
    class (``Other``); if ``Other`` is still below it, it joins the smallest remaining class.
    """
    groups = [[i] for i in range(len(classes))]
    exp = lambda g: float(sum(expected[i] for i in g))  # noqa: E731
    if ordered:
        while len(groups) > 1 and min(exp(g) for g in groups) < MIN_EXPECTED:
            j = min(range(len(groups)), key=lambda i: (exp(groups[i]), i))
            if j == 0:
                nb = 1
            elif j == len(groups) - 1:
                nb = j - 1
            else:
                nb = j - 1 if exp(groups[j - 1]) <= exp(groups[j + 1]) else j + 1
            a, b = sorted((j, nb))
            groups[a:b + 1] = [groups[a] + groups[b]]
        return groups
    other = groups[-1]
    keep = []
    for g in groups[:-1]:
        if exp(g) < MIN_EXPECTED:
            other.extend(g)
        else:
            keep.append(g)
    if exp(other) < MIN_EXPECTED and keep:
        j = min(range(len(keep)), key=lambda i: (exp(keep[i]), i))
        other.extend(keep.pop(j))
    return keep + [sorted(other)]


def compare(seed_rows: np.ndarray, ref_counts: np.ndarray, classes: Sequence[str], ordered: bool, seed: int,
            n_boot: int) -> Dict:
    """``seed_rows``: one row per seed (its class membership; fractional rows sum to 1). JSD with a bootstrap over
    the seeds, and a chi-squared test of the seed counts against the reference proportions."""
    from scipy.stats import chisquare

    obs = seed_rows.sum(axis=0)
    n = float(obs.sum())
    ref_p = ref_counts / ref_counts.sum()
    point = jsd(obs, ref_counts)
    idx = np.random.default_rng(seed).integers(0, len(seed_rows), size=(n_boot, len(seed_rows)))
    boot = np.array([jsd(seed_rows[b].sum(axis=0), ref_counts) for b in idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    expected = n * ref_p
    groups = merge_for_chi2(classes, expected, ordered)
    o = np.array([obs[g].sum() for g in groups])
    e = np.array([expected[g].sum() for g in groups])
    stat, p = chisquare(o, e)
    merged = ["+".join(classes[i] for i in g) for g in groups if len(g) > 1]
    return {"jsd": point, "jsd_lo": float(lo), "jsd_hi": float(hi), "chi2": float(stat), "df": len(groups) - 1,
            "p": float(p), "n_seeds": n, "n_reference": float(ref_counts.sum()), "chi2_groups": len(groups),
            "merged": merged}


# ---------------------------------------------------------------------------
# Inputs for (a)
# ---------------------------------------------------------------------------

def seed_rule(directory: Path = SEED_CSV_DIR) -> Dict:
    """The four IMDb advanced-search exports that define the seeds, and their union."""
    files = sorted(directory.glob(SEED_CSV_GLOB))
    union, per_file, votes, ratings = set(), [], [], []
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        per_file.append({"file": str(f.relative_to(REPO)), "rows": len(rows)})
        for r in rows:
            union.add(r["movie_id"])
            votes.append(int(r["number_of_ratings"]))
            ratings.append(float(r["rating"]))
    return {"files": per_file, "union": sorted(union), "min_votes_in_export": min(votes),
            "min_rating_in_export": min(ratings)}


def kg_movies(kg_path: Path) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """``tt -> datePublished lexical values`` for every ``schema:Movie``, and ``tt -> IMDb ratingCount``."""
    import pyoxigraph as ox

    store = ox.Store()
    with gzip.open(kg_path, "rb") as fh:
        store.bulk_load(fh, ox.RdfFormat.TURTLE)
    p = "PREFIX schema: <http://schema.org/> "
    dates: Dict[str, List[str]] = {}
    for s in store.query(p + "SELECT ?m ?d WHERE { ?m a schema:Movie OPTIONAL { ?m schema:datePublished ?d } }"):
        m = TITLE_RE.match(s["m"].value)
        if not m:
            continue
        dates.setdefault(m.group(1), [])
        if s["d"] is not None:
            dates[m.group(1)].append(s["d"].value)
    votes: Dict[str, int] = {}
    for s in store.query(p + "SELECT ?m ?c WHERE { ?m a schema:Movie ; schema:aggregateRating ?r . "
                             "?r schema:ratingCount ?c }"):
        tt = TITLE_RE.match(s["m"].value).group(1)
        if tt in votes:
            raise ValueError(f"{tt}: several ratingCount values")
        votes[tt] = int(s["c"].value)
    return {k: sorted(v) for k, v in dates.items()}, votes


def earliest_year(values: Sequence[str]):
    years = [int(v[:4]) for v in values if v[:4].isdigit()]
    return min(years) if years else None


def decade(year: int) -> str:
    return f"{year // 10 * 10}s"


def qid(iri: str):
    m = ENTITY_RE.match(iri)
    return m.group(1) if m else None


def seed_wikidata(seeds_raw: Dict, p364_raw: Dict) -> Dict[str, Dict]:
    """``tt -> {qid, year, P495: {qid: label}, P364: {qid: label}, P31: [...], P345: [...]}`` (truthy values).

    P364 comes from the W3 snapshot, which has ranks: the preferred values if any, else the normal ones."""
    by_item: Dict[str, Dict] = defaultdict(lambda: {"P577": [], "P495": {}, "P31": [], "P345": [], "redirect": []})
    for b in seeds_raw["results"]["bindings"]:
        item, prop, value = qid(b["item"]["value"]), b["prop"]["value"], b["value"]["value"]
        label = b.get("valueLabel", {}).get("value")
        if prop == "P495":
            q = qid(value)
            if q:
                by_item[item]["P495"][q] = label or q
        elif prop in ("P31", "redirect"):
            by_item[item][prop].append(qid(value) or value)
        else:
            by_item[item][prop].append(value)
    langs: Dict[str, Dict[str, Tuple[str, str]]] = defaultdict(dict)
    for b in p364_raw["results"]["bindings"]:
        if "lang" not in b or qid(b["lang"]["value"]) is None or b["rank"]["value"] == DEPRECATED:
            continue
        langs[qid(b["item"]["value"])][qid(b["lang"]["value"])] = (
            b["rank"]["value"], b.get("langLabel", {}).get("value") or qid(b["lang"]["value"]))
    out = {}
    for tt, q in sorted(seeds_raw["qids"].items()):
        rec = by_item[q]
        ls = langs.get(q, {})
        pref = {k: v[1] for k, v in ls.items() if v[0] == PREFERRED}
        out[tt] = {"qid": q, "year": earliest_year([d for d in rec["P577"] if re.match(r"^-?\d{4}", d)]),
                   "P495": dict(sorted(rec["P495"].items())), "P364": dict(sorted((pref or {k: v[1] for k, v in ls.items()}).items())),
                   "P31": sorted(set(rec["P31"])), "P345": sorted(set(rec["P345"])), "redirect": rec["redirect"]}
    return out


def reference_counts(snap: Dict, window: Tuple[int, int]) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Reference counts per class within ``window``: decades (integer counts) or values (fractional, ``n / k``)."""
    lo, hi = window
    counts: Dict[str, float] = defaultdict(float)
    labels: Dict[str, str] = {}
    for b in snap["results"]["bindings"]:
        y = int(b["year"]["value"])
        if not lo <= y <= hi:
            continue
        n = int(b["films"]["value"])
        if "value" not in b:
            counts[decade(y)] += n
            continue
        q = qid(b["value"]["value"])
        labels[q] = b.get("valueLabel", {}).get("value") or q
        counts[q] += n / int(b["k"]["value"])
    return dict(counts), labels


def top_classes(counts: Dict[str, float], labels: Dict[str, str], n: int = TOP_VALUES) -> List[str]:
    return sorted(counts, key=lambda q: (-counts[q], int(q[1:])))[:n]


def value_rows(values: Sequence[Dict[str, str]], classes: Sequence[str]) -> np.ndarray:
    """One fractional row per seed over ``classes + [Other]``."""
    pos = {c: j for j, c in enumerate(classes)}
    rows = np.zeros((len(values), len(classes) + 1))
    for i, v in enumerate(values):
        for q in v:
            rows[i, pos.get(q, len(classes))] += 1.0 / len(v)
    return rows


def onehot(values: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    pos = {c: j for j, c in enumerate(classes)}
    rows = np.zeros((len(values), len(classes)))
    for i, v in enumerate(values):
        rows[i, pos[v]] = 1.0
    return rows


# ---------------------------------------------------------------------------
# (a) Representativeness
# ---------------------------------------------------------------------------

def representativeness(args, seeds: Sequence[str], dates: Dict[str, List[str]], votes: Dict[str, int]) -> Dict:
    labels_dir = args.out_dir / "labels"
    dist_rows: List[Tuple] = []
    tests: List[Dict] = []
    info: Dict = {}

    def add_dist(attribute, population, classes, counts, names=None):
        total = float(np.sum(counts))
        for c, k in zip(classes, counts):
            dist_rows.append((attribute, population, (names or {}).get(c, c), lt.r4(k), lt.r4(k / total)))

    def add_test(attribute, reference, population, res):
        tests.append({"attribute": attribute, "reference": reference, "seed_population": population, **res})

    # 1. Seeds vs the context tier, decade (KG).
    seed_set = set(seeds)
    seed_dec = [decade(earliest_year(dates[s])) for s in seeds]
    ctx = {k: v for k, v in dates.items() if k not in seed_set}
    ctx_years = {k: earliest_year(v) for k, v in ctx.items()}
    ctx_dec = Counter(decade(y) for y in ctx_years.values() if y is not None)
    classes = sorted(set(seed_dec) | set(ctx_dec))
    seed_rows = onehot(seed_dec, classes)
    ref = np.array([ctx_dec.get(c, 0) for c in classes], dtype=float)
    add_dist("decade_kg", "seeds", classes, seed_rows.sum(axis=0))
    add_dist("decade_kg", "context_tier", classes, ref)
    add_test("decade_kg", "context_tier", "seeds", compare(seed_rows, ref, classes, True, args.seed, args.bootstrap))
    info["context_tier"] = {
        "movies": len(ctx), "with_date": sum(1 for y in ctx_years.values() if y is not None),
        "without_date": sum(1 for y in ctx_years.values() if y is None),
        "with_several_dates": sum(1 for v in ctx.values() if len(v) > 1),
        "year_min": min(y for y in ctx_years.values() if y is not None),
        "year_max": max(y for y in ctx_years.values() if y is not None),
        "rule": "earliest year among the movie's schema:datePublished values (several values: filmography rows of "
                "series or of several releases)"}
    info["seeds_kg"] = {"with_one_date": sum(1 for s in seeds if len(dates[s]) == 1),
                        "year_min": min(earliest_year(dates[s]) for s in seeds),
                        "year_max": max(earliest_year(dates[s]) for s in seeds)}

    # 2. Seeds vs films on Wikidata.
    snaps = {a: json.loads((labels_dir / f"wikidata_reference_{a}.json").read_text(encoding="utf-8"))
             for a in ("decade", "country", "language")}
    seeds_raw = json.loads((labels_dir / "wikidata_seeds_raw.json").read_text(encoding="utf-8"))
    p364_raw = json.loads(args.w3_p364_raw.read_text(encoding="utf-8"))
    sw = seed_wikidata(seeds_raw, p364_raw)
    w3_lang = {}
    with open(args.language_labels, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["chosen_qid"]:
                w3_lang[r["entity_id"]] = (r["chosen_qid"], r["chosen_label"])
    missing = {p: sorted(tt for tt in seeds if not sw[tt][k]) for p, k in
               (("P577", "year"), ("P495", "P495"), ("P364", "P364"))}
    info["seeds_wikidata"] = {
        "seeds": len(sw), "missing": missing, "redirects": sorted(tt for tt in seeds if sw[tt]["redirect"]),
        "p345_matches_imdb_id": sum(1 for tt in seeds if tt in sw[tt]["P345"]),
        "direct_instance_of_film": sum(1 for tt in seeds if "Q11424" in sw[tt]["P31"]),
        "not_direct_instance_p31": dict(Counter(q for tt in seeds if "Q11424" not in sw[tt]["P31"]
                                                for q in sw[tt]["P31"]).most_common()),
        "year_min": min(sw[tt]["year"] for tt in seeds if sw[tt]["year"]),
        "year_max": max(sw[tt]["year"] for tt in seeds if sw[tt]["year"]),
        "several_p495": sum(1 for tt in seeds if len(sw[tt]["P495"]) > 1),
        "several_p364_truthy": sum(1 for tt in seeds if len(sw[tt]["P364"]) > 1),
        "w3_language_label": len(w3_lang)}
    info["wikidata_reference"] = {}
    for wname, window in WINDOWS.items():
        tot = {}
        # decade
        counts, _ = reference_counts(snaps["decade"], window)
        sd = [decade(sw[tt]["year"]) for tt in seeds if sw[tt]["year"] and window[0] <= sw[tt]["year"] <= window[1]]
        out_of_window = sorted(tt for tt in seeds if not (sw[tt]["year"] and window[0] <= sw[tt]["year"] <= window[1]))
        classes = sorted(counts)
        rows = onehot(sd, classes)
        ref = np.array([counts[c] for c in classes])
        tot["decade"] = {"films": int(ref.sum()), "seeds": len(sd), "seeds_outside_window": out_of_window}
        if wname == PRIMARY_WINDOW:
            add_dist("decade", "seeds_wikidata", classes, rows.sum(axis=0))
        add_dist("decade", wname, classes, ref)
        add_test("decade", wname, "seeds_wikidata", compare(rows, ref, classes, True, args.seed, args.bootstrap))
        # country and language: top 15 of the reference + Other, fractional counting
        for attribute, prop in (("country", "P495"), ("language", "P364")):
            counts, names = reference_counts(snaps[attribute], window)
            top = top_classes(counts, names)
            names = {**names, "Other": "Other"}
            cls = [*top, "Other"]
            ref = np.array([counts[q] for q in top] + [sum(v for q, v in counts.items() if q not in set(top))])
            have = [tt for tt in seeds if sw[tt][prop]]
            rows = value_rows([sw[tt][prop] for tt in have], top)
            tot[attribute] = {"films_with_value": lt.r4(ref.sum()), "distinct_values": len(counts),
                              "seeds": len(have)}
            add_dist(attribute, wname, cls, ref, names)
            if wname == PRIMARY_WINDOW:
                add_dist(attribute, "seeds_wikidata", cls, rows.sum(axis=0), names)
            add_test(attribute, wname, "seeds_wikidata", compare(rows, ref, [names[c] for c in cls], False,
                                                                 args.seed, args.bootstrap))
            if attribute == "language":
                have = [tt for tt in seeds if tt in w3_lang]
                rows = value_rows([{w3_lang[tt][0]: w3_lang[tt][1]} for tt in have], top)
                if wname == PRIMARY_WINDOW:
                    add_dist(attribute, "seeds_w3_label", cls, rows.sum(axis=0), names)
                add_test(attribute, wname, "seeds_w3_label", compare(rows, ref, [names[c] for c in cls], False,
                                                                     args.seed, args.bootstrap))
        info["wikidata_reference"][wname] = tot
    info["wikidata_snapshots"] = {a: {"retrieved": s["retrieved"], "instance": s["instance"],
                                      "instance_pattern": s["instance_pattern"], "rows": len(s["results"]["bindings"]),
                                      "attempts": [{k: v for k, v in x.items() if k != "query"} for x in s["attempts"]]}
                                  for a, s in snaps.items()}
    info["wikidata_snapshots"]["seeds"] = {"retrieved": seeds_raw["retrieved"],
                                           "rows": len(seeds_raw["results"]["bindings"])}

    # 3. Popularity (descriptive).
    v = np.array([votes[s] for s in seeds], dtype=float)
    q = np.percentile(v, [0, 25, 50, 75, 100])
    pop = {"n": int(len(v)), "min": int(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]),
           "max": int(q[4]), "share_above_100000": float(np.mean(v > VOTE_THRESHOLD)),
           "n_above_100000": int(np.sum(v > VOTE_THRESHOLD)), "missing": sorted(set(seeds) - set(votes))}
    return {"dist": dist_rows, "tests": tests, "info": info, "popularity": pop}


# ---------------------------------------------------------------------------
# (c) Result stability
# ---------------------------------------------------------------------------

def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def w3_inputs(args) -> Tuple[Dict, Dict]:
    """The W3 pool, labels and modality matrices, rebuilt with the W3 code; checked against ``results/w3``."""
    ep = lt.ep
    labels = ep.load_movie_labels(args.kg)
    for tt, lang in lt.load_language_labels(args.language_labels).items():
        labels.setdefault(tt, {})[lt.LANGUAGE_KEY_V12] = lang
    heldout = {t: f"kg_heldout_{t}" for t in lt.TARGETS}
    table_ids, cols = lt.load_table(args.table)
    pool = sorted(i for i in table_ids if all(i in cols[c] for c in lt.POOL_COLUMNS)
                  and all(i in cols[heldout[t]] for t in lt.TARGETS))
    base = {m: lt.stack(cols[m], pool) for m in ("image", "video", "audio", "text_avg")}
    w3_pool = defaultdict(list)
    for r in read_csv(args.w3_dir / "pool.csv"):
        w3_pool[r["target"]].append(r["entity_id"])
    targets, check = {}, {"pool": {"n": len(pool), "w3_n": len(w3_pool["pool"]), "ok": pool == w3_pool["pool"]}}
    for target in lt.TARGETS:
        idx, y = lt.target_labels(pool, labels, target, lt.LABEL_FNS_V12)
        ids = [pool[i] for i in idx]
        w3_pred = read_csv(args.w3_dir / "predictions" / f"{target}__kg.csv")
        same_ids = ids == w3_pool[target] == [r["entity_id"] for r in w3_pred]
        same_y = list(y) == [r["y_true"] for r in w3_pred]
        check[target] = {"n": len(ids), "w3_n": len(w3_pool[target]), "same_movies": same_ids, "same_labels": same_y,
                         "ok": same_ids and same_y}
        targets[target] = {"idx": idx, "y": y, "ids": ids, "mats": dict(base, kg=lt.stack(cols[heldout[target]], pool))}
    return targets, check


def half_metrics(mats: Dict[str, np.ndarray], idx: np.ndarray, y: np.ndarray, code: Dict, k: int,
                 fusion_norm: str = "none") -> Dict[str, Dict]:
    preds, _ = lt.predict_rows(mats, idx, y, STABILITY_ROWS, fusion_norm=fusion_norm)
    yt = np.array([code[c] for c in y])
    out = {}
    for row in STABILITY_ROWS:
        yp = np.array([code[c] for c in preds[row.row_id]])
        out[row.row_id] = {"acc": 100 * float(np.mean(yt == yp)), "mf1": 100 * float(lt.macro_f1_codes(yt, yp, k)[0]),
                           "pred": preds[row.row_id]}
    return out


def best_single(m: Dict[str, Dict]) -> str:
    return max(lt.SINGLE_ROWS, key=lambda r: (m[r]["mf1"], -lt.SINGLE_ROWS.index(r)))


def stability(args, targets: Dict) -> Dict:
    from scipy.stats import kendalltau
    from sklearn.model_selection import StratifiedKFold

    fusion_norm = getattr(args, "fusion_norm", "none")
    w3_lift = {(r["target"], r["row_id"]): r for r in read_csv(args.w3_dir / "lift_movies.csv")}
    halves_rows, rank_rows, summary, checks = [], [], [], {"full_pool_predictions": {}, "halves_have_all_classes": {}}
    for target, t in targets.items():
        y, idx = t["y"], t["idx"]
        classes = list(np.unique(y))
        code = {c: j for j, c in enumerate(classes)}
        k = len(classes)
        full = half_metrics(t["mats"], idx, y, code, k, fusion_norm)
        same = {}
        for row in STABILITY_ROWS:
            w3 = read_csv(args.w3_dir / "predictions" / f"{target}__{row.row_id}.csv")
            same[row.row_id] = [r["y_pred"] for r in w3] == list(full[row.row_id]["pred"])
        checks["full_pool_predictions"][target] = {"rows_identical_to_w3": same, "ok": all(same.values())}
        values = defaultdict(list)
        missing_classes = []
        for r in range(args.splits):
            skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=r)
            train, test = next(skf.split(np.zeros(len(y)), y))
            halves = {"A": np.sort(test), "B": np.sort(train)}
            res = {}
            for h, pos in halves.items():
                if set(y[pos]) != set(classes):
                    missing_classes.append({"split": r, "half": h, "missing": sorted(set(classes) - set(y[pos]))})
                res[h] = half_metrics(t["mats"], idx[pos], y[pos], code, k, fusion_norm)
                for row in STABILITY_ROWS:
                    for metric in ("acc", "mf1"):
                        values[(row.row_id, metric)].append(res[h][row.row_id][metric])
            a = [res["A"][m]["mf1"] for m in lt.SINGLE_ROWS]
            b = [res["B"][m]["mf1"] for m in lt.SINGLE_ROWS]
            tau = float(kendalltau(a, b).statistic)
            ba, bb = best_single(res["A"]), best_single(res["B"])
            rank_rows.append((target, r, lt.r4(tau), ba, bb, "yes" if ba == bb else "no",
                              len(halves["A"]), len(halves["B"])))
        checks["halves_have_all_classes"][target] = {"ok": not missing_classes, "missing": missing_classes,
                                                     "half_sizes": sorted({(len(y) + 1) // 2, len(y) // 2})}
        for row in STABILITY_ROWS:
            for metric in ("acc", "mf1"):
                v = np.array(values[(row.row_id, metric)])
                lo, hi = np.percentile(v, [2.5, 97.5])
                w3 = float(w3_lift[(target, row.row_id)][metric])
                halves_rows.append((target, row.row_id, metric, lt.r4(w3), lt.r4(v.mean()), lt.r4(lo), lt.r4(hi)))
                checks["full_pool_predictions"][target].setdefault("w3_metric_recomputed", {})[f"{row.row_id}.{metric}"] = (
                    abs(lt.r4(full[row.row_id][metric]) - w3) < 1e-9)
        mine = [x for x in rank_rows if x[0] == target]
        taus = np.array([float(x[2]) for x in mine])
        best_full = best_single(full)
        summary.append((target, len(y), k, args.splits, lt.r4(np.median(taus)), lt.r4(np.mean(taus)),
                        lt.r4(np.mean([x[5] == "yes" for x in mine])), best_full,
                        lt.r4(np.mean([x[3] == best_full for x in mine] + [x[4] == best_full for x in mine])),
                        lt.r4(np.mean(taus < 0)) if len(taus) else ""))
    ok = all(v["ok"] for v in checks["full_pool_predictions"].values()) and all(
        all(v["w3_metric_recomputed"].values()) for v in checks["full_pool_predictions"].values())
    checks["full_pool_predictions"]["ok"] = ok
    checks["halves_have_all_classes"]["ok"] = all(v["ok"] for v in checks["halves_have_all_classes"].values()
                                                  if isinstance(v, dict))
    return {"halves": halves_rows, "ranks": rank_rows, "summary": summary, "checks": checks}


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

TESTS_HEADER = ("attribute", "reference", "seed_population", "jsd", "jsd_lo", "jsd_hi", "chi2", "df", "p",
                "n_seeds", "n_reference", "chi2_merged_classes")
SUMMARY_HEADER = ("target", "n", "n_classes", "splits", "median_tau", "mean_tau", "share_same_best",
                  "best_single_full_pool", "share_halves_best_equals_full", "share_tau_negative")


def fmt_p(p: float) -> str:
    return f"{p:.3g}" if p >= 1e-4 else f"{p:.2e}"


def readme(args, rule: Dict, rep: Dict, stab: Dict, checks: Dict) -> str:
    info = rep["info"]
    snaps = info["wikidata_snapshots"]
    lines = [f"# W5 seed sensitivity{' (DRY RUN)' if args.dry_run else ''}", "",
             "Parts (a) representativeness and (c) result stability of `docs/handovers/HANDOVER_W5_seed_sensitivity.md`."
             " Part (b) (structural stability) is not in scope.", ""]
    if args.dry_run:
        lines += ["**Dry run** on the current W3 inputs: the W3 labels in `results/w3/` and the first-run analysis inputs "
                  "(`results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet`). The final run follows the "
                  "rebuild (merge handover Section 8b item 7) and the final W3 run, and writes to `results/w5/`.", ""]
    lines += ["## Seed selection rule", "",
              "The seed list is the union of four IMDb advanced-search exports in `data/seeds/`. The rule is the file "
              "names:", ""]
    lines += [f"> `{Path(f['file']).name}` ({f['rows']} rows)" for f in rule["files"]] + [""]
    lines += [f"That is: feature films (IMDb title type \"Movie\") released in 1980-2020, IMDb rating 7-10, at least "
              f"100,000 votes, the top 100 by user rating in each of four ten-year release-date windows (the windows "
              f"share their boundary years, so the 400 rows hold {len(rule['union'])} distinct movies). The union equals "
              f"the 376 seed movies of the KG and of `data/movies/`; the lowest vote count in the exports is "
              f"{rule['min_votes_in_export']:,} and the lowest rating {rule['min_rating_in_export']}. "
              "`data/seeds/sampled_movies.csv` (20 rows) is a subset of the union and does not add movies.", ""]
    lines += ["## (a) Representativeness", "",
              "- **Seeds vs context tier (decade, KG):** decade of the earliest `schema:datePublished` year. Seeds: "
              f"{info['seeds_kg']['with_one_date']} of 376 have exactly one value (years {info['seeds_kg']['year_min']}-"
              f"{info['seeds_kg']['year_max']}). Context tier: {info['context_tier']['movies']:,} movies, "
              f"{info['context_tier']['with_date']:,} with a date (years {info['context_tier']['year_min']}-"
              f"{info['context_tier']['year_max']}), {info['context_tier']['with_several_dates']:,} with several "
              f"`xsd:gYear` values (filmography rows of series or of several releases; earliest year taken), "
              f"{info['context_tier']['without_date']} without.",
              "- **Seeds vs films on Wikidata:** films = instances of Q11424 **including subclasses** "
              f"(`{snaps['decade']['instance_pattern']}`; all three queries finished under the 60 s limit) with an "
              "IMDb ID; year = earliest truthy P577 year; country (P495) and original language (P364) with "
              "fractional counting (a film with k values contributes 1/k to each), classes = the 15 most frequent "
              "values of the reference in the window + Other. Seeds: the same attributes via their QIDs (P577 and P495 "
              "queried once; P364 from the W3 snapshot, truthy rule; `seeds_w3_label` = the single W3 language label "
              "for comparison).",
              f"- **Year window:** the seed range is 1980-2020 (selection rule; seed P577 years "
              f"{info['seeds_wikidata']['year_min']}-{info['seeds_wikidata']['year_max']}). The handover states "
              "1980-2025; both windows are reported (`wikidata_1980_2020` is the seed range, "
              "`wikidata_1980_2025` the handover's), from the same snapshot (counts grouped by year).",
              f"- **Statistics:** Jensen-Shannon divergence (base 2) with a 95% percentile bootstrap interval (B = "
              f"{args.bootstrap}, resampling the seeds, `default_rng({args.seed})`); chi-squared goodness-of-fit of the "
              f"seed counts against the reference proportions, after merging classes with an expected count below "
              f"{MIN_EXPECTED:g} (decades: into the adjacent decade; values: into Other); df = merged classes - 1. "
              "Fractional seed counts enter the chi-squared test as they are.",
              "- **Snapshots** (`labels/`, see `labels/README.md` for the query texts): " + "; ".join(
                  f"{a} {s['retrieved']}" for a, s in snaps.items()) + ".", ""]
    lines += ["| attribute | reference | seeds | JSD [95% CI] | chi2 | df | p |", "|---|---|---|---|---|---|---|"]
    for t in rep["tests"]:
        lines.append(f"| {t['attribute']} | {t['reference']} | {t['seed_population']} | {t['jsd']:.4f} "
                     f"[{t['jsd_lo']:.4f}, {t['jsd_hi']:.4f}] | {t['chi2']:.1f} | {t['df']} | {fmt_p(t['p'])} |")
    pop = rep["popularity"]
    lines += ["", f"**Popularity (IMDb votes, `schema:ratingCount`, descriptive):** n = {pop['n']}, min {pop['min']:,}, "
              f"Q1 {pop['q1']:,.0f}, median {pop['median']:,.0f}, Q3 {pop['q3']:,.0f}, max {pop['max']:,}; "
              f"{pop['n_above_100000']} of {pop['n']} ({100 * pop['share_above_100000']:.1f}%) above 100,000.", ""]
    lines += ["## (c) Result stability (split halves)", "",
              f"For each W3 target pool (same movies, labels and N as `results/w3/`), R = {args.splits} splits into two "
              "halves stratified by the target's class (`StratifiedKFold(n_splits=2, shuffle=True, random_state=r)`, "
              "half A = its first test fold). On each half: the W3 leave-one-out nearest-centroid protocol for `kg`, "
              "`text`, `image`, `video`, `audio` and `late_all` (uniform late fusion of the five), accuracy and "
              "macro-F1 over all classes of the target. No nested CV. Per split: Kendall tau-b between the halves' "
              "macro-F1 of the five single modalities, and the best single modality by macro-F1 in each half (ties: "
              "the W3 row order).", ""]
    lines += ["| target | N | median tau | mean tau | same best (share) | best (full pool, mF1) | share tau < 0 |",
              "|---|---|---|---|---|---|---|"]
    for s in stab["summary"]:
        lines.append(f"| {s[0]} | {s[1]} | {s[4]} | {s[5]} | {s[6]} | {s[7]} | {s[9]} |")
    lines += ["", "## Files", "",
              "- `representativeness.csv`: attribute, population, class, count, share (counts can be fractional).",
              "- `representativeness_tests.csv`: attribute, reference, seed population, JSD and interval, chi2, df, p, "
              "and the classes merged for chi2.",
              "- `popularity.csv`: the vote-count summary.",
              "- `stability_halves.csv`: target, row, metric, full (W3), mean over the 2R half-runs, p2.5, p97.5.",
              "- `stability_ranks.csv`: target, split, tau, best_A, best_B, same_best (and the half sizes).",
              "- `stability_summary.csv`: per target, median and mean tau, share of splits with the same best modality.",
              "- `checks.json`, `run_manifest.json`, `labels/` (Wikidata snapshots and their README).", ""]
    return "\n".join(lines)


def write_outputs(args, rule: Dict, rep: Dict, stab: Dict, checks: Dict) -> None:
    out = args.out_dir
    lt.write_csv(out / "representativeness.csv", ("attribute", "population", "class", "count", "share"), rep["dist"])
    lt.write_csv(out / "representativeness_tests.csv", TESTS_HEADER, [
        (t["attribute"], t["reference"], t["seed_population"], lt.r4(t["jsd"]), lt.r4(t["jsd_lo"]), lt.r4(t["jsd_hi"]),
         lt.r4(t["chi2"]), t["df"], f"{t['p']:.6g}", lt.r4(t["n_seeds"]), lt.r4(t["n_reference"]),
         ";".join(t["merged"])) for t in rep["tests"]])
    pop = rep["popularity"]
    lt.write_csv(out / "popularity.csv", ("statistic", "value"),
                 [(k, pop[k]) for k in ("n", "min", "q1", "median", "q3", "max", "n_above_100000", "share_above_100000")])
    lt.write_csv(out / "stability_halves.csv", ("target", "row", "metric", "full", "mean_half", "p2.5", "p97.5"),
                 stab["halves"])
    lt.write_csv(out / "stability_ranks.csv", ("target", "split", "tau", "best_A", "best_B", "same_best", "n_A", "n_B"),
                 stab["ranks"])
    lt.write_csv(out / "stability_summary.csv", SUMMARY_HEADER, stab["summary"])
    (out / "checks.json").write_text(json.dumps(checks, indent=2, default=str) + "\n")
    (out / "README.md").write_text(readme(args, rule, rep, stab, checks), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w5")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--table", type=Path, default=REPO / "results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet")
    ap.add_argument("--w3-dir", type=Path, default=REPO / "results/w3")
    ap.add_argument("--language-labels", type=Path, default=REPO / "results/w3/labels/language_labels.csv")
    ap.add_argument("--w3-p364-raw", type=Path, default=REPO / "results/w3/labels/wikidata_p364_raw.json")
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    t_start = time.time()

    rule = seed_rule()
    dates, votes = kg_movies(args.kg)
    seeds = sorted(lt.load_table(args.table)[0])
    movie_dirs = sorted(p.name for p in (REPO / "data/movies").iterdir() if p.name.startswith("tt"))
    checks: Dict = {"seed_rule": {"union": len(rule["union"]), "equals_seed_table": rule["union"] == seeds,
                                  "equals_movie_dirs": rule["union"] == movie_dirs,
                                  "seeds_in_kg": sum(1 for s in seeds if s in dates),
                                  "seeds_with_vote_count": sum(1 for s in seeds if s in votes)}}
    checks["seed_rule"]["ok"] = bool(len(seeds) == 376 and checks["seed_rule"]["equals_seed_table"]
                                     and checks["seed_rule"]["equals_movie_dirs"]
                                     and checks["seed_rule"]["seeds_in_kg"] == 376)
    t0 = time.time()
    rep = representativeness(args, seeds, dates, votes)
    log.info("representativeness: %.0f s", time.time() - t0)
    checks["representativeness"] = rep["info"]
    sw = rep["info"]["seeds_wikidata"]
    checks["seed_wikidata_coverage"] = {"ok": not any(sw["missing"].values()) and not sw["redirects"]
                                        and sw["p345_matches_imdb_id"] == 376, "missing": sw["missing"]}
    t0 = time.time()
    targets, pool_check = w3_inputs(args)
    pool_check["ok"] = all(v["ok"] for v in pool_check.values())
    checks["w3_pool_and_labels"] = pool_check
    log.info("W3 inputs: %.0f s", time.time() - t0)
    t0 = time.time()
    stab = stability(args, targets)
    log.info("stability: %.0f s", time.time() - t0)
    checks.update(stab["checks"])
    checks["ok"] = bool(checks["seed_rule"]["ok"] and checks["seed_wikidata_coverage"]["ok"]
                        and checks["w3_pool_and_labels"]["ok"] and checks["full_pool_predictions"]["ok"]
                        and checks["halves_have_all_classes"]["ok"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_outputs(args, rule, rep, stab, checks)

    labels_dir = args.out_dir / "labels"
    inputs = [args.kg, args.table, args.language_labels, args.w3_p364_raw, args.w3_dir / "pool.csv",
              args.w3_dir / "lift_movies.csv", REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl",
              *sorted(SEED_CSV_DIR.glob(SEED_CSV_GLOB)), *sorted(labels_dir.glob("wikidata_*.json"))]
    extra = {"dry_run": args.dry_run,
             "note": ("DRY RUN on the current W3 inputs (first-run analysis inputs); the final W5 run follows the "
                      "rebuild and the final W3 run") if args.dry_run else "",
             "splits": args.splits, "bootstrap_resamples_jsd": args.bootstrap,
             "split_seeds": f"0..{args.splits - 1} (StratifiedKFold random_state)"}
    m = lt.manifest(args, inputs, time.time() - t_start, task="w5-seed-sensitivity", extra=extra)
    m["command"] = " ".join(["python -m scripts.analysis.w5_seed_sensitivity", *sys.argv[1:]])
    m["seeds"] = {"global": args.seed, "jsd_bootstrap": args.seed, "splits": list(range(args.splits))}
    for k in ("bootstrap_resamples", "uniform_mc_draws"):
        m.pop(k, None)
    import pyoxigraph
    m["library_versions"]["pyoxigraph"] = pyoxigraph.__version__
    (args.out_dir / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps({"tests": [{k: t[k] for k in ("attribute", "reference", "seed_population", "jsd", "jsd_lo",
                                                   "jsd_hi", "chi2", "df", "p")} for t in rep["tests"]],
                      "popularity": rep["popularity"], "summary": stab["summary"]}, indent=1, default=str))
    print("CHECKS:", "PASS" if checks["ok"] else "FAIL", f"({time.time() - t_start:.0f} s)")
    return 0 if checks["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
