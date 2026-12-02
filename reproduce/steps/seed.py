"""Section 7.4: representativeness of the seed movies (Table tab:seed-representativeness and the shares of the text)
and the stability of the movie results over 50 split halves on the year-masked text (Table tab:seed-results), with
``scripts/analysis/w5_seed_sensitivity.py`` (seed 0, 1,000 bootstrap resamples for the JSD intervals).

The Wikidata reference populations are the snapshots of 8 November 2026 in ``results/w5/labels/`` of this repository;
the seed movies' P364 values come from the package (``evaluation/movies/labels/wikidata_p364_raw.json``).

The split halves standardise each similarity matrix over the half before the late fusion (``FUSION_NORM``, as in
``results/w5_v3/``); the reported values come from the single modalities, which standardisation does not change.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np

from reproduce.package import GRAPH, REPO, Package

SEED = 0
N_BOOT = 1000
SPLITS = 50
FUSION_NORM = "zscore"
SHARES = (("country", "seeds_wikidata", "United States"), ("country", "wikidata_1980_2020", "United States"),
          ("language", "seeds_wikidata", "English"), ("language", "wikidata_1980_2020", "English"),
          ("country", "seeds_wikidata", "India"), ("country", "seeds_wikidata", "Germany"),
          ("country", "wikidata_1980_2020", "India"), ("country", "wikidata_1980_2020", "Germany"))
PRE_1980 = ("1930s", "1940s", "1950s", "1960s", "1970s")


def representativeness(pkg: Package, modes: set, values: Dict) -> None:
    from scripts.analysis import lift_table as lt
    from scripts.analysis import w5_seed_sensitivity as w5

    dates, votes = w5.kg_movies(pkg.path(GRAPH))
    seeds = sorted(lt.load_table(pkg.path("evaluation/analysis_inputs_v2/seed_movie_embeddings.parquet"))[0])
    args = argparse.Namespace(out_dir=REPO / "results/w5", seed=SEED,
                              bootstrap=N_BOOT if "bootstrap" in modes else 1,
                              w3_p364_raw=pkg.path("evaluation/movies/labels/wikidata_p364_raw.json"),
                              language_labels=pkg.path("evaluation/movies/labels/language_labels.csv"))
    rep = w5.representativeness(args, seeds, dates, votes)
    values["tab:seed-representativeness/seeds"] = len(seeds)
    for t in rep["tests"]:
        if t["reference"] not in ("context_tier", "wikidata_1980_2020") or t["seed_population"] == "seeds_w3_label":
            continue
        k = f"tab:seed-representativeness/{t['attribute']}/{t['reference']}/"
        values[k + "classes"] = t["chi2_groups"] + sum(len(m.split("+")) - 1 for m in t["merged"])
        values[k + "jsd"] = t["jsd"]
        values[k + "chi2"] = t["chi2"]
        values[k + "df"] = t["df"]
        values[k + "p"] = t["p"]
        if "bootstrap" in modes:
            values[k + "jsd_lo"], values[k + "jsd_hi"] = t["jsd_lo"], t["jsd_hi"]
    dist = defaultdict(dict)
    for attribute, population, cls, count, _ in rep["dist"]:
        dist[(attribute, population)][cls] = float(count)
    for attribute, population, cls in SHARES:
        d = dist[(attribute, population)]
        values[f"text:sec7.4/share/{attribute}/{population}/{cls}"] = 100 * d[cls] / sum(d.values())
    ctx = dist[("decade_kg", "context_tier")]
    values["text:sec7.4/context_before_1980"] = sum(ctx[c] for c in PRE_1980 if c in ctx)
    values["text:sec7.4/context_with_date"] = sum(ctx.values())
    values["text:sec7.4/context_before_1980_share"] = 100 * values["text:sec7.4/context_before_1980"] / sum(ctx.values())
    pop = rep["popularity"]
    for name in ("median", "q1", "q3", "n_above_100000"):
        values[f"text:sec7.4/votes/{name}"] = pop[name]


def stability(pkg: Package, values: Dict) -> None:
    from scipy.stats import kendalltau
    from sklearn.model_selection import StratifiedKFold

    from scripts.analysis import lift_table as lt
    from scripts.analysis import w5_seed_sensitivity as w5
    from scripts.eval_v2 import lift_v2 as lv

    ns = argparse.Namespace(table=pkg.path("evaluation/analysis_inputs_v2/seed_movie_embeddings.parquet"),
                            kg=pkg.path(GRAPH),
                            language_labels=pkg.path("evaluation/movies/labels/language_labels.csv"))
    _, spec, _ = lv.movie_targets(ns)
    for target, t in spec["targets"].items():
        y, idx = t["y"], t["idx"]
        mats = dict(t["mats"], text_avg=spec["text"]["masked"])
        classes = list(np.unique(y))
        code = {c: j for j, c in enumerate(classes)}
        k = len(classes)
        full = w5.half_metrics(mats, idx, y, code, k, FUSION_NORM)
        best_full = w5.best_single(full)
        taus, same, match, best_mf1 = [], [], [], []
        for r in range(SPLITS):
            train, test = next(StratifiedKFold(n_splits=2, shuffle=True, random_state=r).split(np.zeros(len(y)), y))
            res = {h: w5.half_metrics(mats, idx[np.sort(pos)], y[np.sort(pos)], code, k, FUSION_NORM)
                   for h, pos in (("A", test), ("B", train))}
            taus.append(float(kendalltau([res["A"][m]["mf1"] for m in lt.SINGLE_ROWS],
                                         [res["B"][m]["mf1"] for m in lt.SINGLE_ROWS]).statistic))
            ba, bb = w5.best_single(res["A"]), w5.best_single(res["B"])
            same.append(ba == bb)
            match += [ba == best_full, bb == best_full]
            best_mf1 += [res["A"][best_full]["mf1"], res["B"][best_full]["mf1"]]
        taus = np.round(np.array(taus), 4)
        lo, hi = np.percentile(best_mf1, [2.5, 97.5])
        key = f"tab:seed-results/{target}/"
        values.update({key + "best": best_full, key + "agree": 100 * float(np.mean(same)),
                       key + "match": 100 * float(np.mean(match)), key + "tau": float(np.median(taus)),
                       key + "mf1": float(np.mean(best_mf1)), key + "mf1_lo": float(lo), key + "mf1_hi": float(hi),
                       key + "negative_tau": int(np.sum(taus < 0)), key + "full_mf1": full[best_full]["mf1"]})


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    values: Dict = {}
    representativeness(pkg, modes, values)
    stability(pkg, values)
    return values
