"""Section 7: the lift tables for movies and persons on the year-masked text (Tables tab:lift-movies and
tab:lift-persons), the paired differences, the key subset differences, the chance marks and the linear probe, with the
code of ``scripts/eval_v2/lift_v2.py`` and ``scripts/analysis/lift_table.py`` (seed 0, 1,000 bootstrap resamples,
10 x 5-fold probe). Without the bootstrap (``--quick``) only the point values are computed.

Every late fusion standardises each modality's cosine-similarity matrix over the target's pool before it combines
them (``FUSION_NORM``: ``standardise_similarity`` in ``plots/embedding_projections.py``); the key differences are
those of ``lift_v2.KEY_PAIRS`` and ``lift_v2.W11_PAIRS``. The probe does not use the similarity matrices.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np

from reproduce.package import GRAPH, Package

SEED = 0
N_BOOT = 1000
FUSION_NORM = "zscore"


def _setting_id(rid: str) -> str:
    from scripts.eval_v2.lift_v2 import PAPER_SUBSETS

    return next((p for p, s in PAPER_SUBSETS.items() if rid == f"subset:{s}"), rid)


def _point_deltas(m: Dict, comparisons) -> list:
    from scripts.analysis import lift_table as lt

    best = max(lt.SINGLE_ROWS, key=lambda r: (m[r]["acc"], -lt.SINGLE_ROWS.index(r)))
    out = []
    for a, b in comparisons:
        b_row = best if b == "best_single" else b
        name = f"{a} - {b}" + (f" ({best})" if b == "best_single" else "")
        for metric in ("acc", "mf1"):
            out.append({"comparison": name, "metric": metric, "delta": m[a][metric] - m[b_row][metric]})
    return out


def lift(mode: str, pool, spec: Dict, pool_csv: Path, modes: set, values: Dict) -> None:
    import csv

    from scripts.analysis import lift_table as lt
    from scripts.eval_v2 import lift_v2 as lv

    cfg = lv.MODES[mode]
    text_slot = cfg["text"]
    boot = "bootstrap" in modes
    n_boot = N_BOOT if boot else 0
    p = f"tab:lift-{mode}"
    with open(pool_csv, newline="") as fh:
        shipped = {r["entity_id"] for r in csv.DictReader(fh) if r["target"] == "pool"}
    values[f"{p}/pool"] = len(pool)
    values[f"{p}/pool_equals_package_pool"] = sorted(shipped) == list(pool)
    half_widths = []
    for target, t in spec["targets"].items():
        idx, y = t["idx"], t["y"]
        values[f"{p}/{target}/n"] = len(y)
        mats = dict(t["mats"], **{text_slot: spec["text"]["masked"]})
        r = lv.ncc_variant(mats, idx, y, spec["rows"], text_slot, SEED, n_boot, FUSION_NORM)
        m = r["eval"]["rows"]
        values[f"{p}/{target}/n_classes"] = r["eval"]["k"]
        rows = [row.row_id for row in spec["lift_rows"]] + (["kg_full"] if mode == "persons" else [])
        for rid in rows:
            k = f"{p}/{target}/{rid}/"
            values[k + "acc"], values[k + "mf1"] = m[rid]["acc"], m[rid]["mf1"]
            if boot and m[rid]["acc_boot"] is not None:
                for metric in ("acc", "mf1"):
                    lo, hi = lt.ci(m[rid][f"{metric}_boot"])
                    values[k + f"{metric}_lo"], values[k + f"{metric}_hi"] = lo, hi
                    if rid != "kg_full":
                        half_widths.append((hi - lo) / 2)
                marks = lv.chance(m[rid], m["uniform"], m["majority"])
                for name, mark in zip(lv.CHANCE_HEADER, marks):
                    values[k + name] = mark
        deltas = lt.deltas(m, spec["comparisons"]) if boot else _point_deltas(m, spec["comparisons"])
        for d in deltas:
            k = f"{p}-deltas/{target}/{d['comparison']}/{d['metric']}/"
            values[k + "delta"] = d["delta"]
            if boot:
                values[k + "lo"], values[k + "hi"] = d["lo"], d["hi"]
        pairs = (*lv.KEY_PAIRS, *lv.W11_PAIRS)
        for a, b, _ in pairs:
            for metric in ("acc", "mf1"):
                k = f"key-deltas-{mode}/{target}/{a} - {b}/{metric}/"
                values[k + "delta"] = m[f"subset:{a}"][metric] - m[f"subset:{b}"][metric]
        if boot:
            for d in lv.key_deltas(m, pairs):
                k = f"key-deltas-{mode}/{target}/{d['comparison']}/{d['metric']}/"
                values[k + "lo"], values[k + "hi"] = d["lo"], d["hi"]

        if "probe" in modes:
            probe(mode, target, t, spec, idx, y, m, values)
    if half_widths:
        values[f"{p}/max_ci_half_width"] = max(half_widths)


def probe(mode: str, target: str, t: Dict, spec: Dict, idx, y, m: Dict, values: Dict) -> None:
    from scripts.eval_v2 import lift_v2 as lv

    classes = list(np.unique(y))
    code = {c: j for j, c in enumerate(classes)}
    yt = np.array([code[c] for c in y])
    k = len(classes)
    feats = {f"single:{s}": {"X": t["mats"][s][idx]} for s in ("kg", "image", "video", "audio")}
    feats["single:text"] = {"X": spec["text"]["masked"][idx]}
    blocks = [t["mats"][s][idx] if s != "text" else spec["text"]["masked"][idx] for s in lv.FIVE_ORDER]
    edges = np.cumsum([0] + [b.shape[1] for b in blocks])
    feats["early"] = {"X": np.hstack(blocks).astype(np.float32),
                      "slices": tuple((int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]))}
    n_jobs = int(os.environ.get("IMDB4M_N_JOBS", min(16, os.cpu_count() or 1)))
    pr = lv.run_probe(feats, yt, k, SEED, n_jobs)
    folds = pr["folds"]
    settings = [(s, f"single:{s}", pr["settings"][f"single:{s}"]["proba"])
                for s in ("kg", "text", "image", "video", "audio")]
    for name, slots in lv.SUBSETS:
        proba = np.mean([pr["settings"][f"single:{x}"]["proba"] for x in slots], axis=0)
        settings.append((f"subset:{name}", name, proba))
    settings.append(("early_all", "early", pr["settings"]["early"]["proba"]))
    summaries = {}
    uni, maj = m["uniform"], m["majority"]
    for rid, _, proba in settings:
        s = lv.probe_summary(lv.probe_scores(proba, yt, k, folds))
        summaries[rid] = s
        if rid.startswith("subset:") and _setting_id(rid) == rid:
            continue
        key = f"tab:probe-{mode}/{target}/{_setting_id(rid)}/"
        for metric in ("acc", "mf1"):
            values[key + metric] = s[metric]
            values[key + f"{metric}_lo"], values[key + f"{metric}_hi"] = s[f"{metric}_lo"], s[f"{metric}_hi"]
        values[key + "above_uniform_acc"] = lv.yn(s["acc_lo"] > uni["acc"])
        values[key + "above_uniform_mf1"] = lv.yn(s["mf1_lo"] > uni["mf1"])
        values[key + "above_majority_acc"] = lv.yn(s["acc_lo"] > maj["acc"])
        values[key + "above_majority_mf1"] = lv.yn(s["mf1_lo"] > maj["mf1"])
    pairs = [(f"subset:{a}", f"subset:{b}", a, b) for a, b, _ in lv.KEY_PAIRS]
    pairs.append(("early_all", "subset:T+I+V+A+K", "early_all", "T+I+V+A+K"))
    for ra, rb, a, b in pairs:
        for metric in ("acc", "mf1"):
            d = summaries[ra][f"{metric}_repeats"] - summaries[rb][f"{metric}_repeats"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            key = f"probe-deltas-{mode}/{target}/{a} - {b}/{metric}/"
            values[key + "delta"] = summaries[ra][metric] - summaries[rb][metric]
            values[key + "lo"], values[key + "hi"] = float(lo), float(hi)


def run_movies(pkg: Package, out_dir: Path, modes: set) -> Dict:
    from scripts.eval_v2 import lift_v2 as lv

    ns = argparse.Namespace(table=pkg.path("evaluation/analysis_inputs_v2/seed_movie_embeddings.parquet"),
                            kg=pkg.path(GRAPH),
                            language_labels=pkg.path("evaluation/movies/labels/language_labels.csv"))
    pool, spec, _ = lv.movie_targets(ns)
    values: Dict = {}
    lift("movies", pool, spec, pkg.path("evaluation/movies/pool.csv"), modes, values)
    return values


def person_audio_input(pkg: Package, dest: Path) -> Path:
    """The per-person audio table of the analysis (mean of the clips flagged ``ok``), rebuilt from the released clip
    embeddings with ``scripts/w2/coverage.py``."""
    from scripts.w2.coverage import audio_rows, write_analysis_input

    ids, flags, X = audio_rows(pkg.path("embeddings/person_audio/person_audio_embeddings.parquet"))
    out = dest / "person_audio.parquet"
    write_analysis_input(ids, flags, X, out)
    return out


def run_persons(pkg: Package, out_dir: Path, modes: set) -> Dict:
    from scripts.eval_v2 import lift_v2 as lv

    with tempfile.TemporaryDirectory() as tmp:
        ns = argparse.Namespace(person_table=pkg.path("evaluation/analysis_inputs_v2/person_embeddings.parquet"),
                                person_audio=person_audio_input(pkg, Path(tmp)),
                                person_labels=pkg.path("evaluation/persons/labels/person_labels.csv"))
        pool, spec, _ = lv.person_targets(ns)
    values: Dict = {}
    lift("persons", pool, spec, pkg.path("evaluation/persons/pool.csv"), modes, values)
    return values
