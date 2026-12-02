#!/usr/bin/env python3
"""eval-v2 Part B: lift tables v2 (docs/handovers/HANDOVER_eval_v2.md).

The W3 movie and W4 person lift tables re-run with two text slots: the year-masked text (main; ``text_avg_yearmasked``
for movies, ``bio_yearmasked`` for persons, from ``results/v12_merge/analysis_inputs_v2/``) and the released text
(sensitivity; ``text_avg`` / ``text_bio``). Pools, labels, held-out KG columns, seeds and the NCC protocol are those
of ``scripts/analysis/lift_table.py``, whose functions are called unchanged. Added:

- uniform late fusion of all 31 non-empty subsets of {text, image, video, audio, KG}, with the same bootstrap
  resamples as the lift rows, and paired differences for the key additions (``all_subsets.csv``, ``key_deltas.csv``);
- for every cell, whether the 95% bootstrap interval lies above the uniform-random and the majority value;
- a linear probe (multinomial logistic regression, C chosen by inner 3-fold CV on macro-F1, 10 x stratified 5-fold
  CV with the same folds for every setting of a target): single modalities, early fusion of all five, and uniform
  late fusion of the per-modality probabilities for all 31 subsets (``probe_lr.csv``, ``probe_lr_deltas.csv``).

Must-equal check: with the released text, the NCC rows and deltas equal ``results/w3/lift_movies*.csv`` and
``results/w4_person_lift/lift_persons*.csv`` byte for byte.

W11 Part A (docs/handovers/HANDOVER_W11_standardised_fusion_and_relations.md): ``--fusion-norm none|zscore``.
``none`` is the eval-v2 protocol (output names ``*_v2*``); ``zscore`` (the default) standardises each modality's
similarity matrix over the target's pool before every late fusion (``ep.standardise_similarity``), writes ``*_v3*``
names, adds the W11 paired differences to ``key_deltas.csv`` and, before the zscore run, repeats the run with
``none`` in a temporary folder and requires every NCC file to equal ``--v2-dir`` (stop if not).

    python3 -m scripts.eval_v2.lift_v2 --mode movies --fusion-norm none --out-dir results/w3_v2
    python3 -m scripts.eval_v2.lift_v2 --mode persons --fusion-norm none --out-dir results/w4_v2
    python3 -m scripts.eval_v2.lift_v2 --mode movies --no-probe      # W11: results/w3_v3
    python3 -m scripts.eval_v2.lift_v2 --mode persons --no-probe     # W11: results/w4_v3
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
import json
import logging
import platform
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import lift_table as lt  # noqa: E402
from scripts.eval_v2.probe import C_GRID, INNER_FOLDS as PROBE_INNER, probe_task  # noqa: E402

ep = lt.ep
log = logging.getLogger("lift_v2")

INPUTS_V2 = REPO / "results/v12_merge/analysis_inputs_v2"
LETTERS = (("T", "text"), ("I", "image"), ("V", "video"), ("A", "audio"), ("K", "kg"))
FIVE_ORDER = ("image", "video", "audio", "kg", "text")
KEY_PAIRS = (
    ("T+I", "I", "image + text vs image"),
    ("T+I", "T", "text + image vs text"),
    ("I+V", "I", "image: + video"),
    ("I+A", "I", "image: + audio"),
    ("T+V", "T", "text: + video"),
    ("T+A", "T", "text: + audio"),
    ("T+I+V", "T+I", "image + text: + video"),
    ("T+I+A", "T+I", "image + text: + audio"),
    ("T+I+V+K", "T+I+K", "image + text + KG: + video"),
    ("T+I+A+K", "T+I+K", "image + text + KG: + audio"),
)


def w11_pairs() -> Tuple[Tuple[str, str, str], ...]:
    """The paired differences of W11 A3 that are not already in ``KEY_PAIRS``."""
    name = {"T": "text", "I": "image", "V": "video", "A": "audio", "K": "KG"}
    five, four = "T+I+V+A+K", "T+I+V+A"
    out = []
    for m in "TIVAK":
        out.append((five, "+".join(x for x in "TIVAK" if x != m), f"all five: leave out {name[m]}"))
    for m in "TIVA":
        out.append((four, "+".join(x for x in "TIVA" if x != m), f"T+I+V+A: leave out {name[m]}"))
    for top in (five, four):
        for m in "TIVAK":
            out.append((top, m, f"{top} vs {name[m]} alone"))
    for base in ("T", "T+A", "T+A+K"):
        for add in ("V", "I"):
            letters = set(base.split("+")) | {add}
            out.append(("+".join(x for x in "TIVAK" if x in letters), base, f"{base}: + {name[add]}"))
    have = {(a, b) for a, b, _ in KEY_PAIRS}
    return tuple(p for p in out if (p[0], p[1]) not in have)


W11_PAIRS = w11_pairs()
PAPER_SUBSETS = {"t_i": "T+I", "t_i_v": "T+I+V", "t_i_v_a": "T+I+V+A", "late_all": "T+I+V+A+K"}
SINGLE_LETTER = {"text": "T", "image": "I", "video": "V", "audio": "A", "kg": "K"}
PROBE_REPEATS = 10
PROBE_FOLDS = 5
MODES = {
    "movies": {"text": "text_avg", "masked": "text_avg_yearmasked", "name": "movies",
               "committed": REPO / "results/w3", "out": REPO / "results/w3_v2", "out_v3": REPO / "results/w3_v3",
               "n_expected": {"decade": 352, "rating": 325, "genre": 349, "language": 352}},
    "persons": {"text": "text_bio", "masked": "bio_yearmasked", "name": "persons",
                "committed": REPO / "results/w4_person_lift", "out": REPO / "results/w4_v2",
                "out_v3": REPO / "results/w4_v3",
                "n_expected": {"birth_decade": 3282, "citizenship": 3345}},
}
VARIANTS = ("masked", "unmasked")


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

def subset_name(letters: Sequence[str]) -> str:
    return "+".join(letters)


def subsets() -> List[Tuple[str, Tuple[str, ...]]]:
    """``(name, slots)`` of the 31 subsets; slots in the order text, image, video, audio, KG (the order of the
    text-first rows ``t_i``, ``t_i_v``, ``t_i_v_a``), the five-modality set in the ``late_all`` order."""
    out = []
    for r in range(1, 6):
        for combo in itertools.combinations(LETTERS, r):
            slots = FIVE_ORDER if r == 5 else tuple(s for _, s in combo)
            out.append((subset_name([l for l, _ in combo]), slots))
    return out


SUBSETS = subsets()


def subset_rows(text_slot: str) -> Tuple[lt.Row, ...]:
    return tuple(lt.Row(f"subset:{name}", "late", tuple(text_slot if s == "text" else s for s in slots))
                 for name, slots in SUBSETS)


# ---------------------------------------------------------------------------
# NCC
# ---------------------------------------------------------------------------

def yn(x: bool) -> str:
    return "yes" if x else "no"


def chance(m: Dict, uniform: Dict, majority: Dict) -> Tuple[str, str, str, str]:
    if m["acc_boot"] is None:
        return ("", "", "", "")
    acc_lo, mf1_lo = lt.ci(m["acc_boot"])[0], lt.ci(m["mf1_boot"])[0]
    return (yn(acc_lo > uniform["acc"]), yn(mf1_lo > uniform["mf1"]),
            yn(acc_lo > majority["acc"]), yn(mf1_lo > majority["mf1"]))


CHANCE_HEADER = ("above_uniform_acc", "above_uniform_mf1", "above_majority_acc", "above_majority_mf1")


def ncc_variant(pool_mats: Dict[str, np.ndarray], idx: np.ndarray, y: np.ndarray, rows: Sequence[lt.Row],
                text_slot: str, seed: int, n_boot: int, fusion_norm: str = "none") -> Dict:
    all_rows = (*rows, *subset_rows(text_slot))
    preds, details = lt.predict_rows(pool_mats, idx, y, all_rows, seed=seed, fusion_norm=fusion_norm)
    ev = lt.evaluate_target(y, preds, all_rows, seed, n_boot)
    return {"preds": preds, "cv": details, "eval": ev}


def key_deltas(metrics: Dict[str, Dict], pairs, prefix: str = "subset:") -> List[Dict]:
    out = []
    for a, b, label in pairs:
        for metric in ("acc", "mf1"):
            d = metrics[prefix + a][f"{metric}_boot"] - metrics[prefix + b][f"{metric}_boot"]
            lo, hi = lt.ci(d)
            out.append({"comparison": f"{a} - {b}", "label": label, "metric": metric,
                        "delta": metrics[prefix + a][metric] - metrics[prefix + b][metric], "lo": lo, "hi": hi,
                        "share_le_0": float(np.mean(d <= 0))})
    return out


def similarity_stats(X: np.ndarray) -> Dict[str, float]:
    """Mean and standard deviation (ddof = 0) of the off-diagonal cosine similarities of the rows of ``X``: the
    statistics that ``ep.standardise_similarity`` uses."""
    S = (X @ X.T).astype(np.float32)
    vals = S[~np.eye(len(S), dtype=bool)].astype(np.float64)
    return {"mean": float(vals.mean()), "std": float(vals.std())}


# ---------------------------------------------------------------------------
# W11 must-equal checks against the committed eval-v2 outputs
# ---------------------------------------------------------------------------

def ncc_files(name: str, mode: str) -> List[str]:
    """The NCC outputs of a ``--fusion-norm none --no-probe`` run, all of which must equal ``results/w3_v2|w4_v2``."""
    files = [f"lift_{name}_v2.csv", f"lift_{name}_v2_unmasked.csv", f"lift_{name}_v2_deltas.csv",
             f"lift_{name}_v2_unmasked_deltas.csv", "all_subsets.csv", "key_deltas.csv", "class_distribution.csv",
             "cv_weights.json", "predictions_ncc.csv.gz"]
    if mode == "persons":
        files.append("class_distribution_pool.csv")
    return files


def file_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", newline="") as fh:
            return fh.read()
    return path.read_text()


def compare_files(mine: Path, committed: Path, files: Sequence[str]) -> Dict:
    """Byte-for-byte equality of each file (``.gz``: of the decompressed text; the gzip header holds a time stamp)."""
    res = {}
    for f in files:
        a, b = file_text(mine / f), file_text(committed / f)
        diff = [x for x, z in itertools.zip_longest(a.splitlines(), b.splitlines()) if x != z]
        res[f] = {"ok": a == b, "lines": len(b.splitlines()), "differing_lines": len(diff), "first_differences": diff[:5]}
    return {"ok": all(v["ok"] for v in res.values()), "compared_with": str(committed.relative_to(REPO))
            if committed.is_relative_to(REPO) else str(committed), "files": res}


def read_predictions(path: Path) -> Dict[Tuple[str, str], Dict[str, List[str]]]:
    out: Dict[Tuple[str, str], Dict[str, List[str]]] = {}
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            d = out.setdefault((r["target"], r["text_variant"]), {})
            for k, v in r.items():
                d.setdefault(k, []).append(v)
    return out


def zscore_vs_v2(out: Path, v2: Path, name: str, rows: Sequence[lt.Row]) -> Dict:
    """Standardisation is affine with a positive scale per matrix, so every row without a multi-modality late
    fusion must equal eval-v2: predictions entity by entity, and the lift / subset lines (metrics, intervals,
    chance marks)."""
    same_rows = [r.row_id for r in rows if r.kind in ("majority", "single", "early")]
    same_rows += [f"subset:{l}" for l, _ in LETTERS]
    mine, theirs = read_predictions(out / "predictions_ncc.csv.gz"), read_predictions(v2 / "predictions_ncc.csv.gz")
    pred = {}
    changed = {}
    for key in theirs:
        a, b = mine[key], theirs[key]
        k = f"{key[0]}/{key[1]}"
        pred[k] = {c: a[c] == b[c] for c in ("entity_id", "y_true", *same_rows)}
        changed[k] = {c: sum(x != z for x, z in zip(a[c], b[c])) for c in a
                      if c not in pred[k] and c not in ("target", "text_variant")}
    lines = {}
    for variant_file in (f"lift_{name}_{{}}.csv", f"lift_{name}_{{}}_unmasked.csv"):
        a = {(r["target"], r["row_id"]): r for r in csv.DictReader(open(out / variant_file.format("v3")))}
        b = {(r["target"], r["row_id"]): r for r in csv.DictReader(open(v2 / variant_file.format("v2")))}
        lines[variant_file.format("v3")] = all(a[k] == b[k] for k in b if k[1] in ("uniform", *same_rows))
    a = {(r["target"], r["text_variant"], r["subset"]): r for r in csv.DictReader(open(out / "all_subsets.csv"))}
    b = {(r["target"], r["text_variant"], r["subset"]): r for r in csv.DictReader(open(v2 / "all_subsets.csv"))}
    lines["all_subsets.csv (one-modality subsets)"] = all(a[k] == b[k] for k in b if r_is_single(k[2]))
    ok = all(all(v.values()) for v in pred.values()) and all(lines.values())
    return {"ok": bool(ok), "rows_compared": same_rows, "predictions_equal": pred, "lines_equal": lines,
            "late_rows_changed_predictions": changed,
            "compared_with": str(v2.relative_to(REPO)) if v2.is_relative_to(REPO) else str(v2)}


def r_is_single(subset: str) -> bool:
    return "+" not in subset


def csv_text(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Linear probe
# ---------------------------------------------------------------------------

def probe_folds(y: np.ndarray) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
    from sklearn.model_selection import StratifiedKFold

    return [list(StratifiedKFold(PROBE_FOLDS, shuffle=True, random_state=r).split(np.zeros(len(y)), y))
            for r in range(PROBE_REPEATS)]


def fold_metrics(yt: np.ndarray, yp: np.ndarray, k: int) -> Tuple[float, float]:
    return 100 * float(np.mean(yt == yp)), 100 * float(lt.macro_f1_codes(yt, yp, k)[0])


def run_probe(mats: Dict[str, np.ndarray], yt: np.ndarray, k: int, seed: int, n_jobs: int) -> Dict:
    """``mats``: setting -> features (rows = the target's entities), keys ``single:<slot>`` and ``early:<variant>``
    (the latter with ``slices``). Returns per setting the out-of-fold probabilities per repeat, chosen C and
    convergence warnings."""
    from joblib import Parallel, delayed

    folds = probe_folds(yt)
    tasks = [(name, r, f) for name in mats for r in range(PROBE_REPEATS) for f in range(PROBE_FOLDS)]
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(probe_task)(mats[name]["X"], yt, *folds[r][f], r, mats[name].get("slices", ()), seed)
        for name, r, f in tasks)
    log.info("probe: %d fits of GridSearchCV in %.0f s", len(tasks), time.time() - t0)
    res = {name: {"proba": np.zeros((PROBE_REPEATS, len(yt), k)), "C": Counter(), "convergence_warnings": 0}
           for name in mats}
    for (name, r, f), (proba, c, n_conv) in zip(tasks, out):
        res[name]["proba"][r, folds[r][f][1]] = proba
        res[name]["C"][c] += 1
        res[name]["convergence_warnings"] += n_conv
    return {"folds": folds, "settings": res}


def probe_scores(proba: np.ndarray, yt: np.ndarray, k: int, folds) -> np.ndarray:
    """``(repeats, folds, 2)``: accuracy and macro-F1 per test fold."""
    s = np.zeros((PROBE_REPEATS, PROBE_FOLDS, 2))
    for r in range(PROBE_REPEATS):
        pred = proba[r].argmax(axis=1)
        for f, (_, test) in enumerate(folds[r]):
            s[r, f] = fold_metrics(yt[test], pred[test], k)
    return s


def probe_summary(scores: np.ndarray) -> Dict:
    rep = scores.mean(axis=1)
    out = {}
    for j, m in enumerate(("acc", "mf1")):
        lo, hi = np.percentile(rep[:, j], [2.5, 97.5])
        out[m] = float(scores[:, :, j].mean())
        out[f"{m}_lo"], out[f"{m}_hi"] = float(lo), float(hi)
        out[f"{m}_repeats"] = rep[:, j]
        out[f"{m}_fold_sd"] = float(scores[:, :, j].std())
    return out


# ---------------------------------------------------------------------------
# Inputs per mode
# ---------------------------------------------------------------------------

def movie_targets(args) -> Tuple[List[str], Dict[str, Dict], Dict]:
    table_ids, cols = lt.load_table(args.table)
    heldout = {t: f"kg_heldout_{t}" for t in lt.TARGETS}
    pool = sorted(i for i in table_ids if all(i in cols[c] for c in lt.POOL_COLUMNS)
                  and all(i in cols[heldout[t]] for t in lt.TARGETS))
    labels = ep.load_movie_labels(args.kg)
    for tt, lang in lt.load_language_labels(args.language_labels).items():
        labels.setdefault(tt, {})[lt.LANGUAGE_KEY_V12] = lang
    base = {m: lt.stack(cols[m], pool) for m in ("image", "video", "audio")}
    text = {"unmasked": lt.stack(cols["text_avg"], pool), "masked": lt.stack(cols["text_avg_yearmasked"], pool)}
    targets = {}
    for target in lt.TARGETS:
        idx, y = lt.target_labels(pool, labels, target, lt.LABEL_FNS_V12)
        targets[target] = {"idx": idx, "y": y, "mats": dict(base, kg=lt.stack(cols[heldout[target]], pool))}
    info = {"pool_requires_masked_text": all(i in cols["text_avg_yearmasked"] for i in pool)}
    return pool, {"targets": targets, "text": text, "rows": lt.MOVIE_ROWS, "comparisons": lt.COMPARISONS,
                  "lift_rows": lt.MOVIE_ROWS}, info


def person_targets(args) -> Tuple[List[str], Dict[str, Dict], Dict]:
    res, cols, labels, maps = lt.person_inputs(args.person_table, args.person_audio, args.person_labels)
    pool = res["pool"]
    mats = {m: lt.stack(cols[m], pool) for m in ("image", "video", "audio", "kg_full")}
    mats["kg"] = lt.stack(cols[lt.PERSON_KG], pool)
    text = {"unmasked": lt.stack(cols["text_bio"], pool), "masked": lt.stack(cols["bio_yearmasked"], pool)}
    targets = {}
    for target in lt.PERSON_TARGETS:
        idx, y = lt.person_target_labels(pool, labels, maps[target])
        targets[target] = {"idx": idx, "y": y, "mats": mats,
                           "raw": [labels[pool[i]]["birth_decade" if target == "birth_decade" else "citizenship"]
                                   for i in idx]}
    info = {"pool_requires_masked_text": all(i in cols["bio_yearmasked"] for i in pool),
            "class_info": res["class_info"], "duplicates": res["duplicates"]}
    return pool, {"targets": targets, "text": text, "rows": (*lt.PERSON_ROWS, lt.KG_FULL_ROW),
                  "comparisons": lt.PERSON_COMPARISONS, "lift_rows": lt.PERSON_ROWS}, info


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(args) -> int:
    cfg = MODES[args.mode]
    t_start = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    text_slot = cfg["text"]
    fusion_norm = args.fusion_norm
    tag = "v2" if fusion_norm == "none" else "v3"
    pairs = KEY_PAIRS if fusion_norm == "none" else (*KEY_PAIRS, *W11_PAIRS)
    sim_rows = []
    if args.mode == "movies":
        pool, spec, info = movie_targets(args)
    else:
        pool, spec, info = person_targets(args)
    log.info("%s: pool %d", args.mode, len(pool))

    lift = {v: [] for v in VARIANTS}
    lift_deltas = {v: [] for v in VARIANTS}
    sub_rows, key_rows, probe_rows, probe_delta_rows, dist_rows, pred_rows = [], [], [], [], [], []
    cv_weights, checks, probe_meta = {}, {"pool": {}, "must_equal": {}, "subset_consistency": {}}, {}
    committed_lift = (cfg["committed"] / f"lift_{cfg['name']}.csv").read_text()
    committed_deltas = (cfg["committed"] / f"lift_{cfg['name']}_deltas.csv").read_text()
    unmasked_lines, unmasked_delta_lines = [], []
    nan = []

    for target, t in spec["targets"].items():
        idx, y = t["idx"], t["y"]
        n = len(y)
        checks["pool"][target] = {"n": n, "expected": cfg["n_expected"][target], "ok": n == cfg["n_expected"][target]}
        classes, counts = np.unique(y, return_counts=True)
        dist_rows += [(target, c, int(m), lt.r4(100 * m / n)) for c, m in zip(classes, counts)]
        evs = {}
        for variant in VARIANTS:
            t0 = time.time()
            mats = dict(t["mats"], **{text_slot: spec["text"][variant]})
            r = ncc_variant(mats, idx, y, spec["rows"], text_slot, args.seed, args.bootstrap, fusion_norm)
            if fusion_norm != "none":
                for slot in (text_slot, *(s for s in FIVE_ORDER if s != "text")):
                    if variant == "unmasked" and slot != text_slot:
                        continue
                    st = similarity_stats(mats[slot][idx])
                    sim_rows.append((target, variant, "text" if slot == text_slot else slot, n,
                                     round(st["mean"], 6), round(st["std"], 6)))
            evs[variant] = r
            ev, m = r["eval"], r["eval"]["rows"]
            log.info("%s %s %s: NCC %d rows (%.0f s)", args.mode, target, variant, len(m), time.time() - t0)
            nan += [(target, variant, row, k) for row, v in m.items() for k in ("acc", "mf1") if not np.isfinite(v[k])]
            uni, maj = m["uniform"], m["majority"]
            for row in spec["lift_rows"]:
                line = lt.lift_line(target, row.row_id, n, ev["k"], m[row.row_id])
                lift[variant].append((*line, *chance(m[row.row_id], uni, maj)))
                if variant == "unmasked":
                    unmasked_lines.append(line)
            for d in lt.deltas(m, spec["comparisons"]):
                line = (target, d["comparison"], d["metric"], lt.r4(d["delta"]), lt.r4(d["lo"]), lt.r4(d["hi"]),
                        lt.r4(d["share_le_0"]))
                lift_deltas[variant].append(line)
                if variant == "unmasked":
                    unmasked_delta_lines.append(line)
            for name, slots in SUBSETS:
                rid = f"subset:{name}"
                sub_rows.append((target, variant, name, len(slots),
                                 "+".join(text_slot if s == "text" else s for s in slots),
                                 *lt.lift_line(target, rid, n, ev["k"], m[rid])[2:], *chance(m[rid], uni, maj)))
            for d in key_deltas(m, pairs):
                key_rows.append((target, variant, d["comparison"], d["label"], d["metric"], lt.r4(d["delta"]),
                                 lt.r4(d["lo"]), lt.r4(d["hi"]), lt.r4(d["share_le_0"])))
            cv_weights.setdefault(target, {})[variant] = r["cv"]
            same_single = {s: bool(np.array_equal(r["preds"][s], r["preds"][f"subset:{SINGLE_LETTER[s]}"]))
                           for s in lt.SINGLE_ROWS}
            same_paper = {p: bool(np.array_equal(r["preds"][p], r["preds"][f"subset:{s}"]))
                          for p, s in PAPER_SUBSETS.items()}
            checks["subset_consistency"].setdefault(target, {})[variant] = {
                "single_rows_equal_one_modality_subsets": same_single,
                "paper_rows_equal_subsets": same_paper,
                "ok": all(same_single.values()) and all(same_paper.values())}
        row_ids = [rid for rid in evs["masked"]["preds"]]
        ids = [pool[i] for i in idx]
        for variant in VARIANTS:
            p = evs[variant]["preds"]
            pred_rows += [(target, variant, ids[j], y[j], *(p[rid][j] for rid in row_ids)) for j in range(n)]

        # Linear probe
        code = {c: j for j, c in enumerate(classes)}
        yt = np.array([code[c] for c in y])
        k = len(classes)
        feats = {f"single:{s}": {"X": t["mats"][s][idx]} for s in ("kg", "image", "video", "audio")}
        for variant in VARIANTS:
            feats[f"single:text:{variant}"] = {"X": spec["text"][variant][idx]}
            blocks = [t["mats"][s][idx] if s != "text" else spec["text"][variant][idx] for s in FIVE_ORDER]
            edges = np.cumsum([0] + [b.shape[1] for b in blocks])
            feats[f"early:{variant}"] = {"X": np.hstack(blocks).astype(np.float32),
                                         "slices": tuple((int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]))}
        if args.no_probe:
            continue
        t0 = time.time()
        pr = run_probe(feats, yt, k, args.seed, args.n_jobs)
        log.info("%s %s: probe (%.0f s)", args.mode, target, time.time() - t0)
        folds = pr["folds"]
        cover = all(sorted(np.concatenate([te for _, te in folds[r]]).tolist()) == list(range(n))
                    for r in range(PROBE_REPEATS))
        uni, maj = evs["masked"]["eval"]["rows"]["uniform"], evs["masked"]["eval"]["rows"]["majority"]
        meta = {}
        for variant in VARIANTS:
            single = {"text": f"single:text:{variant}", **{s: f"single:{s}" for s in ("kg", "image", "video", "audio")}}
            summaries = {}
            settings = []
            for s in ("kg", "text", "image", "video", "audio"):
                settings.append((s, "single", single[s], pr["settings"][single[s]]["proba"], [single[s]]))
            for name, slots in SUBSETS:
                members = [single[x] for x in slots]
                proba = np.mean([pr["settings"][x]["proba"] for x in members], axis=0)
                settings.append((f"subset:{name}", "late", name, proba, members))
            settings.append(("early_all", "early", f"early:{variant}", pr["settings"][f"early:{variant}"]["proba"],
                             [f"early:{variant}"]))
            for rid, kind, label, proba, members in settings:
                summ = probe_summary(probe_scores(proba, yt, k, folds))
                summaries[rid] = summ
                cs = Counter()
                conv = 0
                for x in members:
                    cs.update(pr["settings"][x]["C"])
                    conv += pr["settings"][x]["convergence_warnings"]
                paper = next((p for p, s in PAPER_SUBSETS.items() if rid == f"subset:{s}"), "")
                probe_rows.append((
                    target, variant, rid, kind, paper, n, k,
                    lt.r4(summ["acc"]), lt.r4(summ["acc_lo"]), lt.r4(summ["acc_hi"]), lt.r4(summ["acc_fold_sd"]),
                    lt.r4(summ["mf1"]), lt.r4(summ["mf1_lo"]), lt.r4(summ["mf1_hi"]), lt.r4(summ["mf1_fold_sd"]),
                    yn(summ["acc_lo"] > uni["acc"]), yn(summ["mf1_lo"] > uni["mf1"]),
                    yn(summ["acc_lo"] > maj["acc"]), yn(summ["mf1_lo"] > maj["mf1"]),
                    ";".join(f"{c:g}:{cs[c]}" for c in C_GRID if cs[c]), conv))
            pairs = [(f"subset:{a}", f"subset:{b}", a, b, label) for a, b, label in KEY_PAIRS]
            pairs.append(("early_all", "subset:T+I+V+A+K", "early_all", "T+I+V+A+K", "early fusion vs uniform late fusion"))
            for ra, rb, a, b, label in pairs:
                for metric in ("acc", "mf1"):
                    d = summaries[ra][f"{metric}_repeats"] - summaries[rb][f"{metric}_repeats"]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    probe_delta_rows.append((target, variant, f"{a} - {b}", label, metric,
                                             lt.r4(summaries[ra][metric] - summaries[rb][metric]), lt.r4(lo),
                                             lt.r4(hi), lt.r4(np.mean(d <= 0))))
        meta["folds_cover_every_entity_once_per_repeat"] = cover
        meta["fits"] = {name: {"C": {f"{c:g}": s["C"][c] for c in C_GRID}, "convergence_warnings": s["convergence_warnings"]}
                        for name, s in pr["settings"].items()}
        probe_meta[target] = meta

    # Must-equal checks (released text vs the committed W3 / W4 files; raw fusion only)
    mine_lift = csv_text(lt.LIFT_HEADER, unmasked_lines)
    mine_deltas = csv_text(("target", "comparison", "metric", "delta", "lo", "hi", "share_le_0"), unmasked_delta_lines)
    checks["must_equal"] = {} if fusion_norm != "none" else {
        f"lift_{cfg['name']}.csv": {"ok": mine_lift == committed_lift,
                                    "differing_lines": [a for a, b in itertools.zip_longest(
                                        mine_lift.splitlines(), committed_lift.splitlines()) if a != b][:20]},
        f"lift_{cfg['name']}_deltas.csv": {"ok": mine_deltas == committed_deltas,
                                           "differing_lines": [a for a, b in itertools.zip_longest(
                                               mine_deltas.splitlines(), committed_deltas.splitlines()) if a != b][:20]},
    }
    committed_pool = sorted({r["entity_id"] for r in csv.DictReader(open(cfg["committed"] / "pool.csv"))
                             if r["target"] == "pool"})
    checks["pool"]["pool_equals_committed"] = committed_pool == list(pool)
    checks["pool"]["n_pool"] = len(pool)
    checks["pool"]["masked_text_on_every_pool_entity"] = info["pool_requires_masked_text"]
    checks["no_nan"] = {"ok": not nan, "nan": nan}
    if not args.no_probe:
        checks["probe"] = {"folds_cover_every_entity_once_per_repeat":
                           all(m["folds_cover_every_entity_once_per_repeat"] for m in probe_meta.values())}

    # Outputs
    name = cfg["name"]
    head = (*lt.LIFT_HEADER, *CHANCE_HEADER)
    lt.write_csv(out / f"lift_{name}_{tag}.csv", head, lift["masked"])
    lt.write_csv(out / f"lift_{name}_{tag}_unmasked.csv", head, lift["unmasked"])
    dh = ("target", "comparison", "metric", "delta", "lo", "hi", "share_le_0")
    lt.write_csv(out / f"lift_{name}_{tag}_deltas.csv", dh, lift_deltas["masked"])
    lt.write_csv(out / f"lift_{name}_{tag}_unmasked_deltas.csv", dh, lift_deltas["unmasked"])
    if sim_rows:
        lt.write_csv(out / "similarity_stats.csv", ("target", "text_variant", "slot", "n", "mean_offdiag",
                                                     "std_offdiag"), sim_rows)
    lt.write_csv(out / "all_subsets.csv", ("target", "text_variant", "subset", "n_modalities", "slots", "n",
                                           "n_classes", "acc", "acc_lo", "acc_hi", "mf1", "mf1_lo", "mf1_hi",
                                           *CHANCE_HEADER), sub_rows)
    lt.write_csv(out / "key_deltas.csv", ("target", "text_variant", "comparison", "label", "metric", "delta", "lo",
                                          "hi", "share_le_0"), key_rows)
    if not args.no_probe:
        lt.write_csv(out / "probe_lr.csv", ("target", "text_variant", "setting", "kind", "paper_row", "n", "n_classes",
                                            "acc", "acc_lo", "acc_hi", "acc_fold_sd", "mf1", "mf1_lo", "mf1_hi",
                                            "mf1_fold_sd", *CHANCE_HEADER, "C_chosen", "convergence_warnings"),
                     probe_rows)
        lt.write_csv(out / "probe_lr_deltas.csv", ("target", "text_variant", "comparison", "label", "metric", "delta",
                                                   "lo", "hi", "share_le_0"), probe_delta_rows)
    lt.write_csv(out / "class_distribution.csv", ("target", "class", "count", "share_pct"), dist_rows)
    if args.mode == "persons":
        cdist = []
        for target, t in spec["targets"].items():
            for scope, values in (("pool_unmerged", t["raw"]), ("pool", t["y"])):
                cnt = Counter(values)
                cdist += [(scope, target, c, cnt[c], lt.r4(cnt[c] / len(t["y"]))) for c in sorted(cnt)]
        lt.write_csv(out / "class_distribution_pool.csv", ("scope", "target", "class", "n", "share"), cdist)
    row_ids = [r.row_id for r in spec["rows"] if r.kind != "uniform"] + [f"subset:{s}" for s, _ in SUBSETS]
    with gzip.open(out / "predictions_ncc.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("target", "text_variant", "entity_id", "y_true", *row_ids))
        w.writerows(pred_rows)
    (out / "cv_weights.json").write_text(json.dumps(cv_weights, indent=2) + "\n")
    if probe_meta:
        (out / "probe_fits.json").write_text(json.dumps(probe_meta, indent=2) + "\n")
    if fusion_norm != "none":
        checks["fusion_norm"] = fusion_norm
        checks["must_equal"]["none_vs_v2"] = args.none_check
        checks["must_equal"]["zscore_vs_v2"] = zscore_vs_v2(out, args.v2_dir, name, spec["rows"])
    if args.mode == "persons":
        checks["classes"] = info["class_info"]
        checks["no_duplicate_persons"] = {"ok": not any(info["duplicates"].values()), **info["duplicates"]}
        checks["no_sensitive_fields"] = lt.sensitive_field_scan(out, args.person_labels, args.wikidata_raw)
    ok = (all(v["ok"] for v in checks["must_equal"].values())
          and all(v["ok"] for k, v in checks["pool"].items() if isinstance(v, dict))
          and checks["pool"]["pool_equals_committed"] and checks["pool"]["masked_text_on_every_pool_entity"]
          and checks["no_nan"]["ok"]
          and all(v["ok"] for t in checks["subset_consistency"].values() for v in t.values())
          and checks.get("probe", {"folds_cover_every_entity_once_per_repeat": True})[
              "folds_cover_every_entity_once_per_repeat"]
          and checks.get("no_sensitive_fields", {"ok": True})["ok"])
    checks["ok"] = bool(ok)
    (out / "checks.json").write_text(json.dumps(checks, indent=2, default=str) + "\n")
    write_manifest(args, out, time.time() - t_start)
    print(json.dumps({"fusion_norm": fusion_norm, "must_equal": {k: v["ok"] for k, v in checks["must_equal"].items()},
                      "pool": checks["pool"]}, indent=1))
    print("CHECKS:", "PASS" if ok else "FAIL", f"({time.time() - t_start:.0f} s)")
    return 0 if ok else 1


def write_manifest(args, out: Path, runtime: float) -> None:
    import joblib
    import pyarrow
    import scipy
    import sklearn

    from scripts.v12.build_kg_v12 import git_commit, sha256
    from scripts.w7.manifest import rel

    cfg = MODES[args.mode]
    inputs = ([args.table, args.kg, args.language_labels] if args.mode == "movies"
              else [args.person_table, args.person_audio, args.person_labels, args.wikidata_raw])
    inputs += [cfg["committed"] / f"lift_{cfg['name']}.csv", cfg["committed"] / f"lift_{cfg['name']}_deltas.csv",
               cfg["committed"] / "pool.csv"]
    if args.fusion_norm != "none":
        inputs += [args.v2_dir / f for f in ncc_files(cfg["name"], args.mode)]
    code = [Path(__file__), REPO / "scripts/eval_v2/probe.py", REPO / "scripts/analysis/lift_table.py", REPO / "plots/embedding_projections.py"]
    m = {
        "task": (f"eval-v2 part B: lift tables v2 ({args.mode})" if args.fusion_norm == "none" else
                 f"W11 part A: lift tables v3, standardised late fusion ({args.mode})"),
        "fusion_norm": args.fusion_norm,
        "git_commit": git_commit(),
        "note": "git_commit is the parent commit; the code listed under code is committed together with these "
                "results (one commit per part)",
        "code": {rel(p): sha256(p) for p in code},
        "command": "python3 -m scripts.eval_v2.lift_v2 " + " ".join(sys.argv[1:]),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in inputs],
        "outputs": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.name != "run_manifest.json"),
        "seeds": {"global": args.seed, "bootstrap": args.seed, "uniform_mc": args.seed, "pca": args.seed,
                  "cv": args.seed, "probe_folds": list(range(PROBE_REPEATS))},
        "bootstrap_resamples": args.bootstrap, "uniform_mc_draws": lt.UNIFORM_MC_DRAWS, "cv": lt.CV,
        "pca_dim": lt.PCA_DIM,
        "probe": None if args.no_probe else {
            "model": "LogisticRegression(solver='lbfgs', max_iter=2000, penalty='l2') after StandardScaler",
            "C_grid": list(C_GRID), "inner": f"StratifiedKFold({PROBE_INNER}, shuffle=True, random_state=repeat), "
                                             "scoring f1_macro",
            "outer": f"{PROBE_REPEATS} x StratifiedKFold({PROBE_FOLDS}, shuffle=True, random_state=repeat)",
            "n_jobs": args.n_jobs},
        "machine": "laptop", "gpu": "none",
        "started": datetime.fromtimestamp(time.time() - runtime, timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(runtime, 1),
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                             "pyarrow": pyarrow.__version__, "joblib": joblib.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--table", type=Path, default=INPUTS_V2 / "seed_movie_embeddings.parquet")
    ap.add_argument("--kg", type=Path, default=REPO / lt.VERSIONS["v1.2"]["kg"])
    ap.add_argument("--language-labels", type=Path, default=REPO / "results/w3/labels/language_labels.csv")
    ap.add_argument("--person-table", type=Path, default=INPUTS_V2 / "person_embeddings.parquet")
    ap.add_argument("--person-audio", type=Path,
                    default=REPO / "results/w2_person_audio/analysis_inputs/person_audio.parquet")
    ap.add_argument("--person-labels", type=Path, default=REPO / "results/w4_person_lift/labels/person_labels.csv")
    ap.add_argument("--wikidata-raw", type=Path, default=REPO / "results/w4_person_lift/labels/wikidata_raw.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--no-probe", action="store_true", help="NCC only (development; W11: the probe is not re-run)")
    ap.add_argument("--fusion-norm", choices=ep.FUSION_NORMS, default="zscore",
                    help="late fusion of raw (none, eval-v2) or standardised (zscore, W11) similarity matrices")
    ap.add_argument("--v2-dir", type=Path, default=None,
                    help="zscore: the committed eval-v2 outputs for the must-equal checks (default results/w3_v2|w4_v2)")
    ap.add_argument("--skip-none-check", action="store_true",
                    help="zscore: do not repeat the run with none first (development only; the checks then fail)")
    args = ap.parse_args(argv)
    cfg = MODES[args.mode]
    args.v2_dir = args.v2_dir or cfg["out"]
    if args.out_dir is None:
        if args.fusion_norm == "none":
            ap.error("--fusion-norm none needs --out-dir (its default folder holds the committed v2 results)")
        args.out_dir = cfg["out_v3"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    if args.fusion_norm == "none":
        return run(args)
    args.none_check = {"ok": False, "skipped": True}
    if not args.skip_none_check:
        tmp = Path(tempfile.mkdtemp(prefix="w11_none_"))
        try:
            a = argparse.Namespace(**vars(args))
            a.fusion_norm, a.out_dir, a.no_probe = "none", tmp, True
            log.info("W11: run with --fusion-norm none in %s", tmp)
            rc = run(a)
            args.none_check = compare_files(tmp, args.v2_dir, ncc_files(cfg["name"], args.mode))
            args.none_check["run_checks_ok"] = rc == 0
            args.none_check["ok"] = bool(args.none_check["ok"] and rc == 0)
        finally:
            shutil.rmtree(tmp)
        if not args.none_check["ok"]:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "checks.json").write_text(json.dumps({"ok": False, "must_equal": {
                "none_vs_v2": args.none_check}}, indent=2) + "\n")
            print("STOP: with --fusion-norm none the NCC outputs differ from", args.v2_dir)
            return 2
        log.info("W11: --fusion-norm none reproduces %s", args.v2_dir)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
