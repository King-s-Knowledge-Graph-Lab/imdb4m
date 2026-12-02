#!/usr/bin/env python3
"""W3: the movie lift table (docs/handovers/HANDOVER_W3_movie_lift_table.md); W4: its person mode
(docs/handovers/HANDOVER_W4_person_lift_table.md).

For four targets (decade, rating, genre, language) and the fixed rows of Section 3.2, one out-of-sample
prediction per movie of the target's pool (leave-one-out nearest centroid, or nested CV for ``late_all_cv``),
then accuracy and macro-F1 with a paired bootstrap over movies (the same resamples for every row of a target).

    python -m scripts.analysis.lift_table --version v1.1 --out-dir results/w3   # reproduction check (7.1)
    python -m scripts.analysis.lift_table --version v1.2 --out-dir results/w3   # the table (7.2, Section 8)
    python -m scripts.analysis.lift_table --mode persons --out-dir results/w4_person_lift   # W4 person table

The v1.1 run writes ``reproduction_v11.csv`` (and its full outputs to ``<out-dir>/v11/``) and exits 1 if a
value differs from the published table. Inputs are the per-seed-movie tables of
``results/v12_merge/analysis_inputs/`` (one column per modality, aggregated per entity and L2-normalised);
``--heldout target=column`` names the held-out RotatE column used for each target.

The person mode uses the same rows and protocol on two targets from Wikidata (birth decade, country of
citizenship; ``results/w4_person_lift/labels/person_labels.csv``), with ``text_bio`` as the text slot and
``kg_heldout_person_labels`` as the KG slot; ``--dry-run`` marks the outputs as a dry run in the manifest.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import platform
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

log = logging.getLogger("lift_table")


def _projections():
    spec = importlib.util.spec_from_file_location("embedding_projections", REPO / "plots" / "embedding_projections.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ep = _projections()

TARGETS = ("decade", "rating", "genre", "language")
LABEL_FNS: Dict[str, Callable] = {
    "decade": ep.decade_labels,
    "rating": ep.rating_labels,
    "genre": ep.genre_labels,
    "language": ep.language_labels,
}
# v1.2 (revised 29 Oct): the language target is the Wikidata P364 original language (results/w3/labels/).
LANGUAGE_KEY_V12 = "original_language"
LABEL_FNS_V12: Dict[str, Callable] = dict(
    LABEL_FNS, language=lambda ids, labels: ep.language_labels_from_key(ids, labels, key=LANGUAGE_KEY_V12))
POOL_COLUMNS = ("image", "video", "audio", "text_avg", "kg_full")
VERSIONS = {
    "v1.2": {"kg": "data/kg/v1.2/imdb_kg_v1.2.ttl.gz", "table": "seed_movie_embeddings.parquet",
             "text_sources": ("abstract", "synopsis", "reviewBody", "caption")},
    "v1.1": {"kg": "KG/imdb_kg_cleaned.ttl", "table": "seed_movie_embeddings_v11.parquet",
             "text_sources": ("abstract", "description", "reviewBody", "caption")},
}
LABEL_KEYS = ("genres", "year", "decade", "contentRating", "languages")
PCA_DIM = 256
CV = {"outer_folds": 5, "inner_folds": 3, "weight_step": 0.25}
UNIFORM_MC_DRAWS = 10_000


@dataclass(frozen=True)
class Row:
    row_id: str
    kind: str  # uniform | majority | single | late | early | late_cv
    slots: Tuple[str, ...] = ()


# The five-slot rows use the v1.1 slot order (MODALITIES of embedding_projections.py): it fixes the float
# summation order of the uniform late fusion and the PCA concatenation, and the grid order of the nested CV.
def lift_rows(text: str) -> Tuple[Row, ...]:
    """The rows of Section 3.2 with ``text`` as the text slot (``text_avg`` for movies, ``text_bio`` for persons)."""
    five = ("image", "video", "audio", "kg", text)
    return (
        Row("uniform", "uniform"),
        Row("majority", "majority"),
        Row("kg", "single", ("kg",)),
        Row("text", "single", (text,)),
        Row("image", "single", ("image",)),
        Row("video", "single", ("video",)),
        Row("audio", "single", ("audio",)),
        Row("t_i", "late", (text, "image")),
        Row("t_i_v", "late", (text, "image", "video")),
        Row("t_i_v_a", "late", (text, "image", "video", "audio")),
        Row("early_all", "early", five),
        Row("late_all", "late", five),
        Row("late_all_cv", "late_cv", five),
    )


FIVE = ("image", "video", "audio", "kg", "text_avg")
MOVIE_ROWS: Tuple[Row, ...] = lift_rows("text_avg")
SINGLE_ROWS = ("kg", "text", "image", "video", "audio")
COMPARISONS = (
    ("t_i", "text"),
    ("t_i_v", "t_i"),
    ("t_i_v_a", "t_i_v"),
    ("late_all", "t_i_v_a"),
    ("late_all", "best_single"),
    ("late_all_cv", "late_all"),
)

# Section 7.1: tables/tab_fusion_metrics.tex (Table 7 of the ISWC version), accuracy in %, and N.
EXPECTED_V11 = {
    "image": (77.6, 61.2, 37.5, 12.8),
    "video": (44.6, 56.9, 30.1, 9.7),
    "audio": (34.9, 29.5, 13.8, 6.0),
    "kg": (38.4, 48.0, 25.8, 36.9),
    "text": (40.3, 64.3, 50.1, 10.5),
    "early_all": (54.3, 56.0, 50.7, 19.9),
    "late_all": (60.5, 63.4, 42.7, 11.4),
    "late_all_cv_textsplit": (80.0, 61.6, 57.4, 42.3),
}
EXPECTED_N_V11 = {"pool": (352, 325, 349, 352), "late_all_cv_textsplit": (350, 323, 347, 350)}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_table(path: Path) -> Tuple[np.ndarray, Dict[str, Dict[str, np.ndarray]]]:
    """Return ``(entity_ids, {column: {entity_id: vector}})`` for the non-null cells of every vector column."""
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    ids = np.asarray(t.column("entity_id").to_pylist(), dtype=object)
    cols: Dict[str, Dict[str, np.ndarray]] = {}
    for name in t.column_names:
        if name == "entity_id":
            continue
        cols[name] = {i: np.asarray(v, dtype=np.float32) for i, v in zip(ids, t.column(name).to_pylist()) if v is not None}
    return ids, cols


def stack(col: Dict[str, np.ndarray], ids: Sequence[str]) -> np.ndarray:
    return np.vstack([col[i] for i in ids]).astype(np.float32)


def text_avg_check(cols: Dict[str, Dict[str, np.ndarray]], text_sources: Sequence[str]) -> Dict:
    worst = 0.0
    for eid, avg in cols["text_avg"].items():
        vecs = [cols[f"text_{s}"][eid] for s in text_sources if eid in cols[f"text_{s}"]]
        mean = np.mean(vecs, axis=0)
        worst = max(worst, float(np.abs(mean / np.linalg.norm(mean) - avg).max()))
    return {"movies_checked": len(cols["text_avg"]), "max_abs_difference": worst, "ok": worst < 1e-5}


# ---------------------------------------------------------------------------
# Predictions (generic: modalities, targets and rows are parameters; W4 reuses this)
# ---------------------------------------------------------------------------

def majority_class(y: np.ndarray):
    classes, counts = np.unique(y, return_counts=True)
    return classes[int(np.argmax(counts))]


def predict_rows(pool_mats: Dict[str, np.ndarray], idx: np.ndarray, y: np.ndarray, rows: Sequence[Row],
                 seed: int = 0, pca_dim: int = PCA_DIM, cv: Optional[Dict] = None,
                 fusion_norm: str = "none") -> Tuple[Dict[str, np.ndarray], Dict]:
    """One prediction per movie of ``idx`` for every non-uniform row.

    ``pool_mats``: slot -> matrix over the whole pool (rows in pool order, L2-normalised); ``idx``: pool positions
    of the target's movies; ``y``: their labels. Early fusion is fitted on the whole pool, then restricted to
    ``idx`` (as in v1.1). ``fusion_norm`` (``none`` | ``zscore``): the late and nested-CV rows standardise each
    modality's similarity matrix over ``idx`` before the weighted average (``ep.fusion_similarities``).
    Returns ``(predictions, nested_cv_details)``.
    """
    cv = dict(CV if cv is None else cv)
    preds: Dict[str, np.ndarray] = {}
    details: Dict[str, Dict] = {}
    for row in rows:
        if row.kind == "uniform":
            continue
        if row.kind == "majority":
            preds[row.row_id] = np.array([majority_class(y)] * len(y), dtype=object)
        elif row.kind == "single":
            X = pool_mats[row.slots[0]][idx]
            preds[row.row_id] = ep.ncc_sim_loo_predict((X @ X.T).astype(np.float32), y)
        elif row.kind == "late":
            sims = ep.fusion_similarities(
                [(pool_mats[s][idx] @ pool_mats[s][idx].T).astype(np.float32) for s in row.slots], fusion_norm)
            preds[row.row_id] = ep.ncc_sim_loo_predict(ep._weighted_similarity(sims, [1.0] * len(sims)), y)
        elif row.kind == "early":
            X = ep.concatenate_fusion({s: pool_mats[s] for s in row.slots}, pca_dim=pca_dim, seed=seed,
                                      modalities=row.slots)[idx]
            preds[row.row_id] = ep.ncc_sim_loo_predict((X @ X.T).astype(np.float32), y)
        elif row.kind == "late_cv":
            r = ep.supervised_late_fusion_cv_predict([pool_mats[s][idx] for s in row.slots], y, seed=seed,
                                                     fusion_norm=fusion_norm, **cv)
            preds[row.row_id] = r["pred"]
            details[row.row_id] = {
                "slots": list(row.slots), "outer_folds": r["outer_folds"], "inner_folds": cv["inner_folds"],
                "weight_step": cv["weight_step"], "fold_weights": r["fold_weights"], "fold_acc": r["fold_acc"],
                "fold_acc_mean": float(np.mean(r["fold_acc"])), "fold_acc_std": float(np.std(r["fold_acc"])),
            }
        else:
            raise ValueError(f"unknown row kind {row.kind}")
    return preds, details


# ---------------------------------------------------------------------------
# Metrics and bootstrap
# ---------------------------------------------------------------------------

def macro_f1_codes(yt: np.ndarray, yp: np.ndarray, k: int) -> np.ndarray:
    """Macro-F1 over ``k`` classes for integer-coded labels; leading axes are batches (one value per batch).

    Equals ``sklearn.metrics.f1_score(average="macro", labels=range(k), zero_division=0)``.
    """
    yt = np.atleast_2d(yt)
    yp = np.atleast_2d(yp)
    b = yt.shape[0]
    flat = (np.arange(b)[:, None] * k * k + yt * k + yp).ravel()
    cm = np.bincount(flat, minlength=b * k * k).reshape(b, k, k)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    fp = cm.sum(axis=1) - tp
    fn = cm.sum(axis=2) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return f1.mean(axis=1)


def metric_summary(yt: np.ndarray, yp: np.ndarray, k: int, boot: np.ndarray) -> Dict:
    from sklearn.metrics import f1_score

    acc = 100 * float(np.mean(yt == yp))
    mf1 = 100 * float(f1_score(yt, yp, average="macro", labels=list(range(k)), zero_division=0))
    fast = 100 * float(macro_f1_codes(yt, yp, k)[0])
    assert abs(fast - mf1) < 1e-9, (fast, mf1)
    acc_b = 100 * (yt[boot] == yp[boot]).mean(axis=1)
    mf1_b = 100 * macro_f1_codes(yt[boot], yp[boot], k)
    return {"acc": acc, "mf1": mf1, "acc_boot": acc_b, "mf1_boot": mf1_b}


def ci(values: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_target(y: np.ndarray, preds: Dict[str, np.ndarray], rows: Sequence[Row], seed: int, n_boot: int) -> Dict:
    classes = list(np.unique(y))
    k = len(classes)
    code = {c: j for j, c in enumerate(classes)}
    yt = np.array([code[c] for c in y])
    boot = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    out: Dict[str, Dict] = {}
    for row in rows:
        if row.kind == "uniform":
            draws = np.random.default_rng(seed).integers(0, k, size=(UNIFORM_MC_DRAWS, len(y)))
            mf1 = 100 * float(macro_f1_codes(np.broadcast_to(yt, draws.shape), draws, k).mean())
            out[row.row_id] = {"acc": 100.0 / k, "mf1": mf1, "acc_boot": None, "mf1_boot": None}
            continue
        yp = np.array([code[c] for c in preds[row.row_id]])
        out[row.row_id] = metric_summary(yt, yp, k, boot)
    return {"classes": classes, "k": k, "rows": out}


def deltas(metrics: Dict[str, Dict], comparisons: Sequence[Tuple[str, str]] = COMPARISONS) -> List[Dict]:
    best = max(SINGLE_ROWS, key=lambda r: (metrics[r]["acc"], -SINGLE_ROWS.index(r)))
    out = []
    for a, b in comparisons:
        b_row = best if b == "best_single" else b
        name = f"{a} - {b}" + (f" ({best})" if b == "best_single" else "")
        for metric in ("acc", "mf1"):
            d = metrics[a][f"{metric}_boot"] - metrics[b_row][f"{metric}_boot"]
            lo, hi = ci(d)
            out.append({"comparison": name, "metric": metric, "delta": metrics[a][metric] - metrics[b_row][metric],
                        "lo": lo, "hi": hi, "share_le_0": float(np.mean(d <= 0))})
    return out


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def target_labels(ids: Sequence[str], labels: Dict[str, Dict], target: str,
                  label_fns: Optional[Dict[str, Callable]] = None) -> Tuple[np.ndarray, np.ndarray]:
    keep, y = (label_fns or LABEL_FNS)[target](list(ids), labels)
    return np.where(keep)[0], np.asarray(y, dtype=object)


def run(version: str, table_path: Path, labels: Dict[str, Dict], heldout: Dict[str, str], seed: int, n_boot: int,
        label_fns: Optional[Dict[str, Callable]] = None) -> Dict:
    text_sources = VERSIONS[version]["text_sources"]
    table_ids, cols = load_table(table_path)
    pool = sorted(i for i in table_ids if all(i in cols[c] for c in POOL_COLUMNS)
                  and all(i in cols[heldout[t]] for t in TARGETS))
    textsplit_pool = [i for i in pool if all(i in cols[f"text_{s}"] for s in text_sources)]
    log.info("%s: %d seed movies, pool %d, all four text sources %d", version, len(table_ids), len(pool), len(textsplit_pool))
    base = {m: stack(cols[m], pool) for m in ("image", "video", "audio", "text_avg")}
    split_slots = ("image", "video", "audio", "kg", *(f"text_{s}" for s in text_sources))
    textsplit_row = Row("late_all_cv_textsplit", "late_cv", split_slots)

    result = {"version": version, "pool": pool, "textsplit_pool": textsplit_pool,
              "text_avg_check": text_avg_check(cols, text_sources), "targets": {}}
    for target in TARGETS:
        pool_mats = dict(base, kg=stack(cols[heldout[target]], pool))
        idx, y = target_labels(pool, labels, target, label_fns)
        t0 = time.time()
        preds, details = predict_rows(pool_mats, idx, y, MOVIE_ROWS, seed=seed)
        ev = evaluate_target(y, preds, MOVIE_ROWS, seed, n_boot)

        split_mats = {"image": stack(cols["image"], textsplit_pool), "video": stack(cols["video"], textsplit_pool),
                      "audio": stack(cols["audio"], textsplit_pool), "kg": stack(cols[heldout[target]], textsplit_pool),
                      **{f"text_{s}": stack(cols[f"text_{s}"], textsplit_pool) for s in text_sources}}
        sidx, sy = target_labels(textsplit_pool, labels, target, label_fns)
        spreds, sdetails = predict_rows(split_mats, sidx, sy, (textsplit_row,), seed=seed)
        sev = evaluate_target(sy, spreds, (textsplit_row,), seed, n_boot)
        details.update(sdetails)
        log.info("%s %s: N=%d, textsplit N=%d (%.0f s)", version, target, len(y), len(sy), time.time() - t0)
        result["targets"][target] = {
            "ids": [pool[i] for i in idx], "y": y, "preds": preds, "eval": ev, "deltas": deltas(ev["rows"]),
            "cv": details, "textsplit": {"ids": [textsplit_pool[i] for i in sidx], "y": sy, "preds": spreds, "eval": sev},
        }
    return result


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def r4(x: Optional[float]):
    return "" if x is None else round(float(x), 4)


LIFT_HEADER = ("target", "row_id", "n", "n_classes", "acc", "acc_lo", "acc_hi", "mf1", "mf1_lo", "mf1_hi")


def lift_line(target: str, row_id: str, n: int, k: int, m: Dict) -> Tuple:
    acc_lo, acc_hi = ci(m["acc_boot"]) if m["acc_boot"] is not None else (None, None)
    mf1_lo, mf1_hi = ci(m["mf1_boot"]) if m["mf1_boot"] is not None else (None, None)
    return (target, row_id, n, k, r4(m["acc"]), r4(acc_lo), r4(acc_hi), r4(m["mf1"]), r4(mf1_lo), r4(mf1_hi))


def write_outputs(res: Dict, out_dir: Path, name: str = "movies", rows: Sequence[Row] = MOVIE_ROWS,
                  class_distribution: bool = True) -> None:
    lift, delta_rows, pool_rows, dist_rows, split_rows = [], [], [], [], []
    cv_weights: Dict[str, Dict] = {}
    pool_rows += [("pool", i) for i in res["pool"]]
    for target, t in res["targets"].items():
        ev = t["eval"]
        n = len(t["y"])
        for row in rows:
            lift.append(lift_line(target, row.row_id, n, ev["k"], ev["rows"][row.row_id]))
        for row_id, pred in t["preds"].items():
            write_csv(out_dir / "predictions" / f"{target}__{row_id}.csv", ("entity_id", "y_true", "y_pred"),
                      list(zip(t["ids"], t["y"], pred)))
        for d in t["deltas"]:
            delta_rows.append((target, d["comparison"], d["metric"], r4(d["delta"]), r4(d["lo"]), r4(d["hi"]),
                               r4(d["share_le_0"])))
        pool_rows += [(target, i) for i in t["ids"]]
        classes, counts = np.unique(t["y"], return_counts=True)
        dist_rows += [(target, c, int(k), r4(100 * k / n)) for c, k in zip(classes, counts)]
        cv_weights[target] = t["cv"]
        if "textsplit" not in t:
            continue
        s = t["textsplit"]
        sm = s["eval"]["rows"]["late_all_cv_textsplit"]
        sd = t["cv"]["late_all_cv_textsplit"]
        split_rows.append((target, len(s["y"]), s["eval"]["k"], r4(sm["acc"]), *map(r4, ci(sm["acc_boot"])),
                           r4(100 * sd["fold_acc_mean"]), r4(100 * sd["fold_acc_std"]), r4(sm["mf1"]),
                           *map(r4, ci(sm["mf1_boot"]))))
        write_csv(out_dir / "predictions_textsplit" / f"{target}__late_all_cv_textsplit.csv",
                  ("entity_id", "y_true", "y_pred"), list(zip(s["ids"], s["y"], s["preds"]["late_all_cv_textsplit"])))
    write_csv(out_dir / f"lift_{name}.csv", LIFT_HEADER, lift)
    write_csv(out_dir / f"lift_{name}_deltas.csv",
              ("target", "comparison", "metric", "delta", "lo", "hi", "share_le_0"), delta_rows)
    write_csv(out_dir / "pool.csv", ("target", "entity_id"), pool_rows)
    if class_distribution:
        write_csv(out_dir / "class_distribution.csv", ("target", "class", "count", "share_pct"), dist_rows)
    if split_rows:
        write_csv(out_dir / "late_all_cv_textsplit.csv",
                  ("target", "n", "n_classes", "acc_pooled", "acc_lo", "acc_hi", "acc_fold_mean", "acc_fold_std",
                   "mf1", "mf1_lo", "mf1_hi"), split_rows)
    (out_dir / "cv_weights.json").write_text(json.dumps(cv_weights, indent=2) + "\n")


def reproduction(res: Dict) -> Tuple[List[Tuple], bool]:
    rows, ok = [], True
    for setting, expected in EXPECTED_V11.items():
        for j, target in enumerate(TARGETS):
            t = res["targets"][target]
            if setting == "late_all_cv_textsplit":
                value = 100 * t["cv"]["late_all_cv_textsplit"]["fold_acc_mean"]
                n, n_exp = len(t["textsplit"]["y"]), EXPECTED_N_V11["late_all_cv_textsplit"][j]
            else:
                value = t["eval"]["rows"][setting]["acc"]
                n, n_exp = len(t["y"]), EXPECTED_N_V11["pool"][j]
            match = round(value, 1) == expected[j] and n == n_exp
            ok &= match
            rows.append((setting, target, n, n_exp, round(value, 4), expected[j], "yes" if match else "NO"))
    return rows, ok


def label_differences(a: Dict[str, Dict], b: Dict[str, Dict], ids: Sequence[str]) -> List[Tuple]:
    rows = []
    for tt in ids:
        for key in LABEL_KEYS:
            va, vb = a.get(tt, {}).get(key), b.get(tt, {}).get(key)
            if va != vb:
                rows.append((tt, key, json.dumps(va), json.dumps(vb)))
    return rows


def load_language_labels(path: Path) -> Dict[str, str]:
    """``tt_id -> chosen P364 label`` from ``language_labels.csv`` (movies without P364 are left out)."""
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["entity_id"]: r["chosen_label"] for r in csv.DictReader(fh) if r["chosen_label"]}


def language_rule_changes(pool: Sequence[str], labels: Dict[str, Dict]) -> List[Tuple]:
    """Per pool movie: the language label of the old rule (first ``schema:inLanguage``) and of P364, after the
    top-5 / "Other" mapping on the pool."""
    keep_o, y_o = ep.language_labels(list(pool), labels)
    keep_n, y_n = LABEL_FNS_V12["language"](list(pool), labels)
    old = dict(zip(np.asarray(pool)[keep_o], y_o))
    new = dict(zip(np.asarray(pool)[keep_n], y_n))
    rows = []
    for tt in pool:
        langs = labels.get(tt, {}).get("languages", [])
        o, n = old.get(tt, ""), new.get(tt, "")
        rows.append((tt, langs[0] if langs else "", o, labels.get(tt, {}).get(LANGUAGE_KEY_V12, ""), n,
                     "yes" if o != n else "no"))
    return rows


def pool_changes(v11_table: Path, v12_table: Path, heldout: Dict[str, str]) -> List[Tuple]:
    need = (*POOL_COLUMNS, *(heldout[t] for t in TARGETS))
    _, c11 = load_table(v11_table)
    ids12, c12 = load_table(v12_table)
    out = []
    for eid in sorted(ids12):
        miss11 = [c for c in need if eid not in c11[c]]
        miss12 = [c for c in need if eid not in c12[c]]
        if bool(miss11) != bool(miss12):
            change = "entered" if miss11 else "left"
            out.append((eid, change, "missing in v1.1: " + ",".join(miss11) if miss11 else "missing in v1.2: " + ",".join(miss12)))
    return out


def loo_exclusion_test(res: Dict, cols_path: Path, heldout: Dict[str, str]) -> Dict:
    """Section 7.2 sanity test on the image matrix of the decade target."""
    _, cols = load_table(cols_path)
    t = res["targets"]["decade"]
    return loo_exclusion(stack(cols["image"], t["ids"]), np.asarray(t["y"], dtype=object))


def loo_exclusion(X: np.ndarray, y: np.ndarray) -> Dict:
    S = (X @ X.T).astype(np.float32)
    pred = ep.ncc_sim_loo_predict(S, y)
    correct = [i for i in range(len(y)) if pred[i] == y[i]][:5]
    wrong = [i for i in range(len(y)) if pred[i] != y[i]][:5]
    dup = []
    for i in correct:
        X2 = np.vstack([X, X[i:i + 1]])
        p2 = ep.ncc_sim_loo_predict((X2 @ X2.T).astype(np.float32), np.append(y, y[i]))
        dup.append(bool(p2[i] == pred[i]))
    self_weight = []
    for i in correct + wrong:
        S2 = S.copy()
        S2[i, i] = 1e6
        self_weight.append(bool(ep.ncc_sim_loo_predict(S2, y)[i] == pred[i]))
    return {
        "duplicate_row_original_unchanged": all(dup), "duplicate_row_movies_tested": len(dup),
        "self_similarity_ignored": all(self_weight), "self_similarity_movies_tested": len(self_weight),
        "note": "duplicate test on correctly predicted movies (the duplicate can only raise the own-class score); "
                "self-similarity test on correct and wrong ones (S[i,i] set to 1e6 must not change prediction i)",
    }


def checks(res: Dict, out_dir: Path) -> Dict:
    c: Dict = {"text_avg": res["text_avg_check"]} if "text_avg_check" in res else {}
    nan = [(tg, r, m) for tg, t in res["targets"].items() for r, v in t["eval"]["rows"].items()
           for m in ("acc", "mf1") if not np.isfinite(v[m])]
    c["no_nan"] = {"ok": not nan, "nan": nan}
    maj = {}
    for tg, t in res["targets"].items():
        _, counts = np.unique(t["y"], return_counts=True)
        p, k = counts.max() / counts.sum(), len(counts)
        maj[tg] = {"mf1": t["eval"]["rows"]["majority"]["mf1"], "formula": 100 * (2 * p / (1 + p)) / k}
        maj[tg]["ok"] = bool(abs(maj[tg]["mf1"] - maj[tg]["formula"]) < 1e-9)
    c["majority_mf1_formula"] = maj
    files = {}
    for tg, t in res["targets"].items():
        orders = set()
        for row in t["preds"]:
            with open(out_dir / "predictions" / f"{tg}__{row}.csv") as fh:
                lines = list(csv.reader(fh))[1:]
            orders.add(tuple(r[0] for r in lines))
            if len(lines) != len(t["y"]):
                orders.add(("bad length",))
        files[tg] = {"n": len(t["y"]), "files": len(t["preds"]), "ok": len(orders) == 1}
    c["prediction_files"] = files
    return c


def manifest(args, inputs: Sequence[Path], runtime: float, task: str = "w3-lift-table",
             extra: Optional[Dict] = None) -> Dict:
    import pyarrow
    import rdflib
    import scipy
    import sklearn

    from scripts.v12.build_kg_v12 import git_commit, sha256

    return {
        "task": task,
        **(extra or {}),
        "git_commit": git_commit(),
        "command": " ".join(["python -m scripts.analysis.lift_table", *sys.argv[1:]]),
        "inputs": [{"path": str(p.resolve().relative_to(REPO)) if p.resolve().is_relative_to(REPO) else str(p),
                    "sha256": sha256(p)} for p in inputs],
        "seeds": {"global": args.seed, "bootstrap": args.seed, "uniform_mc": args.seed, "pca": args.seed,
                  "cv": args.seed},
        "bootstrap_resamples": args.bootstrap,
        "uniform_mc_draws": UNIFORM_MC_DRAWS,
        "machine": "laptop",
        "gpu": "none",
        "started": datetime.fromtimestamp(time.time() - runtime, timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(runtime, 1),
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                             "rdflib": rdflib.__version__, "pyarrow": pyarrow.__version__},
    }


# ---------------------------------------------------------------------------
# Person mode (W4: docs/handovers/HANDOVER_W4_person_lift_table.md, Sections 5-8)
# ---------------------------------------------------------------------------

PERSON_TARGETS = ("birth_decade", "citizenship")
PERSON_KG = "kg_heldout_person_labels"
PERSON_POOL_COLUMNS = (PERSON_KG, "text_bio", "image", "video", "audio")
PERSON_ROWS: Tuple[Row, ...] = lift_rows("text_bio")
KG_FULL_ROW = Row("kg_full", "single", ("kg_full",))
PERSON_COMPARISONS = (
    ("t_i", "text"),
    ("t_i_v", "t_i"),
    ("t_i_v_a", "t_i_v"),
    ("audio", "majority"),
    ("late_all", "t_i_v_a"),
    ("late_all", "best_single"),
    ("late_all_cv", "late_all"),
    ("kg_full", "kg"),
)
# Supplementary: each single-modality row on its own maximal pool (row id -> column of the person tables).
MAXIMAL_POOL_ROWS = (("kg", PERSON_KG), ("text", "text_bio"), ("image", "image"), ("video", "video"),
                     ("audio", "audio"), ("kg_full", "kg_full"))
MIN_CLASS = 50
N_COUNTRIES = 5
MIN_POOL = 1500
KG_FULL_FLAG = 5.0
SENSITIVE = re.compile(r"\b(gender|sex|occupation|P21|P106|jobTitle)\b", re.IGNORECASE)


class PersonLabelError(RuntimeError):
    """A stop condition of the W4 handover (pool too small, a class below ``MIN_CLASS``, duplicate persons)."""


def load_person_labels(path: Path) -> Dict[str, Dict]:
    """``entity_id -> {qid, birth_decade (int or None), citizenship_qid, citizenship}`` from ``person_labels.csv``."""
    out: Dict[str, Dict] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["entity_id"] in out:
                raise PersonLabelError(f"{r['entity_id']} appears twice in {path}")
            out[r["entity_id"]] = {
                "qid": r["qid"] or None,
                "birth_decade": int(r["birth_decade"]) if r["birth_decade"] else None,
                "citizenship_qid": r["citizenship_qid"] or None,
                "citizenship": r["citizenship"] or None,
            }
    return out


def birth_decade_classes(decades: Sequence[int], min_class: int = MIN_CLASS) -> Tuple[Callable[[int], str], Dict]:
    """Tail merge on the pool: decades up to the first one with ``min_class`` persons become one class, and so do
    the decades from the last such one on. Class names keep the chronological order under ``np.unique``."""
    counts = Counter(decades)
    big = sorted(d for d, n in counts.items() if n >= min_class)
    if not big:
        raise PersonLabelError(f"no birth decade with {min_class} persons in the pool")
    first, last = big[0], big[-1]

    def name(d: int) -> str:
        if d <= first:
            return f"{first}s_or_earlier"
        if d >= last:
            return f"{last}s_or_later"
        return f"{d}s"

    return name, {"first_decade_with_min_class": first, "last_decade_with_min_class": last,
                  "unmerged_counts": {str(d): counts[d] for d in sorted(counts)}}


def citizenship_classes(qids: Sequence[str], names: Dict[str, str],
                        n_named: int = N_COUNTRIES) -> Tuple[Callable[[str], str], Dict]:
    """The ``n_named`` most frequent countries of the pool (ties by ascending QID number) by name, the rest ``Other``."""
    counts = Counter(qids)
    top = sorted(counts, key=lambda q: (-counts[q], int(q[1:])))[:n_named]
    labels = [names[q] for q in top]
    if len(set(labels)) != len(labels) or "Other" in labels:
        raise PersonLabelError(f"named citizenship classes are not distinct: {labels}")
    keep = set(top)
    return (lambda q: names[q] if q in keep else "Other"), {
        "named": [{"qid": q, "label": names[q], "n": counts[q]} for q in top],
        "other_countries": len(counts) - len(top), "other_persons": sum(counts[q] for q in counts if q not in keep)}


def person_class_maps(pool: Sequence[str], labels: Dict[str, Dict]) -> Tuple[Dict[str, Callable], Dict]:
    """Class mappings of both targets, fixed on the pool and applied unchanged to the maximal pools."""
    dec_name, dec_info = birth_decade_classes([labels[i]["birth_decade"] for i in pool
                                               if labels[i]["birth_decade"] is not None], min_class=MIN_CLASS)
    names = {labels[i]["citizenship_qid"]: labels[i]["citizenship"] for i in labels if labels[i]["citizenship_qid"]}
    cit_name, cit_info = citizenship_classes([labels[i]["citizenship_qid"] for i in pool
                                              if labels[i]["citizenship_qid"]], names)
    maps = {
        "birth_decade": lambda r: None if r["birth_decade"] is None else dec_name(r["birth_decade"]),
        "citizenship": lambda r: None if r["citizenship_qid"] is None else cit_name(r["citizenship_qid"]),
    }
    return maps, {"birth_decade": dec_info, "citizenship": cit_info}


def person_target_labels(ids: Sequence[str], labels: Dict[str, Dict], fn: Callable) -> Tuple[np.ndarray, np.ndarray]:
    y = [fn(labels[i]) if i in labels else None for i in ids]
    idx = np.array([j for j, v in enumerate(y) if v is not None], dtype=int)
    return idx, np.asarray([y[j] for j in idx], dtype=object)


def maximal_pool_rows(cols: Dict[str, Dict[str, np.ndarray]], labels: Dict[str, Dict], fn: Callable, target: str,
                      main_eval: Dict, seed: int, n_boot: int) -> List[Tuple]:
    out = []
    for row_id, col in MAXIMAL_POOL_ROWS:
        ids = sorted(cols[col])
        idx, y = person_target_labels(ids, labels, fn)
        ids = [ids[j] for j in idx]
        rows = (Row("majority", "majority"), Row(row_id, "single", ("x",)))
        preds, _ = predict_rows({"x": stack(cols[col], ids)}, np.arange(len(ids)), y, rows, seed=seed)
        ev = evaluate_target(y, preds, rows, seed, n_boot)
        main = main_eval["rows"][row_id]
        out.append((*lift_line(target, row_id, len(y), ev["k"], ev["rows"][row_id]), col,
                    r4(ev["rows"]["majority"]["acc"]), main_eval["n"], r4(main["acc"]), r4(main["mf1"])))
    return out


def person_inputs(table_path: Path, audio_path: Path, labels_path: Path) -> Tuple[Dict, Dict, Dict, Dict]:
    """``(result skeleton, cols, labels, class maps)``: pool, class mappings and the stop conditions before any
    classification."""
    table_ids, cols = load_table(table_path)
    audio_ids, audio_cols = load_table(audio_path)
    labels = load_person_labels(labels_path)
    duplicates = {"person_table": len(table_ids) - len(set(table_ids)),
                  "audio_table": len(audio_ids) - len(set(audio_ids)),
                  "audio_not_in_person_table": len(set(audio_ids) - set(table_ids))}
    if any(duplicates.values()):
        raise PersonLabelError(f"duplicate or unknown persons: {duplicates}")
    cols["audio"] = audio_cols["audio"]
    pool = sorted(i for i in table_ids if labels.get(i, {}).get("qid") and all(i in cols[c] for c in PERSON_POOL_COLUMNS))
    log.info("persons: %d in the person table, %d with a QID, %d with audio, pool %d", len(table_ids),
             sum(1 for i in table_ids if labels.get(i, {}).get("qid")), len(cols["audio"]), len(pool))
    if len(pool) < MIN_POOL:
        raise PersonLabelError(f"pool of {len(pool)} persons is below {MIN_POOL} (W4 Section 9)")
    maps, class_info = person_class_maps(pool, labels)
    for target in PERSON_TARGETS:
        _, y = person_target_labels(pool, labels, maps[target])
        classes, counts = np.unique(y, return_counts=True)
        small = {c: int(n) for c, n in zip(classes, counts) if n < MIN_CLASS and c != "Other"}
        if small:
            raise PersonLabelError(f"{target}: classes below {MIN_CLASS} persons in the pool: {small}")
    result = {"pool": pool, "class_info": class_info, "duplicates": duplicates, "targets": {},
              "n_person_table": len(table_ids), "n_audio": len(cols["audio"]), "image": stack(cols["image"], pool)}
    return result, cols, labels, maps


def run_persons(table_path: Path, audio_path: Path, labels_path: Path, seed: int, n_boot: int) -> Dict:
    result, cols, labels, maps = person_inputs(table_path, audio_path, labels_path)
    pool = result["pool"]
    mats = {m: stack(cols[m], pool) for m in ("image", "video", "audio", "text_bio", "kg_full")}
    mats["kg"] = stack(cols[PERSON_KG], pool)
    rows = (*PERSON_ROWS, KG_FULL_ROW)
    for target in PERSON_TARGETS:
        idx, y = person_target_labels(pool, labels, maps[target])
        t0 = time.time()
        preds, details = predict_rows(mats, idx, y, rows, seed=seed)
        ev = evaluate_target(y, preds, rows, seed, n_boot)
        ev["n"] = len(y)
        log.info("persons %s: N=%d, %d classes (%.0f s)", target, len(y), ev["k"], time.time() - t0)
        t1 = time.time()
        maximal = maximal_pool_rows(cols, labels, maps[target], target, ev, seed, n_boot)
        log.info("persons %s: maximal pools (%.0f s)", target, time.time() - t1)
        result["targets"][target] = {
            "ids": [pool[i] for i in idx], "y": y, "preds": preds, "eval": ev,
            "deltas": deltas(ev["rows"], PERSON_COMPARISONS), "cv": details, "maximal": maximal,
            "raw": [labels[pool[i]]["birth_decade" if target == "birth_decade" else "citizenship"] for i in idx],
        }
    return result


def write_person_outputs(res: Dict, out_dir: Path) -> None:
    write_outputs(res, out_dir, name="persons", rows=PERSON_ROWS, class_distribution=False)
    dist, kg_full, maximal = [], [], []
    for target, t in res["targets"].items():
        n = len(t["y"])
        for scope, values in (("pool_unmerged", t["raw"]), ("pool", t["y"])):
            counts = Counter(values)
            dist += [(scope, target, c, counts[c], r4(counts[c] / n)) for c in sorted(counts)]
        ev = t["eval"]
        kg_full += [lift_line(target, r, n, ev["k"], ev["rows"][r]) for r in ("kg", "kg_full")]
        maximal += t["maximal"]
    # class_distribution.csv in the same directory is the labels-stage (person-tier) file of w4_person_labels.py
    write_csv(out_dir / "class_distribution_pool.csv", ("scope", "target", "class", "n", "share"), dist)
    write_csv(out_dir / "supplementary_kg_full.csv", LIFT_HEADER, kg_full)
    write_csv(out_dir / "supplementary_maximal_pools.csv",
              (*LIFT_HEADER, "column", "majority_acc", "n_main_pool", "acc_main_pool", "mf1_main_pool"), maximal)


SCAN_SUFFIXES = (".csv", ".json", ".parquet", ".md", ".txt")


def _json_strings(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _json_strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _json_strings(v)
    elif isinstance(x, str):
        yield x


def _data_file_hits(p: Path) -> List[str]:
    """Sensitive terms in one data file: CSV header and cells, JSON keys and string values, Parquet column names
    and string values, the full text of any other file."""
    if p.suffix == ".csv":
        with open(p, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        header = rows[0] if rows else []
        hits = [f"column {h}" for h in header if SENSITIVE.search(h)]
        return hits + [m.group(0) for r in rows[1:] for cell in r for m in SENSITIVE.finditer(cell)]
    if p.suffix == ".json":
        return [m.group(0) for s in _json_strings(json.loads(p.read_text())) for m in SENSITIVE.finditer(s)]
    if p.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(p)
        hits = [f"column {c}" for c in table.column_names if SENSITIVE.search(c)]
        for name in table.column_names:
            col = table.column(name)
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                hits += [m.group(0) for v in col.to_pylist() if v for m in SENSITIVE.finditer(v)]
        return hits
    return [m.group(0) for m in SENSITIVE.finditer(p.read_text())]


def sensitive_field_scan(out_dir: Path, labels_path: Path, raw_path: Path) -> Dict:
    """No gender or occupation anywhere: every data file under ``out_dir`` (``labels/`` included; README.md prose,
    which states that these fields are not collected, and this scan's own checks.json are skipped), the label
    columns, the queried properties."""
    hits = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.suffix in SCAN_SUFFIXES and p.name not in ("README.md", "checks.json"):
            hits += [f"{p.relative_to(out_dir)}: {h}" for h in _data_file_hits(p)]
    with open(labels_path, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    hits += [f"{labels_path.name} column: {h}" for h in header if SENSITIVE.search(h)]
    raw = json.loads(raw_path.read_text())
    props = sorted({b["prop"]["value"] for b in raw["results"]["bindings"] if "prop" in b})
    variables = raw["head"]["vars"]
    hits += [f"{raw_path.name} variable: {v}" for v in variables if SENSITIVE.search(v)]
    ok = not hits and set(props) <= {"P569", "P27"}
    return {"ok": ok, "hits": hits[:50], "n_hits": len(hits), "label_columns": header,
            "wikidata_properties": props, "wikidata_variables": variables}


def person_checks(res: Dict, out_dir: Path) -> Dict:
    c = checks(res, out_dir)
    maj, kgf = {}, {}
    for tg, t in res["targets"].items():
        _, counts = np.unique(t["y"], return_counts=True)
        share = 100 * counts.max() / counts.sum()
        maj[tg] = {"acc": t["eval"]["rows"]["majority"]["acc"], "largest_class_share": share}
        maj[tg]["ok"] = bool(abs(maj[tg]["acc"] - share) < 1e-9)
        rows = t["eval"]["rows"]
        d = {x["metric"]: x for x in t["deltas"] if x["comparison"] == "kg_full - kg"}
        kgf[tg] = {m: {"kg": rows["kg"][m], "kg_full": rows["kg_full"][m], "delta": d[m]["delta"], "lo": d[m]["lo"],
                       "hi": d[m]["hi"], "share_le_0": d[m]["share_le_0"], "flag": bool(d[m]["delta"] > KG_FULL_FLAG)}
                   for m in ("acc", "mf1")}
        kgf[tg]["flag"] = kgf[tg]["acc"]["flag"] or kgf[tg]["mf1"]["flag"]
    c["majority_acc_equals_largest_class_share"] = maj
    c["kg_full_minus_kg"] = {
        "rule": f"reported, not pass/fail (W4 Section 7, revised 8 Nov); flagged if kg_full exceeds kg by more than "
                f"{KG_FULL_FLAG:g} points (leakage through the graph)",
        "flagged": any(v["flag"] for v in kgf.values()), **kgf}
    c["no_duplicate_persons"] = {"ok": not any(res["duplicates"].values()), **res["duplicates"]}
    t = res["targets"]["birth_decade"]
    pos = {i: k for k, i in enumerate(res["pool"])}
    c["loo_exclusion"] = loo_exclusion(res["image"][[pos[i] for i in t["ids"]]], np.asarray(t["y"], dtype=object))
    c["loo_exclusion"]["matrix"] = "image, birth_decade"
    c["pool"] = {"n": len(res["pool"]), "min": MIN_POOL, "ok": len(res["pool"]) >= MIN_POOL,
                 "n_target": {tg: len(v["y"]) for tg, v in res["targets"].items()},
                 "n_person_table": res["n_person_table"], "n_audio": res["n_audio"]}
    c["classes"] = res["class_info"]
    return c


def persons_from_predictions(args) -> Dict:
    """The person result rebuilt from the committed ``predictions/`` and ``cv_weights.json`` of ``--out-dir``
    (no classification); the metrics and the bootstrap are recomputed from the (true, predicted) pairs."""
    out = args.out_dir
    res, _, labels, maps = person_inputs(args.person_table, args.person_audio, args.person_labels)
    pool = res["pool"]
    cv = json.loads((out / "cv_weights.json").read_text())
    rows = (*PERSON_ROWS, KG_FULL_ROW)
    for target in PERSON_TARGETS:
        idx, y = person_target_labels(pool, labels, maps[target])
        ids = [pool[i] for i in idx]
        preds = {}
        for row in rows:
            if row.kind == "uniform":
                continue
            with open(out / "predictions" / f"{target}__{row.row_id}.csv", newline="") as fh:
                lines = list(csv.reader(fh))[1:]
            if [r[0] for r in lines] != ids or [r[1] for r in lines] != list(y):
                raise PersonLabelError(f"{target}__{row.row_id}.csv: persons or labels differ from the pool")
            preds[row.row_id] = np.asarray([r[2] for r in lines], dtype=object)
        ev = evaluate_target(y, preds, rows, args.seed, args.bootstrap)
        ev["n"] = len(y)
        res["targets"][target] = {
            "ids": ids, "y": y, "preds": preds, "eval": ev, "deltas": deltas(ev["rows"], PERSON_COMPARISONS),
            "cv": cv[target], "maximal": [],
            "raw": [labels[pool[i]]["birth_decade" if target == "birth_decade" else "citizenship"] for i in idx],
        }
    return res


def outputs_reproduced(res: Dict, out_dir: Path) -> Dict:
    """Write the outputs of ``res`` to a temporary directory and compare them byte by byte with ``out_dir``
    (all files except the maximal pools, which are not rebuilt)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_person_outputs(res, tmp)
        files = sorted(p.relative_to(tmp) for p in tmp.rglob("*")
                       if p.is_file() and p.name != "supplementary_maximal_pools.csv")
        diff = [str(f) for f in files if (tmp / f).read_bytes() != (out_dir / f).read_bytes()]
    return {"ok": not diff, "files_compared": len(files), "differences": diff}


def person_ok(c: Dict) -> bool:
    return bool(c["no_nan"]["ok"] and all(v["ok"] for v in c["majority_mf1_formula"].values())
                and all(v["ok"] for v in c["prediction_files"].values())
                and all(v["ok"] for v in c["majority_acc_equals_largest_class_share"].values())
                and c["no_duplicate_persons"]["ok"]
                and c["loo_exclusion"]["duplicate_row_original_unchanged"]
                and c["loo_exclusion"]["self_similarity_ignored"]
                and c["pool"]["ok"] and c["no_sensitive_fields"]["ok"]
                and c.get("outputs_reproduced_from_predictions", {"ok": True})["ok"])


def report_persons(c: Dict, t_start: float) -> int:
    ok = person_ok(c)
    print(json.dumps({k: c[k] for k in ("pool", "kg_full_minus_kg", "majority_acc_equals_largest_class_share")},
                     indent=1, default=str))
    if c["kg_full_minus_kg"]["flagged"]:
        print(f"FLAG: kg_full exceeds kg by more than {KG_FULL_FLAG:g} points (check the KG embeddings)")
    print("CHECKS:", "PASS" if ok else "FAIL", f"({time.time() - t_start:.0f} s)")
    return 0 if ok else 1


def checks_only_persons(args, t_start: float) -> int:
    from scripts.v12.build_kg_v12 import git_commit

    out = args.out_dir
    try:
        res = persons_from_predictions(args)
    except PersonLabelError as e:
        print("STOP:", e)
        return 2
    c = person_checks(res, out)
    c["outputs_reproduced_from_predictions"] = outputs_reproduced(res, out)
    c["no_sensitive_fields"] = sensitive_field_scan(out, args.person_labels, args.wikidata_raw)
    (out / "checks.json").write_text(json.dumps(c, indent=2, default=str) + "\n")
    m = json.loads((out / "run_manifest.json").read_text())
    m["checks_rerun"] = {
        "git_commit": git_commit(),
        "command": " ".join(["python -m scripts.analysis.lift_table", *sys.argv[1:]]),
        "started": datetime.fromtimestamp(t_start, timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t_start, 1),
        "note": "checks.json recomputed from the committed predictions (revised W4 Section 7, 8 Nov); "
                "no classification, all other outputs unchanged",
    }
    (out / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    return report_persons(c, t_start)


def main_persons(args, t_start: float) -> int:
    out = args.out_dir
    if args.checks_only:
        return checks_only_persons(args, t_start)
    out.mkdir(parents=True, exist_ok=True)
    try:
        res = run_persons(args.person_table, args.person_audio, args.person_labels, args.seed, args.bootstrap)
    except PersonLabelError as e:
        print("STOP:", e)
        return 2
    write_person_outputs(res, out)
    c = person_checks(res, out)
    extra = {
        "dry_run": args.dry_run,
        "note": ("DRY RUN on the first-run embeddings (merge Steps 5-6, first workstation run); the final W4 table "
                 "is produced after the final rebuild, on the re-exported analysis inputs") if args.dry_run else "",
        "mode": "persons",
        "pool": len(res["pool"]),
        "n_target": {tg: len(v["y"]) for tg, v in res["targets"].items()},
        "cv": CV, "pca_dim": PCA_DIM,
    }
    inputs = [args.person_table, args.person_audio, args.person_labels, args.wikidata_raw]
    (out / "run_manifest.json").write_text(
        json.dumps(manifest(args, inputs, time.time() - t_start, task="w4-person-lift", extra=extra), indent=2) + "\n")
    c["no_sensitive_fields"] = sensitive_field_scan(out, args.person_labels, args.wikidata_raw)
    (out / "checks.json").write_text(json.dumps(c, indent=2, default=str) + "\n")
    return report_persons(c, t_start)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("movies", "persons"), default="movies")
    ap.add_argument("--version", choices=sorted(VERSIONS), default="v1.2")
    ap.add_argument("--kg", type=Path, default=None, help="labels (default: the KG of --version)")
    ap.add_argument("--embed-dir", type=Path, default=REPO / "results/v12_merge/analysis_inputs")
    ap.add_argument("--heldout", nargs="*", default=[], metavar="TARGET=COLUMN",
                    help="held-out RotatE column per target (default kg_heldout_<target>)")
    ap.add_argument("--v11-kg", type=Path, default=REPO / VERSIONS["v1.1"]["kg"], help="v1.2 run: label comparison")
    ap.add_argument("--language-labels", type=Path, default=REPO / "results/w3/labels/language_labels.csv",
                    help="v1.2 run: Wikidata P364 labels (scripts/analysis/w3_language_labels.py)")
    ap.add_argument("--person-table", type=Path,
                    default=REPO / "results/v12_merge/analysis_inputs/person_embeddings.parquet",
                    help="persons: image, video, text_bio, kg_full, kg_heldout_person_labels")
    ap.add_argument("--person-audio", type=Path,
                    default=REPO / "results/w2_person_audio/analysis_inputs/person_audio.parquet")
    ap.add_argument("--person-labels", type=Path, default=REPO / "results/w4_person_lift/labels/person_labels.csv")
    ap.add_argument("--wikidata-raw", type=Path, default=REPO / "results/w4_person_lift/labels/wikidata_raw.json",
                    help="persons: the snapshot behind --person-labels (provenance and the property check)")
    ap.add_argument("--dry-run", action="store_true", help="persons: mark the run manifest as a dry run")
    ap.add_argument("--checks-only", action="store_true",
                    help="persons: recompute checks.json from the predictions in --out-dir (no classification)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default results/w3 (movies) or results/w4_person_lift (persons)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    t_start = time.time()
    if args.mode == "persons":
        args.out_dir = args.out_dir or REPO / "results/w4_person_lift"
        return main_persons(args, t_start)
    args.out_dir = args.out_dir or REPO / "results/w3"

    heldout = {t: f"kg_heldout_{t}" for t in TARGETS}
    heldout.update(dict(h.split("=", 1) for h in args.heldout))
    kg = args.kg or REPO / VERSIONS[args.version]["kg"]
    table = args.embed_dir / VERSIONS[args.version]["table"]
    labels = ep.load_movie_labels(kg)

    if args.version == "v1.1":
        out = args.out_dir / "v11"
        out.mkdir(parents=True, exist_ok=True)
        seeds = list(load_table(table)[0])
        old = ep.parse_movie_labels(kg)
        parser_diff = label_differences(old, labels, seeds)
        write_csv(out / "label_parser_differences.csv", ("entity_id", "key", "parse_movie_labels", "load_movie_labels"),
                  parser_diff)
        res = run("v1.1", table, labels, heldout, args.seed, args.bootstrap)
        write_outputs(res, out)
        rows, ok = reproduction(res)
        write_csv(args.out_dir / "reproduction_v11.csv",
                  ("setting", "target", "n", "expected_n", "acc", "expected_acc", "match"), rows)
        (out / "run_manifest.json").write_text(json.dumps(manifest(args, [kg, table], time.time() - t_start), indent=2) + "\n")
        for r in rows:
            print(*r, sep="\t")
        print(f"label parser differences on the seed movies: {len(parser_diff)}")
        ok &= not parser_diff
        print("REPRODUCTION:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p364 = load_language_labels(args.language_labels)
    for tt, lang in p364.items():
        labels.setdefault(tt, {})[LANGUAGE_KEY_V12] = lang
    res = run("v1.2", table, labels, heldout, args.seed, args.bootstrap, label_fns=LABEL_FNS_V12)
    write_outputs(res, args.out_dir)
    v11_table = args.embed_dir / VERSIONS["v1.1"]["table"]
    write_csv(args.out_dir / "pool_changes_v11_v12.csv", ("entity_id", "change", "reason"),
              pool_changes(v11_table, table, heldout))
    labels_v11 = ep.load_movie_labels(args.v11_kg)
    seeds = sorted(load_table(table)[0])
    label_diff = label_differences(labels_v11, labels, seeds)
    write_csv(args.out_dir / "label_changes_v11_v12.csv", ("entity_id", "key", "v1.1", "v1.2"), label_diff)
    c = checks(res, args.out_dir)
    c["loo_exclusion"] = loo_exclusion_test(res, table, heldout)
    c["pool"] = {"n": len(res["pool"]), "n_target": {t: len(v["y"]) for t, v in res["targets"].items()},
                 "textsplit_n": len(res["textsplit_pool"])}
    c["seed_movies_with_several_inLanguage"] = sum(1 for s in seeds if len(labels.get(s, {}).get("languages", [])) > 1)
    c["seed_movies_with_label_changes_v11_v12"] = len({r[0] for r in label_diff})
    lang_rows = language_rule_changes(res["pool"], labels)
    write_csv(args.out_dir / "language_label_changes_old_rule.csv",
              ("entity_id", "old_rule_raw", "old_rule_label", "p364_raw", "p364_label", "changed"), lang_rows)
    c["language_labels"] = {
        "source": str(args.language_labels.relative_to(REPO)) if args.language_labels.is_relative_to(REPO)
        else str(args.language_labels),
        "seed_movies_with_p364": len(p364),
        "pool_movies_label_changed_vs_old_rule": sum(1 for r in lang_rows if r[5] == "yes"),
        "pool_movies_compared": len(lang_rows),
    }
    (args.out_dir / "checks.json").write_text(json.dumps(c, indent=2, default=str) + "\n")
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest(args, [kg, args.v11_kg, table, v11_table, args.language_labels], time.time() - t_start),
                   indent=2) + "\n")
    ok = (c["no_nan"]["ok"] and all(v["ok"] for v in c["majority_mf1_formula"].values())
          and all(v["ok"] for v in c["prediction_files"].values()) and c["text_avg"]["ok"]
          and c["loo_exclusion"]["duplicate_row_original_unchanged"] and c["loo_exclusion"]["self_similarity_ignored"])
    print(json.dumps({k: c[k] for k in ("pool", "seed_movies_with_several_inLanguage",
                                        "seed_movies_with_label_changes_v11_v12", "language_labels")}, indent=1))
    print("CHECKS:", "PASS" if ok else "FAIL", f"({time.time() - t_start:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
