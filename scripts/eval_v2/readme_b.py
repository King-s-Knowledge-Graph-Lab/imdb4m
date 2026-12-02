#!/usr/bin/env python3
"""README.md of eval-v2 Part B (``results/w3_v2/``, ``results/w4_v2/``) from the outputs of ``scripts/eval_v2/lift_v2.py``.

    python3 -m scripts.eval_v2.readme_b --mode movies
    python3 -m scripts.eval_v2.readme_b --mode persons
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[2]

ROW_NAMES = {
    "uniform": "Uniform random", "majority": "Majority", "kg": "KG (held-out RotatE)", "text": "Text",
    "image": "Image (CLIP)", "video": "Video (X-CLIP)", "audio": "Audio (CLAP)", "t_i": "Text + image",
    "t_i_v": "Text + image + video", "t_i_v_a": "Text + image + video + audio", "early_all": "Early fusion (all five)",
    "late_all": "Late fusion (all five, uniform)", "late_all_cv": "Late fusion (all five, nested CV)",
}
MODES = {
    "movies": {"dir": REPO / "results/w3_v2", "name": "movies", "committed": "results/w3/lift_movies.csv",
               "text": "`text_avg_yearmasked` (main) and `text_avg` (released; sensitivity)",
               "title": "W3 movie lift table v2"},
    "persons": {"dir": REPO / "results/w4_v2", "name": "persons", "committed": "results/w4_person_lift/lift_persons.csv",
                "text": "`bio_yearmasked` (main) and `text_bio` (released; sensitivity)",
                "title": "W4 person lift table v2"},
}


def read(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def f1(x: str) -> str:
    return "" if x == "" else f"{float(x):.1f}"


def cell(r: Dict[str, str], m: str) -> str:
    if r[f"{m}_lo"] == "":
        return f1(r[m])
    return f"{f1(r[m])} [{f1(r[f'{m}_lo'])}, {f1(r[f'{m}_hi'])}]"


def table(header: List[str], rows: List[List[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def subset_label(s: str) -> str:
    return s.replace("T", "text").replace("I", "image").replace("V", "video").replace("A", "audio").replace("K", "KG")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    args = ap.parse_args(argv)
    cfg = MODES[args.mode]
    d = cfg["dir"]
    name = cfg["name"]
    masked = read(d / f"lift_{name}_v2.csv")
    unmasked = {(r["target"], r["row_id"]): r for r in read(d / f"lift_{name}_v2_unmasked.csv")}
    targets = list(dict.fromkeys(r["target"] for r in masked))
    keyd = read(d / "key_deltas.csv")
    probe = read(d / "probe_lr.csv")
    probe_d = read(d / "probe_lr_deltas.csv")
    subsets = read(d / "all_subsets.csv")
    dist = read(d / "class_distribution.csv")
    checks = json.loads((d / "checks.json").read_text())
    manifest = json.loads((d / "run_manifest.json").read_text())

    out = [f"# {cfg['title']}: year-masked text, all subsets, chance marks, linear probe (eval-v2 Part B)", "",
           "Produced by `scripts/eval_v2/lift_v2.py` (handover `docs/handovers/HANDOVER_eval_v2.md`, Part B); this "
           "README by `scripts/eval_v2/readme_b.py`. Inputs: `results/v12_merge/analysis_inputs_v2/` (Part A). "
           f"Text slot: {cfg['text']}. Pools, labels, N, held-out KG columns, seeds and the NCC code are those of "
           "`scripts/analysis/lift_table.py` (called unchanged).", "",
           "## Protocol facts", "",
           "- **Bootstrap.** It resamples the fixed out-of-sample predictions (leave-one-out NCC, or the nested-CV "
           "out-of-fold predictions); centroids are **not** recomputed on each resample. B = "
           f"{manifest['bootstrap_resamples']} resamples of the entities with `numpy.random.default_rng("
           f"{manifest['seeds']['bootstrap']})`, the same resamples for every row and subset of a target "
           "(paired differences use them).",
           "- **Nested-CV late fusion** (`late_all_cv`): outer stratified 5-fold, inner stratified 3-fold, weights on "
           "the simplex with step 0.25; the inner criterion is **NCC accuracy** (mean over the inner folds; ties go "
           "to the first grid point), not macro-F1.",
           "- **Uniform random**: accuracy 100/k; macro-F1 by Monte Carlo (10,000 random label vectors).",
           "- **Chance marks**: `above_uniform_*` / `above_majority_*` = the lower end of the 95% interval is above "
           "the uniform-random / majority value of the target (accuracy and macro-F1).",
           "- **Linear probe**: multinomial logistic regression (scikit-learn `lbfgs`, `max_iter=2000`, L2) on the "
           "L2-normalised frozen embeddings, standardised inside each training fold; C in {0.01, 0.1, 1, 10} by an "
           "inner stratified 3-fold CV on macro-F1 inside each training fold; 10 repeats of stratified 5-fold CV "
           "(seeds 0-9), the same folds for every setting of a target. Early fusion: per modality PCA to at most "
           "256 components fitted inside the training fold (inside the inner folds too), L2, concatenation, L2. "
           "Late fusion: uniform average of the per-modality test-fold probabilities. Reported: mean over the 50 "
           "folds, interval = 2.5-97.5 percentiles of the 10 repeat means (it reflects the fold assignment only, "
           "not the sampling of entities, so it is narrower than the bootstrap intervals of the NCC).", ""]

    out += ["## Lift table v2 (NCC): masked text next to the current table", "",
            f"Accuracy and macro-F1 in %, 95% bootstrap intervals. \"Current\" = the released text, identical to "
            f"`{cfg['committed']}` (must-equal check). Rows without text are unchanged.", ""]
    for t in targets:
        rows = []
        for r in (x for x in masked if x["target"] == t):
            u = unmasked[(t, r["row_id"])]
            rows.append([ROW_NAMES[r["row_id"]], cell(r, "acc"), f1(u["acc"]), cell(r, "mf1"), f1(u["mf1"]),
                         "" if r["above_uniform_acc"] == "" else f"{r['above_uniform_acc']}/{r['above_uniform_mf1']}"])
        n = next(x["n"] for x in masked if x["target"] == t)
        k = next(x["n_classes"] for x in masked if x["target"] == t)
        out += [f"**{t}** (N = {n}, {k} classes)", "",
                table(["Row", "Acc (masked)", "Acc (current)", "Macro-F1 (masked)", "Macro-F1 (current)",
                       "Above uniform (acc/mF1)"], rows), ""]

    out += ["## Key deltas (NCC, uniform late fusion, paired bootstrap)", "",
            "Difference in points, 95% interval; masked text, with the released-text value after the slash.", ""]
    kd = {(r["target"], r["text_variant"], r["comparison"], r["metric"]): r for r in keyd}
    comps = list(dict.fromkeys((r["comparison"], r["label"]) for r in keyd))
    for t in targets:
        rows = []
        for c, label in comps:
            m_a, m_f = kd[(t, "masked", c, "acc")], kd[(t, "masked", c, "mf1")]
            u_a, u_f = kd[(t, "unmasked", c, "acc")], kd[(t, "unmasked", c, "mf1")]
            rows.append([label, f"{float(m_a['delta']):+.1f} [{f1(m_a['lo'])}, {f1(m_a['hi'])}] / {float(u_a['delta']):+.1f}",
                         f"{float(m_f['delta']):+.1f} [{f1(m_f['lo'])}, {f1(m_f['hi'])}] / {float(u_f['delta']):+.1f}"])
        out += [f"**{t}**", "", table(["Comparison", "Δ acc", "Δ macro-F1"], rows), ""]

    out += ["## Linear probe", "",
            "Mean over 50 folds, interval over the 10 repeat means. Masked text; the last row of each target is the "
            "released text alone.", ""]
    pr = {(r["target"], r["text_variant"], r["setting"]): r for r in probe}
    show = [("kg", "KG (held-out RotatE)"), ("text", "Text"), ("image", "Image (CLIP)"), ("video", "Video (X-CLIP)"),
            ("audio", "Audio (CLAP)"), ("subset:T+I", "Text + image (late)"), ("subset:T+I+V", "Text + image + video (late)"),
            ("subset:T+I+V+A", "Text + image + video + audio (late)"), ("subset:T+I+V+A+K", "Late fusion (all five)"),
            ("early_all", "Early fusion (all five)")]
    for t in targets:
        rows = [[label, cell(pr[(t, "masked", s)], "acc"), cell(pr[(t, "masked", s)], "mf1"),
                 f"{pr[(t, 'masked', s)]['above_uniform_acc']}/{pr[(t, 'masked', s)]['above_uniform_mf1']}"]
                for s, label in show]
        u = pr[(t, "unmasked", "text")]
        rows.append(["Text (released, unmasked)", cell(u, "acc"), cell(u, "mf1"),
                     f"{u['above_uniform_acc']}/{u['above_uniform_mf1']}"])
        out += [f"**{t}**", "", table(["Setting", "Acc", "Macro-F1", "Above uniform (acc/mF1)"], rows), ""]
    out += ["Probe key deltas (masked text; interval over the 10 paired repeat differences):", ""]
    pdd = {(r["target"], r["text_variant"], r["comparison"], r["metric"]): r for r in probe_d}
    pcomps = list(dict.fromkeys((r["comparison"], r["label"]) for r in probe_d))
    for t in targets:
        rows = []
        for c, label in pcomps:
            a, f = pdd[(t, "masked", c, "acc")], pdd[(t, "masked", c, "mf1")]
            rows.append([label, f"{float(a['delta']):+.1f} [{f1(a['lo'])}, {f1(a['hi'])}]",
                         f"{float(f['delta']):+.1f} [{f1(f['lo'])}, {f1(f['hi'])}]"])
        out += [f"**{t}**", "", table(["Comparison", "Δ acc", "Δ macro-F1"], rows), ""]

    out += ["## Cells not above uniform random (masked text)", "",
            "Cells whose 95% interval does not lie above the uniform-random value in accuracy or in macro-F1 "
            "(lift table, all 31 subsets, probe).", ""]
    rows = []
    for r in masked:
        if r["row_id"] != "uniform" and "no" in (r["above_uniform_acc"], r["above_uniform_mf1"]):
            rows.append([r["target"], "NCC lift", ROW_NAMES[r["row_id"]], cell(r, "acc"), cell(r, "mf1"),
                         f"{r['above_uniform_acc']}/{r['above_uniform_mf1']}"])
    for r in subsets:
        if r["text_variant"] == "masked" and "no" in (r["above_uniform_acc"], r["above_uniform_mf1"]):
            rows.append([r["target"], "NCC subset", subset_label(r["subset"]), cell(r, "acc"), cell(r, "mf1"),
                         f"{r['above_uniform_acc']}/{r['above_uniform_mf1']}"])
    for r in probe:
        if r["text_variant"] == "masked" and "no" in (r["above_uniform_acc"], r["above_uniform_mf1"]):
            rows.append([r["target"], "probe", r["setting"], cell(r, "acc"), cell(r, "mf1"),
                         f"{r['above_uniform_acc']}/{r['above_uniform_mf1']}"])
    out += [table(["Target", "Table", "Row", "Acc", "Macro-F1", "Above uniform (acc/mF1)"], rows) if rows
            else "None.", ""]
    n_maj = sum(1 for r in subsets if r["text_variant"] == "masked" and "no" in (r["above_majority_acc"], r["above_majority_mf1"]))
    out += [f"Against the majority baseline: {n_maj} of {sum(1 for r in subsets if r['text_variant'] == 'masked')} "
            "masked subset cells are not above it in accuracy or macro-F1 (columns `above_majority_*`; majority "
            "accuracy is the largest class share, so many cells of imbalanced targets are not above it in accuracy).", ""]

    out += ["## Class sizes", "", table(["Target", "Class", "Count", "Share %"],
                                         [[r["target"], r["class"], r["count"], r["share_pct"]] for r in dist]), ""]
    if args.mode == "movies":
        c2020 = next(r for r in dist if r["target"] == "decade" and r["class"] == "2020s")
        out += [f"The 2020s decade class has {c2020['count']} movies ({c2020['share_pct']}%); in the probe each test "
                "fold holds one of them.", ""]

    ok = checks["ok"]
    me = checks["must_equal"]
    out += ["## Checks (`checks.json`)", "",
            f"- Must-equal: with the released text, {', '.join(f'`{k}` ' + ('identical' if v['ok'] else 'DIFFERS') for k, v in me.items())} "
            f"(byte for byte against `{Path(cfg['committed']).parent}/`).",
            f"- Pool equals the committed pool: {'yes' if checks['pool']['pool_equals_committed'] else 'NO'} "
            f"({checks['pool']['n_pool']}); N per target as expected: "
            f"{'yes' if all(v['ok'] for v in checks['pool'].values() if isinstance(v, dict)) else 'NO'}.",
            "- One-modality subsets equal the single rows, and the subsets T+I, T+I+V, T+I+V+A, T+I+V+A+K equal "
            "`t_i`, `t_i_v`, `t_i_v_a`, `late_all` (same predictions): "
            f"{'yes' if all(v['ok'] for t in checks['subset_consistency'].values() for v in t.values()) else 'NO'}.",
            f"- Probe folds cover every entity once per repeat: {'yes' if checks.get('probe', {}).get('folds_cover_every_entity_once_per_repeat') else 'NO'}.",
            f"- No NaN: {'yes' if checks['no_nan']['ok'] else 'NO'}."]
    if "no_sensitive_fields" in checks:
        out.append(f"- No gender or occupation field in any output: {'yes' if checks['no_sensitive_fields']['ok'] else 'NO'}.")
    out += [f"- Overall: {'PASS' if ok else 'FAIL'}.", "",
            "## Files", "",
            f"- `lift_{name}_v2.csv` (masked text, paper layout, chance columns), `lift_{name}_v2_unmasked.csv` "
            f"(released text), `lift_{name}_v2_deltas.csv`, `lift_{name}_v2_unmasked_deltas.csv` (the comparisons "
            "of the W3/W4 tables).",
            "- `all_subsets.csv`: the 31 uniform late-fusion subsets (T text, I image, V video, A audio, K KG) per "
            "target and text variant; `key_deltas.csv`.",
            "- `probe_lr.csv` (settings `kg`/`text`/`image`/`video`/`audio`, `subset:*` late fusion, `early_all`; "
            "chosen C counts and convergence warnings per row), `probe_lr_deltas.csv`, `probe_fits.json`.",
            "- `class_distribution.csv`" + (", `class_distribution_pool.csv`" if args.mode == "persons" else "")
            + "; `predictions_ncc.csv.gz` (every NCC prediction, both text variants); `cv_weights.json`; "
            "`checks.json`; `run_manifest.json`.", ""]
    (d / "README.md").write_text("\n".join(out))
    print(f"wrote {d / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
