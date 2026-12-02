#!/usr/bin/env python3
"""README.md of W11 Part A (``results/w3_v3/``, ``results/w4_v3/``) from the outputs of
``scripts/eval_v2/lift_v2.py --fusion-norm zscore`` and the committed eval-v2 folders.

    python3 -m scripts.w11.readme_a --mode movies
    python3 -m scripts.w11.readme_a --mode persons
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.eval_v2.readme_b import ROW_NAMES, cell, f1, table  # noqa: E402

MODES = {
    "movies": {"dir": REPO / "results/w3_v3", "v2": REPO / "results/w3_v2", "name": "movies",
               "title": "W3 movie lift table v3", "text": "`text_avg_yearmasked`"},
    "persons": {"dir": REPO / "results/w4_v3", "v2": REPO / "results/w4_v2", "name": "persons",
                "title": "W4 person lift table v3", "text": "`bio_yearmasked`"},
}
SLOT_NAMES = {"text": "Text", "image": "Image (CLIP)", "video": "Video (X-CLIP)", "audio": "Audio (CLAP)",
              "kg": "KG (RotatE, held-out)", "kg_heldout_person_labels": "KG (RotatE, held-out)"}
LATE_ROWS = ("t_i", "t_i_v", "t_i_v_a", "late_all", "late_all_cv")


def read(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def delta_cell(r: Dict[str, str]) -> str:
    return f"{float(r['delta']):+.1f} [{f1(r['lo'])}, {f1(r['hi'])}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    args = ap.parse_args(argv)
    cfg = MODES[args.mode]
    d, v2d, name = cfg["dir"], cfg["v2"], cfg["name"]
    v3 = read(d / f"lift_{name}_v3.csv")
    v2 = {(r["target"], r["row_id"]): r for r in read(v2d / f"lift_{name}_v2.csv")}
    targets = list(dict.fromkeys(r["target"] for r in v3))
    kd3 = read(d / "key_deltas.csv")
    kd2 = {(r["target"], r["text_variant"], r["comparison"], r["metric"]): r for r in read(v2d / "key_deltas.csv")}
    ld3 = read(d / f"lift_{name}_v3_deltas.csv")
    ld2 = {(r["target"], r["comparison"], r["metric"]): r for r in read(v2d / f"lift_{name}_v2_deltas.csv")}
    sim = read(d / "similarity_stats.csv")
    cvw3 = json.loads((d / "cv_weights.json").read_text())
    cvw2 = json.loads((v2d / "cv_weights.json").read_text())
    checks = json.loads((d / "checks.json").read_text())
    manifest = json.loads((d / "run_manifest.json").read_text())
    me = checks["must_equal"]

    out = [f"# {cfg['title']}: standardised late fusion (W11 Part A)", "",
           "Produced by `scripts/eval_v2/lift_v2.py --fusion-norm zscore --no-probe` (handover "
           "`docs/handovers/HANDOVER_W11_standardised_fusion_and_relations.md`, Part A); this README by "
           "`scripts/w11/readme_a.py`. Everything is as in eval-v2 (`" + str(v2d.relative_to(REPO)) + "/`): pools, "
           f"labels, N, held-out KG columns, text slot {cfg['text']} (main) and the released text (sensitivity), "
           "the weight grid (step 0.25), the inner criterion (NCC accuracy), the folds and seeds, the bootstrap "
           f"({manifest['bootstrap_resamples']} resamples of the fixed predictions, `default_rng(0)`, the same "
           "resamples for every row of a target) and the chance marks.", "",
           "**The one change.** Before every late fusion (the rows `t_i`, `t_i_v`, `t_i_v_a`, `late_all`, all 31 "
           "uniform subsets, and the nested-CV `late_all_cv`), each modality's cosine-similarity matrix is "
           "standardised over the target's pool with `standardise_similarity` (`plots/embedding_projections.py`): "
           "mean and standard deviation (ddof = 0) over the n(n-1) off-diagonal entries, then `(S - mean) / std`. "
           "The nested CV standardises each matrix once over the target's pool and slices it for the folds; the "
           "statistics use no labels. Single modalities, the majority row and early fusion do not change "
           "(standardisation is affine with a positive scale per matrix). The diagonal never enters a score: "
           "`ncc_sim_loo_predict` subtracts `S[i, i]` and the nested-CV scorer only reads training columns of test "
           "rows.", "",
           "**The linear probe is not re-run**: `probe_lr.csv` and `probe_lr_deltas.csv` of `"
           + str(v2d.relative_to(REPO)) + "/` remain the source of Table `tab:probe`.", "",
           "## Similarity statistics per target (off-diagonal mean and standard deviation, year-masked text)", ""]
    rows = []
    for t in targets:
        for r in sim:
            if r["target"] == t and r["text_variant"] == "masked":
                rows.append([t, r["n"], SLOT_NAMES.get(r["slot"], r["slot"]), f"{float(r['mean_offdiag']):.3f}",
                             f"{float(r['std_offdiag']):.3f}"])
    out += [table(["Target", "N", "Modality", "Mean", "Std"], rows), "",
            "The released (unmasked) text slot: `similarity_stats.csv`, `text_variant = unmasked`.", "",
            "## Lift table v3 next to v2 (NCC, year-masked text)", "",
            "Accuracy and macro-F1 in %, 95% bootstrap intervals. Rows that do not involve a multi-modality late "
            "fusion are identical to v2 (must-equal check) and are shown once.", ""]
    for t in targets:
        rows = []
        for r in (x for x in v3 if x["target"] == t):
            o = v2[(t, r["row_id"])]
            late = r["row_id"] in LATE_ROWS
            rows.append([ROW_NAMES[r["row_id"]], cell(r, "acc"), f1(o["acc"]) if late else "=",
                         cell(r, "mf1"), f1(o["mf1"]) if late else "=",
                         "" if r["above_uniform_acc"] == "" else f"{r['above_uniform_acc']}/{r['above_uniform_mf1']}"])
        n = next(x["n"] for x in v3 if x["target"] == t)
        k = next(x["n_classes"] for x in v3 if x["target"] == t)
        out += [f"**{t}** (N = {n}, {k} classes)", "",
                table(["Row", "Acc v3", "Acc v2", "Macro-F1 v3", "Macro-F1 v2", "Above uniform v3 (acc/mF1)"], rows), ""]

    out += ["## Paired differences of the lift table (v3, v2 value after the slash)", ""]
    for t in targets:
        rows = []
        for metric in ("acc", "mf1"):
            for r in (x for x in ld3 if x["target"] == t and x["metric"] == metric):
                o = ld2.get((t, r["comparison"], metric))
                rows.append([r["comparison"], metric, delta_cell(r) + (f" / {float(o['delta']):+.1f}" if o else "")])
        out += [f"**{t}**", "", table(["Comparison", "Metric", "Δ v3 [95%] / Δ v2"], rows), ""]

    out += ["## Key deltas (uniform late fusion, year-masked text)", "",
            "Difference in points with the 95% paired-bootstrap interval; the eval-v2 value after the slash where "
            "eval-v2 reported the pair. T text, I image, V video, A audio, K KG.", ""]
    for t in targets:
        rows = []
        for r in (x for x in kd3 if x["target"] == t and x["text_variant"] == "masked" and x["metric"] == "acc"):
            f = next(x for x in kd3 if x["target"] == t and x["text_variant"] == "masked" and x["metric"] == "mf1"
                     and x["comparison"] == r["comparison"])
            oa, of = kd2.get((t, "masked", r["comparison"], "acc")), kd2.get((t, "masked", r["comparison"], "mf1"))
            rows.append([r["comparison"], r["label"], delta_cell(r) + (f" / {float(oa['delta']):+.1f}" if oa else ""),
                         delta_cell(f) + (f" / {float(of['delta']):+.1f}" if of else "")])
        out += [f"**{t}**", "", table(["Comparison", "Label", "Δ acc v3 / v2", "Δ macro-F1 v3 / v2"], rows), ""]

    out += ["## Nested-CV weights per outer fold (`late_all_cv`, year-masked text)", "",
            "Slots in the order of the row; weights on the simplex, step 0.25, chosen by inner 3-fold NCC accuracy.", ""]
    for t in targets:
        c3, c2 = cvw3[t]["masked"]["late_all_cv"], cvw2[t]["masked"]["late_all_cv"]
        slots = [SLOT_NAMES.get(s, "Text" if s.startswith(("text", "bio")) else s) for s in c3["slots"]]
        rows = [[str(i), " / ".join(f"{w:.2f}" for w in w3), f"{100 * a3:.1f}", " / ".join(f"{w:.2f}" for w in w2),
                 f"{100 * a2:.1f}"]
                for i, (w3, a3, w2, a2) in enumerate(zip(c3["fold_weights"], c3["fold_acc"], c2["fold_weights"],
                                                         c2["fold_acc"]))]
        out += [f"**{t}** ({', '.join(slots)})", "",
                table(["Fold", "Weights v3", "Fold acc v3", "Weights v2", "Fold acc v2"], rows), ""]

    ch = me["zscore_vs_v2"]["late_rows_changed_predictions"]
    out += ["## Changed predictions (v3 against v2, year-masked text)", "",
            table(["Target", "Row", "Changed predictions"],
                  [[k.split("/")[0], row, str(v)] for k, rows_ in ch.items() if k.endswith("/masked")
                   for row, v in rows_.items() if row in LATE_ROWS]), "",
            "All 26 multi-modality subsets: `checks.json`, `must_equal.zscore_vs_v2.late_rows_changed_predictions`.", ""]

    none_files = me["none_vs_v2"]["files"]
    out += ["## Checks (`checks.json`)", "",
            f"- **Must equal, `--fusion-norm none`:** the run is repeated with raw fusion (in a temporary folder, "
            f"before the zscore run) and {len(none_files)} NCC files equal `{me['none_vs_v2']['compared_with']}/` "
            f"byte for byte (`predictions_ncc.csv.gz` decompressed): "
            + ", ".join(f"`{f}` {'yes' if v['ok'] else 'NO'}" for f, v in none_files.items()) + ".",
            f"- **Must equal, `--fusion-norm zscore`:** the majority, single-modality, early-fusion and one-modality "
            f"subset predictions equal eval-v2 entity by entity for both text variants, and so do their lift and "
            f"subset lines: {'yes' if me['zscore_vs_v2']['ok'] else 'NO'}.",
            f"- Pool equals the committed pool ({checks['pool']['n_pool']}) and N per target as expected: "
            f"{'yes' if checks['pool']['pool_equals_committed'] and all(v['ok'] for v in checks['pool'].values() if isinstance(v, dict)) else 'NO'}.",
            "- One-modality subsets equal the single rows, and T+I, T+I+V, T+I+V+A, T+I+V+A+K equal `t_i`, "
            "`t_i_v`, `t_i_v_a`, `late_all`: "
            f"{'yes' if all(v['ok'] for t in checks['subset_consistency'].values() for v in t.values()) else 'NO'}.",
            f"- No NaN: {'yes' if checks['no_nan']['ok'] else 'NO'}."]
    if "no_sensitive_fields" in checks:
        out.append(f"- No gender or occupation field in any output: {'yes' if checks['no_sensitive_fields']['ok'] else 'NO'}.")
    out += [f"- Overall: {'PASS' if checks['ok'] else 'FAIL'}.", "",
            "## Files", "",
            f"- `lift_{name}_v3.csv` (year-masked text, paper layout, chance columns), `lift_{name}_v3_unmasked.csv` "
            f"(released text), `lift_{name}_v3_deltas.csv`, `lift_{name}_v3_unmasked_deltas.csv`.",
            "- `all_subsets.csv` (31 uniform late-fusion subsets per target and text variant), `key_deltas.csv` "
            "(the eval-v2 pairs plus the W11 pairs: leave one out of all five and of T+I+V+A, T+I+V+A+K and T+I+V+A "
            "against each single modality, video and image added to T, T+A and T+A+K).",
            "- `similarity_stats.csv`, `class_distribution.csv`" + (", `class_distribution_pool.csv`"
                                                                   if args.mode == "persons" else "")
            + ", `predictions_ncc.csv.gz`, `cv_weights.json`, `checks.json`, `run_manifest.json`.", ""]
    (d / "README.md").write_text("\n".join(out))
    print(f"wrote {d / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
