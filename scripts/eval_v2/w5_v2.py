#!/usr/bin/env python3
"""eval-v2 Part C.2: W5 part (c), result stability over split halves, on the year-masked text
(docs/handovers/HANDOVER_eval_v2.md). Part (a) is unchanged and not re-run.

``scripts/analysis/w5_seed_sensitivity.stability()`` is called unchanged with the text slot set to
``text_avg_yearmasked`` (``results/v12_merge/analysis_inputs_v2/``). Its built-in check compares the full-pool
predictions with a W3-style directory; here that directory is assembled from the Part B masked outputs
(``results/w3_v2/predictions_ncc.csv.gz``, ``lift_movies_v2.csv``). The same run with the released text must reproduce
``results/w5/stability_*.csv`` byte for byte. Writes ``results/w5_v2/``.

W11 Part A: ``--fusion-norm none|zscore`` (default ``zscore``, written to ``results/w5_v3/``). ``zscore`` standardises
each similarity matrix over each half (and over the full pool) before ``late_all``; the full-pool check then uses
``results/w3_v3/``. Before the zscore run the masked run is repeated with ``none`` and must equal ``results/w5_v2/``
byte for byte; with zscore every value that involves single modalities only (``stability_ranks.csv``,
``stability_summary.csv`` and the single-modality rows of ``stability_halves.csv``) must equal it too.

    python3 -m scripts.eval_v2.w5_v2 --fusion-norm none --out-dir results/w5_v2
    python3 -m scripts.eval_v2.w5_v2                        # W11: results/w5_v3
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import platform
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import lift_table as lt  # noqa: E402
from scripts.analysis import w5_seed_sensitivity as w5  # noqa: E402

log = logging.getLogger("w5_v2")

HALVES_HEADER = ("target", "row", "metric", "full", "mean_half", "p2.5", "p97.5")
RANKS_HEADER = ("target", "split", "tau", "best_A", "best_B", "same_best", "n_A", "n_B")


def w3_style_dir(w3v2: Path, w3: Path, dest: Path, lift_name: str = "lift_movies_v2.csv") -> None:
    """``pool.csv``, ``lift_movies.csv`` and ``predictions/<target>__<row>.csv`` of the masked Part B run."""
    (dest / "predictions").mkdir(parents=True)
    shutil.copy(w3 / "pool.csv", dest / "pool.csv")
    shutil.copy(w3v2 / lift_name, dest / "lift_movies.csv")
    rows = defaultdict(list)
    with gzip.open(w3v2 / "predictions_ncc.csv.gz", "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["text_variant"] == "masked":
                rows[r["target"]].append(r)
    for target, rs in rows.items():
        for row in w5.STABILITY_ROWS:
            lt.write_csv(dest / "predictions" / f"{target}__{row.row_id}.csv", ("entity_id", "y_true", "y_pred"),
                         [(r["entity_id"], r["y_true"], r[row.row_id]) for r in rs])


def run_variant(args, text_column: str, w3_dir: Path) -> Dict:
    a = argparse.Namespace(**vars(args))
    a.w3_dir = w3_dir
    if text_column != "text_avg":
        import pyarrow as pa
        import pyarrow.parquet as pq

        t = pq.read_table(args.table)
        t = t.drop(["text_avg"]).append_column("text_avg", t.column(text_column))
        tmp = Path(tempfile.mkdtemp()) / "table.parquet"
        pq.write_table(t, tmp)
        a.table = tmp
    targets, pool_check = w5.w3_inputs(a)
    pool_check["ok"] = all(v["ok"] for v in pool_check.values())
    stab = w5.stability(a, targets)
    return {"stab": stab, "pool_check": pool_check}


def csv_lines(header, rows) -> str:
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def readme(masked: Dict, released_summary: Dict, c: Dict, splits: int) -> str:
    lines = ["# W5 part (c) on the year-masked text (eval-v2 Part C.2)", "",
             "Produced by `scripts/eval_v2/w5_v2.py` (handover `docs/handovers/HANDOVER_eval_v2.md`, Part C): "
             "`stability()` of `scripts/analysis/w5_seed_sensitivity.py`, unchanged, with the text slot "
             "`text_avg_yearmasked` (`results/v12_merge/analysis_inputs_v2/`). Same pools, labels, N, held-out KG, "
             f"rows (`kg`, `text`, `image`, `video`, `audio`, `late_all`) and R = {splits} stratified split halves "
             "(`StratifiedKFold(n_splits=2, shuffle=True, random_state=r)`) as `results/w5/`. Part (a) is unchanged "
             "and not re-run.", "",
             "## Summary (masked text; released text from `results/w5/stability_summary.csv` in brackets)", "",
             "| target | N | median tau | mean tau | same best (share) | best (full pool, mF1) | share tau < 0 |",
             "|---|---|---|---|---|---|---|"]
    for s in masked["summary"]:
        r = released_summary[s[0]]
        lines.append(f"| {s[0]} | {s[1]} | {s[4]} [{r['median_tau']}] | {s[5]} [{r['mean_tau']}] | {s[6]} "
                     f"[{r['share_same_best']}] | {s[7]} [{r['best_single_full_pool']}] | {s[9]} "
                     f"[{r['share_tau_negative']}] |")
    lines += ["", "## Text rows over the half-runs (masked)", "",
              "| target | row | metric | full pool | mean over halves | p2.5 | p97.5 |", "|---|---|---|---|---|---|---|"]
    for h in masked["halves"]:
        if h[1] in ("text", "late_all"):
            lines.append("| " + " | ".join(str(x) for x in h) + " |")
    lines += ["", "## Checks (`checks.json`)", "",
              f"- Pool, movies and labels equal `results/w3/`: {'yes' if c['w3_pool_and_labels']['ok'] else 'NO'}.",
              f"- Full-pool masked predictions equal the Part B masked predictions (`results/w3_v2/`) and its metrics "
              f"equal `lift_movies_v2.csv`: {'yes' if c['full_pool_predictions']['ok'] else 'NO'}.",
              f"- Every half holds every class: {'yes' if c['halves_have_all_classes']['ok'] else 'NO'}.",
              f"- With the released text, `stability_halves.csv`, `stability_ranks.csv` and `stability_summary.csv` "
              f"equal `results/w5/` byte for byte: {'yes' if c['released_text_reproduces_w5']['ok'] else 'NO'}.", "",
              "## Files", "",
              "- `stability_halves.csv`, `stability_ranks.csv`, `stability_summary.csv` (the W5 layout, masked text); "
              "`checks.json`; `run_manifest.json`.", ""]
    return "\n".join(lines)


FILES = ("stability_halves.csv", "stability_ranks.csv", "stability_summary.csv")


def masked_run(args, w3v2: Path, lift_name: str, fusion_norm: str) -> Dict:
    a = argparse.Namespace(**vars(args))
    a.fusion_norm = fusion_norm
    with tempfile.TemporaryDirectory() as tmp:
        w3m = Path(tmp) / "w3_masked"
        w3_style_dir(w3v2, args.w3_dir, w3m, lift_name)
        return run_variant(a, "text_avg_yearmasked", w3m)


def stab_texts(stab: Dict) -> Dict[str, str]:
    return {"stability_halves.csv": csv_lines(HALVES_HEADER, stab["halves"]),
            "stability_ranks.csv": csv_lines(RANKS_HEADER, stab["ranks"]),
            "stability_summary.csv": csv_lines(w5.SUMMARY_HEADER, stab["summary"])}


def zscore_vs_v2(stab: Dict, v2_dir: Path) -> Dict:
    texts = stab_texts(stab)
    same = {f: texts[f] == (v2_dir / f).read_text() for f in ("stability_ranks.csv", "stability_summary.csv")}
    v2 = {(r["target"], r["row"], r["metric"]): r for r in w5.read_csv(v2_dir / "stability_halves.csv")}
    rows = {f"{h[0]}/{h[1]}/{h[2]}": [str(x) for x in h] == list(v2[(h[0], h[1], h[2])].values())
            for h in stab["halves"] if h[1] != "late_all"}
    return {"ok": all(same.values()) and all(rows.values()), "files_equal": same,
            "single_modality_halves_rows_equal": rows}


def readme_v3(ms: Dict, v2_dir: Path, c: Dict, splits: int) -> str:
    v2h = {(r["target"], r["row"], r["metric"]): r for r in w5.read_csv(v2_dir / "stability_halves.csv")}
    lines = ["# W5 part (c) with standardised late fusion (W11 Part A)", "",
             "Produced by `scripts/eval_v2/w5_v2.py --fusion-norm zscore` (handover "
             "`docs/handovers/HANDOVER_W11_standardised_fusion_and_relations.md`, Part A): as `results/w5_v2/` "
             f"(year-masked text, R = {splits} stratified split halves, same pools, labels and rows), except that "
             "`late_all` standardises each modality's similarity matrix over each half (and over the full pool for the "
             "`full` column) before the uniform average (`standardise_similarity` in "
             "`plots/embedding_projections.py`). Single-modality rows, ranks, tau and the best modality do not change "
             "(checked).", "",
             "## Summary (unchanged from v2)", "",
             "| target | N | median tau | mean tau | same best (share) | best (full pool, mF1) | share tau < 0 |",
             "|---|---|---|---|---|---|---|"]
    for s_ in ms["summary"]:
        lines.append(f"| {s_[0]} | {s_[1]} | {s_[4]} | {s_[5]} | {s_[6]} | {s_[7]} | {s_[9]} |")
    lines += ["", "## `late_all` over the half-runs: v3 next to v2", "",
              "| target | metric | full v3 | full v2 | mean half v3 | mean half v2 | p2.5–p97.5 v3 | p2.5–p97.5 v2 |",
              "|---|---|---|---|---|---|---|---|"]
    for h in ms["halves"]:
        if h[1] == "late_all":
            o = v2h[(h[0], h[1], h[2])]
            lines.append(f"| {h[0]} | {h[2]} | {h[3]} | {o['full']} | {h[4]} | {o['mean_half']} | {h[5]}–{h[6]} | "
                         f"{o['p2.5']}–{o['p97.5']} |")
    lines += ["", "## Single-modality rows (unchanged from v2)", "",
              "| target | row | metric | full pool | mean over halves | p2.5 | p97.5 |", "|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(x) for x in h) + " |" for h in ms["halves"] if h[1] != "late_all"]
    me = c["must_equal"]
    lines += ["", "## Checks (`checks.json`)", "",
              f"- With `--fusion-norm none`, the three files equal `results/w5_v2/` byte for byte: "
              f"{'yes' if me['none_vs_v2']['ok'] else 'NO'}.",
              f"- With `zscore`, `stability_ranks.csv`, `stability_summary.csv` and every single-modality row of "
              f"`stability_halves.csv` equal `results/w5_v2/`: {'yes' if me['zscore_vs_v2']['ok'] else 'NO'}.",
              f"- Pool, movies and labels equal `results/w3/`: {'yes' if c['w3_pool_and_labels']['ok'] else 'NO'}.",
              f"- Full-pool predictions equal `results/w3_v3/` (masked, standardised `late_all`) and its metrics equal "
              f"`lift_movies_v3.csv`: {'yes' if c['full_pool_predictions']['ok'] else 'NO'}.",
              f"- Every half holds every class: {'yes' if c['halves_have_all_classes']['ok'] else 'NO'}.", "",
              "## Files", "", "- `stability_halves.csv`, `stability_ranks.csv`, `stability_summary.csv`, `checks.json`, "
              "`run_manifest.json`.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=REPO / "results/v12_merge/analysis_inputs_v2/seed_movie_embeddings.parquet")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--language-labels", type=Path, default=REPO / "results/w3/labels/language_labels.csv")
    ap.add_argument("--w3-dir", type=Path, default=REPO / "results/w3")
    ap.add_argument("--w3v2-dir", type=Path, default=REPO / "results/w3_v2")
    ap.add_argument("--w3v3-dir", type=Path, default=REPO / "results/w3_v3")
    ap.add_argument("--w5-dir", type=Path, default=REPO / "results/w5")
    ap.add_argument("--v2-dir", type=Path, default=REPO / "results/w5_v2", help="zscore: must-equal reference")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--fusion-norm", choices=lt.ep.FUSION_NORMS, default="zscore")
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.out_dir is None:
        if args.fusion_norm == "none":
            ap.error("--fusion-norm none needs --out-dir (its default folder holds the committed v2 results)")
        args.out_dir = REPO / "results/w5_v3"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    zscore = args.fusion_norm != "none"

    if zscore:
        none = masked_run(args, args.w3v2_dir, "lift_movies_v2.csv", "none")
        texts = stab_texts(none["stab"])
        files = {f: texts[f] == (args.v2_dir / f).read_text() for f in FILES}
        none_check = {"ok": all(files.values()), "files": files, "compared_with": str(args.v2_dir.relative_to(REPO))}
        if not none_check["ok"]:
            (out / "checks.json").write_text(json.dumps({"ok": False, "must_equal": {"none_vs_v2": none_check}},
                                                        indent=2) + "\n")
            print("STOP: with --fusion-norm none the W5 outputs differ from", args.v2_dir, files)
            return 2
        log.info("W11: --fusion-norm none reproduces %s", args.v2_dir)
        masked = masked_run(args, args.w3v3_dir, "lift_movies_v3.csv", "zscore")
        ms = masked["stab"]
        for name, text in stab_texts(ms).items():
            (out / name).write_text(text)
        c = {"fusion_norm": args.fusion_norm, "w3_pool_and_labels": masked["pool_check"], **ms["checks"],
             "must_equal": {"none_vs_v2": none_check, "zscore_vs_v2": zscore_vs_v2(ms, args.v2_dir)}}
        c["ok"] = bool(c["w3_pool_and_labels"]["ok"] and c["full_pool_predictions"]["ok"]
                       and c["halves_have_all_classes"]["ok"] and all(v["ok"] for v in c["must_equal"].values()))
        (out / "checks.json").write_text(json.dumps(c, indent=2, default=str) + "\n")
        (out / "README.md").write_text(readme_v3(ms, args.v2_dir, c, args.splits), encoding="utf-8")
        repro = {}
    else:
        released = run_variant(args, "text_avg", args.w3_dir)
        rs = released["stab"]
        repro = {}
        for name, header, rows in (("stability_halves.csv", HALVES_HEADER, rs["halves"]),
                                   ("stability_ranks.csv", RANKS_HEADER, rs["ranks"]),
                                   ("stability_summary.csv", w5.SUMMARY_HEADER, rs["summary"])):
            repro[name] = csv_lines(header, rows) == (args.w5_dir / name).read_text()
        masked = masked_run(args, args.w3v2_dir, "lift_movies_v2.csv", "none")
        ms = masked["stab"]
        lt.write_csv(out / "stability_halves.csv", HALVES_HEADER, ms["halves"])
        lt.write_csv(out / "stability_ranks.csv", RANKS_HEADER, ms["ranks"])
        lt.write_csv(out / "stability_summary.csv", w5.SUMMARY_HEADER, ms["summary"])
        c = {"w3_pool_and_labels": masked["pool_check"], **ms["checks"],
             "released_text_reproduces_w5": {"ok": all(repro.values()), "files": repro,
                                             "released_pool_check": released["pool_check"]["ok"],
                                             "released_full_pool_predictions": rs["checks"]["full_pool_predictions"]["ok"]}}
        c["ok"] = bool(c["w3_pool_and_labels"]["ok"] and c["full_pool_predictions"]["ok"]
                       and c["halves_have_all_classes"]["ok"] and c["released_text_reproduces_w5"]["ok"])
        (out / "checks.json").write_text(json.dumps(c, indent=2, default=str) + "\n")
        rsum = {r["target"]: r for r in w5.read_csv(args.w5_dir / "stability_summary.csv")}
        (out / "README.md").write_text(readme(ms, rsum, c, args.splits), encoding="utf-8")

    import scipy
    import sklearn

    from scripts.v12.build_kg_v12 import git_commit, sha256
    from scripts.w7.manifest import rel

    w3x = args.w3v3_dir if zscore else args.w3v2_dir
    inputs = [args.table, args.kg, args.language_labels, args.w3_dir / "pool.csv",
              w3x / "predictions_ncc.csv.gz", w3x / ("lift_movies_v3.csv" if zscore else "lift_movies_v2.csv")]
    inputs += [args.v2_dir / n for n in FILES] if zscore else [args.w5_dir / n for n in repro]
    code = [Path(__file__), REPO / "scripts/analysis/w5_seed_sensitivity.py", REPO / "scripts/analysis/lift_table.py",
            REPO / "plots/embedding_projections.py"]
    m = {
        "task": ("eval-v2 part C.2: W5 part (c) on the year-masked text" if not zscore else
                 "W11 part A: W5 part (c) with standardised late fusion"),
        "fusion_norm": args.fusion_norm,
        "git_commit": git_commit(),
        "note": "git_commit is the parent commit; the code listed under code is committed together with these "
                "results (one commit per part)",
        "code": {rel(p): sha256(p) for p in code},
        "command": "python3 -m scripts.eval_v2.w5_v2 " + " ".join(argv or sys.argv[1:]),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in inputs],
        "outputs": sorted(p.name for p in out.iterdir() if p.name != "run_manifest.json"),
        "seeds": {"global": args.seed, "splits": list(range(args.splits))},
        "machine": "laptop", "gpu": "none", "started": started, "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scikit-learn": sklearn.__version__, "scipy": scipy.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps({"summary": ms["summary"], "reproduces_w5": repro}, indent=1, default=str))
    print("CHECKS:", "PASS" if c["ok"] else "FAIL", f"({time.time() - t0:.0f} s)")
    return 0 if c["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
