#!/usr/bin/env python3
"""Appendix B (per-modality and per-text-predicate metrics) and Appendix C (UMAP / t-SNE figures) on the final
v1.2 inputs (HANDOVER_small_jobs, J5; W3 handover, Section 9).

Runs the appendix analysis of ``plots/embedding_projections.py`` (its metric, fusion, projection and plotting
functions, unchanged) on

* ``results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet`` (one row per seed movie, aggregated and
  L2-normalised; ``kg_full`` for the figures, ``kg_heldout_<target>`` for every metric that uses the KG);
* the labels of the W3 lift table: ``load_movie_labels`` on the v1.2 graph, with the language target from
  ``results/w3/labels/language_labels.csv`` (Wikidata P364);
* the individual poster embeddings (``embeddings_output/v1.2/image/image_embeddings.parquet``) for the
  intra-movie consistency figure.

The pool is the W3 pool (all five modalities and the four held-out variants); the per-predicate text rows use
every seed movie with that text; the nested-CV row is the eight-slot variant of the appendix (media, held-out
KG, four text predicates; W3 ``late_all_cv_textsplit``). Writes to ``results/w3/appendix/``:
``tab_fusion_metrics.tex`` (the layout of the paper's table, with the synopsis row), ``fusion_metrics.csv``,
``metrics.json``, ``fig_fusion_{decade,rating,genre}_{umap,tsne}.pdf``, ``fig_consistency_{umap,tsne}.pdf``,
``projections.npz``, ``checks.json`` and ``run_manifest.json``. Exits 1 unless the rows shared with the W3 lift
table equal it and N per target is the W3 N.

    python -m scripts.analysis.appendix_bc --image-raw <embeddings_output>/v1.2/image/image_embeddings.parquet
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import lift_table as lt  # noqa: E402

ep = lt.ep
log = logging.getLogger("appendix_bc")

TARGETS = lt.TARGETS
TEXT_SOURCES = lt.VERSIONS["v1.2"]["text_sources"]
TEXT_KEYS = tuple(f"text_{s}" for s in TEXT_SOURCES)
PCA_DIM = 256
LATE_WEIGHTS = {"fused_late": (1.0, 1.0, 1.0, 1.0, 1.0), "fused_late_wp": (2.0, 1.0, 1.0, 1.0, 1.0)}
CV = {"outer_folds": 5, "inner_folds": 3, "weight_step": 0.25}
EXPECTED_N = {"decade": 352, "rating": 325, "genre": 349, "language": 352}

ROWS = ("image", "video", "audio", "kg", *TEXT_KEYS, "text_avg", "fused",
        "fused_late", "fused_late_wp", "fused_late_cv")
DISPLAY = {
    "image": "Poster (CLIP)",
    "video": "Trailer (X-CLIP)",
    "audio": "Soundtrack (CLAP)",
    "kg": "KG (RotatE, held-out)",
    "text_abstract": "Text -- abstract (BGE)",
    "text_synopsis": "Text -- synopsis (BGE)",
    "text_reviewBody": "Text -- review body (BGE)",
    "text_caption": "Text -- caption (BGE)",
    "text_avg": "Text -- balanced avg. (BGE)",
    "fused": "Fused -- early (concat.)",
    "fused_late": "Fused -- late, uniform",
    "fused_late_wp": "Fused -- late, poster-weighted",
    "fused_late_cv": "Fused -- late, nested CV",
}
FIRST_BLOCK = ROWS.index("fused") + 1
# Appendix rows that are also rows of the W3 lift table (lift_movies.csv) or its eight-slot companion
# (late_all_cv_textsplit.csv, compared on the fold mean, as in the W3 v1.1 reproduction).
SHARED_W3 = {"image": "image", "video": "video", "audio": "audio", "kg": "kg", "text_avg": "text",
             "fused_late": "late_all"}
INFORMATIONAL_W3 = {"fused": "early_all"}


def load_labels(kg: Path, language_labels: Path, ids) -> Dict[str, Dict]:
    """The W3 v1.2 labels, plus ``name`` (the smallest ``schema:name``, for the figure legends)."""
    from rdflib import URIRef

    from scripts.utils.kg_io import load_kg

    graph = load_kg(kg)
    labels = ep.load_movie_labels(kg, graph=graph)
    for tt, lang in lt.load_language_labels(language_labels).items():
        labels.setdefault(tt, {})[lt.LANGUAGE_KEY_V12] = lang
    name = URIRef("http://schema.org/name")
    for tt in ids:
        names = sorted(str(o) for o in graph.objects(URIRef(f"https://www.imdb.com/title/{tt}/"), name))
        if names:
            labels.setdefault(tt, {})["name"] = names[0]
    return labels


def compute(table_ids, cols: Dict[str, Dict[str, np.ndarray]], labels: Dict[str, Dict], seed: int,
            fusion_norm: str = "none") -> Dict:
    """``fusion_norm`` applies to the late-fusion rows (``fused_late``, ``fused_late_wp``, ``fused_late_cv``) and
    the five-slot nested CV; with ``zscore`` the fixed-weight late rows carry the NCC accuracy only."""
    heldout = {t: f"kg_heldout_{t}" for t in TARGETS}
    pool = sorted(i for i in table_ids
                  if all(i in cols[k] for k in lt.POOL_COLUMNS) and all(i in cols[heldout[t]] for t in TARGETS))
    supervised = [i for i in pool if all(i in cols[k] for k in TEXT_KEYS)]
    fusion_ids = np.array(pool)
    mats = {m: lt.stack(cols[m], pool) for m in ("image", "video", "audio", "text_avg")}
    mats["kg"] = lt.stack(cols["kg_full"], pool)
    mats["fused"] = ep.concatenate_fusion(mats, pca_dim=PCA_DIM, seed=seed, modalities=ep.MODALITIES)
    heldout_mats = {t: lt.stack(cols[heldout[t]], pool) for t in TARGETS}
    label_fns = lt.LABEL_FNS_V12

    metrics: Dict[str, Dict[str, Dict]] = {r: {} for r in ROWS}
    five_slot_cv: Dict[str, Dict] = {}
    for target in TARGETS:
        keep, y = label_fns[target](list(pool), labels)
        idx = np.where(keep)[0]
        per = {m: mats[m] for m in ("image", "video", "audio", "text_avg")}
        per["kg"] = heldout_mats[target]
        for m in ("image", "video", "audio", "kg", "text_avg"):
            metrics[m][target] = ep.compute_metrics(per[m][idx], y, seed=seed)
        X = ep.concatenate_fusion(per, pca_dim=PCA_DIM, seed=seed, modalities=ep.MODALITIES)
        metrics["fused"][target] = ep.compute_metrics(X[idx], y, seed=seed)
        Xs = [per[m][idx] for m in ep.MODALITIES]
        for key, w in LATE_WEIGHTS.items():
            metrics[key][target] = ep.compute_late_fusion_metrics(Xs, y, seed=seed, weights=w,
                                                                  fusion_norm=fusion_norm)

        skeep, sy = label_fns[target](supervised, labels)
        sidx = np.where(skeep)[0]
        smats = [ep.restrict_to_ids(fusion_ids, per[m], supervised)[sidx] for m in ("image", "video", "audio", "kg")]
        smats += [lt.stack(cols[k], supervised)[sidx] for k in TEXT_KEYS]
        metrics["fused_late_cv"][target] = ep.compute_supervised_late_fusion_cv_metrics(
            smats, sy, modality_names=["image", "video", "audio", "kg", *TEXT_KEYS], seed=seed,
            fusion_norm=fusion_norm, **CV)

        r = ep.supervised_late_fusion_cv_predict(Xs, y, seed=seed, fusion_norm=fusion_norm, **CV)
        five_slot_cv[target] = {"n": int(len(y)), "acc_pooled": 100 * float(np.mean(r["pred"] == y)),
                                "fold_acc_mean": 100 * float(np.mean(r["fold_acc"]))}
        log.info("%s: N=%d, nested-CV N=%d", target, len(y), len(sy))

    for key in TEXT_KEYS:
        ids_text = sorted(cols[key])
        X_text = lt.stack(cols[key], ids_text)
        for target in TARGETS:
            keep, y = label_fns[target](ids_text, labels)
            metrics[key][target] = ep.compute_metrics(X_text[np.where(keep)[0]], y, seed=seed)
    return {"pool": pool, "supervised": supervised, "mats": mats, "metrics": metrics, "five_slot_cv": five_slot_cv}


def figures(res: Dict, labels: Dict[str, Dict], image_raw: Path, out_dir: Path, seed: int) -> Dict[str, np.ndarray]:
    fusion_ids = np.array(res["pool"])
    projections = {"umap": {}, "tsne": {}}
    for m in ep.FUSION_ORDER:
        X = res["mats"][m]
        log.info("Projecting %s (N=%d, D=%d)", m, *X.shape)
        projections["umap"][m] = ep.project_pca_umap(X, seed=seed)
        projections["tsne"][m] = ep.project_pca_tsne(X, seed=seed)
    for target, fn in (("decade", ep.decade_labels), ("rating", ep.rating_labels), ("genre", ep.genre_labels)):
        keep, y = fn(fusion_ids, labels)
        idx = np.where(keep)[0]
        if target == "decade":
            order = [d for d in ep.DECADE_COLORS if d in set(y)]
            palette = {d: ep.DECADE_COLORS[d] for d in order}
        elif target == "rating":
            order = [r for r in ep.RATING_ORDER if r in set(y)]
            palette = ep._ordinal_palette(order)
        else:
            order = [g for g in ep.TARGET_GENRES if g in set(y)] + sorted(set(y) - set(ep.TARGET_GENRES))
            palette = ep._categorical_palette(order, ordered=order)
        for method in ("umap", "tsne"):
            panels = {m: {"coords": projections[method][m][idx], "labels": y} for m in ep.FUSION_ORDER}
            ep.plot_fusion_grid(panels, out_dir / f"fig_fusion_{target}_{method}.pdf",
                                "UMAP" if method == "umap" else "t-SNE", palette, order)
    ids_raw, _, X_raw = ep.load_parquet_embeddings(image_raw)
    ep.plot_consistency(ids_raw, X_raw, top_n_movies=5, movie_labels=labels,
                        out_pdf_umap=out_dir / "fig_consistency_umap.pdf",
                        out_pdf_tsne=out_dir / "fig_consistency_tsne.pdf", seed=seed)
    out = {f"{method}_{m}": projections[method][m] for method in projections for m in ep.FUSION_ORDER}
    out["fusion_ids"] = fusion_ids
    return out


def cell(m: Dict, bold: bool) -> List[str]:
    if "ncc_acc" not in m:
        return ["--"] * 4
    ncc = f"{100 * m['ncc_acc']:.1f}\\%"
    if bold:
        ncc = f"\\textbf{{{ncc}}}"
    if "ncc_acc_std" in m:
        ncc += f" $\\pm$ {100 * m['ncc_acc_std']:.1f}"
    sil = f"{m['silhouette_cosine']:+.3f}" if "silhouette_cosine" in m else "--"
    ari = f"{m['ari_kmeans']:.3f}" if "ari_kmeans" in m else "--"
    return [str(m["n"]), ncc, sil, ari]


def write_table(metrics: Dict[str, Dict[str, Dict]], out_tex: Path) -> None:
    """The layout of the paper's ``tables/tab_fusion_metrics.tex``: two stacked panels, best NCC per target in
    bold (rounded to one decimal, ties all bold), a uniform-random row."""
    best = {t: max(round(100 * metrics[r][t]["ncc_acc"], 1) for r in ROWS if "ncc_acc" in metrics[r][t])
            for t in TARGETS}
    lines = [
        "% v1.2 results (generated by scripts/analysis/appendix_bc.py, results/w3/appendix/; the layout of the",
        "% paper's table: two stacked panels, best NCC per target in bold).",
        "{\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
    ]
    names = {"decade": "Decade", "rating": "Rating", "genre": "Genre", "language": "Language"}
    for p, pair in enumerate((("decade", "rating"), ("genre", "language"))):
        if p:
            lines += ["\\addlinespace[0.6em]", "\\midrule[\\heavyrulewidth]", "\\addlinespace[0.2em]"]
        lines.append(" & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{names[t]}}}" for t in pair) + " \\\\")
        lines.append(" & " + " & ".join("$N$ & NCC & silh. & ARI" for _ in pair) + " \\\\")
        lines.append("\\midrule")
        for i, r in enumerate(ROWS):
            if i == FIRST_BLOCK:
                lines.append("\\midrule")
            cells = []
            for t in pair:
                m = metrics[r][t]
                cells += cell(m, "ncc_acc" in m and round(100 * m["ncc_acc"], 1) == best[t])
            lines.append(DISPLAY[r] + " & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
        lines.append("Uniform random & " + " & ".join(
            f"-- & {100 * metrics['image'][t]['ncc_baseline']:.1f}\\% & -- & 0.000" for t in pair) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "}"]
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metrics_csv(metrics: Dict[str, Dict[str, Dict]], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("row", "target", "n", "n_classes", "ncc_acc", "ncc_acc_std", "silhouette_cosine", "ari"))
        for r in ROWS:
            for t in TARGETS:
                m = metrics[r][t]
                w.writerow((r, t, m.get("n"), m.get("n_classes"), lt.r4(100 * m["ncc_acc"]),
                            lt.r4(100 * m["ncc_acc_std"]) if "ncc_acc_std" in m else "",
                            lt.r4(m["silhouette_cosine"]) if "silhouette_cosine" in m else "",
                            lt.r4(m["ari_kmeans"]) if "ari_kmeans" in m else ""))


def read_csv(path: Path) -> List[Dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def checks(res: Dict, w3_dir: Path) -> Dict:
    metrics = res["metrics"]
    lift = {(r["target"], r["row_id"]): r for r in read_csv(w3_dir / "lift_movies.csv")}
    split = {r["target"]: r for r in read_csv(w3_dir / "late_all_cv_textsplit.csv")}
    shared, info = [], []
    for row, w3_row in {**SHARED_W3, **INFORMATIONAL_W3}.items():
        for t in TARGETS:
            m, w = metrics[row][t], lift[t, w3_row]
            acc = lt.r4(100 * m["ncc_acc"])
            entry = {"row": row, "w3_row": w3_row, "target": t, "n": m["n"], "w3_n": int(w["n"]),
                     "acc": acc, "w3_acc": float(w["acc"])}
            entry["equal"] = entry["n"] == entry["w3_n"] and acc == entry["w3_acc"]
            (shared if row in SHARED_W3 else info).append(entry)
    for t in TARGETS:
        m, w = metrics["fused_late_cv"][t], split[t]
        entry = {"row": "fused_late_cv", "w3_row": "late_all_cv_textsplit (fold mean)", "target": t, "n": m["n"],
                 "w3_n": int(w["n"]), "acc": lt.r4(100 * m["ncc_acc"]), "w3_acc": float(w["acc_fold_mean"]),
                 "std": lt.r4(100 * m["ncc_acc_std"]), "w3_std": float(w["acc_fold_std"])}
        entry["equal"] = (entry["n"] == entry["w3_n"] and entry["acc"] == entry["w3_acc"]
                          and entry["std"] == entry["w3_std"])
        shared.append(entry)
    five = []
    for t in TARGETS:
        f, w = res["five_slot_cv"][t], lift[t, "late_all_cv"]
        five.append({"target": t, "n": f["n"], "w3_n": int(w["n"]), "acc_pooled": lt.r4(f["acc_pooled"]),
                     "w3_acc": float(w["acc"]), "fold_acc_mean": lt.r4(f["fold_acc_mean"]),
                     "equal": f["n"] == int(w["n"]) and lt.r4(f["acc_pooled"]) == float(w["acc"])})
    n_pool = {t: metrics["image"][t]["n"] for t in TARGETS}
    n_rows = {r: {t: metrics[r][t]["n"] for t in TARGETS} for r in ROWS}
    pool_rows_n_ok = all(n_rows[r] == EXPECTED_N for r in ROWS if r not in TEXT_KEYS and r != "fused_late_cv")
    nan = [(r, t, k) for r in ROWS for t in TARGETS for k in ("ncc_acc", "silhouette_cosine", "ari_kmeans")
           if k in metrics[r][t] and not np.isfinite(metrics[r][t][k])]
    return {
        "pool": len(res["pool"]), "nested_cv_pool": len(res["supervised"]),
        "n_per_target": n_pool, "expected_n_per_target": EXPECTED_N, "pool_rows_n_ok": pool_rows_n_ok,
        "n_per_row": n_rows,
        "shared_rows_equal_w3": all(e["equal"] for e in shared), "shared_rows": shared,
        "early_fusion_vs_w3_early_all": info,
        "five_slot_nested_cv_vs_w3_late_all_cv": five,
        "no_nan": not nan, "nan": nan,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=REPO / "results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--language-labels", type=Path, default=REPO / "results/w3/labels/language_labels.csv")
    ap.add_argument("--image-raw", type=Path, default=REPO / "embeddings_output/v1.2/image/image_embeddings.parquet",
                    help="individual poster embeddings (consistency figure)")
    ap.add_argument("--w3-dir", type=Path, default=REPO / "results/w3")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w3/appendix")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    table_ids, cols = lt.load_table(args.table)
    labels = load_labels(args.kg, args.language_labels, table_ids)
    res = compute(table_ids, cols, labels, args.seed)
    metrics = res["metrics"]
    write_table(metrics, out / "tab_fusion_metrics.tex")
    write_metrics_csv(metrics, out / "fusion_metrics.csv")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    c = checks(res, args.w3_dir)
    (out / "checks.json").write_text(json.dumps(c, indent=2) + "\n")
    np.savez(out / "projections.npz", **figures(res, labels, args.image_raw, out, args.seed))

    import matplotlib
    import pyarrow
    import rdflib
    import sklearn
    import umap

    from scripts.v12.build_kg_v12 import git_commit, sha256
    from scripts.w7.manifest import rel

    inputs = [args.table, args.kg, args.language_labels, args.image_raw, args.w3_dir / "lift_movies.csv",
              args.w3_dir / "late_all_cv_textsplit.csv"]
    manifest = {
        "task": "small-jobs-j5-appendix-bc",
        "git_commit": git_commit(),
        "command": "python -m scripts.analysis.appendix_bc " + " ".join(argv or sys.argv[1:]),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in inputs],
        "outputs": sorted(p.name for p in out.iterdir() if p.name != "run_manifest.json"),
        "seeds": {"global": args.seed, "pca": args.seed, "kmeans": args.seed, "spectral": args.seed,
                  "cv": args.seed, "umap": args.seed, "tsne": args.seed},
        "pca_dim": PCA_DIM, "cv": CV,
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scikit-learn": sklearn.__version__, "umap-learn": umap.__version__,
                             "matplotlib": matplotlib.__version__, "rdflib": rdflib.__version__,
                             "pyarrow": pyarrow.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ok = c["shared_rows_equal_w3"] and c["pool_rows_n_ok"] and c["no_nan"]
    print(json.dumps({k: c[k] for k in ("pool", "nested_cv_pool", "n_per_target", "shared_rows_equal_w3",
                                        "pool_rows_n_ok", "no_nan")}, indent=1))
    for e in c["shared_rows"]:
        if not e["equal"]:
            print("DIFFERS:", e)
    print("CHECKS:", "PASS" if ok else "FAIL", f"({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
