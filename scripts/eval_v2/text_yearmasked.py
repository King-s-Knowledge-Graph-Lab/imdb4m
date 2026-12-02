#!/usr/bin/env python3
"""eval-v2 Part A: year-masked text embeddings (docs/handovers/HANDOVER_eval_v2.md, decision #38).

Every embedded text (seed-movie abstracts, synopses, reviews and captions; person biographies) is scanned exactly as
in Step 6 (``embeddings.text_scanner.KGTextScanner``), each standalone year token is replaced by ``[YEAR]``
(``YEAR_RE``; ``SHORT_YEAR_RE`` for ``'97``-style years after a space or "("), and the texts are re-embedded with the
released settings (``embeddings.text_embedder.TextEmbedder``: BGE-large-EN v1.5, fp16, windows of at most 512
tokens with stride 64, mean pooling per text). The texts are held in memory only; no text is written.

Outputs:

* ``<out-dir>/text_embeddings.parquet`` and ``embeddings.h5``: the masked table, same columns, row names and order
  as the released text table, ``model_id`` = ``BAAI/bge-large-en-v1.5+yearmasked``; ``SHA256SUMS``;
* ``<inputs-dir>/seed_movie_embeddings.parquet``: the released analysis-input columns plus
  ``text_<source>_yearmasked`` and ``text_avg_yearmasked``; ``person_embeddings.parquet``: plus ``bio_yearmasked``
  (same per-entity aggregation as ``scripts/v12/export_analysis_inputs.py``);
* ``<inputs-dir>/yearmask_report.json`` (masked-token counts and shares, the parity check), ``README.md``,
  ``SHA256SUMS``, ``run_manifest.json``.

Checks (exit 1 if one fails): the scanned rows equal the released table's rows; re-embedding the unmasked texts of
200 rows per source reproduces the released vectors with cosine >= 0.99999; no masked text contains a year token;
the unmasked columns of the new analysis inputs equal the released ones.

    python -m scripts.eval_v2.text_yearmasked --released-dir embeddings_output/v1.2/text \\
        --out-dir embeddings_output/v1.2/text_yearmasked     # GPU; the venv of Step 6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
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

from embeddings.config import TEXT_BATCH_SIZE, TEXT_CHUNK_STRIDE, TEXT_MAX_TOKENS, TEXT_MODEL_ID  # noqa: E402
from embeddings.text_scanner import KGTextScanner, TextItem  # noqa: E402

YEAR_RE = re.compile(r"\b(18|19|20)\d{2}s?\b")
SHORT_YEAR_RE = re.compile(r"(?<=[\s(])'\d{2}s?\b")
TYPOGRAPHIC_SHORT_YEAR_RE = re.compile(r"(?<=[\s(])\u2019\d{2}s?\b")
PLACEHOLDER = "[YEAR]"
MODEL_SUFFIX = "+yearmasked"
SOURCES = ("abstract", "synopsis", "reviewBody", "caption", "bio")
MOVIE_SOURCES = ("abstract", "synopsis", "reviewBody", "caption")
PARITY_SAMPLE = 200
PARITY_MIN_COSINE = 0.99999


def mask_years(text: str) -> Tuple[str, int]:
    """``text`` with every standalone year token replaced by ``[YEAR]``, and the number of replacements."""
    text, n_long = YEAR_RE.subn(PLACEHOLDER, text)
    text, n_short = SHORT_YEAR_RE.subn(PLACEHOLDER, text)
    return text, n_long + n_short


def has_year_token(text: str) -> bool:
    return bool(YEAR_RE.search(text) or SHORT_YEAR_RE.search(text))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label(path: Path) -> str:
    path = Path(path).resolve()
    for base in (REPO, REPO.parent / "imdb4m_code"):
        if path.is_relative_to(base):
            return str(path.relative_to(base))
    return str(path)


def load_released(path: Path) -> Tuple[List[Dict], np.ndarray]:
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    meta = t.drop(["embedding"]).to_pylist()
    X = np.asarray(t.column("embedding").combine_chunks().flatten().to_numpy(), dtype=np.float32).reshape(t.num_rows, -1)
    return meta, X


def write_tables(items: Sequence[TextItem], X: np.ndarray, out_dir: Path, model_id: str) -> List[Path]:
    """The masked table in the released layout (``embeddings/storage.py``), with ``model_id`` set."""
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    X = np.ascontiguousarray(X, dtype=np.float32)
    table = pa.table({
        "entity_id": [it.entity_id for it in items], "kg_uri": [it.kg_uri for it in items],
        "source_url": [it.source_url for it in items], "filename": [it.filename for it in items],
        "model_id": [model_id] * len(items),
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1), type=pa.float32()), X.shape[1]),
    })
    pq_path = out_dir / "text_embeddings.parquet"
    pq.write_table(table, str(pq_path), compression="zstd")
    h5_path = out_dir / "embeddings.h5"
    if h5_path.exists():
        h5_path.unlink()
    now = datetime.now(timezone.utc).isoformat()
    with h5py.File(str(h5_path), "w") as hf:
        hf.attrs["created_at"] = now
        grp = hf.create_group("text")
        grp.create_dataset("embeddings", data=X, dtype="float32")
        str_dt = h5py.string_dtype(encoding="utf-8")
        for col in ("entity_id", "kg_uri", "source_url", "filename"):
            grp.create_dataset(col, data=[getattr(it, col) for it in items], dtype=str_dt)
        grp.attrs["model_id"] = model_id
        grp.attrs["embed_dim"] = X.shape[1]
        grp.attrs["count"] = len(items)
        grp.attrs["created_at"] = now
    return [pq_path, h5_path]


def write_sums(paths: Sequence[Path], out: Path) -> None:
    out.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in paths))


def embed(embedder, items: Sequence[TextItem]) -> Tuple[np.ndarray, Dict[str, int]]:
    vectors = {}
    for item, vec in embedder.embed(list(items)):
        vectors[item.filename] = vec
    if embedder.failures:
        raise RuntimeError(f"{len(embedder.failures)} texts failed: {embedder.failures[:3]}")
    windows = {f: n for f, (_, n) in embedder.window_counts.items()}
    return np.vstack([vectors[it.filename] for it in items]), windows


def export_inputs(masked_table: Path, released_inputs: Path, out_dir: Path) -> Dict:
    """The released analysis inputs plus the masked per-entity columns."""
    import pyarrow.parquet as pq

    from scripts.v12.export_analysis_inputs import build_table, summary, text_per_source, write

    masked = text_per_source(masked_table, (*MOVIE_SOURCES, "bio"))
    report = {}
    for name, new_cols in (
        ("seed_movie_embeddings.parquet",
         {**{f"text_{s}_yearmasked": masked[f"text_{s}"] for s in MOVIE_SOURCES},
          "text_avg_yearmasked": masked["text_avg"]}),
        ("person_embeddings.parquet", {"bio_yearmasked": masked["text_bio"]}),
    ):
        released = pq.read_table(released_inputs / name)
        ids = released.column("entity_id").to_pylist()
        extra = build_table(ids, new_cols)
        table = released
        for col in extra.column_names[1:]:
            table = table.append_column(col, extra.column(col))
        path = out_dir / name
        size = write(table, path)
        back = pq.read_table(path)
        same = all(back.column(c).equals(released.column(c)) for c in released.column_names)
        report[name] = {"bytes": size, **summary(table), "released_columns_identical": same,
                        "released_sha256": sha256(released_inputs / name)}
    return report


def text_avg_check(path: Path) -> Dict:
    from scripts.v12.export_analysis_inputs import check_text_avg
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    renamed = t.select(["entity_id", *(f"text_{s}_yearmasked" for s in MOVIE_SOURCES), "text_avg_yearmasked"])
    renamed = renamed.rename_columns(["entity_id", *(f"text_{s}" for s in MOVIE_SOURCES), "text_avg"])
    return check_text_avg(renamed, MOVIE_SOURCES)


README = """# Analysis inputs v2: year-masked text (eval-v2 Part A, decision #38)

Produced by `scripts/eval_v2/text_yearmasked.py` (handover `docs/handovers/HANDOVER_eval_v2.md`, Part A).

| File | Content |
|---|---|
| `seed_movie_embeddings.parquet` | the columns of `results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet` (unchanged), plus `text_abstract_yearmasked`, `text_synopsis_yearmasked`, `text_reviewBody_yearmasked`, `text_caption_yearmasked` and `text_avg_yearmasked` |
| `person_embeddings.parquet` | the columns of `results/v12_merge/analysis_inputs/person_embeddings.parquet` (unchanged), plus `bio_yearmasked` |
| `yearmask_report.json` | masked-token counts and shares per source, the parity check, the table checks |
| `SHA256SUMS` | checksums of the two tables; the masked embedding tables have their own `SHA256SUMS` in `embeddings_output/v1.2/text_yearmasked/` |

## Masking rule

In every embedded text, each standalone year token is replaced by `[YEAR]`: the regex `\\b(18|19|20)\\d{{2}}s?\\b`,
and `'\\d{{2}}s?\\b` when preceded by a space or "(" (`'97`, `'80s`). No other number is touched. The texts are the
Step 6 texts (`embeddings/text_scanner.py`: abstracts, synopses from the local, non-redistributed synopsis file,
both reviews, the captions of the seed movies' images, person biographies); no text is written to any output.

| Source | Texts | With a masked token | Share | Tokens replaced |
|---|---|---|---|---|
{share_rows}

Not covered by the rule (reported, not masked): {typographic} short years written with a typographic apostrophe
(`\u201997`) after a space or "(".

## Embedding

Re-embedded with the released settings (`embeddings/text_embedder.py`): `BAAI/bge-large-en-v1.5`, fp16, windows of
at most 512 tokens with stride 64, mean pooling per window and per text, L2-normalised; per entity and per
predicate as in Step 6 (`scripts/v12/export_analysis_inputs.py`: L2-normalise, mean per entity, re-normalise;
`text_avg_yearmasked` = equal-weight mean of the masked per-source vectors a movie has, re-normalised). The masked
table has the released row names and order and `model_id` = `BAAI/bge-large-en-v1.5+yearmasked`.

## Checks

- Re-embedding the **unmasked** texts of {parity_n} rows per source ({parity_total} rows) with the same code reproduces the
  released vectors: minimum cosine {parity_min:.7f} (threshold {parity_threshold}).
- No masked text contains a year token: {no_year}.
- The scanned rows equal the rows of the released text table ({rows} rows): {rows_ok}.
- The released columns of both analysis-input tables are unchanged: {released_ok}; `text_avg_yearmasked` equals the
  re-normalised mean of the masked per-source columns (max abs difference {avg_diff:.2e}).
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl")
    ap.add_argument("--synopsis", type=Path, default=REPO / "data/text/synopses/synopsis.json")
    ap.add_argument("--released-dir", type=Path, default=REPO / "embeddings_output/v1.2/text")
    ap.add_argument("--out-dir", type=Path, default=REPO / "embeddings_output/v1.2/text_yearmasked")
    ap.add_argument("--released-inputs", type=Path, default=REPO / "results/v12_merge/analysis_inputs")
    ap.add_argument("--inputs-dir", type=Path, default=REPO / "results/v12_merge/analysis_inputs_v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text-batch", type=int, default=TEXT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timings = {}

    items = list(KGTextScanner(args.kg, synopsis_path=args.synopsis).scan())
    timings["scan"] = round(time.time() - t0, 1)
    released_meta, released_X = load_released(args.released_dir / "text_embeddings.parquet")
    rows_ok = [(it.filename, it.entity_id, it.kg_uri, it.source_url) for it in items] == \
        [(m["filename"], m["entity_id"], m["kg_uri"], m["source_url"]) for m in released_meta]
    if not rows_ok:
        print("STOP: the scanned text rows differ from the released table")
        return 1
    released_model = {m["model_id"] for m in released_meta}

    masked_items, counts = [], defaultdict(Counter)
    for it in items:
        text, n = mask_years(it.text)
        c = counts[it.predicate]
        c["texts"] += 1
        c["texts_masked"] += n > 0
        c["tokens"] += n
        c["typographic_short_years_left"] += len(TYPOGRAPHIC_SHORT_YEAR_RE.findall(text))
        c["year_token_left"] += has_year_token(text)
        masked_items.append(TextItem(**{**it.__dict__, "text": text}))
    shares = {s: {**counts[s], "share_masked": counts[s]["texts_masked"] / counts[s]["texts"]} for s in SOURCES}

    from embeddings.text_embedder import TextEmbedder
    import torch
    import transformers

    embedder = TextEmbedder(device=args.device, batch_size=args.text_batch, local_files_only=True)
    rng = np.random.default_rng(args.seed)
    by_source = defaultdict(list)
    for k, it in enumerate(items):
        by_source[it.predicate].append(k)
    sample = sorted(int(k) for s in SOURCES for k in rng.choice(by_source[s], min(PARITY_SAMPLE, len(by_source[s])),
                                                              replace=False))
    t = time.time()
    X_par, _ = embed(embedder, [items[k] for k in sample])
    timings["parity_embedding"] = round(time.time() - t, 1)
    cos = np.sum(X_par * released_X[sample], axis=1) / (
        np.linalg.norm(X_par, axis=1) * np.linalg.norm(released_X[sample], axis=1))
    parity = {"rows_per_source": PARITY_SAMPLE, "rows": len(sample), "min_cosine": float(cos.min()),
              "min_cosine_by_source": {s: float(cos[[items[k].predicate == s for k in sample]].min()) for s in SOURCES},
              "rows_identical": int(np.sum(np.all(X_par == released_X[sample], axis=1))),
              "threshold": PARITY_MIN_COSINE, "ok": bool(cos.min() >= PARITY_MIN_COSINE)}
    print("parity:", json.dumps(parity))
    if not parity["ok"]:
        print("STOP: re-embedding the unmasked texts does not reproduce the released vectors")
        return 1

    t = time.time()
    X, windows = embed(embedder, masked_items)
    timings["masked_embedding"] = round(time.time() - t, 1)
    embedder.unload_model()
    model_id = TEXT_MODEL_ID + MODEL_SUFFIX
    tables = write_tables(masked_items, X, args.out_dir, model_id)
    write_sums(tables, args.out_dir / "SHA256SUMS")
    unchanged = [k for k, it in enumerate(items) if it.text == masked_items[k].text]
    unchanged_cos = np.sum(X[unchanged] * released_X[unchanged], axis=1)

    args.inputs_dir.mkdir(parents=True, exist_ok=True)
    inputs = export_inputs(tables[0], args.released_inputs, args.inputs_dir)
    avg = text_avg_check(args.inputs_dir / "seed_movie_embeddings.parquet")
    write_sums([args.inputs_dir / n for n in ("seed_movie_embeddings.parquet", "person_embeddings.parquet")],
               args.inputs_dir / "SHA256SUMS")
    no_year = all(c["year_token_left"] == 0 for c in counts.values())
    report = {
        "rule": {"year": YEAR_RE.pattern, "short_year": SHORT_YEAR_RE.pattern, "placeholder": PLACEHOLDER},
        "rows": len(items), "rows_equal_released": rows_ok, "released_model_id": sorted(released_model),
        "model_id": model_id,
        "masked_tokens_by_source": shares,
        "no_masked_text_contains_a_year_token": no_year,
        "parity_unmasked": parity,
        "texts_without_a_year_token": {"rows": len(unchanged), "min_cosine_to_released": float(unchanged_cos.min()),
                                       "rows_identical_to_released": int(np.sum(np.all(X[unchanged] == released_X[unchanged], axis=1)))},
        "token_windows": {s: int(sum(windows[it.filename] for it in masked_items if it.predicate == s)) for s in SOURCES},
        "tables": {p.name: {"path": label(p), "sha256": sha256(p), "bytes": p.stat().st_size} for p in tables},
        "analysis_inputs": inputs,
        "text_avg_yearmasked_check": avg,
        "timings_seconds": timings,
    }
    (args.inputs_dir / "yearmask_report.json").write_text(json.dumps(report, indent=2) + "\n")
    share_rows = "\n".join(f"| {s} | {shares[s]['texts']:,} | {shares[s]['texts_masked']:,} | "
                           f"{100 * shares[s]['share_masked']:.1f}% | {shares[s]['tokens']:,} |" for s in SOURCES)
    (args.inputs_dir / "README.md").write_text(README.format(
        share_rows=share_rows, typographic=sum(c["typographic_short_years_left"] for c in counts.values()),
        parity_n=PARITY_SAMPLE, parity_total=len(sample), parity_min=parity["min_cosine"],
        parity_threshold=PARITY_MIN_COSINE, no_year="yes" if no_year else "NO", rows=len(items),
        rows_ok="yes" if rows_ok else "NO",
        released_ok="yes" if all(v["released_columns_identical"] for v in inputs.values()) else "NO",
        avg_diff=avg["max_abs_difference"]))

    from scripts.v12.build_kg_v12 import git_commit
    manifest = {
        "task": "eval-v2 part A: year-masked text embeddings",
        "git_commit": git_commit(),
        "command": "python -m scripts.eval_v2.text_yearmasked " + " ".join(argv if argv is not None else sys.argv[1:]),
        "inputs": [{"path": label(p), "sha256": sha256(p)} for p in
                   (args.kg, args.released_dir / "text_embeddings.parquet",
                    args.released_inputs / "seed_movie_embeddings.parquet",
                    args.released_inputs / "person_embeddings.parquet")]
                  + [{"path": "data/text/synopses/synopsis.json (private, not redistributed)",
                      "sha256": sha256(args.synopsis)}],
        "outputs": [{"path": label(p), "sha256": sha256(p)} for p in
                    (*tables, args.inputs_dir / "seed_movie_embeddings.parquet",
                     args.inputs_dir / "person_embeddings.parquet")],
        "settings": {"model": TEXT_MODEL_ID, "dtype": "float16", "max_tokens": TEXT_MAX_TOKENS,
                     "stride": TEXT_CHUNK_STRIDE, "batch": args.text_batch, "device": args.device},
        "code": {label(Path(__file__)): sha256(Path(__file__))},
        "note": "git_commit is the parent commit; the code above is committed together with these results "
                "(one commit per part)",
        "seeds": {"global": args.seed, "parity_sample": args.seed},
        "machine": "laptop",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "transformers": transformers.__version__, "numpy": np.__version__},
    }
    (args.inputs_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ok = (rows_ok and parity["ok"] and no_year and avg["ok"]
          and all(v["released_columns_identical"] for v in inputs.values()))
    print(json.dumps({"masked_tokens_by_source": shares, "no_year": no_year, "inputs": {
        k: v["released_columns_identical"] for k, v in inputs.items()}, "text_avg": avg}, indent=1))
    print("CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
