"""Write embeddings_manifest.json: path, size, SHA-256, rows and columns of every v1.2 embedding file.

Parquet files list their rows and columns, HDF5 files the shape of every
dataset per group. The smoke-test directory (``kg_smoke/``) is skipped.

    python -m scripts.v12.embeddings_manifest --dir embeddings_output/v1.2 \
        --out results/v12_merge/embeddings_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.v12.build_kg_v12 import sha256  # noqa: E402

SKIP_DIRS = {"kg_smoke"}


def describe(path: Path) -> dict:
    entry = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if path.suffix == ".parquet":
        meta = pq.read_metadata(path)
        entry["rows"] = meta.num_rows
        entry["columns"] = meta.schema.to_arrow_schema().names
    elif path.suffix == ".h5":
        import h5py

        with h5py.File(str(path), "r") as hf:
            entry["groups"] = {
                name: {ds: list(hf[name][ds].shape) for ds in hf[name]} for name in hf
            }
    return entry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, default=Path("embeddings_output/v1.2"))
    ap.add_argument("--out", type=Path, default=Path("results/v12_merge/embeddings_manifest.json"))
    args = ap.parse_args(argv)

    files = {}
    for path in sorted(args.dir.rglob("*")):
        rel = path.relative_to(args.dir)
        if not path.is_file() or rel.parts[0] in SKIP_DIRS:
            continue
        files[str(rel)] = describe(path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"dir": str(args.dir), "files": files}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(files)} files -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
