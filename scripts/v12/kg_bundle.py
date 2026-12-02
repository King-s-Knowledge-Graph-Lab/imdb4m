#!/usr/bin/env python3
"""The RotatE bundle: workstation -> laptop, once, on a USB drive (merge handover, Section 8b, items 5-7).

The bundle is the part of embeddings_output/v1.2/kg/ the laptop needs, for each of the seven variants:
``<modality>_embeddings.parquet`` (IMDb entities), ``<modality>_pykeen_entities.parquet`` (all nodes),
``kg_rotate_models/<variant>/trained_model_state_dict.pt``, ``kg_rotate_models/<variant>/training_summary.json``
and ``kg_rotate_<variant>_manifest.json``; plus ``kg_rotate_runs.json``. The model file is
``trained_model_state_dict.pt`` because embeddings/kg_rotate.py exports the vectors from ``result.model`` after the
loss callback has restored the best-loss weights, and saves exactly that model as ``trained_model_state_dict.pt``
(``KGTrainingResult`` has no ``save_to_directory``); ``best-loss-model.pt`` is the callback's intermediate checkpoint
and is not in the bundle. ``embeddings.h5`` is not in the bundle either: the laptop rebuilds it from the Parquet
tables (``rebuild-h5``). ``rebuild-h5`` refuses tables whose rows are not in the writer's sort order, which the v1.2
tables are not since the country rename (results/country_rename/README.md).

    # workstation (scripts/runs/v12_export_bundle.sh)
    python -m scripts.v12.kg_bundle export --kg-dir embeddings_output/v1.2/kg --dest /media/usb/imdb4m_v12_kg_bundle \
        --manifest-out results/v12_merge/rotate/bundle_manifest.json --run-manifest results/v12_merge/rotate/run_manifest.json
    # laptop (scripts/runs/v12_import_bundle.sh)
    python -m scripts.v12.kg_bundle check-set --dir <bundle> --manifest <manifest from git>
    python -m scripts.v12.kg_bundle copy --src <bundle> --dest embeddings_output/v1.2/kg.import --manifest ...
    python -m scripts.v12.kg_bundle verify --dir embeddings_output/v1.2/kg.import --manifest ...
    python -m scripts.v12.kg_bundle rebuild-h5 --kg-dir embeddings_output/v1.2/kg --manifest ... --report ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from embeddings.kg_config import ALL_TRAINING_VARIANTS, VARIANT_TO_MODALITY  # noqa: E402

BUNDLE_DIRNAME = "imdb4m_v12_kg_bundle"
MODEL_FILE = "trained_model_state_dict.pt"
CHUNK = 8 * 1024 * 1024
H5_STRING_COLUMNS = ("entity_id", "kg_uri", "source_url", "filename")
H5_PYKEEN_COLUMNS = ("node_kind", "pykeen_label")


def bundle_files() -> List[str]:
    files = ["kg_rotate_runs.json"]
    for variant in ALL_TRAINING_VARIANTS:
        modality = VARIANT_TO_MODALITY[variant]
        files += [
            f"{modality}_embeddings.parquet",
            f"{modality}_pykeen_entities.parquet",
            f"kg_rotate_models/{variant}/{MODEL_FILE}",
            f"kg_rotate_models/{variant}/training_summary.json",
            f"kg_rotate_{variant.replace('-', '_')}_manifest.json",
        ]
    return sorted(files)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def copy_with_hash(src: Path, dst: Path) -> str:
    """Copy src to dst (through dst.part, fsync'd), returning the SHA-256 of the bytes read from src."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    h = hashlib.sha256()
    with open(src, "rb") as fin, open(part, "wb") as fout:
        for block in iter(lambda: fin.read(CHUNK), b""):
            h.update(block)
            fout.write(block)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(part, dst)
    return h.hexdigest()


def files_under(root: Path) -> List[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def load_manifest(path: Path) -> Dict[str, dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = {e["path"]: e for e in manifest["files"]}
    if sorted(entries) != bundle_files():
        raise SystemExit(f"{path}: the manifest does not list exactly the bundle files of kg_bundle.bundle_files()")
    return entries


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def set_problems(root: Path, entries: Dict[str, dict]) -> Dict[str, list]:
    present = set(files_under(root)) if root.is_dir() else set()
    expected = set(entries)
    wrong_size = sorted(p for p in expected & present if (root / p).stat().st_size != entries[p]["bytes"])
    return {"missing": sorted(expected - present), "extra": sorted(present - expected), "wrong_size": wrong_size}


def report_problems(problems: Dict[str, list]) -> bool:
    bad = False
    for kind, paths in problems.items():
        if paths:
            bad = True
            print(f"{kind} ({len(paths)}):", file=sys.stderr)
            for p in paths:
                print(f"  {p}", file=sys.stderr)
    return bad


def cmd_export(args) -> int:
    kg_dir, dest = args.kg_dir, args.dest
    files = bundle_files()
    missing = [f for f in files if not (kg_dir / f).is_file()]
    if missing:
        print("missing in " + str(kg_dir) + ":\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    if dest.exists() and any(dest.iterdir()):
        print(f"{dest} exists and is not empty; use an empty folder", file=sys.stderr)
        return 1
    total = sum((kg_dir / f).stat().st_size for f in files)
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    print(f"bundle: {len(files)} files, {total / 1e9:.2f} GB; free on the drive: {free / 1e9:.2f} GB")
    if free < total * 1.02:
        print("not enough free space on the drive", file=sys.stderr)
        return 1

    if not args.run_manifest.is_file():
        print(f"missing {args.run_manifest}: run scripts/runs/v12_rotate.sh first", file=sys.stderr)
        return 1
    run = json.loads(args.run_manifest.read_text(encoding="utf-8"))
    prefix = str(args.kg_dir).rstrip("/") + "/"
    recorded = {o["path"][len(prefix):]: o["sha256"] for o in run.get("outputs", []) if o["path"].startswith(prefix)}
    unrecorded = [f for f in files if f not in recorded]
    if unrecorded:
        print(f"not in {args.run_manifest} (outputs under {prefix}):\n  " + "\n  ".join(unrecorded), file=sys.stderr)
        return 1

    entries, mismatches = [], []
    for i, f in enumerate(files, 1):
        src = kg_dir / f
        print(f"[{i}/{len(files)}] {f} ({src.stat().st_size / 1e9:.2f} GB)", flush=True)
        digest = copy_with_hash(src, dest / f)
        if recorded[f] != digest:
            mismatches.append(f"{f}: source {digest}, run manifest {recorded[f]}")
        entries.append({"path": f, "bytes": src.stat().st_size, "sha256": digest})
    if mismatches:
        print("bundle files differ from results/v12_merge/rotate/run_manifest.json:\n  " + "\n  ".join(mismatches),
              file=sys.stderr)
        return 1

    print("verifying the copies on the drive ...", flush=True)
    bad = [e["path"] for e in entries if sha256(dest / e["path"]) != e["sha256"]]
    if bad:
        print("copies differ from the source:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1

    manifest = {
        "bundle": BUNDLE_DIRNAME,
        "source_dir": str(args.kg_dir),
        "model_file": MODEL_FILE,
        "git_commit": git_commit(),
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files_count": len(entries),
        "total_bytes": total,
        "checked_against": str(args.run_manifest),
        "files": entries,
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.manifest_out}: {len(entries)} files, {total / 1e9:.2f} GB, copies verified")
    return 0


def cmd_check_set(args) -> int:
    entries = load_manifest(args.manifest)
    if not args.dir.is_dir():
        print(f"{args.dir} is not a directory", file=sys.stderr)
        return 1
    if report_problems(set_problems(args.dir, entries)):
        return 1
    print(f"{args.dir}: all {len(entries)} bundle files present, no extra file, sizes as in the manifest")
    return 0


def cmd_copy(args) -> int:
    entries = load_manifest(args.manifest)
    for i, f in enumerate(sorted(entries), 1):
        print(f"[{i}/{len(entries)}] {f}", flush=True)
        copy_with_hash(args.src / f, args.dest / f)
    return 0


def cmd_verify(args) -> int:
    entries = load_manifest(args.manifest)
    problems = set_problems(args.dir, entries)
    checksum = []
    for f in sorted(set(entries) - set(problems["missing"]) - set(problems["wrong_size"])):
        if sha256(args.dir / f) != entries[f]["sha256"]:
            checksum.append(f)
    problems["checksum_mismatch"] = checksum
    if report_problems(problems):
        return 1
    print(f"{args.dir}: all {len(entries)} files match the manifest (SHA-256)")
    return 0


def read_parquet_table(path: Path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    emb = table.column("embedding").combine_chunks()
    X = np.asarray(emb.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(table.num_rows, -1)
    cols = {c: table.column(c).to_pylist() for c in table.column_names if c != "embedding"}
    return cols, X


def writer_order_break(path: Path) -> Optional[str]:
    """Where the table leaves the row order of embeddings/kg_storage.py (URI tables: entity_id; all-node tables:
    node_kind, entity_id, pykeen_label), or None if it is in that order."""
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    key = ["node_kind", "entity_id", "pykeen_label"] if "pykeen_label" in names else ["entity_id"]
    cols = pq.read_table(path, columns=key).to_pydict()
    rows = list(zip(*(cols[k] for k in key)))
    for i in range(1, len(rows)):
        if rows[i - 1] > rows[i]:
            return f"sorted by ({', '.join(key)}) up to row {i - 1}, then {rows[i - 1]} > {rows[i]}"
    return None


def rebuild_h5(kg_dir: Path, parquet_files: List[str], h5_path: Path) -> List[dict]:
    unsorted = {f: where for f in parquet_files if (where := writer_order_break(kg_dir / f))}
    if unsorted:
        raise SystemExit(
            "rebuild-h5 refused: these tables are not in the row order of embeddings/kg_storage.py:\n"
            + "".join(f"  {f}: {where}\n" for f, where in unsorted.items())
            + "The HDF5 writer re-sorts the rows, so the rebuilt embeddings.h5 would not match the tables row for "
            "row. Since the country rename (decision #33, results/country_rename/README.md) the v1.2 tables are out "
            "of that order on purpose: the 27 schema:countryOfOrigin nodes were renamed in place, keeping the row "
            "order, PyKEEN IDs and vectors, and embeddings.h5 was renamed in place in the same way "
            "(scripts/v12/rename_country_embeddings.py). Use that embeddings.h5 (its checksum is in "
            "results/v12_merge/embeddings_manifest.json); do not rebuild it from these tables."
        )
    print(f"rebuilding {h5_path} from {len(parquet_files)} Parquet tables", flush=True)
    from embeddings.kg_storage import (
        KGEmbeddingRecord,
        PyKEENEntityEmbeddingRecord,
        write_kg_hdf5,
        write_pykeen_entities_hdf5,
    )

    groups = []
    for f in parquet_files:
        cols, X = read_parquet_table(kg_dir / f)
        model_ids = sorted(set(cols["model_id"]))
        if len(model_ids) != 1:
            raise SystemExit(f"{f}: expected one model_id, found {model_ids}")
        stem = Path(f).stem
        if stem.endswith("_pykeen_entities"):
            group = stem
            records = [
                PyKEENEntityEmbeddingRecord(entity_id=e, kg_uri=u, source_url=s, filename=n, embedding=X[i],
                                            node_kind=k, pykeen_label=lab)
                for i, (e, u, s, n, k, lab) in enumerate(zip(cols["entity_id"], cols["kg_uri"], cols["source_url"],
                                                             cols["filename"], cols["node_kind"], cols["pykeen_label"]))
            ]
            write_pykeen_entities_hdf5(records, h5_path.parent, group, model_ids[0], filename=h5_path.name,
                                       overwrite_group=False, renormalize=False)
        else:
            group = stem[: -len("_embeddings")]
            records = [
                KGEmbeddingRecord(entity_id=e, kg_uri=u, source_url=s, filename=n, embedding=X[i])
                for i, (e, u, s, n) in enumerate(zip(cols["entity_id"], cols["kg_uri"], cols["source_url"],
                                                     cols["filename"]))
            ]
            write_kg_hdf5(records, h5_path.parent, group, model_ids[0], filename=h5_path.name,
                          overwrite_group=False, renormalize=False)
        print(f"  /{group}: {len(records)} rows from {f}", flush=True)
        groups.append({"group": group, "parquet": f})
        del records, cols, X
    return groups


def check_h5(kg_dir: Path, groups: List[dict], h5_path: Path) -> List[dict]:
    """Every group must hold the rows of its Parquet table, in the same order, with bit-identical vectors."""
    import h5py

    results = []
    with h5py.File(h5_path, "r") as hf:
        extra = sorted(set(hf.keys()) - {g["group"] for g in groups})
        results.append({"check": "no group without a Parquet table", "ok": not extra, "detail": extra})
        for g in groups:
            cols, X = read_parquet_table(kg_dir / g["parquet"])
            grp = hf[g["group"]]
            H = grp["embeddings"][:]
            detail = {"rows_parquet": int(X.shape[0]), "rows_h5": int(H.shape[0]), "dim": int(X.shape[1])}
            ok = H.shape == X.shape and np.array_equal(H, X)
            detail["vectors_identical"] = bool(ok)
            names = H5_STRING_COLUMNS + (H5_PYKEEN_COLUMNS if "node_kind" in cols else ())
            for name in names:
                same = grp[name].asstr()[:].tolist() == cols[name]
                detail[f"{name}_identical"] = same
                ok = ok and same
            same_model = grp.attrs["model_id"] == cols["model_id"][0] and int(grp.attrs["count"]) == X.shape[0]
            detail["model_id_and_count"] = bool(same_model)
            results.append({"check": f"/{g['group']} = {g['parquet']}", "ok": bool(ok and same_model), "detail": detail})
            del cols, X, H
    return results


def cmd_rebuild_h5(args) -> int:
    entries = load_manifest(args.manifest)
    parquet_files = sorted(f for f in entries if f.endswith(".parquet"))
    h5_path = args.kg_dir / "embeddings.h5"
    if h5_path.exists():
        print(f"{h5_path} exists; move it aside first", file=sys.stderr)
        return 1
    tmp = args.kg_dir / "embeddings.h5.tmp"
    tmp.unlink(missing_ok=True)
    groups = rebuild_h5(args.kg_dir, parquet_files, tmp)
    print("checking every group against its Parquet table", flush=True)
    results = check_h5(args.kg_dir, groups, tmp)
    ok = all(r["ok"] for r in results)
    if ok:
        os.replace(tmp, h5_path)
    report = {
        "h5": str(h5_path),
        "groups": len(groups),
        "all_checks_pass": ok,
        "bytes": h5_path.stat().st_size if ok else None,
        "sha256": sha256(h5_path) if ok else None,
        "checks": results,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(f"  {'pass' if r['ok'] else 'FAIL'}  {r['check']}")
    if not ok:
        print(f"HDF5 check failed; the file is left at {tmp}", file=sys.stderr)
        return 1
    print(f"wrote {h5_path}: {len(groups)} groups, all identical to their Parquet tables")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export", help="workstation: copy the bundle to the drive and write bundle_manifest.json")
    p.add_argument("--kg-dir", type=Path, default=Path("embeddings_output/v1.2/kg"))
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--manifest-out", type=Path, default=Path("results/v12_merge/rotate/bundle_manifest.json"))
    p.add_argument("--run-manifest", type=Path, default=Path("results/v12_merge/rotate/run_manifest.json"))
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("check-set", help="missing, extra or wrong-size files in a bundle directory")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.set_defaults(func=cmd_check_set)

    p = sub.add_parser("copy", help="copy the manifest's files from --src to --dest")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.set_defaults(func=cmd_copy)

    p = sub.add_parser("verify", help="set, sizes and SHA-256 of a directory against the manifest")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("rebuild-h5", help="rebuild <kg-dir>/embeddings.h5 from the Parquet tables and check it")
    p.add_argument("--kg-dir", type=Path, default=Path("embeddings_output/v1.2/kg"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    p.set_defaults(func=cmd_rebuild_h5)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
