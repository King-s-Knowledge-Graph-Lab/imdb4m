#!/usr/bin/env python3
"""Rename the 27 country nodes in the trained RotatE artefacts; no retraining (country rename, Section 4).

    python -m scripts.v12.rename_country_embeddings --embed-dir embeddings_output/v1.2

For each of the seven variants, the URIRef table ``<modality>_embeddings.parquet`` and the all-node table
``<modality>_pykeen_entities.parquet`` get the new ``kg_uri`` (and ``pykeen_label``) of the 27 nodes, with
``entity_id`` and ``filename`` derived from it by the rule of ``embeddings/kg_rotate.py``
(``kg_<sha1(iri)[:16]>``). Row order, every other value and every vector are kept. ``kg/embeddings.h5`` gets the
same string changes in its 14 groups; its vector datasets are not touched.

Every file is written to a new file and swapped in with ``os.replace`` only after all checks pass, so a file that
is hard-linked elsewhere (the built Zenodo package) keeps its old content there. Before any change, each
variant's ``trained_model_state_dict.pt`` is checked against the all-node table: row ``i`` of the entity matrix
is the entity whose PyKEEN label has rank ``i`` among the variant's labels sorted as before the rename
(``TriplesFactory`` numbering). The PyKEEN IDs of the 27 nodes go to ``results/country_rename/pykeen_ids.csv``.
Results: the ``embeddings`` section of ``results/country_rename/checks.json``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from embeddings.kg_config import ALL_TRAINING_VARIANTS, VARIANT_TO_MODALITY  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402
from scripts.v12.rename_countries import load_mapping, update_checks  # noqa: E402

STRING_COLUMNS = ("entity_id", "kg_uri", "source_url", "filename", "model_id")
TMP_SUFFIX = ".country_rename.tmp"
CHUNK = 65536


def new_entity_id(iri: str) -> str:
    return f"kg_{hashlib.sha1(iri.encode('utf-8')).hexdigest()[:16]}"


def read_table(path: Path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    emb = table.column("embedding").combine_chunks()
    X = np.asarray(emb.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(table.num_rows, -1)
    return table, X


def label_column(table) -> str:
    return "pykeen_label" if "pykeen_label" in table.column_names else "kg_uri"


def writer_order(cols: dict) -> dict:
    """Is the table in the row order of embeddings/kg_storage.py (URI table: entity_id; all-node table:
    node_kind, entity_id, pykeen_label)?"""
    if "pykeen_label" in cols:
        keys = list(zip(cols["node_kind"], cols["entity_id"], cols["pykeen_label"]))
        name = "node_kind, entity_id, pykeen_label"
    else:
        keys, name = cols["entity_id"], "entity_id"
    return {"key": name, "sorted": keys == sorted(keys)}


def rename_table(src: Path, dst: Path, mapping: Dict[str, str]) -> dict:
    """Write ``src`` with the 27 nodes renamed to ``dst``; return the checks."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table, X_old = read_table(src)
    cols = {c: table.column(c).to_pylist() for c in table.column_names if c != "embedding"}
    n = table.num_rows
    lab = label_column(table)
    old_labels = list(cols[lab])
    rows = [i for i, u in enumerate(cols["kg_uri"]) if u in mapping]
    found = sorted({cols["kg_uri"][i] for i in rows})
    c: dict = {"rows": n, "label_column": lab, "old_labels_present_before": len(found),
               "rows_renamed": len(rows), "entity_ids_renamed": {}}
    existing_ids = set(cols["entity_id"])
    sorted_before = writer_order(cols)
    for i in rows:
        old_uri = cols["kg_uri"][i]
        new_uri = mapping[old_uri]
        if lab == "pykeen_label" and cols["pykeen_label"][i] != old_uri:
            raise SystemExit(f"{src.name}: row {i} pykeen_label {cols['pykeen_label'][i]} != kg_uri {old_uri}")
        if cols["entity_id"][i] != new_entity_id(old_uri) or cols["filename"][i] != f"kg_entity:{cols['entity_id'][i]}":
            raise SystemExit(f"{src.name}: row {i} entity_id/filename do not follow the kg_<sha1(kg_uri)> rule")
        nid = new_entity_id(new_uri)
        if nid in existing_ids:
            raise SystemExit(f"{src.name}: new entity_id {nid} of {new_uri} already exists")
        c["entity_ids_renamed"][cols["entity_id"][i]] = nid
        cols["kg_uri"][i] = new_uri
        cols["entity_id"][i] = nid
        cols["filename"][i] = f"kg_entity:{nid}"
        if lab == "pykeen_label":
            cols["pykeen_label"][i] = new_uri

    arrays = {}
    for name in table.column_names:
        arrays[name] = table.column("embedding") if name == "embedding" else pa.array(cols[name], type=pa.string())
    out = pa.table(arrays, schema=table.schema)
    pq.write_table(out, str(dst), compression="zstd")
    del table, out, arrays

    new_table, X_new = read_table(dst)
    new_cols = {c2: new_table.column(c2).to_pylist() for c2 in new_table.column_names if c2 != "embedding"}
    c["schema_unchanged"] = new_table.schema.equals(pq.read_schema(src), check_metadata=True)
    c["rows_unchanged"] = new_table.num_rows == n
    c["vectors_byte_identical_rowwise"] = X_new.shape == X_old.shape and all(
        np.array_equal(X_new[a:a + CHUNK].view(np.uint32), X_old[a:a + CHUNK].view(np.uint32))
        for a in range(0, n, CHUNK))
    del cols
    old_cols_reloaded = {c2: pq.read_table(src, columns=[c2]).column(c2).to_pylist()
                         for c2 in new_table.column_names if c2 != "embedding"}
    diff_rows = {k: [i for i in range(n) if new_cols[k][i] != old_cols_reloaded[k][i]] for k in new_cols}
    renamed_cols = {"entity_id", "kg_uri", "filename"} | ({"pykeen_label"} if lab == "pykeen_label" else set())
    c["only_the_27_rows_and_their_id_columns_changed"] = all(
        (diff_rows[k] == rows) if k in renamed_cols else not diff_rows[k] for k in new_cols)
    c["old_labels_absent_after"] = not (set(new_cols[lab]) & set(mapping))
    c["new_labels_present_after"] = len(set(new_cols[lab]) & set(mapping.values()))
    c["labels_unique_after"] = len(set(new_cols[lab])) == n
    c["entity_ids_unique_after"] = len(set(new_cols["entity_id"])) == n

    import pandas as pd

    old_index = pd.Index(old_labels)
    new_index = pd.Index(new_cols[lab])
    lookup = [mapping.get(x, x) for x in old_labels]
    pos = new_index.get_indexer(lookup)
    c["entities_compared_by_label"] = int((pos >= 0).sum())
    c["vectors_byte_identical_by_label"] = bool((pos >= 0).all() and old_index.is_unique and all(
        np.array_equal(X_new[pos[a:a + CHUNK]].view(np.uint32), X_old[a:a + CHUNK].view(np.uint32))
        for a in range(0, n, CHUNK)))
    c["renamed_rows_moved_by_label_lookup"] = int(sum(1 for i in rows if pos[i] != i))
    c["in_writer_sort_order_before"] = sorted_before
    c["in_writer_sort_order_after"] = writer_order(new_cols)
    c["ok"] = (c["old_labels_present_before"] == 27 and c["rows_renamed"] == 27 and c["schema_unchanged"]
               and c["rows_unchanged"] and c["vectors_byte_identical_rowwise"]
               and c["only_the_27_rows_and_their_id_columns_changed"] and c["old_labels_absent_after"]
               and c["new_labels_present_after"] == 27 and c["labels_unique_after"] and c["entity_ids_unique_after"]
               and c["entities_compared_by_label"] == n and c["vectors_byte_identical_by_label"])
    return c


def model_check(model_path: Path, table_path: Path, mapping: Dict[str, str], variant: str,
                trained_labels: Optional[Dict[str, str]] = None) -> tuple:
    """State-dict rows against the all-node table, under PyKEEN's sorted-label numbering (before the rename).
    ``trained_labels`` maps a label of the table back to the label it had in training (a later rename)."""
    import pyarrow.parquet as pq
    import torch

    t = pq.read_table(table_path, columns=["pykeen_label"])
    labels = t.column("pykeen_label").to_pylist()
    if trained_labels:
        labels = [trained_labels.get(x, x) for x in labels]
    _, X = read_table(table_path)
    order = sorted(range(len(labels)), key=lambda i: labels[i])
    sd = torch.load(model_path, map_location="cpu", mmap=True, weights_only=True)
    W = sd["entity_representations.0._embeddings.weight"].numpy()
    c = {"model_rows": int(W.shape[0]), "table_rows": len(labels)}
    ok = W.shape[0] == len(labels)
    max_err = None
    if ok:
        max_err = 0.0
        for start in range(0, len(order), 65536):
            ids = np.arange(start, min(start + 65536, len(order)))
            w = np.asarray(W[ids], dtype=np.float32)
            v = np.concatenate([w[:, 0::2], w[:, 1::2]], axis=1)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            max_err = max(max_err, float(np.abs(v - X[np.asarray(order)[ids]]).max()))
        ok = max_err < 1e-5
    c["max_abs_difference"] = max_err
    c["rows_match_sorted_old_labels"] = bool(ok)
    rank = {labels[i]: r for r, i in enumerate(order)}
    ids_rows = [(variant, old, mapping[old], rank[old]) for old in sorted(mapping) if old in rank]
    new_sorted = sorted(mapping.get(x, x) for x in labels)
    old_sorted = [labels[i] for i in order]
    moved = sum(1 for a, b in zip(old_sorted, new_sorted) if mapping.get(a, a) != b)
    c["ids_that_a_sort_of_the_new_labels_would_misassign"] = moved
    del sd, W, X
    return c, ids_rows


def rename_h5(src: Path, dst: Path, mapping: Dict[str, str], groups: List[dict]) -> dict:
    """Copy ``src`` to ``dst`` (new inode) and rewrite the string datasets of the renamed rows in place."""
    import h5py

    shutil.copyfile(src, dst)
    c: dict = {"groups": {}}
    with h5py.File(dst, "r+") as hf:
        for g in groups:
            grp = hf[g["group"]]
            uris = grp["kg_uri"].asstr()[:].tolist()
            rows = [i for i, u in enumerate(uris) if u in mapping]
            for i in rows:
                new_uri = mapping[uris[i]]
                nid = new_entity_id(new_uri)
                grp["kg_uri"][i] = new_uri
                grp["entity_id"][i] = nid
                grp["filename"][i] = f"kg_entity:{nid}"
                if "pykeen_label" in grp:
                    grp["pykeen_label"][i] = new_uri
            c["groups"][g["group"]] = {"rows_renamed": len(rows)}
    return c


def check_h5(old_h5: Path, new_h5: Path, groups: List[dict]) -> dict:
    """Each group: vectors byte-identical to the old file and to its renamed Parquet table; strings equal to it."""
    import h5py
    import pyarrow.parquet as pq

    out = {}
    with h5py.File(old_h5, "r") as ho, h5py.File(new_h5, "r") as hn:
        extra = sorted(set(hn.keys()) ^ set(ho.keys()))
        out["same_groups"] = not extra and sorted(hn.keys()) == sorted(g["group"] for g in groups)
        for g in groups:
            go, gn = ho[g["group"]], hn[g["group"]]
            table = pq.read_table(g["parquet_tmp"])
            emb = table.column("embedding").combine_chunks()
            X = np.asarray(emb.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(table.num_rows, -1)
            same_old = same_parquet = True
            for start in range(0, gn["embeddings"].shape[0], 65536):
                a = gn["embeddings"][start:start + 65536]
                same_old &= a.tobytes() == go["embeddings"][start:start + 65536].tobytes()
                same_parquet &= a.tobytes() == X[start:start + 65536].tobytes()
            d = {"vectors_identical_to_old_h5": bool(same_old), "vectors_identical_to_parquet": bool(same_parquet),
                 "datasets_unchanged": sorted(gn.keys()) == sorted(go.keys()),
                 "attrs_unchanged": {k: str(v) for k, v in gn.attrs.items()} == {k: str(v) for k, v in go.attrs.items()}}
            for name in gn.keys():
                if name == "embeddings":
                    continue
                d[f"{name}_identical_to_parquet"] = gn[name].asstr()[:].tolist() == table.column(name).to_pylist()
            d["model_id_and_count"] = (gn.attrs["model_id"] == table.column("model_id")[0].as_py()
                                       and int(gn.attrs["count"]) == table.num_rows)
            d["ok"] = all(v for v in d.values())
            out[g["group"]] = d
            del table, X
    out["ok"] = out["same_groups"] and all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed-dir", type=Path, default=REPO / "embeddings_output/v1.2")
    ap.add_argument("--mapping", type=Path, default=REPO / "results/country_rename/mapping.csv")
    ap.add_argument("--checks", type=Path, default=REPO / "results/country_rename/checks.json")
    ap.add_argument("--ids-out", type=Path, default=REPO / "results/country_rename/pykeen_ids.csv")
    args = ap.parse_args(argv)
    t0 = time.time()
    kg_dir = args.embed_dir / "kg"
    mapping = {str(k): str(v) for k, v in load_mapping(args.mapping).items()}

    report: dict = {"embed_dir": str(args.embed_dir), "variants": {}, "files": {}}
    ids_rows: list = []
    groups: list = []
    swaps: list = []
    ok = True
    for variant in ALL_TRAINING_VARIANTS:
        modality = VARIANT_TO_MODALITY[variant]
        v: dict = {}
        model = kg_dir / "kg_rotate_models" / variant / "trained_model_state_dict.pt"
        print(f"[{variant}] model rows vs table", flush=True)
        v["model"], rows = model_check(model, kg_dir / f"{modality}_pykeen_entities.parquet", mapping, variant)
        ids_rows += rows
        ok &= v["model"]["rows_match_sorted_old_labels"]
        for kind, stem in (("uri_table", f"{modality}_embeddings"), ("all_node_table", f"{modality}_pykeen_entities")):
            src = kg_dir / f"{stem}.parquet"
            dst = src.with_name(src.name + TMP_SUFFIX)
            print(f"[{variant}] {src.name}", flush=True)
            v[kind] = rename_table(src, dst, mapping)
            v[kind]["file"] = src.name
            ok &= v[kind]["ok"]
            swaps.append((dst, src))
            groups.append({"group": stem[: -len("_embeddings")] if kind == "uri_table" else stem, "parquet_tmp": dst})
        report["variants"][variant] = v

    with open(args.ids_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("variant", "old_label", "new_label", "pykeen_id"))
        w.writerows(ids_rows)

    h5 = kg_dir / "embeddings.h5"
    h5_tmp = h5.with_name(h5.name + TMP_SUFFIX)
    if ok:
        print("embeddings.h5: copy and rename", flush=True)
        report["h5_rename"] = rename_h5(h5, h5_tmp, mapping, groups)
        print("embeddings.h5: check", flush=True)
        report["h5_check"] = check_h5(h5, h5_tmp, groups)
        ok &= report["h5_check"]["ok"] and all(
            g["rows_renamed"] == 27 for g in report["h5_rename"]["groups"].values())
        swaps.append((h5_tmp, h5))

    report["ok"] = bool(ok)
    if ok:
        for dst, src in swaps:
            before = {"sha256": sha256(src), "bytes": src.stat().st_size, "hard_links": src.stat().st_nlink}
            os.replace(dst, src)
            report["files"][str(src.relative_to(args.embed_dir))] = {
                "before": before, "after": {"sha256": sha256(src), "bytes": src.stat().st_size}}
    else:
        print("checks failed: the temporary files are left next to the originals (*" + TMP_SUFFIX + ")")
    report["git_commit"] = git_commit()
    report["runtime_seconds"] = round(time.time() - t0, 1)
    update_checks(args.checks, "embeddings", report)
    for variant, v in report["variants"].items():
        print(variant, "model", v["model"]["rows_match_sorted_old_labels"], "uri", v["uri_table"]["ok"],
              "all", v["all_node_table"]["ok"])
    print("RENAME:", "PASS" if ok else "FAIL (no artefact was replaced)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
