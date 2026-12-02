#!/usr/bin/env python3
"""W10 Part D2: relabel the literal nodes of the seven RotatE variants; no retraining (the procedure of the country
rename, ``scripts/v12/rename_country_embeddings.py``).

    python -m scripts.w10.relabel_rotate --embed-dir embeddings_output/v1.2

Needs the markers ``mapping``, ``pseudonymise`` and ``graph``. A literal node of RotatE has the label
``literal:<datatype>:<language>:<sha1 of its N3>`` (``embeddings.kg_rotate._literal_label``) and the entity ID
``literal_<sha1(label)[:16]>``. For every original of the mapping, the row of its label in each variant's all-node
table ``<modality>_pykeen_entities.parquet`` gets the label of the new literal, the new entity ID and the filename
``kg_entity:<entity ID>``; row order, every other value and every vector are kept. The URI tables
``<modality>_embeddings.parquet`` hold no literal and are only checked. The 7 ``*_pykeen_entities`` groups of
``kg/embeddings.h5`` get the same string changes; their vectors are not touched (no ``kg_bundle rebuild-h5``).

Before any change, each model's entity matrix is checked against its all-node table under PyKEEN's sorted-label
numbering (as in the country rename). After the change, each table is checked against the new graph: its URI and
literal labels equal the labels of the nodes of the variant's training triples (the new graph minus the variant's
held-out predicates).

Every file is written to a new file and swapped in with ``os.replace`` only after all checks pass, so the files
hard-linked into a built package keep their old content there. The PyKEEN IDs of the relabelled nodes go to
``<private>/pykeen_ids.csv`` (old labels are hashes of the originals: kept private). Results:
``results/w10/rotate_checks.json``; then ``python -m scripts.v12.embeddings_manifest`` regenerates
``results/v12_merge/embeddings_manifest.json`` (done here). Marker: ``rotate``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
from rdflib import Literal

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from embeddings.kg_config import ALL_TRAINING_VARIANTS, VARIANT_TO_HELDOUT, VARIANT_TO_MODALITY  # noqa: E402
from scripts.w10 import common as c  # noqa: E402

TMP_SUFFIX = ".w10_relabel.tmp"
CHUNK = 65536
LABEL_STRINGS = ("entity_id", "filename", "pykeen_label")
COUNTRY_MAPPING = REPO / "results/country_rename/mapping.csv"


def literal_label(lit: Literal) -> str:
    """``embeddings.kg_rotate._literal_label``, repeated here so the rule is pinned by the tests."""
    datatype = str(lit.datatype) if lit.datatype else ""
    return f"literal:{datatype}:{lit.language or ''}:{hashlib.sha1(lit.n3().encode('utf-8')).hexdigest()}"


def trained_labels(country_mapping: Optional[Path]) -> Dict[str, str]:
    """The labels of the country rename back to their training labels (``new_iri`` -> ``old_iri``): PyKEEN numbered
    the entities by the sorted labels of training, before that rename."""
    import csv

    if not country_mapping or not Path(country_mapping).exists():
        return {}
    with open(country_mapping, newline="", encoding="utf-8") as fh:
        return {r["new_iri"]: r["old_iri"] for r in csv.DictReader(fh)}


def literal_entity_id(label: str) -> str:
    return f"literal_{hashlib.sha1(label.encode('utf-8')).hexdigest()[:16]}"


def label_mapping(mapping: Dict[Literal, Literal]) -> Dict[str, str]:
    out = {literal_label(o): literal_label(n) for o, n in mapping.items()}
    if len(set(out.values())) != len(out):
        raise SystemExit("two new literals share a RotatE label")
    return out


def read_table(path: Path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    emb = table.column("embedding").combine_chunks()
    X = np.asarray(emb.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(table.num_rows, -1)
    return table, X


def relabel_table(src: Path, dst: Path, labels: Dict[str, str]) -> Dict:
    """Write ``src`` with the literal rows of ``labels`` relabelled to ``dst``; return the checks."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    table, X_old = read_table(src)
    cols = {k: table.column(k).to_pylist() for k in table.column_names if k != "embedding"}
    n = table.num_rows
    old_labels = list(cols["pykeen_label"])
    rows = [i for i, lab in enumerate(old_labels) if lab in labels]
    ck: Dict = {"rows": n, "old_labels_present_before": len(rows), "mapping_labels": len(labels)}
    existing_ids, existing_labels = set(cols["entity_id"]), set(old_labels)
    for i in rows:
        old = old_labels[i]
        if cols["node_kind"][i] != "literal" or cols["entity_id"][i] != literal_entity_id(old) \
                or cols["filename"][i] != f"kg_entity:{cols['entity_id'][i]}" or cols["kg_uri"][i]:
            raise SystemExit(f"{src.name}: row {i} does not follow the literal_<sha1(label)> rule")
        new = labels[old]
        nid = literal_entity_id(new)
        if nid in existing_ids or new in existing_labels:
            raise SystemExit(f"{src.name}: the new label of row {i} already exists")
        cols["pykeen_label"][i], cols["entity_id"][i], cols["filename"][i] = new, nid, f"kg_entity:{nid}"
    arrays = {k: table.column("embedding") if k == "embedding" else pa.array(cols[k], type=pa.string())
              for k in table.column_names}
    pq.write_table(pa.table(arrays, schema=table.schema), str(dst), compression="zstd")
    del table, arrays

    new_table, X_new = read_table(dst)
    new_cols = {k: new_table.column(k).to_pylist() for k in new_table.column_names if k != "embedding"}
    ck["schema_unchanged"] = new_table.schema.equals(pq.read_schema(src), check_metadata=True)
    ck["rows_unchanged"] = new_table.num_rows == n
    ck["vectors_byte_identical_rowwise"] = X_new.shape == X_old.shape and all(
        np.array_equal(X_new[a:a + CHUNK].view(np.uint32), X_old[a:a + CHUNK].view(np.uint32))
        for a in range(0, n, CHUNK))
    old_cols = {k: pq.read_table(src, columns=[k]).column(k).to_pylist() for k in new_cols}
    rowset = set(rows)
    diff = {k: [i for i in range(n) if new_cols[k][i] != old_cols[k][i]] for k in new_cols}
    ck["only_relabelled_rows_and_label_columns_changed"] = all(
        (set(diff[k]) == rowset) if k in LABEL_STRINGS else not diff[k] for k in new_cols)
    ck["old_labels_absent_after"] = not (set(new_cols["pykeen_label"]) & set(labels))
    ck["new_labels_present_after"] = len(set(new_cols["pykeen_label"]) & set(labels.values()))
    ck["labels_unique_after"] = len(set(new_cols["pykeen_label"])) == n
    ck["entity_ids_unique_after"] = len(set(new_cols["entity_id"])) == n
    pos = pd.Index(new_cols["pykeen_label"]).get_indexer([labels.get(x, x) for x in old_labels])
    ck["vectors_byte_identical_by_label"] = bool((pos >= 0).all() and all(
        np.array_equal(X_new[pos[a:a + CHUNK]].view(np.uint32), X_old[a:a + CHUNK].view(np.uint32))
        for a in range(0, n, CHUNK)))
    ck["ok"] = (ck["schema_unchanged"] and ck["rows_unchanged"] and ck["vectors_byte_identical_rowwise"]
                and ck["only_relabelled_rows_and_label_columns_changed"] and ck["old_labels_absent_after"]
                and ck["new_labels_present_after"] == len(rows) and ck["labels_unique_after"]
                and ck["entity_ids_unique_after"] and ck["vectors_byte_identical_by_label"])
    ck["relabelled_rows"] = rows
    return ck


def uri_table_check(path: Path, labels: Dict[str, str]) -> Dict:
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["entity_id", "kg_uri"])
    ids = set(t.column("entity_id").to_pylist())
    old_ids = {literal_entity_id(lab) for lab in labels}
    return {"rows": t.num_rows, "literal_rows": sum(1 for i in ids if i.startswith("literal_")),
            "relabelled_ids_present": len(ids & old_ids), "unchanged": not (ids & old_ids)}


def relabel_h5(src: Path, dst: Path, groups: Dict[str, List[int]], tables: Dict[str, Path]) -> Dict:
    """Copy ``src`` to ``dst`` (a new inode) and rewrite the label strings of the relabelled rows of each group from
    its relabelled Parquet table."""
    import h5py
    import pyarrow.parquet as pq

    shutil.copyfile(src, dst)
    out = {}
    with h5py.File(dst, "r+") as hf:
        for grp_name, rows in groups.items():
            grp = hf[grp_name]
            t = pq.read_table(tables[grp_name], columns=list(LABEL_STRINGS))
            vals = {k: t.column(k).to_pylist() for k in LABEL_STRINGS}
            for i in rows:
                for k in LABEL_STRINGS:
                    grp[k][i] = vals[k][i]
            out[grp_name] = {"rows_relabelled": len(rows)}
    return out


def check_h5(old_h5: Path, new_h5: Path, groups: Dict[str, List[int]], tables: Dict[str, Path]) -> Dict:
    """Every group: vectors byte-identical to the old file; strings equal to the relabelled table (relabelled
    groups) or unchanged (the other groups); attributes unchanged."""
    import h5py
    import pyarrow.parquet as pq

    out = {}
    with h5py.File(old_h5, "r") as ho, h5py.File(new_h5, "r") as hn:
        out["same_groups"] = sorted(ho.keys()) == sorted(hn.keys())
        for name in hn.keys():
            go, gn = ho[name], hn[name]
            same = all(gn["embeddings"][a:a + CHUNK].tobytes() == go["embeddings"][a:a + CHUNK].tobytes()
                       for a in range(0, gn["embeddings"].shape[0], CHUNK))
            d = {"vectors_identical_to_old_h5": bool(same),
                 "attrs_unchanged": {k: str(v) for k, v in gn.attrs.items()} == {k: str(v) for k, v in go.attrs.items()},
                 "datasets_unchanged": sorted(gn.keys()) == sorted(go.keys())}
            if name in groups:
                t = pq.read_table(tables[name])
                for k in gn.keys():
                    if k != "embeddings":
                        d[f"{k}_equal_to_table"] = gn[k].asstr()[:].tolist() == t.column(k).to_pylist()
            else:
                for k in gn.keys():
                    if k != "embeddings":
                        d[f"{k}_unchanged"] = gn[k].asstr()[:].tolist() == go[k].asstr()[:].tolist()
            d["ok"] = all(d.values())
            out[name] = d
    out["ok"] = out["same_groups"] and all(v["ok"] for k, v in out.items() if isinstance(v, dict))
    return out


def graph_labels(g, heldout: frozenset) -> Set[str]:
    """The non-blank node labels of the variant's training triples (``kg_rotate._node_label``)."""
    from rdflib import URIRef

    out = set()
    for s, p, o in g:
        if str(p) in heldout:
            continue
        for x in (s, o):
            if isinstance(x, URIRef):
                out.add(str(x))
            elif isinstance(x, Literal):
                out.add(literal_label(x))
    return out


def table_labels(path: Path) -> Set[str]:
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["node_kind", "pykeen_label"])
    return {lab for k, lab in zip(t.column("node_kind").to_pylist(), t.column("pykeen_label").to_pylist())
            if k != "bnode"}


def run(embed_dir: Path, root: Path, kg_new: Path, mapping: Optional[Dict[Literal, Literal]] = None,
        variants=ALL_TRAINING_VARIANTS, check_models: bool = True,
        country_mapping: Optional[Path] = COUNTRY_MAPPING) -> Dict:
    from scripts.v12.rename_country_embeddings import model_check

    t0 = time.time()
    kg_dir = embed_dir / "kg"
    if mapping is None:
        from scripts.w10.rewrite_graph import literal_mapping

        mapping = literal_mapping(root)
    labels = label_mapping(mapping)
    trained = trained_labels(country_mapping)
    report: Dict = {"embed_dir": c.rel(embed_dir), "mapping_labels": len(labels),
                    "labels_restored_to_training": len(trained), "variants": {}, "files": {}}
    need = sum((kg_dir / f"{VARIANT_TO_MODALITY[v]}_pykeen_entities.parquet").stat().st_size for v in variants)
    need += (kg_dir / "embeddings.h5").stat().st_size
    free = shutil.disk_usage(kg_dir).free
    report["disk"] = {"bytes_to_write": need, "bytes_free": free}
    if free < need * 1.1:
        raise SystemExit(f"not enough disk: {need / 1e9:.1f} GB to write, {free / 1e9:.1f} GB free")

    g_new = c.load_graph(kg_new)
    ok = True
    swaps, groups, tables, id_rows = [], {}, {}, []
    for variant in variants:
        mod = VARIANT_TO_MODALITY[variant]
        v: Dict = {}
        src = kg_dir / f"{mod}_pykeen_entities.parquet"
        if check_models:
            print(f"[{variant}] model rows vs table", flush=True)
            v["model"], rows = model_check(kg_dir / "kg_rotate_models" / variant / "trained_model_state_dict.pt",
                                           src, labels, variant, trained)
            id_rows += rows
            ok &= v["model"]["rows_match_sorted_old_labels"]
        print(f"[{variant}] {src.name}", flush=True)
        dst = src.with_name(src.name + TMP_SUFFIX)
        v["all_node_table"] = relabel_table(src, dst, labels)
        relabelled = v["all_node_table"].pop("relabelled_rows")
        v["uri_table"] = uri_table_check(kg_dir / f"{mod}_embeddings.parquet", labels)
        expected = graph_labels(g_new, VARIANT_TO_HELDOUT[variant])
        got = table_labels(dst)
        v["labels_vs_new_graph"] = {"graph": len(expected), "table": len(got), "only_in_graph": len(expected - got),
                                    "only_in_table": len(got - expected), "equal": expected == got}
        ok &= v["all_node_table"]["ok"] and v["uri_table"]["unchanged"] and v["labels_vs_new_graph"]["equal"]
        swaps.append((dst, src))
        groups[f"{mod}_pykeen_entities"] = relabelled
        tables[f"{mod}_pykeen_entities"] = dst
        report["variants"][variant] = v

    h5 = kg_dir / "embeddings.h5"
    h5_tmp = h5.with_name(h5.name + TMP_SUFFIX)
    if ok:
        print("embeddings.h5: copy and relabel", flush=True)
        report["h5_relabel"] = relabel_h5(h5, h5_tmp, groups, tables)
        print("embeddings.h5: check", flush=True)
        report["h5_check"] = check_h5(h5, h5_tmp, groups, tables)
        ok &= report["h5_check"]["ok"]
        swaps.append((h5_tmp, h5))
    report["ok"] = bool(ok)
    if ok:
        for dst, src in swaps:
            before = {"sha256": c.sha256_file(src), "bytes": src.stat().st_size, "hard_links": src.stat().st_nlink}
            os.replace(dst, src)
            report["files"][str(src.relative_to(embed_dir))] = {"before": before,
                                                                 "after": {"sha256": c.sha256_file(src),
                                                                           "bytes": src.stat().st_size}}
        c.atomic_write_csv(root / "pykeen_ids.csv", ["variant", "old_label", "new_label", "pykeen_id"],
                           [(r[0], r[1], r[2], r[3]) for r in id_rows])
    else:
        print("checks failed: the temporary files are left next to the originals (*" + TMP_SUFFIX + ")")
    report["runtime_seconds"] = round(time.time() - t0, 1)
    return report


def update_manifest(manifest: Path, embed_dir: Path, files: List[str]) -> Dict:
    """Redescribe the relabelled ``files`` (paths under ``embed_dir``) in the embeddings manifest; every other entry,
    and the set of files, stay those of the manifest (files added to the folder later are not listed)."""
    from scripts.v12.embeddings_manifest import describe

    m = json.loads(manifest.read_text(encoding="utf-8"))
    missing = [f for f in files if f not in m["files"]]
    if missing:
        raise SystemExit(f"not in {manifest}: {missing}")
    for f in files:
        m["files"][f] = describe(Path(embed_dir) / f)
    c.atomic_write_text(manifest, json.dumps(m, indent=2) + "\n")
    return {"manifest": c.rel(manifest), "files": len(m["files"]), "redescribed": len(files)}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed-dir", type=Path, default=REPO / "embeddings_output/v1.2")
    ap.add_argument("--kg", type=Path, default=c.KG, help="the new graph (Part D1)")
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    ap.add_argument("--manifest", type=Path, default=REPO / "results/v12_merge/embeddings_manifest.json")
    args = ap.parse_args(argv)
    root = c.private_dir()
    if c.read_marker("rotate", root):
        print("the RotatE artefacts are already relabelled (marker 'rotate'); nothing to do")
        return 0
    graph = c.require_marker("graph", root)
    if c.sha256_file(args.kg) != graph["kg_sha256_new"]:
        raise SystemExit(f"{args.kg} is not the new graph of Part D1")
    report = run(args.embed_dir.resolve(), root, args.kg.resolve())
    report["git_commit"] = c.git_commit()
    c.atomic_write_json(args.out_dir / "rotate_checks.json", report)
    for variant, v in report["variants"].items():
        print(variant, "model", v.get("model", {}).get("rows_match_sorted_old_labels"), "table",
              v["all_node_table"]["ok"], "uri", v["uri_table"]["unchanged"], "graph",
              v["labels_vs_new_graph"]["equal"])
    if not report["ok"]:
        print("RELABEL: FAIL (no artefact was replaced)")
        return 1
    print(json.dumps(update_manifest(args.manifest, args.embed_dir, list(report["files"]))))
    c.write_marker("rotate", {"files": report["files"], "embeddings_manifest": c.sha256_file(args.manifest)}, root)
    print("RELABEL: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
