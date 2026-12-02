"""Step 6.1: align the v1.1 image, video and audio embedding tables with the v1.2 KG.

The media did not change, so the vectors are copied as they are. ``kg_uri`` is
rewritten with ``data/kg/v1.2/iri_map.tsv`` (v1.1 slash-less IRI -> canonical
IRI). In the image table, ``source_url`` (empty or a CDN URL in v1.1) is set to
the KG node of the image: the object of ``schema:image`` or ``schema:thumbnail``
from the row's entity whose IRI or ``schema:url`` ends in the row's file name
(``@`` in the CDN name is ``_`` in the file name). When two nodes match (a person
headshot is both a CDN node and a ``mediaviewer`` ImageObject), the
``mediaviewer`` ImageObject is used, then the first IRI in sorted order. A row
without a match fails the check (needs ``--kg``).

Per modality the script checks that

- every ``kg_uri`` is a canonical IMDb IRI after the rewrite;
- each ``entity_id`` has exactly one ``kg_uri`` and vice versa, and a ``tt``/``nm``
  ``entity_id`` equals the last path segment of its ``kg_uri``;
- with ``--kg``, every ``kg_uri`` is an IRI of the v1.2 KG;
- no entity had rows under both v1.1 IRI forms (``split_entities``). The tables
  hold one row per media file, so a split entity needs no change here; the
  per-entity vectors (L2 -> mean -> L2) are computed downstream by
  ``scripts/v12/export_analysis_inputs.py``.

Writes ``<out-dir>/<modality>/<modality>_embeddings.parquet`` and
``<out-dir>/<modality>/embeddings.h5`` (group ``/<modality>``, same datasets and
group attributes as the v1.1 master file), plus ``alignment_report.json``.

    python -m scripts.v12.align_media_embeddings \
        --src-dir embeddings_output --out-dir embeddings_output/v1.2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.utils.imdb_iri import is_canonical_imdb_iri

MODALITIES = ("image", "video", "audio")
COLUMNS = ["entity_id", "kg_uri", "source_url", "filename", "model_id", "embedding"]
STRING_COLUMNS = ["entity_id", "kg_uri", "source_url", "filename"]
# An IMDb entity IRI in either v1.1 form (with or without the trailing slash); sub-pages do not match.
IMDB_ENTITY_RE = re.compile(r"^https?://www\.imdb\.com/(title|name|video|company)/(tt|nm|vi|co)\d+/?$")


def load_iri_map(path: Path) -> Dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    if header[:2] != ["old_iri", "canonical_iri"]:
        raise ValueError(f"unexpected iri_map header {header}")
    return dict(line.split("\t")[:2] for line in lines[1:] if line)


SCHEMA = "http://schema.org/"


def _file_name(iri: str) -> str:
    return iri.rsplit("/", 1)[-1].replace("@", "_")


def kg_index(kg_path: Path) -> tuple[set, Dict[str, Dict[str, List[str]]]]:
    """All IRIs of the KG, and per entity IRI: file name -> image nodes linked from it."""
    from collections import defaultdict

    from embeddings.text_scanner import load_kg_graph
    from rdflib import URIRef

    graph = load_kg_graph(kg_path)
    iris = set()
    urls: Dict[str, set] = defaultdict(set)
    links: Dict[str, set] = defaultdict(set)
    image_preds = {URIRef(SCHEMA + "image"), URIRef(SCHEMA + "thumbnail")}
    url_pred = URIRef(SCHEMA + "url")
    for s, p, o in graph:
        if isinstance(s, URIRef):
            iris.add(str(s))
        if isinstance(o, URIRef):
            iris.add(str(o))
            if p in image_preds and isinstance(s, URIRef):
                links[str(s)].add(str(o))
            elif p == url_pred:
                urls[str(s)].add(str(o))
    images: Dict[str, Dict[str, List[str]]] = {}
    for entity, nodes in links.items():
        by_name: Dict[str, set] = defaultdict(set)
        for node in nodes:
            for name in {_file_name(node), *(_file_name(u) for u in urls.get(node, ()))}:
                by_name[name].add(node)
        images[entity] = {name: sorted(ns) for name, ns in by_name.items()}
    return iris, images


def image_node(candidates: List[str]) -> str:
    viewer = [c for c in candidates if "/mediaviewer/" in c]
    return (viewer or candidates)[0]


def fill_image_source_urls(
    table: pa.Table, images: Dict[str, Dict[str, List[str]]],
) -> tuple[pa.Table, dict]:
    kg_uri = table.column("kg_uri").to_pylist()
    filenames = table.column("filename").to_pylist()
    old = table.column("source_url").to_pylist()
    new, unresolved, ties = [], [], 0
    for uri, name, prev in zip(kg_uri, filenames, old):
        candidates = images.get(uri, {}).get(name, [])
        if not candidates:
            unresolved.append(name)
            new.append(prev)
            continue
        if len([c for c in candidates if "/mediaviewer/" in c]) != 1 and len(candidates) > 1:
            ties += 1
        new.append(image_node(candidates))
    report = {
        "source_url_set_to_mediaviewer_image": sum(1 for u in new if "/mediaviewer/" in u),
        "source_url_set_to_cdn_image": len(new) - len(unresolved) - sum(1 for u in new if "/mediaviewer/" in u),
        "source_url_replaced_nonempty_v11_value": sum(1 for a, b in zip(old, new) if a and a != b),
        "rows_resolved_by_sorted_iri_tie_break": ties,
        "rows_without_image_node": unresolved,
    }
    idx = table.column_names.index("source_url")
    return table.set_column(idx, "source_url", pa.array(new, type=pa.string())), report


def align_table(
    table: pa.Table, iri_map: Dict[str, str], known_iris: set | None = None,
) -> tuple[pa.Table, dict]:
    if table.column_names != COLUMNS:
        raise ValueError(f"unexpected columns {table.column_names}; expected {COLUMNS}")
    old_uri = table.column("kg_uri").to_pylist()
    entity_ids = table.column("entity_id").to_pylist()
    new_uri = [iri_map.get(u, u) for u in old_uri]

    uris_per_entity_old: Dict[str, set] = {}
    uris_per_entity: Dict[str, set] = {}
    entities_per_uri: Dict[str, set] = {}
    for eid, old, new in zip(entity_ids, old_uri, new_uri):
        uris_per_entity_old.setdefault(eid, set()).add(old)
        uris_per_entity.setdefault(eid, set()).add(new)
        entities_per_uri.setdefault(new, set()).add(eid)

    non_canonical = sorted({u for u in new_uri if IMDB_ENTITY_RE.match(u) and not is_canonical_imdb_iri(u)})
    id_mismatch = sorted({
        eid for eid, u in zip(entity_ids, new_uri)
        if eid[:2] in ("tt", "nm") and u.rstrip("/").rsplit("/", 1)[-1] != eid
    })
    source_urls = table.column("source_url").to_pylist()
    non_canonical_source = sorted({
        u for u in source_urls if IMDB_ENTITY_RE.match(u) and not is_canonical_imdb_iri(u)
    })
    report = {
        "rows": table.num_rows,
        "entities": len(uris_per_entity),
        "kg_uri_rewritten_rows": sum(1 for a, b in zip(old_uri, new_uri) if a != b),
        "kg_uri_rewritten_entities": len({e for e, a, b in zip(entity_ids, old_uri, new_uri) if a != b}),
        "split_entities": sorted(e for e, us in uris_per_entity_old.items() if len(us) > 1),
        "entity_ids_with_several_kg_uris": sorted(e for e, us in uris_per_entity.items() if len(us) > 1),
        "kg_uris_with_several_entity_ids": sorted(u for u, es in entities_per_uri.items() if len(es) > 1),
        "non_canonical_kg_uris": non_canonical,
        "entity_id_not_last_segment": id_mismatch,
        "non_canonical_imdb_source_urls": non_canonical_source,
        "rows_with_empty_source_url": sum(1 for u in source_urls if not u),
    }
    if known_iris is not None:
        report["kg_uris_not_in_kg"] = sorted({u for u in new_uri if u not in known_iris})
    report["ok"] = not (
        report["entity_ids_with_several_kg_uris"] or report["kg_uris_with_several_entity_ids"]
        or non_canonical or id_mismatch or non_canonical_source or report.get("kg_uris_not_in_kg")
    )
    idx = table.column_names.index("kg_uri")
    aligned = table.set_column(idx, "kg_uri", pa.array(new_uri, type=pa.string()))
    return aligned, report


def write_hdf5(table: pa.Table, modality: str, path: Path, group_attrs: dict) -> None:
    import h5py

    emb = table.column("embedding").combine_chunks()
    dim = emb.type.list_size
    X = emb.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, dim)
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(str(path), "w") as hf:
        hf.attrs["created_at"] = datetime.now(timezone.utc).isoformat()
        grp = hf.create_group(modality)
        grp.create_dataset("embeddings", data=X, dtype="float32")
        for col in STRING_COLUMNS:
            grp.create_dataset(col, data=table.column(col).to_pylist(), dtype=str_dt)
        for key, value in group_attrs.items():
            grp.attrs[key] = value
        grp.attrs["count"] = table.num_rows


def v11_group_attrs(h5_path: Path, modality: str) -> dict:
    import h5py

    if not h5_path.exists():
        return {}
    with h5py.File(str(h5_path), "r") as hf:
        if modality not in hf:
            return {}
        return {k: v for k, v in hf[modality].attrs.items()}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src-dir", type=Path, default=Path("embeddings_output"))
    ap.add_argument("--iri-map", type=Path, default=Path("data/kg/v1.2/iri_map.tsv"))
    ap.add_argument("--out-dir", type=Path, default=Path("embeddings_output/v1.2"))
    ap.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    ap.add_argument("--kg", type=Path, default=None, help="v1.2 KG (.ttl, .ttl.gz or .nt) to check kg_uri membership")
    ap.add_argument("--no-hdf5", action="store_true", help="Write Parquet only")
    args = ap.parse_args(argv)

    iri_map = load_iri_map(args.iri_map)
    known_iris, images = kg_index(args.kg) if args.kg else (None, None)
    report: Dict[str, dict] = {
        "iri_map": str(args.iri_map), "iri_map_rows": len(iri_map),
        "kg": str(args.kg) if args.kg else None, "modalities": {},
    }
    for modality in args.modalities:
        src = args.src_dir / f"{modality}_embeddings.parquet"
        table = pq.read_table(src)
        aligned, rep = align_table(table, iri_map, known_iris)
        if modality == "image":
            if images is None:
                raise SystemExit("--kg is required to set the image source_url")
            aligned, fill = fill_image_source_urls(aligned, images)
            rep["image_source_url"] = fill
            rep["ok"] = rep["ok"] and not fill["rows_without_image_node"]
        out = args.out_dir / modality
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(aligned, str(out / f"{modality}_embeddings.parquet"), compression="zstd")
        if not args.no_hdf5:
            attrs = v11_group_attrs(args.src_dir / "embeddings.h5", modality)
            attrs["aligned_from"] = src.name
            write_hdf5(aligned, modality, out / "embeddings.h5", attrs)
        rep["source"] = str(src)
        report["modalities"][modality] = rep
        print(f"{modality}: {rep['rows']} rows, {rep['kg_uri_rewritten_rows']} kg_uri rewritten "
              f"({rep['kg_uri_rewritten_entities']} entities), split entities {len(rep['split_entities'])}, "
              f"ok={rep['ok']}")

    report["ok"] = all(r["ok"] for r in report["modalities"].values())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "alignment_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
