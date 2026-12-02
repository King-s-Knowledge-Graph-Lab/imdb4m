#!/usr/bin/env python3
"""Step 5 checks on the v1.2 RotatE outputs, plus the per-variant summary the handover asks for.

For every variant in --variants (default: all seven):

* the URIRef-only table and the exhaustive table exist (Parquet, and HDF5 groups if --format has them) with the
  v1.1 column contract;
* no exported kg_uri is a slash-less IMDb entity IRI;
* no tt/nm entity_id carries a collision hash suffix;
* every seed movie has exactly one row, the number of tt rows whose IRI is typed schema:Movie in --kg equals the
  distinct movies of Step 3, and the untyped tt rows (schema:isSimilarTo targets that were never crawled; 279 in
  v1.2) equal the untyped tt IRIs of --kg (skipped with --smoke, where only the first N triples are trained);
* the held-out predicates are absent from the training relations, and training triples = input - removed.

    python -m scripts.v12.check_rotate_outputs --dir embeddings_output/v1.2/kg --out-dir results/v12_merge/rotate
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from embeddings.kg_config import ALL_TRAINING_VARIANTS, VARIANT_TO_HELDOUT, VARIANT_TO_MODALITY  # noqa: E402
from scripts.utils.imdb_iri import SLASHLESS_ENTITY_IRI_RE  # noqa: E402

# Column contract of the v1.1 Zenodo tables (kg_embeddings.parquet, kg_pykeen_entities.parquet).
URI_TABLE_COLUMNS = [("entity_id", "string"), ("kg_uri", "string"), ("source_url", "string"),
                     ("filename", "string"), ("model_id", "string"), ("embedding", "fixed_size_list<element: float>[{dim}]")]
EXHAUSTIVE_TABLE_COLUMNS = URI_TABLE_COLUMNS[:5] + [("node_kind", "string"), ("pykeen_label", "string"),
                                                     URI_TABLE_COLUMNS[5]]
URI_H5_DATASETS = {"embeddings", "entity_id", "filename", "kg_uri", "source_url"}
EXHAUSTIVE_H5_DATASETS = URI_H5_DATASETS | {"node_kind", "pykeen_label"}
H5_ATTRS = {"count", "created_at", "embed_dim", "model_id"}
V11_EXPORTED_DIM = 512
SUFFIXED_ID_RE = re.compile(r"^(tt|nm)\d+_")
TT_IRI_RE = re.compile(r"^https://www\.imdb\.com/title/tt\d+/$")
SCHEMA_MOVIE = "http://schema.org/Movie"


def seed_movies() -> set[str]:
    rows = (REPO / "data/kg/v1.2/iri_map.tsv").read_text().splitlines()[1:]
    return {re.search(r"/title/(tt\d+)", r).group(1) for r in rows if "/title/" in r}


def kg_tt_iris(g) -> tuple[set[str], set[str]]:
    """(tt IRIs typed schema:Movie, tt IRIs that occur in the KG without that type)."""
    from rdflib import RDF, URIRef

    typed = {str(s) for s in g.subjects(RDF.type, URIRef(SCHEMA_MOVIE)) if TT_IRI_RE.match(str(s))}
    nodes = {str(n) for n in (*g.subjects(unique=True), *g.objects(unique=True)) if isinstance(n, URIRef)}
    return typed, {n for n in nodes if TT_IRI_RE.match(n)} - typed


def tt_row_check(ids: list[str], uris: list[str], typed_movies: set[str], untyped_tt_in_kg: int,
                 distinct_movies: int) -> tuple[dict, list[str]]:
    tt_uris = [u for i, u in zip(ids, uris) if re.fullmatch(r"tt\d+", i)]
    typed = sum(1 for u in tt_uris if u in typed_movies)
    counts = {"tt_rows_typed_movie": typed, "tt_rows_untyped": len(tt_uris) - typed}
    problems = []
    if typed != distinct_movies:
        problems.append(f"tt rows typed schema:Movie {typed} != distinct movies {distinct_movies}")
    if counts["tt_rows_untyped"] != untyped_tt_in_kg:
        problems.append(f"untyped tt rows {counts['tt_rows_untyped']} != untyped tt IRIs in the KG {untyped_tt_in_kg}")
    return counts, problems


def check_variant(out_dir: Path, variant: str, smoke: bool, distinct_movies: int, seeds: set[str],
                  kg_tt: tuple[set[str], set[str]] | None = None) -> dict:
    import pyarrow.parquet as pq

    modality = VARIANT_TO_MODALITY[variant]
    problems: list[str] = []
    manifest_path = out_dir / f"kg_rotate_{variant.replace('-', '_')}_manifest.json"
    if not manifest_path.exists():
        return {"variant": variant, "problems": [f"missing {manifest_path.name}"]}
    m = json.loads(manifest_path.read_text())
    dim = m["exported_embedding_dim"]
    if not smoke and dim != V11_EXPORTED_DIM:
        problems.append(f"exported dim {dim} != {V11_EXPORTED_DIM}")

    heldout = set(VARIANT_TO_HELDOUT[variant])
    if sorted(heldout) != m["heldout_predicates"]:
        problems.append("manifest held-out predicates differ from kg_config")
    leaked = heldout & set(m.get("training_relations", []))
    if leaked:
        problems.append(f"held-out predicates in training relations: {sorted(leaked)}")
    if m["training_variant_triples"] != m["input_triples"] - m["removed_triples"]:
        problems.append("training triples != input - removed")
    if heldout and m["removed_triples"] == 0 and not smoke:
        problems.append("no held-out triple removed")

    tables = {}
    for kind, stem, contract in (("uri", f"{modality}_embeddings", URI_TABLE_COLUMNS),
                                 ("exhaustive", f"{modality}_pykeen_entities", EXHAUSTIVE_TABLE_COLUMNS)):
        path = out_dir / f"{stem}.parquet"
        if not path.exists():
            problems.append(f"missing {path.name}")
            continue
        schema = [(f.name, str(f.type)) for f in pq.read_schema(path)]
        expected = [(n, t.format(dim=dim)) for n, t in contract]
        if schema != expected:
            problems.append(f"{path.name}: columns {schema} != v1.1 contract {expected}")
        t = pq.read_table(path, columns=["entity_id", "kg_uri"])
        ids, uris = t.column("entity_id").to_pylist(), t.column("kg_uri").to_pylist()
        slashless = [u for u in uris if u and SLASHLESS_ENTITY_IRI_RE.match(u)]
        suffixed = [i for i in ids if SUFFIXED_ID_RE.match(i)]
        if slashless:
            problems.append(f"{path.name}: {len(slashless)} slash-less IMDb kg_uri, e.g. {slashless[:3]}")
        if suffixed:
            problems.append(f"{path.name}: {len(suffixed)} tt/nm entity_id with a hash suffix, e.g. {suffixed[:3]}")
        tables[kind] = {"rows": len(ids), "tt_rows": sum(1 for i in ids if re.fullmatch(r"tt\d+", i)),
                        "nm_rows": sum(1 for i in ids if re.fullmatch(r"nm\d+", i)),
                        "slashless_kg_uri": len(slashless), "suffixed_tt_nm_ids": len(suffixed)}
        if kind == "uri":
            counts: dict[str, int] = {}
            for i in ids:
                if i in seeds:
                    counts[i] = counts.get(i, 0) + 1
            not_one = sorted(s for s in seeds if counts.get(s, 0) != 1)
            tables[kind]["seed_movies_with_exactly_one_row"] = len(seeds) - len(not_one)
            if not smoke:
                if not_one:
                    problems.append(f"{len(not_one)} seed movies without exactly one row, e.g. {not_one[:5]}")
                typed_movies, untyped_tt = kg_tt
                counts, tt_problems = tt_row_check(ids, uris, typed_movies, len(untyped_tt), distinct_movies)
                tables[kind].update(counts)
                problems.extend(tt_problems)

    h5_path = out_dir / "embeddings.h5"
    if "hdf5" in m.get("storage", {}):
        import h5py

        with h5py.File(h5_path, "r") as hf:
            for group, datasets in ((modality, URI_H5_DATASETS), (f"{modality}_pykeen_entities", EXHAUSTIVE_H5_DATASETS)):
                if group not in hf:
                    problems.append(f"HDF5 group /{group} missing")
                    continue
                if set(hf[group].keys()) != datasets or not H5_ATTRS <= set(hf[group].attrs):
                    problems.append(f"HDF5 group /{group}: {sorted(hf[group].keys())} differs from the v1.1 layout")

    return {
        "variant": variant,
        "modality": modality,
        "training_variant_triples": m["training_variant_triples"],
        "removed_triples": m["removed_triples"],
        "num_entities": m.get("num_entities"),
        "num_relations": m.get("num_relations"),
        "epochs_run": m.get("epochs_run", len(m.get("losses", []))),
        "loss_best_epoch": m["early_stopping"].get("loss_best_epoch"),
        "final_loss": m.get("final_loss"),
        "wall_clock_seconds": m.get("wall_clock_seconds"),
        "gpu": m.get("gpu"),
        "tables": tables,
        "problems": problems,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="kg_rotate.py --output-dir")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--variants", nargs="*", default=list(ALL_TRAINING_VARIANTS))
    ap.add_argument("--stats", type=Path, default=REPO / "results/v12_merge/stats/kg_stats_v1.2.json")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl",
                    help="KG the variants were trained on (for the typed and untyped tt IRIs; not read with --smoke)")
    ap.add_argument("--smoke", action="store_true", help="skip the count checks that need the full KG")
    args = ap.parse_args(argv)

    distinct_movies = json.loads(args.stats.read_text())["distinct_imdb_entities"]["movies"]["distinct_ids"]
    seeds = seed_movies()
    kg_tt = None
    if not args.smoke:
        from scripts.utils.kg_io import load_kg

        kg_tt = kg_tt_iris(load_kg(args.kg))
    results = [check_variant(args.dir, v, args.smoke, distinct_movies, seeds, kg_tt) for v in args.variants]
    report = {
        "dir": str(args.dir),
        "smoke": args.smoke,
        "distinct_movies_step3": distinct_movies,
        "seed_movies": len(seeds),
        "kg_tt_iris_typed_movie": None if kg_tt is None else len(kg_tt[0]),
        "kg_tt_iris_untyped": None if kg_tt is None else len(kg_tt[1]),
        "variants": results,
        "all_checks_pass": all(not r["problems"] for r in results),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = "checks_smoke.json" if args.smoke else "checks.json"
    (args.out_dir / name).write_text(json.dumps(report, indent=2) + "\n")

    lines = ["| Variant | Triples after held-out filtering | Removed | Entities | Relations | Epochs run (best) | "
             "Final loss | Wall clock (s) | GPU | Checks |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "modality" not in r:
            lines.append(f"| {r['variant']} | – | – | – | – | – | – | – | – | {'; '.join(r['problems'])} |")
            continue
        loss = f"{r['final_loss']:.5f}" if r["final_loss"] is not None else "–"
        lines.append(f"| {r['variant']} | {r['training_variant_triples']:,} | {r['removed_triples']:,} | "
                     f"{r['num_entities']:,} | {r['num_relations']} | {r['epochs_run']} ({r['loss_best_epoch']}) | "
                     f"{loss} | {r['wall_clock_seconds']} | {r['gpu']} | {'pass' if not r['problems'] else '; '.join(r['problems'])} |")
    if kg_tt is not None:
        untyped_rows = sorted({r["tables"]["uri"].get("tt_rows_untyped") for r in results if "uri" in r.get("tables", {})},
                              key=str)
        lines += ["", f"Untyped tt rows (schema:isSimilarTo targets, not schema:Movie; not a failure): "
                      f"{', '.join(map(str, untyped_rows))} per variant; untyped tt IRIs in the KG: {len(kg_tt[1])}."]
    (args.out_dir / name.replace(".json", ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"all checks pass: {report['all_checks_pass']}")
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
