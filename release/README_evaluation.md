# evaluation/: pools and labels of the lift tables

What the lift tables of the article (and `tutorials/03_reproduce_lift_table_cell.ipynb` in the repository) need
beyond the graph and the embeddings. The code is `scripts/analysis/lift_table.py` in the repository.

## movies/ (movie lift table)

- `pool.csv` (`target, entity_id`): the pool, 352 seed movies with a vector in every modality (`target =
  pool`), and for each target the pool movies that have its label (`genre` 349, `rating` 325, `decade` 352,
  `language` 352). Genre, rating and decade labels come from the graph (`schema:genre`,
  `schema:contentRating`, `schema:datePublished`).
- `labels/wikidata_p364_raw.json`: the Wikidata snapshot of P364 (original language) of the 376 seed movies,
  every binding unmodified, retrieved on 29 Oct 2026 from `https://query.wikidata.org/sparql` for the QIDs of
  `kg/sameas_mappings_v1.2.ttl`.
- `labels/language_overrides.csv`: the confirmed choice for each of the 78 movies with several P364 values.
- `labels/language_labels.csv`: the language label per movie (`chosen_label`) derived from the two files above:
  deprecated statements ignored; with several values, the one with preferred rank if exactly one has it,
  otherwise the override. The lift table keeps the 5 most frequent labels in the pool and maps the rest to
  `Other`; movies without P364 are left out of the language target only.

## persons/ (person lift table)

- `pool.csv` (`target, entity_id`): the pool, 3,460 persons of the person tier with a Wikidata QID and all five
  modalities (`target = pool`), and for each target the pool persons that have its label (`birth_decade`
  3,282, `citizenship` 3,345).
- `labels/wikidata_raw.json`: the Wikidata snapshot of P569 (date of birth, with precision) and P27 (country of
  citizenship) of the persons with exactly one QID in `kg/sameas_mappings_v1.2.ttl`, every binding unmodified,
  retrieved on 29 Oct 2026. Gender and occupation are not queried, stored or derived.
- `labels/person_labels.csv`: derived from the snapshot. Birth decade from the P569 values with year precision
  or finer (missing if none, if they disagree on the decade, or before 1850); citizenship = the person's P27
  value most frequent in the person tier (ties by ascending QID). The decade tail merge and the top-5 / `Other`
  citizenship mapping are applied on the pool by the lift table.

## analysis_inputs_v2/ (per-entity vectors, with the year-masked text)

- `seed_movie_embeddings.parquet` (376 rows) and `person_embeddings.parquet` (5,484 rows): one vector per entity
  and modality, as the lift tables use them (`entity_id`; `image`, `video`, `audio` (movies only), the text
  sources and, for movies, their average `text_avg`, the full and held-out RotatE vectors), plus the year-masked text columns (`text_*_yearmasked`, `bio_yearmasked`),
  computed from `embeddings/text_yearmasked/` in the same way as the released columns from `embeddings/text/`.
- `yearmask_report.json`: the masking rule, the masked-token counts and shares per source, and the checks.
- `README.md`, `SHA256SUMS`, `run_manifest.json`: the description, checksums and provenance of these files as
  written in the repository (`results/v12_merge/analysis_inputs_v2/`).

The SPARQL queries and the full rules are in `results/w3/labels/README.md` and
`results/w4_person_lift/labels/README.md` of the repository.
