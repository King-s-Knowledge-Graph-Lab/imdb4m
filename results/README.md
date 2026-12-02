# results/

Small derived files that the reproduction, the query guide and the tutorials read. The other results of the paper
are recomputed by `python -m reproduce` from the Zenodo package.

| File | Used by | Contents |
|---|---|---|
| `w5/labels/wikidata_reference_{decade,country,language}.json` | `reproduce` (Section 7.4) | The reference populations of the seed-sensitivity analysis: aggregate counts of the films on Wikidata with an IMDb identifier by first publication year, country of origin and original language, retrieved from the Wikidata Query Service on 8 November 2026 (query, endpoint and retrieval time in each file) |
| `w5/labels/wikidata_seeds_raw.json` | `reproduce` (Section 7.4) | The truthy Wikidata statements P577, P495, P31 and P345 (and redirects) of the 376 seed movies, retrieved on the same day |
| `w3_v3/lift_movies_v3.csv` | `tutorials/03_reproduce_lift_table_cell.ipynb` | The movie lift table of the paper (year-masked text; each late fusion standardises the similarity matrices of the modalities before combining them); the image × decade cell is the one the notebook recomputes |
| `w7/cq_empty_pairs.csv` | `docs/query_guide.md` | The (competency question, seed movie) pairs without an answer |

The Wikidata snapshots are inputs, not outputs: the live queries are not re-run by the reproduction, since Wikidata
changes. `python -m scripts.analysis.w5_wikidata --sameas <package>/kg/sameas_mappings_v1.2.ttl --out-dir <dir>`
retrieves them again.
