# IMDB4M Tutorials

This directory contains the executable companion to the IMDB4M dataset
publication. The two notebooks form a self-contained guide to using the
released knowledge graph and the five embedding modalities that ship with
it. They are intended for readers of the publication who want to inspect
the resource in practice, reproduce the headline statistics from the
released artifacts, and exercise the multimodal embedding spaces on
concrete downstream tasks.

The notebooks are written so that every cell can be run end-to-end on a
single machine without any access to private services or unreleased data.
They read only the IMDB4M v1.2 package (Zenodo); see
[Data Layout](#data-layout) for the files they read and how to point them
at the package. If the package is not found, the setup cell stops with
the list of missing files.

## Notebooks

### `01_multimodal_retrieval.ipynb`

This notebook walks through the full multimodal retrieval workflow that
IMDB4M is designed to support. It loads the v1.2 RDF graph
(`kg/imdb_kg_v1.2.ttl.gz`), parses movie display labels, and ingests the
five released embedding tables:

- image vectors from CLIP ViT-L/14 (768 dimensions);
- video vectors from X-CLIP base patch-32 (512 dimensions);
- audio vectors from LAION CLAP (512 dimensions);
- text vectors from BGE-large-en-v1.5 (1024 dimensions), aggregated over
  the textual literals attached to each movie (abstracts, descriptions,
  reviews, and image captions);
- knowledge-graph vectors from RotatE trained on the v1.2 graph and
  exported as 512-dimensional real-valued vectors per entity.

For media and text rows the notebook applies the release-time pooling
recipe (L2-normalize each row, mean-pool by IMDb identifier,
L2-normalize the pooled vector). For the knowledge-graph modality each
movie is a single entity row and only the final L2 step is required.
The notebook then demonstrates nearest-neighbour retrieval for each
modality individually and a late-fusion combination over all five
modalities, with weights that emphasize visual evidence while retaining
a meaningful contribution from text and from the relational structure
of the graph. Before fusion, each modality's cosine similarity matrix
over the candidate movies is standardised (off-diagonal mean and
standard deviation, as `standardise_similarity` in
`plots/embedding_projections.py`), so the fused value is a standardised
score, the weighted mean of the standardised similarities, and not a
cosine similarity.

### `02_kg_visualization_and_metrics.ipynb`

This notebook complements the retrieval workflow with a closer look at
the structure of the knowledge graph and at the quality of the released
embedding spaces. It performs five reproducible analyses:

1. **Bounded subgraph visualization.** Rather than attempting to render
   the full graph of approximately 1.8 million triples, the notebook
   extracts a movie-centred neighbourhood, restricts it to a configurable
   set of predicates, and renders it as an interactive `pyvis` graph
   (with a `matplotlib` fallback when `pyvis` is unavailable).
2. **Structural metrics.** Triple count, node and predicate counts,
   distribution over node kinds (URI, blank node, literal), degree
   statistics on the directed graph, connected-component statistics on
   the URI-only entity graph, density, average clustering on a
   deterministic node sample, and top-ranked predicates and RDF types
   are computed directly from the released Turtle file.
3. **Per-movie modality coverage.** Image, video, and audio coverage are
   read from the KG; text coverage combines KG text literals with the
   released text embeddings; KG coverage is read from the RotatE entity
   table. The notebook reports per-modality coverage and an
   "all-modalities" intersection over a metadata-rich seed population.
4. **SPARQL competency questions.** The 22 competency questions of the
   package (`cq/sparql_queries.txt`) are parsed with the PREFIX lines of
   the file and bound to the sample movie (*Titanic*, tt0120338), as
   `cq/cq_queries.py` of the package does. The notebook shows one row
   per query: its id, the question, the rows it returns, the rows
   expected for that movie in `cq/expected_counts.csv`, and whether
   they match. For Titanic all 22 counts equal the expected file.
5. **Embedding-quality metrics.** For each modality and each
   KG-derived label (`decade`, `rating`, `genre`, `language`) the
   notebook reports leave-one-out nearest-class-centroid accuracy under
   cosine similarity, the cosine silhouette, and the adjusted Rand
   index between K-Means clusters and the ground-truth labels. For the
   knowledge-graph modality the held-out RotatE variant of the label is
   used so that the predicate that defines the evaluation label is
   never present in the training graph used to produce the KG features
   being scored.

### `03_reproduce_lift_table_cell.ipynb`

This notebook recomputes one cell of the article's movie lift table,
image (CLIP) × decade, from the released files only: the decade labels
from the v1.2 graph and the image embedding table of the Zenodo
package (path in the `PACKAGE` variable at the top, or the
`IMDB4M_PACKAGE` environment variable). It reuses the lift-table code
(`scripts/analysis/lift_table.py`) for the labels, the per-movie
aggregation, the W3 pool and leave-one-out nearest-centroid
classification, and asserts that accuracy and macro-F1 equal
`results/w3_v3/lift_movies_v3.csv` (the movie lift table of the paper) to
0.1 points. CPU only, about one minute.

## Knowledge-Graph Embeddings (RotatE)

The knowledge-graph modality is produced by training RotatE on the
v1.2 graph with PyKEEN. RotatE represents each relation as a rotation
in a complex vector space, so for a triple \((h, r, t)\) the model
encourages \(h \circ r \approx t\), where \(\circ\) denotes the
Hadamard product over complex-valued embeddings. The complex
embedding dimension is \(d = 256\); for storage and downstream
cosine-based use, real and imaginary parts are concatenated into a
single real-valued vector of dimension \(2d = 512\) and the vectors
are L2-normalized.

Seven variants are released. The `full` variant retains every triple in
the v1.2 graph and is used for retrieval, projection, and KG-inclusive
multimodal fusion. Four held-out variants additionally remove a single
label-defining predicate from the training graph (`schema:genre`,
`schema:contentRating`, `schema:datePublished`, and `schema:inLanguage`,
respectively). A stricter `all-labels` variant simultaneously removes
every movie label predicate, and the `person-labels` variant removes
`schema:birthDate` and `schema:birthPlace` (for person labels). The
held-out variants are intended exclusively for label-clean
classification metrics, so that the KG embeddings used to predict a
given label have not been exposed to the corresponding predicate during
training. The retrieval tutorial uses the `full` variant; the metrics
tutorial loads all seven and automatically selects the appropriate
held-out variant for each evaluated movie label.

## Text Embeddings

The text modality is computed by the BAAI/`bge-large-en-v1.5` sentence
encoder. Text payloads are extracted from KG literals attached to four
schema.org predicates: `schema:abstract`, `schema:description`,
`schema:reviewBody`, and `schema:caption`. Each text item is resolved
to its owning movie (directly when the literal is attached to the
movie node, or indirectly through `schema:review`,
`schema:itemReviewed`, `schema:image`, `schema:trailer`,
`schema:video`, `schema:productionBudget`, or
`schema:aggregateRating` for non-movie subjects). Long texts are
chunked with overlap and the chunk vectors are mean-pooled. All
vectors are L2-normalized at storage time.

## Data Layout

The notebooks read these files of the IMDB4M v1.2 package, in the layout
of its README:

```text
<package>/
├── kg/
│   └── imdb_kg_v1.2.ttl.gz
├── cq/
│   ├── sparql_queries.txt
│   └── expected_counts.csv
└── embeddings/
    ├── image/image_embeddings.parquet
    ├── video/video_embeddings.parquet
    ├── audio/audio_embeddings.parquet
    ├── text/text_embeddings.parquet
    └── kg/
        ├── kg_embeddings.parquet
        ├── kg_heldout_genre_embeddings.parquet
        ├── kg_heldout_rating_embeddings.parquet
        ├── kg_heldout_decade_embeddings.parquet
        ├── kg_heldout_language_embeddings.parquet
        ├── kg_heldout_all_labels_embeddings.parquet
        └── kg_heldout_person_labels_embeddings.parquet
```

`resolve_paths` (in `imdb4m_tutorial_utils.py`) looks for the package in
this order:

1. `DATA_ROOT` in the setup cell of the notebook;
2. the environment variable `IMDB4M_PACKAGE`;
3. `release/v1.2` in the repository.

The package as downloaded from Zenodo has flat file names
(`kg__imdb_kg_v1.2.ttl.gz`, ...); run `python restore_layout.py` in its
folder first to restore the folders above. If any of the files above is
missing, `resolve_paths` stops with the list of missing files.

All Parquet files share the same schema:

| column       | type                       | description                                          |
| ------------ | -------------------------- | ---------------------------------------------------- |
| `entity_id`  | string                     | IMDb identifier (`tt...`, `nm...`) or KG-derived id  |
| `kg_uri`     | string                     | Full KG URI of the entity                            |
| `source_url` | string                     | Source URL of the underlying media (when applicable) |
| `filename`   | string                     | Basename on disk or stable text identifier           |
| `model_id`   | string                     | Identifier of the model that produced the vector     |
| `embedding`  | `FixedSizeList[float32]`   | L2-normalized vector of fixed dimension              |

## Setup

Install the main project requirements first, then the notebook extras:

```bash
pip install -r requirements.txt
pip install -r tutorials/requirements.txt
IMDB4M_PACKAGE=/path/to/imdb4m-v1.2 jupyter lab tutorials/
```

The notebooks also run with `requirements-reproduce.txt` in place of
`requirements.txt`.

`pyvis`, `plotly`, `ipywidgets`, and `umap-learn` are optional in the
sense that the notebooks include fallbacks, but installing them gives
the best interactive experience.

## Runtime Notes

- Loading the v1.2 graph parses 1,802,289 RDF triples and can take a
  few minutes depending on hardware.
- The full KG is never visualized directly; the visualization notebook
  always extracts a bounded one- or two-hop subgraph around a selected
  movie.
- Raw images, videos, and audio files are not redistributed by IMDB4M.
  The notebooks operate on external URIs, KG metadata, and the released
  embeddings, and show retrieval results as neighbour tables.
- The structural-metrics cell can compute exact average clustering on a
  deterministic node sample (default 5,000 nodes) so that the notebook
  remains responsive on the full release graph.

## Reproducibility Of The Reported Numbers

Every number printed by the notebooks is computed at runtime from the
exact files loaded by `resolve_paths`. Each cell that depends on the
RDF build is therefore release-derived: rerunning the notebooks on a
different build will produce values consistent with that build rather
than with any pre-computed table.
