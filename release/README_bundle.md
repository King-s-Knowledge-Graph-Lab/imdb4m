# IMDB4M v1.2: knowledge graph, embeddings and evaluation files

IMDB4M is a multimodal knowledge graph of movies in schema.org (1,802,289 triples): 376 seed movies, their cast
and crew, and links to their images, trailers and clips, soundtrack recordings (YouTube) and the people's videos.
This deposit contains the graph and pre-computed embeddings of every modality: CLIP (images), X-CLIP (videos),
CLAP (soundtracks and person audio), BGE (text) and RotatE (the graph: the full model and six variants with label
predicates held out). The media themselves are not redistributed ("linking over hosting"); only their IRIs and
the vectors are. Code, documentation and the query guide: <https://github.com/King-s-Knowledge-Graph-Lab/imdb4m>.

DOI of this version: [`{{DOI}}`](https://doi.org/{{DOI}}). All versions (concept DOI): `{{CONCEPT_DOI}}`.

## 1. Contents

Zenodo keeps no folders, so the files are uploaded under flat names: a file at the root keeps its name, every
other file is named after its path with `/` replaced by `__` (`embeddings/image/embeddings.h5` is
`embeddings__image__embeddings.h5`). After downloading every file into one folder, run
`python restore_layout.py` there (Python 3.8 or later, no packages needed): it moves each file to its path below,
using `MANIFEST.sha256`, checks the sizes, never overwrites a file, and reports missing and unexpected files.
`python restore_layout.py --check` verifies every SHA-256, before or after the move. The paths below, and every
command in this README, refer to the restored layout.

```
kg/
  imdb_kg_v1.2.ttl.gz             the graph (Turtle, gzip)
  sameas_mappings_v1.2.ttl        owl:sameAs links of movies and people to Wikidata
  void.ttl                        VoID description (statistics, dataset IRIs)
  country_mappings.csv            the 27 IMDb country codes of the graph, their Wikidata items and labels
                                  (XWG, West Germany, mapped by hand: it has no ISO 3166 code)
embeddings/
  image/ video/ audio/ text/      one Parquet table and one HDF5 file per modality
  person_audio/                   CLAP vectors of the audio of the people's videos (its own table)
  kg/                             RotatE: per variant the IMDb-entity table (kg*_embeddings.parquet), the
                                  all-node table (kg*_pykeen_entities.parquet), the training manifest
                                  (kg_rotate_*_manifest.json) and the model (kg_rotate_models/<variant>/
                                  trained_model_state_dict.pt, training_summary.json); kg_rotate_runs.json;
                                  embeddings.h5 with all 14 tables
  text_yearmasked/                the BGE text vectors re-embedded with every year token (1800-2099, '90s)
                                  replaced by [YEAR], same rows and row order as text/; model_id
                                  BAAI/bge-large-en-v1.5+yearmasked
gold/
  QA_gold.json                    gold answers of the 18 competency questions on 20 movies
  w6/                             the human evaluation (see w6/README.md): judgements of the 165 soundtrack
                                  tracks of 20 movies and their YouTube links (two annotators, adjudicated),
                                  the context-tier facts, the person-audio listening, the classified
                                  discrepancies of the QA answers with the gold set, and the agreement
cq/                               the 22 competency questions (SPARQL), their expected result counts on the
                                  376 seed movies, and the pytest suite that checks them
shapes/                           SHACL shapes of the graph (imdb4m_shapes.ttl), the validator (validate.py)
                                  and the result of its run on this graph (summary.csv, README.md)
evaluation/                       pools and labels of the movie and person lift tables (see evaluation/README.md);
                                  analysis_inputs_v2/: the per-entity inputs of the lift tables (one vector per
                                  seed movie and per person and modality), with the year-masked text columns
README.md  LICENSE.md  CHANGELOG.md  MANIFEST.sha256  restore_layout.py
```

Embedding tables:

{{CONTENTS}}

The RotatE variants: `kg` (full graph), `kg_heldout_genre`, `_rating` (`schema:contentRating`), `_decade`
(`schema:datePublished`), `_language` (`schema:inLanguage`), `_all_labels` (the four together) and
`_person_labels` (`schema:birthDate`, `schema:birthPlace`). Each held-out model was trained on the graph without those
triples, so it can be used to predict them without having seen the answer. RotatE is trained at complex
dimension 256; vectors are exported as 512 real values (real and imaginary parts).

## 2. Table format

Every Parquet table (zstd) has the columns `entity_id`, `kg_uri`, `source_url`, `filename`, `model_id`,
`embedding` (`FixedSizeList[float32]`); the all-node RotatE tables add `node_kind` and `pykeen_label`, the person
audio table adds `flag` (`ok`, or `silent` for 3 clips without sound). Every vector is L2-normalised, so cosine
similarity equals the dot product. Each HDF5 file holds the same rows in the same order (`parquet_row ==
hdf5_index`), one group per table (`/image`, …, `/kg`, `/kg_heldout_genre`, `/kg_pykeen_entities`, …) with the
datasets `embeddings`, `entity_id`, `kg_uri`, `source_url`, `filename` and the attributes `model_id`, `embed_dim`,
`count`.

```python
import numpy as np, pandas as pd
images = pd.read_parquet("embeddings/image/image_embeddings.parquet")
X = np.stack(images["embedding"].to_numpy())          # (33247, 768)
```

## 3. Identifiers: from a graph node to its vectors

There is no RDF pointer file; graph and tables are linked by identifiers:

- every IMDb entity has one canonical IRI ending in a slash (`https://www.imdb.com/title/tt0096895/`,
  `https://www.imdb.com/name/nm0000107/`); `kg_uri` is that IRI and `entity_id` its last path segment
  (`tt0096895`);
- `source_url` is the IRI of what was embedded: the `schema:image` / `schema:thumbnail` node (image), the
  `schema:VideoObject` (video, person audio), the YouTube URL of the recording (audio), the source of the text
  (text) or empty (RotatE);
- text rows are named after their source (`tt0096895_abstract.txt`, `tt0096895_synopsis.txt`,
  `tt0096895_review_<n>.txt`, `tt0096895_caption_<rm id>.txt`, `nm0000107_bio.txt`). These are row names only:
  **no text is published**, and the synopsis is not in the graph (its page is, through `schema:subjectOf`).

Per-item vectors join on `(kg_uri, source_url)`, per-entity vectors on `entity_id`. The full rules and a worked
example on *Batman* (1989) are in the repository README, section "Identifiers and file names".

## 4. Querying the graph

No endpoint is needed: the graph loads into an in-memory [pyoxigraph](https://pyoxigraph.readthedocs.io/) store
in a few seconds (`pip install pyoxigraph`):

```python
import gzip, pyoxigraph as ox
store = ox.Store()
with gzip.open("kg/imdb_kg_v1.2.ttl.gz", "rb") as fh:
    store.bulk_load(fh, format=ox.RdfFormat.TURTLE)
print(next(iter(store.query("SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }")))["n"].value)   # 1802289
```

The competency questions run as a test suite (22 questions × 376 seed movies), from this folder:

```bash
pip install pyoxigraph pytest
IMDB4M_KG=kg/imdb_kg_v1.2.ttl.gz pytest cq -q
```

Worked queries (cast and character names, soundtracks and their YouTube links, the plot-summary page, a person's
videos and their audio, Wikidata links) with their outputs, and the known gaps of the graph, are in the query
guide: `docs/query_guide.md` in the repository.

## 5. Reproducing a result

`tutorials/03_reproduce_lift_table_cell.ipynb` in the repository recomputes one cell of the movie lift table
(image × decade) from this deposit only (the graph, `embeddings/image/` and `evaluation/movies/pool.csv`):

```bash
IMDB4M_PACKAGE=/path/to/this/folder jupyter nbconvert --to notebook --execute tutorials/03_reproduce_lift_table_cell.ipynb
```

## 6. Integrity

`MANIFEST.sha256` lists every other file twice: a comment line `#> <bytes>  <path>` with its size and its path
in the folder layout, then a `sha256sum` line `<sha256>  <Zenodo file name>`. In the folder of the downloaded
files, before restoring the layout:

```bash
sha256sum -c MANIFEST.sha256
```

or, on any system and in either layout, `python restore_layout.py --check`.

## 7. Licences

See `LICENSE.md`. The content of the graph belongs to IMDb and is shared for non-commercial research;
its free texts are paraphrases and the review authors are pseudonymised. The embeddings, models,
annotations, gold standard, competency questions, shapes, VoID and evaluation files are released under
CC BY-NC 4.0; the code is released under the MIT licence. The Wikidata snapshots under `evaluation/`
are CC0, the media are not redistributed, and the encoders have their own licences.

## 8. Citation

Please cite the article and this deposit:

> {{CITATION}} <https://doi.org/{{DOI}}>
