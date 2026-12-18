<div align="center">

# IMDB4M

### A Multimodal Knowledge Graph of Movies with Linked Media and Embeddings

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24309527-1682D4)](https://doi.org/10.5281/zenodo.24309527)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

This repository holds the code of IMDB4M: the pipeline that builds the graph, the SHACL shapes, the competency
questions, the tutorials, and a script that reproduces the numbers of the paper from the released data. The data
(the graph, the Wikidata links, the embeddings, the gold standard and the evaluation inputs) are on Zenodo:
[10.5281/zenodo.24309527](https://doi.org/10.5281/zenodo.24309527).

## 1. Overview

IMDB4M is a knowledge graph of movies and the people who make them, modelled with `schema.org`, in which text,
images, video, and audio are typed objects linked to the entities they describe. It holds 1,802,289 triples in three
tiers:

- **Seed tier**: 376 movies with text, images, trailers and soundtrack audio;
- **Person tier**: 5,484 persons (actors, directors, and composers) with text, images, videos, and the audio of
  their videos;
- **Context tier**: 50,005 movies from the persons' filmographies, with symbolic metadata.

Movies and persons are aligned with Wikidata through their IMDb identifiers (`owl:sameAs`, in a separate file), and
soundtracks are linked to YouTube recordings. The graph follows *linking over hosting*: it stores the URLs of the
media on IMDb and YouTube, not the media themselves, and the release adds per-modality embeddings (CLIP, X-CLIP,
CLAP, BGE, and RotatE) computed from them.

The graph is validated with 22 competency questions, SHACL shapes, a gold standard of 20 seed and 20 context-tier
movies, and a manual assessment of the soundtrack links and of the person audio by two annotators: 129 of the 148
retrieved soundtrack links are correct, with a Cohen's κ of 0.76 between the annotators on the links and 0.71 on the
person audio.

<p align="center"><img src="docs/imdb_example.png" alt="An IMDB4M movie with its linked modalities" width="700"></p>

Repository layout:

| Folder | Contents |
|---|---|
| `extractor/`, `scripts/parsing/`, `pop/` | Parsing of saved IMDb pages into RDF |
| `data/seeds/` | Seed lists: the four IMDb advanced-search exports that define the 376 seed movies, and the 20-movie QA sample (IMDb IDs, titles, ratings, vote counts) |
| `scripts/v12/`, `kg_cleanup/` | Construction of the v1.2 graph (merge, canonical IRIs, alignment with the media) |
| `linker/`, `scripts/soundtrack/` | Linking of soundtracks to YouTube recordings |
| `embeddings/` | Media, text and RotatE embeddings |
| `scripts/wikidata/` | Wikidata alignment |
| `shapes/`, `scripts/shacl/` | SHACL shapes and validator |
| `cq_tests/`, `QA/` | Competency questions as a test suite, gold answers and QA evaluation |
| `scripts/analysis/`, `scripts/eval_v2/`, `plots/` | Statistics, validation and evaluation of the paper |
| `reproduce/` | Reproduction of the paper's numbers from the Zenodo package |
| `tutorials/` | Notebooks on retrieval, graph statistics and one cell of the evaluation |
| `release/` | Construction and checks of the Zenodo package (`restore_layout.py`) |
| `docs/query_guide.md` | Worked SPARQL queries |
| `void.ttl` | VoID description of the dataset |

## 2. Get the package from Zenodo

The package is the Zenodo record [10.5281/zenodo.24309527](https://doi.org/10.5281/zenodo.24309527). Zenodo keeps no
folders, so every file is stored under its path with `/` replaced by `__` (for example
`kg__imdb_kg_v1.2.ttl.gz` for `kg/imdb_kg_v1.2.ttl.gz`), and `MANIFEST.sha256` lists the size and SHA-256 of every
file. `restore_layout.py`, in the record, moves the files into their folders and checks them:

```bash
pip install zenodo_get
zenodo_get 10.5281/zenodo.24309527 -o imdb4m_v1.2/
cd imdb4m_v1.2
python restore_layout.py           # flat names -> folders
python restore_layout.py --check   # sizes and SHA-256 against MANIFEST.sha256
```

The package holds the graph (`kg/`), the Wikidata links, the SHACL shapes, the competency questions with their
expected counts (`cq/`), the embeddings (`embeddings/`), the gold standard and the human judgements (`gold/`), and the
evaluation inputs (`evaluation/`). Its README describes every file. The reproduction script below reads the package
in either layout.

## 3. Install

Python 3.10 or later.

```bash
git clone https://github.com/King-s-Knowledge-Graph-Lab/imdb4m.git
cd imdb4m
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-reproduce.txt   # enough for the reproduction, queries, SHACL and the tests
pip install -r requirements.txt             # only to rebuild the resource (parsing, linking, embeddings)
```

## 4. Reproduce the paper

```bash
python -m reproduce --package /path/to/imdb4m_v1.2 --quick   # statistics, CQs, validation, point values
python -m reproduce --package /path/to/imdb4m_v1.2 --shacl   # everything, with the bootstrap, the probe and SHACL
```

The script checks the SHA-256 of every file it reads against the package's manifest, runs on the CPU with seed 0
and no network access, and compares every value with `reproduce/expected.json`, the values of the paper with their
tolerance (exact for counts, half a unit of the last printed digit otherwise). It writes `report.md` and
`report.json` to `--out` (default `reproduce_out/`), grouped by section of the paper, and exits with 0 only if
every value passes. `--quick` skips the bootstrap intervals and the linear probe and takes about 20 minutes on a
laptop CPU; the SHACL report runs only with `--shacl`.
[reproduce/README.md](reproduce/README.md) lists what is reproduced, the runtimes, and what is not reproduced (the
acquisition of the source pages and the media, the live Wikidata queries, the RotatE training and the media embeddings).

The test suite runs with `pytest`; tests that need the raw data or the build outputs of the pipeline are skipped.
`IMDB4M_KG=<package>/kg/imdb_kg_v1.2.ttl.gz` enables the competency-question tests, and `IMDB4M_PACKAGE=<package>`
the end-to-end `--quick` run.

A GitHub action (`.github/workflows/validate.yml`) runs the competency questions, the tests of the SHACL shapes and
the SHACL validation of the released graph on every push and pull request.

## 5. Query the graph

The graph and its Wikidata links can be queried at a public, read-only SPARQL endpoint, as two named graphs:
<https://radio.liverpool.ac.uk/imdb4m/sparql>. The graph also loads into an in-memory store:

```python
import gzip, pyoxigraph as ox
store = ox.Store()
with gzip.open("kg/imdb_kg_v1.2.ttl.gz", "rb") as fh:
    store.bulk_load(fh, format=ox.RdfFormat.TURTLE)
print(next(iter(store.query("SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }")))["n"].value)   # 1802289
```

The 22 competency questions run as a test suite, one case per question and seed movie:

```bash
IMDB4M_KG=/path/to/imdb_kg_v1.2.ttl.gz pytest cq_tests -q
```

[docs/query_guide.md](docs/query_guide.md) has worked queries on *Batman* (1989): cast and characters, soundtrack,
plot-summary page, a person's videos and their audio, Wikidata links, the step from an entity to its vectors, and the
known gaps. Movies are linked to their cast by `schema:actor` in two ways: directly to persons
(`movie schema:actor person`, the cast of the movie's page) and to performance roles for the characters
(`movie schema:actor role`, where `role` is a `schema:PerformanceRole` with `schema:actor person` and
`schema:characterName`):

```sparql
PREFIX schema: <http://schema.org/>
SELECT ?name ?character WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:actor ?role .
  ?role a schema:PerformanceRole ; schema:actor ?person ; schema:characterName ?character .
  ?person schema:name ?name .
}
```

The SHACL shapes validate the graph with its Wikidata links: `python -m scripts.shacl.validate` (on a local copy of
the graph), or `python -m reproduce --package <dir> --shacl --steps shacl` on the package.

## 6. Rebuild from scratch

Rebuilding needs `requirements.txt` (Section 3). The pipeline starts from saved source pages (the IMDb movie,
person, soundtrack and plot-summary pages), which are not distributed; the code that acquired them and the media is
not part of this repository. The repository includes the code of every other step: the parsing of the saved pages
into RDF (`extractor/`, `scripts/parsing/`, `pop/`), the expansion, pruning and reconciliation of the graph
(`scripts/v12/`, `kg_cleanup/`), the linking of the soundtracks to YouTube recordings (`linker/`,
`scripts/soundtrack/`), the Wikidata alignment (`scripts/wikidata/`), the embeddings (`embeddings/`,
`scripts/runs/`) and the validation (`shapes/`, `scripts/shacl/`, `cq_tests/`, `QA/`). The media of the graph can
be retrieved from their URLs in the graph. The YouTube linking needs API keys for the YouTube Data API and Gemini
in a `.env` file at the repository root:

```bash
cp .env.template .env   # then fill in YOUTUBE_API_KEY and GEMINI_API_KEY
```

The IMDb pages change over time, so a rebuild from newer pages gives a different graph. The released graph is the
one on Zenodo.

## 7. Citation

If you use IMDB4M, please cite the paper and the dataset:

```bibtex
@unpublished{reklos2026imdb4m,
  title   = {{IMDB4M}: a Multimodal Knowledge Graph of Movies with Linked Media and Embeddings},
  author  = {Reklos, Ioannis and de Berardinis, Jacopo and Simperl, Elena and Mero{\~n}o-Pe{\~n}uela, Albert},
  year    = {2026},
  note    = {Under review}
}

@dataset{reklos2026imdb4m_data,
  title   = {{IMDB4M}: a Multimodal Knowledge Graph of Movies with Linked Media and Embeddings (v1.2)},
  author  = {Reklos, Ioannis and de Berardinis, Jacopo and Simperl, Elena and Mero{\~n}o-Pe{\~n}uela, Albert},
  year    = {2026},
  version = {1.2},
  doi     = {10.5281/zenodo.24309527},
  url     = {https://doi.org/10.5281/zenodo.24309527}
}
```

## 8. Licence

**Licence.** The content of the graph belongs to IMDb and is shared for non-commercial research; its free texts are paraphrases generated for IMDB4M, and the review authors are pseudonymised. The embeddings, trained models, annotations and gold standard of the Zenodo record are released under CC BY-NC 4.0, as they are derived from IMDb content. The code of IMDB4M (this repository and the scripts in the Zenodo record) is released under the MIT licence (`LICENSE`). Images, videos and recordings are referenced by URL and remain the property of their owners. To request the removal of an entity, a text or a link, open an issue.
