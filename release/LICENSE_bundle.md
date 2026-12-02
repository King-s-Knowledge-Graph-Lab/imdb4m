# IMDB4M v1.2: licence and use

## 1. Ownership

The content of IMDB4M is derived from IMDb, a privately owned web resource, and belongs to IMDb.
The graph (`kg/imdb_kg_v1.2.ttl.gz`) holds IMDb's identifiers and facts, shared for non-commercial
research. Its free texts (plot outlines, reviews and their titles, biographies, video descriptions)
are paraphrases generated for IMDB4M, and the authors of the reviews are pseudonymised.

## 2. Derived material: CC BY-NC 4.0

The embeddings and trained models (`embeddings/`), the annotations and gold standard (`gold/`), the
competency questions and expected counts (`cq/`), the SHACL shapes and their report (`shapes/`), the
VoID description (`kg/void.ttl`) and the evaluation pools and labels (`evaluation/`) are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), as they are derived from IMDb content.
Attribute IMDB4M (see `README.md`, Citation).

## 3. Code: MIT

The code in this deposit (`restore_layout.py`, the Python files under `cq/`, `shapes/validate.py`)
and the code at https://github.com/King-s-Knowledge-Graph-Lab/imdb4m are released under the MIT licence.

## 4. Removal requests

To request the removal of an entity, a text or a link, open an issue in the GitHub repository.

## 5. Wikidata

The Wikidata snapshots under `evaluation/` (`wikidata_p364_raw.json`, `wikidata_raw.json` and the labels derived
from them) and the `owl:sameAs` targets in `kg/sameas_mappings_v1.2.ttl` come from Wikidata, available under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

## 6. Media

**No image, video or audio file is redistributed.** Only their IRIs, file names and derived embedding vectors
are. The media remain the property of their rights-holders (studios, artists, IMDb, YouTube uploaders, …).

## 7. Pre-trained models

The vectors were produced with third-party models, each under its own licence (see the model cards):

* [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14)
* [`microsoft/xclip-base-patch32`](https://huggingface.co/microsoft/xclip-base-patch32)
* [`laion/larger_clap_music_and_speech`](https://huggingface.co/laion/larger_clap_music_and_speech)
* [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5)

The RotatE models were trained with [PyKEEN](https://github.com/pykeen/pykeen).

## 8. No warranty

THE DATASET IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED. THE AUTHORS SHALL NOT BE
LIABLE FOR ANY CLAIM, DAMAGE, OR OTHER LIABILITY ARISING FROM THE USE OF THE DATASET.
