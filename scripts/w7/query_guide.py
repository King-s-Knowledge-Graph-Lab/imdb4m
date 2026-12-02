#!/usr/bin/env python3
"""W7a-2: write ``docs/query_guide.md`` ("Querying IMDB4M") with the real outputs of its queries.

Every query of the guide is run with pyoxigraph on the released graph (plus the sameAs file for the Wikidata
query) and its result is pasted below it, so the guide cannot drift from the graph:

    python -m scripts.w7.query_guide            # write docs/query_guide.md
    python -m scripts.w7.query_guide --check    # exit 1 if the committed guide differs from a fresh render
"""
from __future__ import annotations

import argparse
import difflib
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import load_store  # noqa: E402

KG = REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz"
SAMEAS = REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl"
OUT = REPO / "docs/query_guide.md"
PREFIXES = "PREFIX schema: <http://schema.org/>\nPREFIX owl: <http://www.w3.org/2002/07/owl#>\n"

FIVE_LINES = '''\
import gzip, pyoxigraph as ox
store = ox.Store()
with gzip.open("imdb_kg_v1.2.ttl.gz", "rb") as fh:
    store.bulk_load(fh, format=ox.RdfFormat.TURTLE)
print(next(iter(store.query("SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }")))["n"].value)
'''

QUERIES = {
    "cast_roles": """\
SELECT ?actorName ?characterName WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:actor ?role .
  ?role a schema:PerformanceRole ;
        schema:actor ?actor ;
        schema:characterName ?characterName .
  ?actor schema:name ?actorName .
}
ORDER BY ?actorName ?characterName""",
    "cast_direct": """\
SELECT ?actor ?actorName WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:actor ?actor .
  ?actor a schema:Person ;
         schema:name ?actorName .
}
ORDER BY ?actorName""",
    "soundtrack": """\
SELECT ?track ?youtube ?performer ?composition ?author WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:audio ?recording .
  ?recording a schema:MusicRecording ;
             schema:name ?track .
  OPTIONAL { ?recording schema:url ?youtube }
  OPTIONAL { ?recording schema:byArtist/schema:name ?performer }
  OPTIONAL { ?recording schema:recordingOf ?work .
             ?work a schema:MusicComposition ; schema:name ?composition .
             OPTIONAL { ?work schema:author/schema:name ?author } }
}
ORDER BY ?track ?performer ?author""",
    "plot_page": """\
SELECT ?page ?type WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:subjectOf ?page .
  ?page a ?type .
}""",
    "person_videos": """\
SELECT ?video ?videoName ?audioType ?basedOn WHERE {
  <https://www.imdb.com/name/nm0000107/> schema:video ?video .
  ?video a schema:VideoObject ;
         schema:name ?videoName .
  OPTIONAL { ?video schema:audio ?audio .
             ?audio a ?audioType ;
                    schema:isBasedOn ?basedOn . }
}
ORDER BY ?video""",
    "wikidata": """\
SELECT ?entity ?name ?wikidata WHERE {
  VALUES ?entity { <https://www.imdb.com/title/tt0096895/>
                   <https://www.imdb.com/name/nm0000474/>
                   <https://www.imdb.com/name/nm0000107/>
                   <https://www.imdb.com/name/nm0000197/> }
  ?entity schema:name ?name .
  OPTIONAL { ?entity owl:sameAs ?wikidata }
}
ORDER BY ?entity""",
}

TEMPLATE = """\
# Querying IMDB4M

IMDB4M v1.2 is distributed as a Turtle dump (`imdb_kg_v1.2.ttl.gz`, {triples:,} triples) plus the Wikidata links
in a separate file (`sameas_mappings_v1.2.ttl`). There is no public SPARQL endpoint: the graph is small enough to
load into an in-memory store on a laptop. This guide uses [pyoxigraph](https://pyoxigraph.readthedocs.io/), which
loads the graph in a few seconds; rdflib works too (about a minute) and gives the same answers. Every output
below is the real output on the released graph, produced by `scripts/w7/query_guide.py`.

## Load and query in five lines

`pip install pyoxigraph`, download `imdb_kg_v1.2.ttl.gz` from the Zenodo record (folder `kg/`), then:

```python
{five_lines}```

```text
{five_lines_output}
```

The queries below are run with `store.query(PREFIXES + query)`, where

```sparql
{prefixes}```

## Competency-question test suite

The 22 competency questions of the article (`QA/sparql_queries.txt`, one question per query, `?movie` bound to
one seed movie at a time) are a pytest suite: one case per question and seed movie (22 × 376 = 8,272), each
checking the number of result rows against `expected_counts.csv`. 8,185 of the 8,272 pairs have at least one
answer; the 87 empty pairs (soundtracks by composer 28, Metacritic score 18, budget 17, content rating 6,
characters played 6, stills featuring an actor 4, trailer 3, trailer duration 3, alternate names 2) are listed in
`results/w7/cq_empty_pairs.csv`. With only `pip install pyoxigraph pytest` and the graph file:

```bash
IMDB4M_KG=/path/to/imdb_kg_v1.2.ttl.gz pytest cq_tests -q
```

(in the Zenodo package the folder is `cq/`: `IMDB4M_KG=kg/imdb_kg_v1.2.ttl.gz pytest cq -q`). The suite takes
about 10 seconds. New questions are added by appending them to the query file and regenerating the expected
counts with `scripts/w7/cq_expected_counts.py`.

## Worked queries on *Batman* (1989, tt0096895)

### Cast with character names

Roles are blank nodes typed `schema:PerformanceRole`: movie → `schema:actor` → role → `schema:actor` → person,
with the character on the role (`schema:characterName`).

```sparql
{cast_roles}
```

{cast_roles_output}

The movie is also linked **directly** to people by `schema:actor` (movie → person). The two patterns come from
different pages and give overlapping but different sets of people: the direct links are the cast listed on the
movie's own IMDb page (without character names); the role nodes come from the filmographies on the crawled
actors' pages (with character names). Here Michael Keaton and Kim Basinger have only a direct link, Tip Tipping
only a role. Use the role pattern when you need character names, the direct links for the cast as the movie page
lists it, and the union of both for everyone who appears in the movie.

```sparql
{cast_direct}
```

{cast_direct_output}

### Soundtrack

Each soundtrack entry is a blank node typed `schema:MusicRecording` (movie → `schema:audio`), with its
YouTube link (`schema:url`, an IRI; at most one per recording, {youtube_links:,} in the graph), its performers
(`schema:byArtist`) and, when IMDb lists them, the composition (`schema:recordingOf` →
`schema:MusicComposition`) and its authors. A recording without a matched YouTube video has no `schema:url`.

```sparql
{soundtrack}
```

{soundtrack_output}

The CLAP vector of a recording is the row of the audio embedding table (`embeddings/audio/audio_embeddings.parquet`)
whose `kg_uri` is the movie and whose `source_url` is the recording's `schema:url` (3,984 of the 3,986 soundtrack
rows with a URL have it in the graph; `results/v12_merge/soundtrack_links_report.json`).

### Plot-summary page

Each seed movie points to its IMDb plot-summary page (`schema:subjectOf` → `schema:WebPage`). The synopsis text
itself is not in the graph or in any released file; only its BGE embedding is released.

```sparql
{plot_page}
```

{plot_page_output}

### A person's videos and their audio

Videos are `schema:VideoObject` IRIs (person → `schema:video`). In v1.2 a video whose sound track was embedded
has an audio node: a blank `schema:AudioObject` (video → `schema:audio`) whose `schema:isBasedOn` is the video.
Its CLAP vector is in `person_audio_embeddings.parquet`: the row with the video as `source_url` and the person as
`entity_id`. Here for Kim Basinger (nm0000107):

```sparql
{person_videos}
```

{person_videos_output}

### Wikidata links

The `owl:sameAs` links to Wikidata are in `sameas_mappings_v1.2.ttl` (4,660 links: 376 seed movies and 4,284
people). Load it into the same store (`store.bulk_load(path="sameas_mappings_v1.2.ttl",
format=ox.RdfFormat.TURTLE)`), then:

```sparql
{wikidata}
```

{wikidata_output}

## From an entity to its vectors

The embedding tables are joined to the graph on `entity_id` (per-entity vectors) or `source_url` (per-item
vectors); see [Python: Joining KG and Vectors](../README.md#python-joining-kg-and-vectors) and
[Identifiers and file names](../README.md#identifiers-and-file-names) in the README.

## Known gaps

- Context-tier titles (the 50,005 `schema:Movie` nodes that are not seed movies) include TV series, episodes and
  shorts, all typed `schema:Movie`.
- 279 `tt` IRIs are only objects of `schema:isSimilarTo` ("similar titles" that were never crawled) and have no
  type.
- Actor filmographies stop at 2019: 1,613 filmography titles are dated 2019, 4 are dated 2020.
- 6 seed movies have no `schema:PerformanceRole`: *Bowling for Columbine*, *Soorarai Pottru*, *The Father*,
  *Soul*, *Dil Bechara*, *Hamilton*. Their cast is in the direct `schema:actor` links.
"""


def term(t) -> str:
    if t is None:
        return ""
    value = t.value
    return f"<{value}>" if t.__class__.__name__ == "NamedNode" else value


def table(store, query: str) -> str:
    res = store.query(PREFIXES + query)
    cols = [v.value for v in res.variables]
    rows = [[term(r[c]).replace("|", "\\|") for c in cols] for r in res]
    lines = ["| " + " | ".join(f"`{c}`" for c in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + f"\n\n({len(rows)} row{'' if len(rows) == 1 else 's'})"


def five_lines_output(kg: Path) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(FIVE_LINES.replace('"imdb_kg_v1.2.ttl.gz"', repr(str(kg))), {})
    return buf.getvalue().strip()


def render(kg: Path = KG, sameas: Path = SAMEAS) -> str:
    import pyoxigraph as ox

    store = load_store(kg)
    store.bulk_load(path=str(sameas), format=ox.RdfFormat.TURTLE)
    triples = int(five_lines_output(kg))
    youtube = next(iter(store.query(PREFIXES + "SELECT (COUNT(*) AS ?n) WHERE { ?r a schema:MusicRecording ; "
                                    "schema:url ?u }")))["n"].value
    values = {"five_lines": FIVE_LINES, "five_lines_output": str(triples), "prefixes": PREFIXES,
              "triples": triples, "youtube_links": int(youtube)}
    for name, query in QUERIES.items():
        values[name] = query
        values[f"{name}_output"] = table(store, query)
    return TEMPLATE.format(**values)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        diff = list(difflib.unified_diff(OUT.read_text(encoding="utf-8").splitlines(), text.splitlines(),
                                         "committed", "fresh", lineterm=""))
        print("\n".join(diff) or "query guide is up to date")
        return 1 if diff else 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
