# Querying IMDB4M

IMDB4M v1.2 is distributed as a Turtle dump (`imdb_kg_v1.2.ttl.gz`, 1,802,289 triples) plus the Wikidata links
in a separate file (`sameas_mappings_v1.2.ttl`). There is no public SPARQL endpoint: the graph is small enough to
load into an in-memory store on a laptop. This guide uses [pyoxigraph](https://pyoxigraph.readthedocs.io/), which
loads the graph in a few seconds; rdflib works too (about a minute) and gives the same answers. Every output
below is the real output on the released graph, produced by `scripts/w7/query_guide.py`.

## Load and query in five lines

`pip install pyoxigraph`, download `imdb_kg_v1.2.ttl.gz` from the Zenodo record (folder `kg/`), then:

```python
import gzip, pyoxigraph as ox
store = ox.Store()
with gzip.open("imdb_kg_v1.2.ttl.gz", "rb") as fh:
    store.bulk_load(fh, format=ox.RdfFormat.TURTLE)
print(next(iter(store.query("SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }")))["n"].value)
```

```text
1802289
```

The queries below are run with `store.query(PREFIXES + query)`, where

```sparql
PREFIX schema: <http://schema.org/>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
```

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
SELECT ?actorName ?characterName WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:actor ?role .
  ?role a schema:PerformanceRole ;
        schema:actor ?actor ;
        schema:characterName ?characterName .
  ?actor schema:name ?actorName .
}
ORDER BY ?actorName ?characterName
```

| `actorName` | `characterName` |
|---|---|
| Billy Dee Williams | Harvey Dent |
| Carl Chase | Goon |
| Christopher Fairbank | Nic |
| David Baxt | Dr. Wayne |
| Edwin Craig | Rotelli |
| George Lane Cooper | Goon |
| Jack Nicholson | Joker |
| Jack Palance | Grissom |
| Lee Wallace | Mayor |
| Pat Gorman | Cop at Axis Chemicals |
| Philip Tan | Goon |
| Richard Strange | Goon |
| Robert Wuhl | Alexander Knox |
| Sam Douglas | Lawyer |
| Terence Plummer | Goon |
| Tip Tipping | Smylex Poisoned Punk |

(16 rows)

The movie is also linked **directly** to people by `schema:actor` (movie → person). The two patterns come from
different pages and give overlapping but different sets of people: the direct links are the cast listed on the
movie's own IMDb page (without character names); the role nodes come from the filmographies on the crawled
actors' pages (with character names). Here Michael Keaton and Kim Basinger have only a direct link, Tip Tipping
only a role. Use the role pattern when you need character names, the direct links for the cast as the movie page
lists it, and the union of both for everyone who appears in the movie.

```sparql
SELECT ?actor ?actorName WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:actor ?actor .
  ?actor a schema:Person ;
         schema:name ?actorName .
}
ORDER BY ?actorName
```

| `actor` | `actorName` |
|---|---|
| <https://www.imdb.com/name/nm0001850/> | Billy Dee Williams |
| <https://www.imdb.com/name/nm0153704/> | Carl Chase |
| <https://www.imdb.com/name/nm0178059/> | George Lane Cooper |
| <https://www.imdb.com/name/nm0000197/> | Jack Nicholson |
| <https://www.imdb.com/name/nm0001588/> | Jack Palance |
| <https://www.imdb.com/name/nm0355717/> | Jerry Hall |
| <https://www.imdb.com/name/nm0000107/> | Kim Basinger |
| <https://www.imdb.com/name/nm0908751/> | Lee Wallace |
| <https://www.imdb.com/name/nm0567881/> | Mac McDonald |
| <https://www.imdb.com/name/nm0001284/> | Michael Gough |
| <https://www.imdb.com/name/nm0000474/> | Michael Keaton |
| <https://www.imdb.com/name/nm0385757/> | Pat Hingle |
| <https://www.imdb.com/name/nm0848883/> | Philip Tan |
| <https://www.imdb.com/name/nm0833380/> | Richard Strange |
| <https://www.imdb.com/name/nm0943237/> | Robert Wuhl |
| <https://www.imdb.com/name/nm0687658/> | Terence Plummer |
| <https://www.imdb.com/name/nm0910145/> | Tracey Walter |
| <https://www.imdb.com/name/nm0393853/> | William Hootkins |

(18 rows)

### Soundtrack

Each soundtrack entry is a blank node typed `schema:MusicRecording` (movie → `schema:audio`), with its
YouTube link (`schema:url`, an IRI; at most one per recording, 4,015 in the graph), its performers
(`schema:byArtist`) and, when IMDb lists them, the composition (`schema:recordingOf` →
`schema:MusicComposition`) and its authors. A recording without a matched YouTube video has no `schema:url`.

```sparql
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
ORDER BY ?track ?performer ?author
```

| `track` | `youtube` | `performer` | `composition` | `author` |
|---|---|---|---|---|
| Batdance |  | Sounds of Blackness |  |  |
| Beautiful Dreamer | <https://www.youtube.com/watch?v=H3bn4YO6NKs> |  | Beautiful Dreamer | Stephen Foster |
| Electric Chair | <https://www.youtube.com/watch?v=kIjZwhHuB5s> |  |  |  |
| Lemon Crush | <https://www.youtube.com/watch?v=gMi0ZwMOq68> |  |  |  |
| Partyman | <https://www.youtube.com/watch?v=AjY8HvpNu6o> |  |  |  |
| Scandalous | <https://www.youtube.com/watch?v=QN4EB8z4oTA> | Prince | Scandalous | John L. Nelson |
| Scandalous | <https://www.youtube.com/watch?v=QN4EB8z4oTA> | Prince | Scandalous | Prince |
| Serenade no. 13 in G, K. 525 ('Eine Kleine Nachtmusik'), second movement | <https://www.youtube.com/watch?v=psL8JKqy4tc> |  | Serenade no. 13 in G, K. 525 ('Eine Kleine Nachtmusik'), second movement | Wolfgang Amadeus Mozart |
| The Arms of Orion | <https://www.youtube.com/watch?v=9lFa75IUfuc> | Prince | The Arms of Orion | Prince |
| The Arms of Orion | <https://www.youtube.com/watch?v=9lFa75IUfuc> | Sheena Easton | The Arms of Orion | Prince |
| The Future | <https://www.youtube.com/watch?v=vzBmOEAIOHc> |  |  |  |
| Theme From A Summer Place | <https://www.youtube.com/watch?v=3ofmPuHBCCc> | Percy Faith and His Orchestra | Theme From A Summer Place | Max Steiner |
| There'll Be A Hot Time In The Old Town Tonight | <https://www.youtube.com/watch?v=0pwadwCKT4g> | Jack Nicholson | There'll Be A Hot Time In The Old Town Tonight | Joe Hayden |
| There'll Be A Hot Time In The Old Town Tonight | <https://www.youtube.com/watch?v=0pwadwCKT4g> | Jack Nicholson | There'll Be A Hot Time In The Old Town Tonight | Theodore A. Metz |
| Trust | <https://www.youtube.com/watch?v=jsw0Sht66BA> |  |  |  |
| Vicki Waiting | <https://www.youtube.com/watch?v=_uPacOTApbM> |  |  |  |

(16 rows)

The CLAP vector of a recording is the row of the audio embedding table (`embeddings/audio/audio_embeddings.parquet`)
whose `kg_uri` is the movie and whose `source_url` is the recording's `schema:url` (3,984 of the 3,986 soundtrack
rows with a URL have it in the graph; `python -m scripts.v12.check_soundtrack_links` reports the count).

### Plot-summary page

Each seed movie points to its IMDb plot-summary page (`schema:subjectOf` → `schema:WebPage`). The synopsis text
itself is not in the graph or in any released file; only its BGE embedding is released.

```sparql
SELECT ?page ?type WHERE {
  <https://www.imdb.com/title/tt0096895/> schema:subjectOf ?page .
  ?page a ?type .
}
```

| `page` | `type` |
|---|---|
| <https://www.imdb.com/title/tt0096895/plotsummary/> | <http://schema.org/WebPage> |

(1 row)

### A person's videos and their audio

Videos are `schema:VideoObject` IRIs (person → `schema:video`). In v1.2 a video whose sound track was embedded
has an audio node: a blank `schema:AudioObject` (video → `schema:audio`) whose `schema:isBasedOn` is the video.
Its CLAP vector is in `person_audio_embeddings.parquet`: the row with the video as `source_url` and the person as
`entity_id`. Here for Kim Basinger (nm0000107):

```sparql
SELECT ?video ?videoName ?audioType ?basedOn WHERE {
  <https://www.imdb.com/name/nm0000107/> schema:video ?video .
  ?video a schema:VideoObject ;
         schema:name ?videoName .
  OPTIONAL { ?video schema:audio ?audio .
             ?audio a ?audioType ;
                    schema:isBasedOn ?basedOn . }
}
ORDER BY ?video
```

| `video` | `videoName` | `audioType` | `basedOn` |
|---|---|---|---|
| <https://www.imdb.com/video/vi2403123993/> | Official Trailer | <http://schema.org/AudioObject> | <https://www.imdb.com/video/vi2403123993/> |

(1 row)

### Wikidata links

The `owl:sameAs` links to Wikidata are in `sameas_mappings_v1.2.ttl` (4,660 links: 376 seed movies and 4,284
people). Load it into the same store (`store.bulk_load(path="sameas_mappings_v1.2.ttl",
format=ox.RdfFormat.TURTLE)`), then:

```sparql
SELECT ?entity ?name ?wikidata WHERE {
  VALUES ?entity { <https://www.imdb.com/title/tt0096895/>
                   <https://www.imdb.com/name/nm0000474/>
                   <https://www.imdb.com/name/nm0000107/>
                   <https://www.imdb.com/name/nm0000197/> }
  ?entity schema:name ?name .
  OPTIONAL { ?entity owl:sameAs ?wikidata }
}
ORDER BY ?entity
```

| `entity` | `name` | `wikidata` |
|---|---|---|
| <https://www.imdb.com/name/nm0000107/> | Kim Basinger | <http://www.wikidata.org/entity/Q131380> |
| <https://www.imdb.com/name/nm0000197/> | Jack Nicholson | <http://www.wikidata.org/entity/Q39792> |
| <https://www.imdb.com/name/nm0000474/> | Michael Keaton | <http://www.wikidata.org/entity/Q138005> |
| <https://www.imdb.com/title/tt0096895/> | Batman | <http://www.wikidata.org/entity/Q116852> |

(4 rows)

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
