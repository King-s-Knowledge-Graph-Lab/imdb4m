"""Extract the text sources of the IMDB4M KG for text embedding.

Rows are shaped like media items so the existing Parquet/HDF5 writers can
store text embeddings without a separate schema. The text itself is only held
in memory; the writers store ids, IRIs, row names and vectors.

Row names follow the identifier and file-name convention of v1.2 (README,
"Identifiers and file names"):

- ``tt0096895_abstract.txt``
- ``tt0096895_synopsis.txt``
- ``tt0096895_review_<n>.txt`` (n = 1, 2, ... sorted by the SHA-1 of the review text)
- ``tt0096895_caption_<rm id>.txt`` (``_caption_<n>.txt`` in SHA-1 order if the image has no rm ID)
- ``nm0000107_bio.txt``
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from rdflib import Graph, Literal, Namespace, RDF, URIRef

logger = logging.getLogger(__name__)

SCHEMA = Namespace("http://schema.org/")
TITLE_URI_RE = re.compile(r"https?://www\.imdb\.com/title/(tt\d+)/?")
NAME_URI_RE = re.compile(r"https?://www\.imdb\.com/name/(nm\d+)/?")
PLOT_SUMMARY_URI_RE = re.compile(r"https://www\.imdb\.com/title/(tt\d+)/plotsummary/")
RM_ID_RE = re.compile(r"/(rm\d+)(?:[/?#]|$)")

DEFAULT_SYNOPSIS_PATH = Path("data/text/synopses/synopsis.json")

# Literal predicates attributed to movies in v1.1. In v1.1 ``description`` also
# followed schema:trailer / schema:video / schema:productionBudget /
# schema:aggregateRating from the movie (trailer blurbs and budget strings,
# D17); that branch is gone, so ``description`` now only picks up literals
# asserted on the movie node itself.
TEXT_PREDICATES_V11: Dict[str, URIRef] = {
    "abstract": SCHEMA.abstract,
    "description": SCHEMA.description,
    "reviewBody": SCHEMA.reviewBody,
    "caption": SCHEMA.caption,
}

# Text sources of v1.2: movie text (abstract, synopsis, reviews, captions) and
# person biographies.
TEXT_PREDICATES: Dict[str, Optional[URIRef]] = {
    "abstract": SCHEMA.abstract,
    "synopsis": None,
    "reviewBody": SCHEMA.reviewBody,
    "caption": SCHEMA.caption,
    "bio": SCHEMA.description,
}

ALL_TEXT_SOURCES = ("abstract", "synopsis", "description", "reviewBody", "caption", "bio")

# Filename tag of each source (``tt…_<tag>[_<suffix>].txt``).
FILENAME_TAG = {
    "abstract": "abstract",
    "synopsis": "synopsis",
    "description": "description",
    "reviewBody": "review",
    "caption": "caption",
    "bio": "bio",
}


@dataclass(frozen=True)
class TextItem:
    """One text row with entity linkage metadata."""

    entity_id: str
    kg_uri: str
    source_url: str
    modality: str
    filepath: str
    filename: str
    text: str
    predicate: str
    subject_uri: str


def text_id(item: TextItem) -> str:
    """Stable row id used by progress tracking."""

    return item.filepath


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_kg_graph(kg_path: str | Path) -> Graph:
    """Parse a Turtle or N-Triples KG, optionally gzip-compressed."""

    path = Path(kg_path)
    name = path.name[:-3] if path.name.endswith(".gz") else path.name
    fmt = "nt" if name.endswith(".nt") else "turtle"
    graph = Graph()
    if path.name.endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            graph.parse(fh, format=fmt)
    else:
        graph.parse(str(path), format=fmt)
    return graph


class KGTextScanner:
    """Collect text rows from the KG and the private synopsis file."""

    def __init__(
        self,
        kg_path: str | Path,
        predicates: Optional[Iterable[str]] = None,
        synopsis_path: str | Path = DEFAULT_SYNOPSIS_PATH,
    ) -> None:
        self.kg_path = Path(kg_path)
        self.predicates = list(predicates or TEXT_PREDICATES.keys())
        unknown = sorted(set(self.predicates) - set(ALL_TEXT_SOURCES))
        if unknown:
            raise ValueError(f"Unknown text predicate(s): {', '.join(unknown)}")
        self.synopsis_path = Path(synopsis_path)
        self.stats: Dict[str, Dict[str, int]] = {}

    def scan(self, graph: Optional[Graph] = None) -> Iterator[TextItem]:
        if graph is None:
            logger.info("Parsing KG text sources from %s", self.kg_path)
            graph = load_kg_graph(self.kg_path)

        items: List[TextItem] = []
        for name in self.predicates:
            if name == "synopsis":
                rows = self._synopsis_items(graph)
            elif name == "bio":
                rows = self._bio_items(graph)
            else:
                rows = self._movie_literal_items(graph, name)
            items.extend(rows)
            self.stats[name] = {
                "rows": len(rows),
                "entities": len({r.entity_id for r in rows}),
                **self.stats.get(name, {}),
            }

        seen: Dict[str, TextItem] = {}
        for item in items:
            if item.filename in seen:
                raise ValueError(f"Duplicate text row name {item.filename!r}")
            seen[item.filename] = item

        logger.info("Text rows per source: %s", {k: v["rows"] for k, v in self.stats.items()})
        logger.info("Entities per source: %s", {k: v["entities"] for k, v in self.stats.items()})
        yield from sorted(items, key=lambda i: i.filename)

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------

    def _movie_literal_items(self, graph: Graph, predicate_name: str) -> List[TextItem]:
        predicate = TEXT_PREDICATES_V11[predicate_name]
        tag = FILENAME_TAG[predicate_name]
        skipped = 0
        per_movie: Dict[URIRef, List[Tuple[object, str]]] = defaultdict(list)
        for subject, obj in graph.subject_objects(predicate):
            if not isinstance(obj, Literal):
                skipped += 1
                continue
            text = str(obj).strip()
            if not text:
                skipped += 1
                continue
            movie_uri = self._resolve_movie_uri(graph, subject, predicate_name)
            if movie_uri is None or self._movie_id(movie_uri) is None:
                skipped += 1
                continue
            per_movie[movie_uri].append((subject, text))

        rows: List[TextItem] = []
        for movie_uri, entries in per_movie.items():
            entity_id = self._movie_id(movie_uri)
            entries.sort(key=lambda e: (_sha1(e[1]), str(e[0])))
            for n, (subject, text) in enumerate(entries, start=1):
                if predicate_name == "caption":
                    rm = RM_ID_RE.search(str(subject))
                    suffix = f"_{rm.group(1)}" if rm else f"_{n}"
                    source_url = str(subject)
                elif predicate_name in ("reviewBody", "description"):
                    suffix = f"_{n}"
                    source_url = str(movie_uri)
                else:
                    if len(entries) > 1:
                        raise ValueError(
                            f"{entity_id} has {len(entries)} {predicate_name} literals; expected one"
                        )
                    suffix = ""
                    source_url = str(movie_uri)
                rows.append(self._item(
                    entity_id, str(movie_uri), source_url,
                    f"{entity_id}_{tag}{suffix}.txt", text, predicate_name, str(subject),
                ))
        self.stats[predicate_name] = {"skipped": skipped}
        return rows

    def _synopsis_items(self, graph: Graph) -> List[TextItem]:
        synopses: Dict[str, str] = json.loads(self.synopsis_path.read_text(encoding="utf-8"))

        movies: Dict[str, URIRef] = {}
        for movie in graph.subjects(RDF.type, SCHEMA.Movie):
            if isinstance(movie, URIRef):
                tt = self._movie_id(movie)
                if tt is not None:
                    movies[tt] = movie
        not_movies = sorted(tt for tt in synopses if tt not in movies)
        if not_movies:
            raise ValueError(
                f"{len(not_movies)} synopsis key(s) are not movies in {self.kg_path}: "
                f"{', '.join(not_movies[:10])}"
            )

        rows: List[TextItem] = []
        without_page: List[str] = []
        for tt in sorted(synopses):
            movie = movies[tt]
            pages = sorted(
                str(page) for page in graph.objects(movie, SCHEMA.subjectOf)
                if isinstance(page, URIRef) and PLOT_SUMMARY_URI_RE.fullmatch(str(page))
            )
            text = str(synopses[tt]).strip()
            if not pages or not text:
                without_page.append(tt)
                continue
            rows.append(self._item(
                tt, str(movie), pages[0], f"{tt}_synopsis.txt", text, "synopsis", pages[0],
            ))
        if without_page:
            logger.warning(
                "%d synopsis movie(s) have no plot-summary page in the KG or an empty synopsis: %s",
                len(without_page), ", ".join(without_page),
            )
        self.stats["synopsis"] = {"skipped": len(without_page)}
        return rows

    def _bio_items(self, graph: Graph) -> List[TextItem]:
        per_person: Dict[str, List[Tuple[URIRef, str]]] = defaultdict(list)
        skipped = 0
        for person in graph.subjects(RDF.type, SCHEMA.Person):
            if not isinstance(person, URIRef):
                continue
            m = NAME_URI_RE.fullmatch(str(person))
            for obj in graph.objects(person, SCHEMA.description):
                if not isinstance(obj, Literal) or not str(obj).strip() or m is None:
                    skipped += 1
                    continue
                per_person[m.group(1)].append((person, str(obj).strip()))

        rows: List[TextItem] = []
        for nm, entries in per_person.items():
            if len(entries) > 1:
                raise ValueError(f"{nm} has {len(entries)} biography literals; expected one")
            person, text = entries[0]
            rows.append(self._item(
                nm, str(person), str(person), f"{nm}_bio.txt", text, "bio", str(person),
            ))
        self.stats["bio"] = {"skipped": skipped}
        return rows

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _item(
        entity_id: str, kg_uri: str, source_url: str, filename: str,
        text: str, predicate: str, subject_uri: str,
    ) -> TextItem:
        return TextItem(
            entity_id=entity_id,
            kg_uri=kg_uri,
            source_url=source_url,
            modality="text",
            filepath=f"text://{filename}",
            filename=filename,
            text=text,
            predicate=predicate,
            subject_uri=subject_uri,
        )

    @staticmethod
    def _movie_id(uri: URIRef) -> Optional[str]:
        m = TITLE_URI_RE.fullmatch(str(uri))
        return m.group(1) if m else None

    def _resolve_movie_uri(
        self,
        graph: Graph,
        subject,
        predicate_name: str,
    ) -> Optional[URIRef]:
        if isinstance(subject, URIRef) and self._is_movie(graph, subject):
            return subject

        candidates: List[URIRef] = []
        # Reviews are usually blank nodes linked from the movie by schema:review.
        if predicate_name == "reviewBody":
            candidates.extend(graph.subjects(SCHEMA.review, subject))
            candidates.extend(graph.objects(subject, SCHEMA.itemReviewed))
        # Captions sit on ImageObject nodes linked from movies by schema:image.
        elif predicate_name == "caption":
            candidates.extend(graph.subjects(SCHEMA.image, subject))

        movies = sorted(
            str(c) for c in candidates if isinstance(c, URIRef) and self._is_movie(graph, c)
        )
        return URIRef(movies[0]) if movies else None

    @staticmethod
    def _is_movie(graph: Graph, node: URIRef) -> bool:
        return (node, RDF.type, SCHEMA.Movie) in graph


def scan_text_items(
    kg_path: str | Path,
    predicates: Optional[Iterable[str]] = None,
    synopsis_path: str | Path = DEFAULT_SYNOPSIS_PATH,
) -> List[TextItem]:
    """Convenience wrapper returning all text items as a list."""

    return list(KGTextScanner(kg_path, predicates=predicates, synopsis_path=synopsis_path).scan())


_FILENAME_V12_RE = re.compile(
    r"^(?:tt|nm)\d+_(abstract|synopsis|description|review|caption|bio)(?:_[A-Za-z0-9]+)?\.txt$"
)
_TAG_TO_SOURCE = {tag: source for source, tag in FILENAME_TAG.items()}


def text_source_from_filename(filename: str) -> Optional[str]:
    """Text source of a row name, for the v1.2 and the v1.1 naming.

    v1.2: ``tt0096895_review_3.txt`` -> ``reviewBody``;
    v1.1: ``tt0096895__reviewBody__000012__ab12cd34ef56.txt`` -> ``reviewBody``.
    """

    name = str(filename)
    parts = name.split("__")
    if len(parts) >= 3:
        return parts[1] if parts[1] in ALL_TEXT_SOURCES else None
    m = _FILENAME_V12_RE.match(name)
    return _TAG_TO_SOURCE[m.group(1)] if m else None
