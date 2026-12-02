"""Soundtrack YouTube links into the v1.2 KG (merge handover, Section 8c, D25: Step 2, rule 6).

For each seed movie with ``data/movies/<tt>/movie_soundtrack/soundtrack_links.json`` and each entry with a
``best_match.url``, one triple ``<recording> schema:url <https://www.youtube.com/watch?v=<id>>`` is added to the
movie's matching ``schema:MusicRecording`` (a blank node, object of the movie's ``schema:audio``).

Matching, within the movie, by the entry's ``soundtrack.title`` against the recording's ``schema:name`` after the
literal cleaning of rule 2 (HTML unescaping, surrounding whitespace). The revised rules of 8 Nov (Section 8c, item 1):

1. Performer strings are split on ``, ``, `` & ``, `` and ``, `` feat. ``, `` ft. `` (case-insensitive); every given
   performer must be a ``schema:name`` of the recording's ``schema:byArtist`` values.
2. When several recordings of a movie share the name, the entries of that name (identical entries, with the same
   URL, performer and composer, form one item) are assigned to the recordings jointly: an item is compatible with a
   recording when its performers match (rule 1) and, if it gives a composer, every composer (split as in rule 1) is a
   ``schema:author`` or ``schema:composer`` of the recording's composition. The assignment is accepted only if it
   is the unique maximum one-to-one matching; otherwise the items stay unassigned.
3. Recordings with exactly the same description (blank-node identity aside) are interchangeable: their items are
   assigned in a fixed order (recordings by sorted N-Triples serialisation, items by video ID).
4. A recording that receives several different URLs keeps the one whose audio is in the audio embedding table; if
   both or neither are, the higher ``match_score.confidence``, then the smaller video ID. The others are left out.
5. Entries with the same URL for the same recording add one triple.
6. Entries whose name matches no recording of the movie get no triple.
"""
from __future__ import annotations

import csv
import hashlib
import html
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from rdflib import BNode, Literal, URIRef
from rdflib.namespace import RDF

SCHEMA = "http://schema.org/"
AUDIO, NAME, BY_ARTIST, URL, RECORDING_OF, AUTHOR, COMPOSER = (
    URIRef(SCHEMA + x) for x in ("audio", "name", "byArtist", "url", "recordingOf", "author", "composer"))
MUSIC_RECORDING = URIRef(SCHEMA + "MusicRecording")
YOUTUBE_WATCH = "https://www.youtube.com/watch?v="
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL_VIDEO_ID_RE = re.compile(r"^https?://(?:www\.|m\.)?youtube\.com/watch\?(?:.*&)?v=([A-Za-z0-9_-]{11})(?:[&#].*)?$")
_PERSON_SPLIT_RE = re.compile(r", | & | and | feat\. | ft\. ", re.IGNORECASE)
MAX_GROUP_ITEMS = 12


def clean_text(value: Optional[str]) -> Optional[str]:
    """Rule 2 literal cleaning: HTML unescaping and surrounding whitespace."""
    if value is None:
        return None
    out = html.unescape(str(value)).strip()
    return out or None


def split_persons(value: Optional[str]) -> List[str]:
    """Rule 1: the names in a performer (or composer) string."""
    v = clean_text(value)
    if not v:
        return []
    return [p for p in (clean_text(x) for x in _PERSON_SPLIT_RE.split(v)) if p]


def persons_match(value: Optional[str], names: Set[str]) -> bool:
    """Every person of ``value`` is in ``names``; an unsplit string equal to one of the names also matches."""
    v = clean_text(value)
    if not v:
        return True
    return v in names or set(split_persons(v)) <= names


def canonical_youtube_url(best_match: dict) -> str:
    """``https://www.youtube.com/watch?v=<video_id>``; the ID of ``best_match.url`` must be the same."""
    vid = best_match.get("video_id")
    if not vid or not _VIDEO_ID_RE.match(vid):
        raise ValueError(f"invalid video_id {vid!r}")
    m = _URL_VIDEO_ID_RE.match(best_match.get("url") or "")
    if not m or m.group(1) != vid:
        raise ValueError(f"best_match.url {best_match.get('url')!r} does not carry video_id {vid!r}")
    return YOUTUBE_WATCH + vid


def video_id(url: str) -> str:
    return url[len(YOUTUBE_WATCH):]


def load_link_files(movies_dir: Path) -> Dict[str, list]:
    """``{tt: entries}`` for every ``<tt>/movie_soundtrack/soundtrack_links.json`` under ``movies_dir``."""
    out = {}
    for path in sorted(Path(movies_dir).glob("tt*/movie_soundtrack/soundtrack_links.json")):
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise ValueError(f"{path}: expected a list of entries")
        out[path.parts[-3]] = entries
    return out


def load_embedded_urls(path: Path) -> Set[Tuple[str, str]]:
    """``{(tt, source_url)}`` of the soundtrack rows of the audio embedding table (TSV with a header)."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {(r["entity_id"], r["source_url"]) for r in csv.DictReader(fh, delimiter="\t") if r["source_url"]}


class _GraphIndex:
    def __init__(self, triples: Iterable[tuple]):
        triples = list(triples)
        self.recordings: Set[BNode] = {s for s, p, o in triples if p == RDF.type and o == MUSIC_RECORDING}
        self.out: Dict[BNode, List[tuple]] = defaultdict(list)
        self.names: Dict[object, Set[str]] = defaultdict(set)
        self.audio_of: Dict[URIRef, List[BNode]] = defaultdict(list)
        for s, p, o in triples:
            if isinstance(s, BNode):
                self.out[s].append((p, o))
            if p == NAME and isinstance(o, Literal):
                self.names[s].add(clean_text(str(o)))
            elif p == AUDIO and o in self.recordings:
                self.audio_of[s].append(o)
        self._sig: Dict[BNode, str] = {}

    def signature(self, b: BNode) -> str:
        """Content of a blank node (sorted N-Triples-like lines, nested blank nodes by content)."""
        if b not in self._sig:
            lines = sorted(f"{p.n3()} {self.signature(o) if isinstance(o, BNode) else o.n3()}" for p, o in self.out[b])
            self._sig[b] = "[" + " ; ".join(lines) + "]"
        return self._sig[b]

    def objects(self, b: BNode, p: URIRef) -> List[object]:
        return [o for q, o in self.out.get(b, ()) if q == p]

    def performer_names(self, rec: BNode) -> Set[str]:
        return {n for a in self.objects(rec, BY_ARTIST) for n in self.names.get(a, ())}

    def author_names(self, rec: BNode) -> Set[str]:
        """Names of the ``schema:author``s and ``schema:composer``s of the recording's composition."""
        return {n for c in self.objects(rec, RECORDING_OF) for p in (AUTHOR, COMPOSER)
                for a in self.objects(c, p) for n in self.names.get(a, ())}

    def existing_urls(self, rec: BNode) -> Set[str]:
        return {str(o) for o in self.objects(rec, URL)}


def _maximum_assignments(items: List[dict], classes: List[List[BNode]], compat) -> List[Tuple[Optional[int], ...]]:
    """All maximum assignments of items to recording classes (capacity = class size)."""
    if len(items) > MAX_GROUP_ITEMS:
        raise ValueError(f"name group with {len(items)} items")
    options = [[None] + [k for k in range(len(classes)) if compat(it, classes[k][0])] for it in items]
    best, found = -1, []
    for combo in itertools.product(*options):
        used = defaultdict(int)
        for k in combo:
            if k is not None:
                used[k] += 1
        if any(used[k] > len(classes[k]) for k in used):
            continue
        size = sum(used.values())
        if size > best:
            best, found = size, [combo]
        elif size == best:
            found.append(combo)
    return found


def match_links(triples: Iterable[tuple], link_files: Dict[str, list],
                embedded: Set[Tuple[str, str]]) -> Tuple[List[tuple], dict]:
    """Return the ``schema:url`` triples to add (one per recording) and a report of the matching."""
    g = _GraphIndex(triples)
    counts = defaultdict(int)
    unmatched: Dict[str, list] = defaultdict(list)
    unassigned: Dict[str, list] = defaultdict(list)
    left_out: Dict[str, list] = defaultdict(list)
    interchangeable_groups = []
    performer_split_used = 0
    # recording -> url -> [entry dicts]
    assigned: Dict[BNode, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    rec_movie: Dict[BNode, str] = {}
    movies_with_url = 0

    for tt, entries in sorted(link_files.items()):
        movie = URIRef(f"https://www.imdb.com/title/{tt}/")
        recs = g.audio_of.get(movie, [])
        for r in recs:
            rec_movie[r] = tt
        by_name: Dict[str, List[BNode]] = defaultdict(list)
        for r in recs:
            for n in g.names.get(r, ()):
                by_name[n].append(r)
        groups: Dict[str, List[dict]] = defaultdict(list)
        any_url = False
        for idx, e in enumerate(entries):
            counts["entries"] += 1
            bm = e.get("best_match") or {}
            if not bm.get("url"):
                continue
            counts["entries_with_best_match_url"] += 1
            any_url = True
            st = e.get("soundtrack") or {}
            item = {"index": idx, "title": st.get("title"), "performer": st.get("performer"),
                    "composer": st.get("composer"), "url": canonical_youtube_url(bm),
                    "confidence": (e.get("match_score") or {}).get("confidence")}
            title = clean_text(st.get("title"))
            if not title or title not in by_name:
                reason = ("the movie has no schema:MusicRecording" if not recs
                          else "no recording of the movie has this name")
                unmatched[tt].append({**item, "reason": reason})
                counts["entries_unmatched_rule6"] += 1
                continue
            groups[title].append(item)
        movies_with_url += any_url

        for title, items in sorted(groups.items()):
            cands = sorted(set(by_name[title]), key=g.signature)
            if len(cands) == 1:
                for it in items:
                    assigned[cands[0]][it["url"]].append({**it, "rule": "name"})
                continue
            # rules 2 and 3: identical entries (URL, performer, composer) form one item (rule 5);
            # classes of interchangeable recordings
            by_key: Dict[tuple, List[dict]] = defaultdict(list)
            for it in items:
                by_key[(video_id(it["url"]), clean_text(it["performer"]) or "", clean_text(it["composer"]) or "")].append(it)
            url_items = [{"url": by_key[k][0]["url"], "performer": by_key[k][0]["performer"],
                          "composer": by_key[k][0]["composer"], "entries": by_key[k]} for k in sorted(by_key)]
            classes = [list(grp) for _, grp in itertools.groupby(cands, key=g.signature)]

            def compat(ui, rec):
                return (persons_match(ui["performer"], g.performer_names(rec))
                        and persons_match(ui["composer"], g.author_names(rec)))

            maxima = _maximum_assignments(url_items, classes, compat)
            if len(maxima) != 1:
                for ui in url_items:
                    for e in ui["entries"]:
                        unassigned[tt].append({**e, "reason": f"{len(cands)} recordings share the name; "
                                                              f"{len(maxima)} maximum one-to-one assignments"})
                        counts["entries_unassigned_rule2"] += 1
                continue
            combo = maxima[0]
            for k, cls in enumerate(classes):
                mine = [ui for ui, kk in zip(url_items, combo) if kk == k]
                rule = "interchangeable" if len(cls) > 1 else "one_to_one"
                if len(cls) > 1:
                    interchangeable_groups.append({"movie": tt, "name": title, "recordings": len(cls),
                                                   "urls": [ui["url"] for ui in mine]})
                for rec, ui in zip(cls, mine):
                    for e in ui["entries"]:
                        assigned[rec][ui["url"]].append({**e, "rule": rule})
                        if clean_text(e["performer"]) not in g.performer_names(rec) and len(split_persons(e["performer"])) > 1:
                            performer_split_used += 1
            for ui, kk in zip(url_items, combo):
                if kk is None:
                    for e in ui["entries"]:
                        unassigned[tt].append({**e, "reason": f"{len(cands)} recordings share the name; "
                                                              "no compatible recording left"})
                        counts["entries_unassigned_rule2"] += 1

    added = []
    recordings_with_several_urls = []
    resolved = defaultdict(int)
    for rec, urls in assigned.items():
        tt = rec_movie[rec]
        if g.existing_urls(rec):
            raise ValueError(f"recording of {tt} already has a schema:url: {sorted(g.existing_urls(rec))}")
        if len(urls) == 1:
            keep = next(iter(urls))
        else:
            emb = [u for u in urls if (tt, u) in embedded]
            conf = {u: max((e["confidence"] or 0) for e in es) for u, es in urls.items()}
            if len(emb) == 1:
                keep, why = emb[0], "the only URL in the audio embedding table"
            else:
                keep = sorted(urls, key=lambda u: (-conf[u], video_id(u)))[0]
                why = (f"{'all' if emb else 'none'} of the URLs in the audio embedding table; "
                       "higher confidence, then smaller video ID")
            recordings_with_several_urls.append({"movie": tt, "name": sorted(g.names.get(rec, ())), "kept": keep,
                                                 "reason": why})
            for u, es in sorted(urls.items()):
                if u != keep:
                    for e in es:
                        left_out[tt].append({**e, "kept_url": keep, "reason": f"rule 4: {why}"})
                        resolved["left_out_rule4"] += 1
            resolved["kept_rule4"] += len(urls[keep])
        for e in urls[keep]:
            resolved[e["rule"]] += 1
        resolved["duplicate_entries_rule5"] += len(urls[keep]) - 1
        added.append((rec, URL, URIRef(keep)))
    added.sort(key=lambda t: (rec_movie[t[0]], str(t[2]), g.signature(t[0])))

    linked = sum(len(es) for urls in assigned.values() for es in urls.values()) - resolved["left_out_rule4"]
    report = {
        "movies_with_link_file": len(link_files),
        "movies_with_a_best_match_url": movies_with_url,
        "entries": counts["entries"],
        "entries_with_best_match_url": counts["entries_with_best_match_url"],
        "entries_linked": linked,
        "entries_by_rule": {
            "name_single_recording": resolved["name"],
            "one_to_one_rule2": resolved["one_to_one"],
            "interchangeable_rule3": resolved["interchangeable"],
            "of_which_kept_on_a_recording_with_several_urls_rule4": resolved["kept_rule4"],
            "of_which_duplicates_with_the_same_url_rule5": resolved["duplicate_entries_rule5"],
            "of_which_performer_matched_only_after_splitting_rule1": performer_split_used,
            "left_out_rule4": resolved["left_out_rule4"],
            "unassigned_rule2": counts["entries_unassigned_rule2"],
            "unmatched_rule6": counts["entries_unmatched_rule6"],
        },
        "recordings_linked": len(added),
        "triples_added": len(added),
        "distinct_youtube_urls": len({str(o) for _, _, o in added}),
        "music_recordings_in_graph": len(g.recordings),
        "interchangeable_groups": len(interchangeable_groups),
        "interchangeable_groups_detail": interchangeable_groups,
        "recordings_with_several_urls": sorted(recordings_with_several_urls, key=lambda x: (x["movie"], x["kept"])),
        "unmatched_by_movie": dict(sorted(unmatched.items())),
        "unassigned_by_movie": dict(sorted(unassigned.items())),
        "left_out_urls_by_movie": dict(sorted(left_out.items())),
    }
    return added, report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_embedded_rows(audio_table: Path, out: Path) -> int:
    """Write the soundtrack (``tt``) rows of an audio embedding table as TSV: entity_id, source_url, filename."""
    import pandas as pd

    df = pd.read_parquet(audio_table, columns=["entity_id", "source_url", "filename"])
    df = df[df.entity_id.str.startswith("tt")].fillna("")
    df.to_csv(out, sep="\t", index=False, lineterminator="\n")
    return len(df)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export the soundtrack rows of the audio embedding table (rule 4 input).")
    ap.add_argument("--audio-table", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/kg/v1.2/soundtrack_audio_rows.tsv"))
    a = ap.parse_args()
    n = export_embedded_rows(a.audio_table, a.out)
    print(f"{n} rows -> {a.out}; source sha256 {sha256_file(a.audio_table)}")
