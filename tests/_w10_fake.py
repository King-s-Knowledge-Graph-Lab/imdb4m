"""A small fake graph in the layout of the released one, for the W10 tests (no network, no real graph)."""
from __future__ import annotations

from pathlib import Path

from rdflib import Graph

FAKE_TTL = """
@prefix schema: <http://schema.org/> .
<https://www.imdb.com/title/tt0000001/> a schema:Movie ; schema:name "Alpha Film" ;
  schema:abstract "A young farmer travels to the city in 1950 and meets Maria Lopez there by chance." ;
  schema:review [ a schema:Review ; schema:name "Great film" ;
     schema:reviewBody "I liked the story and the music a lot, it is truly a moving experience." ;
     schema:author [ a schema:Person ; schema:name "moviefan42" ] ] ;
  schema:review [ a schema:Review ; schema:name "Summary" ;
     schema:reviewBody "Viewers praise the acting, the photography and the score of the film." ;
     schema:author [ a schema:SoftwareApplication ; schema:name "AI-Generated Review" ] ] ;
  schema:trailer [ a schema:VideoObject ; schema:name "Official Trailer" ; schema:description "Official Trailer" ] ;
  schema:video [ a schema:VideoObject ; schema:name "Clip" ;
     schema:description "A short clip from the opening scene of the film, with the farmer at dawn." ] .
<https://www.imdb.com/title/tt0000002/> a schema:Movie ; schema:name "Beta Story" ;
  schema:abstract "Two sisters inherit an old hotel on the coast and try to save it from ruin." ;
  schema:review [ a schema:Review ; schema:name "Not bad at all" ;
     schema:reviewBody "The hotel looks wonderful and the sisters are played with real warmth." ;
     schema:author [ a schema:Person ; schema:name "moviefan42" ] ] ;
  schema:review [ a schema:Review ; schema:name "Too slow for my taste" ;
     schema:reviewBody "Nothing much happens for an hour, and then the ending is rushed." ;
     schema:author [ a schema:Person ; schema:name "cinephile_7" ] ] .
<https://www.imdb.com/name/nm0000001/> a schema:Person ; schema:name "Maria Lopez" ;
  schema:description "Maria Lopez is an actress born in Madrid who started acting at the age of ten." .
<https://www.imdb.com/name/nm0000002/> a schema:Person ; schema:name "John Carter" ;
  schema:description "John Carter. Director: Beta Story. John Carter is a director known for quiet dramas about family life." .
"""


def fake_graph() -> Graph:
    return Graph().parse(data=FAKE_TTL, format="turtle")


def write_fake(path: Path, header: str = "") -> Path:
    from scripts.v12.merge_person_audio import PREFIXES
    from scripts.v12.turtle_writer import write_turtle_gz

    path.parent.mkdir(parents=True, exist_ok=True)
    write_turtle_gz(set(fake_graph()), path, PREFIXES, header=header)
    return path
