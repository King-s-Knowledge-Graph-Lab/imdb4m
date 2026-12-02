"""The automatic checks of a paraphrase (W10 Part B, item 4).

| Check | Rule (``DEFAULT_THRESHOLDS``, fixed after the pilot) |
|---|---|
| similarity | cosine of the BGE-large-EN v1.5 embeddings (released settings) >= ``cosine_min`` (or the type's value in ``cosine_min_by_type``; ``short_cosine_min`` for an original under ``short_cosine_chars`` characters) |
| lexical | longest run of words shared with the original, after masking the protected spans, <= ``longest_run_max`` |
| facts | every number and year of the original, and every name of a graph node (person or title, role and credit labels excepted) found in the original, appears in the paraphrase (``missing_facts``) |
| length | character length within +-``length_tol`` of the original (+-``length_tol_short`` under ``short_chars``) |
| form | non-empty, no preamble, no refusal, no quotation marks around the whole text, the language of the original (a paraphrase of ``MIN_WORDS_FOR_LANGUAGE`` words or more must be recognisably in it) |

ROUGE-L F1 is not checked; it enters the selection ``score`` (cosine - ``rouge_weight`` x ROUGE-L) among the
candidates that pass. ``collision`` (the paraphrase equals another literal) and ``identical`` (it
equals the original) are decided by the runner, which sees every text.

Protected spans of the original: the graph names found in it (``NameIndex``), its numbers, and its capitalised words
that do not start a sentence (names of characters and places that are not graph nodes). Their words are masked in
both texts before the longest shared run is measured, so that a kept name does not count as copied wording. Kept
verbatim as well (``verbatim_spans``): the text inside quotation marks, and in an English original the clauses in
another language (untranslated titles, lyrics, phrases); these spans are masked in the original, and their word
sequences (every three-word slice) wherever the paraphrase repeats them.

Facts (decision of 2026-11-26): a name made only of common words (``NameIndex.is_common``) whose every occurrence starts a
sentence or a line, and none is quoted, is the capitalised first word of a sentence, not a title, and is not required
("Together they ..."); capitalised in mid-sentence ("the Apocalypse") it is. A name is kept in any of the letter cases
it has in the original ("Big Boss", "BIG BOSS"). A number other than a year may be spelled out ("two", "Thirteen");
a year stays in digits, and a decade word ("sixties") stands for a year only where the original has the decade
("1960s").
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

DEFAULT_THRESHOLDS = {
    "cosine_min": 0.85,
    "cosine_min_by_type": {},
    "longest_run_max": 6,
    "length_tol": 0.20,
    "length_tol_short": 0.50,
    "short_chars": 40,
    "rouge_weight": 0.3,
    "short_cosine_chars": 80,
    "short_cosine_min": 0.60,
}
CHECKS = ("similarity", "lexical", "facts", "length", "form")
# IMDb role labels of the biography headers ("Name. Self: Title."): graph titles too, but no fact of the text.
ROLE_LABELS = frozenset("Self Actor Actress Director Writer Producer Composer Editor Cinematographer Stunts "
                        "Soundtrack Animator".split())
# Credit wording of video descriptions and reviews ("Written & Directed by ..."): graph titles too, but no fact.
CREDIT_LABEL_RE = re.compile(r"(?:Written|Directed|Produced|Created|Edited|Composed|Narrated|Presented|Starring)"
                             r"(?: [Bb]y)?", re.IGNORECASE)
# A word that occurs in lower case in at least this many originals is a common word (``build_lexicon``).
LEXICON_MIN_TEXTS = 3
REFUSAL_RE = re.compile(
    r"^\s*(?:i'?m sorry|i am sorry|sorry\b|unfortunately\b|i can(?:not|'t|\u2019t)\b|i'?m (?:not able|unable)\b|"
    r"i am (?:not able|unable)\b|i need (?:the|more)\b|i don'?t have\b|as an ai\b)"
    r"|\b(?:please (?:provide|share|send)|the text you (?:provided|sent|shared)|you(?:'ve| have) (?:provided|sent)|"
    r"(?:nothing|no (?:text|description)) to (?:paraphrase|reword|rewrite))", re.IGNORECASE)
MIN_WORDS_FOR_LANGUAGE = 12

WORD_RE = re.compile(r"[^\W_]+(?:['\u2019.\-][^\W_]+)*", re.UNICODE)
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
PREAMBLE_RE = re.compile(
    r"^\s*(?:here(?:'s| is| are)\b|sure\b|certainly\b|of course\b|okay\b|ok\b|below is\b|the following\b|"
    r"paraphrase[ds]?\s*(?:version|text)?\s*:|rewritten\s*(?:version|text)?\s*:|paraphrasing\b|i (?:have|'ve) "
    r"(?:rewritten|paraphrased)\b)", re.IGNORECASE)
QUOTE_PAIRS = {'"': '"', "\u201c": "\u201d", "'": "'", "\u2018": "\u2019", "\u00ab": "\u00bb", "\u201e": "\u201c"}
SENTENCE_START_RE = re.compile(r"(?:^|[.!?:;]\s+|\n\s*|[\"'\u201c(]\s*)$")

# Single-word names shorter than this, or in COMMON_WORDS, are not treated as names (too many false matches).
MIN_SINGLE_WORD_NAME = 4
COMMON_WORDS = frozenset("""
a about above after again against all also always am among an and another any are around as at away back be
because been before being below best better between big black blue both boy but by can come could dark day dead
death did do does down during each end even ever every face family far fast father few find first five for four
free friend friends from game get girl give go god gold good great green had has have he her here high him his
home house how i if in inside into is it its just keep kid kids king last life light like little live long look
lost love made make man many may me men might mine more most mother much must my never new next night no not
nothing now of off old on once one only open or other our out over own part people place play power queen real
red right road run same say see she show side so some something soon star still stop story such summer sun take
than that the their them then there these they thing things think this those three through time to too top
town true two under until up upon us very want war was water way we well were what when where which while white
who why wild will winter with without woman women world would year yes yet you young your
action adventure animation biography comedy crime documentary drama family fantasy history horror music musical
mystery romance sport thriller western trailer official clip featurette teaser review summary great brilliant
masterpiece outstanding perfect classic special amazing excellent wonderful beautiful awesome fantastic superb
""".split())

# Short stopword lists for the language check (most frequent words).
STOPWORDS = {
    "en": set("the and of to a in is it that was he for with as his on be at by i this had not are but from or".split()),
    "fr": set("le la les de des et est un une du en que qui dans pour pas sur au avec il elle ce son".split()),
    "de": set("der die das und ist nicht ein eine zu den mit von sich des auf für im dem auch er sie es".split()),
    "es": set("el la los las de y que en un una es por con para del se no su al lo como más".split()),
    "it": set("il la le di e che un una per non è con del della si sono gli lo da al".split()),
    "pt": set("o a os as de e que em um uma do da para com não por se no na mais como".split()),
    "nl": set("de het een en van is dat niet ik je hij zij op te met voor zijn maar".split()),
}
SCRIPTS = (("cjk", ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")), ("cyrillic", ("CYRILLIC",)),
           ("arabic", ("ARABIC",)), ("devanagari", ("DEVANAGARI",)), ("greek", ("GREEK",)),
           ("hebrew", ("HEBREW",)), ("thai", ("THAI",)))


def tokens(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def words(text: str) -> List[str]:
    return [t.lower() for t, _, _ in tokens(text)]


def numbers(text: str) -> List[str]:
    """The numbers of ``text`` (years included), normalised: thousands separators removed."""
    out = []
    for m in NUMBER_RE.finditer(text):
        s = m.group(0)
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            out.append(s.replace(",", "").rstrip("."))
        else:
            out += [p for p in s.rstrip(".,").split(",") if p]       # "4,1955" is "4, 1955" without its space
    return out


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
DECADE_WORDS = {d: TENS[d][:-1] + "ies" for d in range(2, 10)}       # 6 -> "sixties"
YEAR_RE = re.compile(r"1\d{3}|20\d{2}")


def _words_below_1000(n: int) -> List[str]:
    if n < 20:
        return [ONES[n]]
    if n < 100:
        t, o = divmod(n, 10)
        return [TENS[t]] if not o else [f"{TENS[t]} {ONES[o]}"]
    h, rest = divmod(n, 100)
    heads = [f"{ONES[h]} hundred"] + (["a hundred", "hundred"] if h == 1 else [])
    if not rest:
        return heads
    return [f"{x}{j}{r}" for x in heads for j in (" ", " and ") for r in _words_below_1000(rest)]


def number_words(n: int) -> List[str]:
    """English spellings of a whole number below a million ("one hundred and five", "a hundred five", ...); hyphens
    are compared as spaces."""
    if n < 1000:
        return _words_below_1000(n)
    th, rest = divmod(n, 1000)
    heads = [f"{x} thousand" for x in _words_below_1000(th)] + (["a thousand"] if th == 1 else [])
    if not rest:
        return heads
    return [f"{x}{j}{r}" for x in heads for j in (" ", " and ") for r in _words_below_1000(rest)]


def _spelled(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9']+", " ", text.lower().replace("-", " ")) + " "


def number_kept(n: str, original: str, paraphrase_numbers: Set[str], spelled_paraphrase: str) -> bool:
    """A number of the original is kept in digits; a year only in digits, or as its decade word where the
    original has the decade ("1960s" -> "sixties", "'60s"); another whole number below a million also spelled
    out."""
    if n in paraphrase_numbers:
        return True
    if YEAR_RE.fullmatch(n):
        if n.endswith("0") and re.search(r"(?<![\w.])" + n + r"'?s\b", original):
            short = n[2:]
            return any(f" {w} " in spelled_paraphrase for w in (f"'{short}s", f"{short}s")) or (
                n[2] != "0" and f" {DECADE_WORDS[int(n[2])]} " in spelled_paraphrase)
        return False
    if not n.isdigit() or int(n) >= 1_000_000:
        return False
    return any(f" {w} " in spelled_paraphrase for w in number_words(int(n)))


def build_lexicon(texts: Iterable[str], min_texts: int = LEXICON_MIN_TEXTS) -> Set[str]:
    """The common words of a corpus: words written in lower case in at least ``min_texts`` of its texts."""
    df: Dict[str, int] = {}
    for t in texts:
        for w in {tok for tok, _, _ in tokens(t) if tok.islower()}:
            df[w] = df.get(w, 0) + 1
    return {w for w, n in df.items() if n >= min_texts}


# ---------------------------------------------------------------------------
# Names of graph nodes
# ---------------------------------------------------------------------------

class NameIndex:
    """The names (``schema:name``, ``schema:alternateName``) of the person and title nodes of the graph, matched in a
    text case-sensitively on word boundaries, longest match first."""

    def __init__(self, names: Iterable[str], lexicon: Optional[Set[str]] = None):
        self.by_first: Dict[str, List[Tuple[str, ...]]] = {}
        self.lexicon: Set[str] = set(lexicon or ())
        n = 0
        for name in set(names):
            toks = tuple(t for t, _, _ in tokens(name))
            if not toks:
                continue
            if len(toks) == 1 and (len(toks[0]) < MIN_SINGLE_WORD_NAME or toks[0].lower() in COMMON_WORDS
                                   or toks[0] in ROLE_LABELS):
                continue
            if CREDIT_LABEL_RE.fullmatch(name.strip()):
                continue
            if all(t.lower() in COMMON_WORDS for t in toks) and len(toks) <= 2:
                continue
            self.by_first.setdefault(toks[0], []).append(toks)
            n += 1
        for v in self.by_first.values():
            v.sort(key=len, reverse=True)
        self.size = n

    @classmethod
    def from_graph(cls, g) -> "NameIndex":
        from rdflib import RDF, Literal, URIRef

        schema = "http://schema.org/"
        keep = {URIRef(schema + "Person"), URIRef(schema + "Movie")}
        typed = {s for s, o in g.subject_objects(RDF.type) if o in keep and isinstance(s, URIRef)}
        names = [str(o) for p in (URIRef(schema + "name"), URIRef(schema + "alternateName"))
                 for s, o in g.subject_objects(p) if s in typed and isinstance(o, Literal)]
        return cls(names)

    def find(self, text: str) -> List[Tuple[str, int, int]]:
        """``[(name, start, end)]`` of the names in ``text``, non-overlapping, longest first at each position."""
        toks = tokens(text)
        out = []
        i = 0
        while i < len(toks):
            hit = None
            for cand in self.by_first.get(toks[i][0], ()):
                k = len(cand)
                if i + k <= len(toks) and tuple(t for t, _, _ in toks[i:i + k]) == cand \
                        and "\n" not in text[toks[i][1]:toks[i + k - 1][2]]:
                    hit = (text[toks[i][1]:toks[i + k - 1][2]], toks[i][1], toks[i + k - 1][2], k)
                    break
            if hit:
                out.append(hit[:3])
                i += hit[3]
            else:
                i += 1
        return out

    def is_common(self, name: str) -> bool:
        """Every word of ``name`` is a common word (``COMMON_WORDS`` or the corpus lexicon)."""
        ws = words(name)
        return bool(ws) and all(w in COMMON_WORDS or w in self.lexicon for w in ws)

    def required(self, text: str) -> List[str]:
        """The names of ``text`` a paraphrase must keep: all found, except a name made only of common words whose
        every occurrence starts a sentence or a line, unquoted (a capitalised first word, not a title)."""
        quoted = quoted_spans(text)
        occ: Dict[str, List[int]] = {}
        for s, a, _ in self.find(text):
            occ.setdefault(s, []).append(a)
        out = []
        for s, starts in occ.items():
            if self.is_common(s) and all(SENTENCE_START_RE.search(text[max(0, a - 3):a]) for a in starts) \
                    and not any(qa <= a < qb for a in starts for qa, qb in quoted):
                continue
            out.append(s)
        return out


def capitalised_inner_words(text: str) -> List[Tuple[str, int, int]]:
    """Capitalised words that do not start a sentence: proper nouns that are not graph nodes."""
    out = []
    for t, a, b in tokens(text):
        if t[:1].isupper() and not SENTENCE_START_RE.search(text[max(0, a - 3):a]) and t.lower() not in COMMON_WORDS:
            out.append((t, a, b))
    return out


QUOTED_RE = re.compile(r'(?<!\w)"([^"\n]+)"(?!\w)|\u201c([^\u201d\n]+)\u201d|\u00ab([^\u00bb\n]+)\u00bb|'
                       r"(?<!\w)\u2018([^\u2019\n]+)\u2019(?!\w)|(?<!\w)'([^'\n]+)'(?!\w)")
CLAUSE_RE = re.compile(r"[^.,;:!?()\[\]{}\"\u201c\u201d\u00ab\u00bb\u2014\u2013\n]+")
FOREIGN_MIN_WORDS = 3
FOREIGN_UNKNOWN_SHARE = 0.75


def quoted_spans(text: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of the text inside each pair of quotation marks (on one line)."""
    out = []
    for m in QUOTED_RE.finditer(text):
        g = next(i for i in range(1, 6) if m.group(i) is not None)
        out.append((m.start(g), m.end(g)))
    return out


def foreign_spans(text: str, lexicon: Set[str]) -> List[Tuple[int, int]]:
    """In an English text: ``(start, end)`` of the clauses of at least ``FOREIGN_MIN_WORDS`` words in another
    language - recognised by its stopwords, or with at least ``FOREIGN_MIN_WORDS`` lower-case words of which at least
    ``FOREIGN_UNKNOWN_SHARE`` are neither common nor in the corpus lexicon (romanised titles)."""
    if language_of(text) != "en":
        return []
    out = []
    for m in CLAUSE_RE.finditer(text):
        clause = m.group(0)
        toks = tokens(clause)
        if len(toks) < FOREIGN_MIN_WORDS:
            continue
        lang = language_of(clause)
        low = [t for t, _, _ in toks if t.islower()]
        unknown = sum(1 for w in low if w not in COMMON_WORDS and w not in lexicon and w not in STOPWORDS["en"])
        if (lang not in ("en", "und") and lang in STOPWORDS) or (
                lexicon and len(low) >= FOREIGN_MIN_WORDS and unknown / len(low) >= FOREIGN_UNKNOWN_SHARE):
            out.append((m.start() + toks[0][1], m.start() + toks[-1][2]))
    return out


def verbatim_spans(text: str, names: Optional["NameIndex"]) -> List[Tuple[int, int]]:
    """The spans of the original a paraphrase keeps as they are: quotations and foreign clauses."""
    return sorted(set(quoted_spans(text)) | set(foreign_spans(text, names.lexicon if names else set())))


def masked_words(original: str, paraphrase: str, protected: Set[str],
                 spans: Sequence[Tuple[int, int]] = ()) -> Tuple[List[Optional[str]], List[Optional[str]]]:
    """The lower-cased words of both texts with the protected words masked (None), and the verbatim spans: their
    words in the original, and in the paraphrase every three-word slice of a span's words (a shorter span whole)."""
    a = [w.lower() if w.lower() not in protected and not any(s <= p < e for s, e in spans) else None
         for w, p, _ in tokens(original)]
    pw = words(paraphrase)
    b: List[Optional[str]] = [w if w not in protected else None for w in pw]
    for s, e in spans:
        seq = words(original[s:e])
        k = min(3, len(seq))
        grams = {tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)}
        for j in range(len(pw) - k + 1):
            if tuple(pw[j:j + k]) in grams:
                b[j:j + k] = [None] * k
    return a, b


def protected_words(text: str, names: Optional[NameIndex]) -> Set[str]:
    """Lower-cased words of the protected spans of ``text``: graph names, numbers, inner capitalised words."""
    spans = [s for s, _, _ in (names.find(text) if names else [])]
    spans += [t for t, _, _ in capitalised_inner_words(text)]
    spans += numbers(text)
    return {w for s in spans for w in words(s)}


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def longest_shared_run(original: str, paraphrase: str, protected: Set[str] = frozenset(),
                       spans: Sequence[Tuple[int, int]] = ()) -> Tuple[int, str]:
    """The length (in words) and the text of the longest run of words of ``paraphrase`` that also occurs in
    ``original``; protected words and verbatim spans break a run (``masked_words``)."""
    a, b = masked_words(original, paraphrase, protected, spans)
    best, best_run = 0, ""
    k = 1
    while True:
        grams = {tuple(a[i:i + k]) for i in range(len(a) - k + 1) if None not in a[i:i + k]}
        hit = next((b[j:j + k] for j in range(len(b) - k + 1)
                    if None not in b[j:j + k] and tuple(b[j:j + k]) in grams), None)
        if hit is None:
            return best, best_run
        best, best_run = k, " ".join(hit)
        k += 1


def shared_runs(original: str, paraphrase: str, protected: Set[str] = frozenset(), min_len: int = 4,
                limit: int = 12, spans: Sequence[Tuple[int, int]] = ()) -> List[str]:
    """Every maximal run of at least ``min_len`` words of ``paraphrase`` covered by ``min_len``-grams of
    ``original`` (protected words and verbatim spans masked), longest first: the copied wording a regeneration
    prompt quotes."""
    a, b = masked_words(original, paraphrase, protected, spans)
    grams = {tuple(a[i:i + min_len]) for i in range(len(a) - min_len + 1) if None not in a[i:i + min_len]}
    covered = [False] * len(b)
    for j in range(len(b) - min_len + 1):
        if None not in b[j:j + min_len] and tuple(b[j:j + min_len]) in grams:
            covered[j:j + min_len] = [True] * min_len
    runs, j = [], 0
    while j < len(b):
        if covered[j]:
            k = j
            while k < len(b) and covered[k]:
                k += 1
            runs.append(" ".join(b[j:k]))
            j = k
        else:
            j += 1
    return sorted(dict.fromkeys(runs), key=lambda r: -len(r.split()))[:limit]


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence (bit-parallel, Hyyro 2004)."""
    if not a or not b:
        return 0
    masks: Dict[str, int] = {}
    for i, x in enumerate(a):
        masks[x] = masks.get(x, 0) | (1 << i)
    v = (1 << len(a)) - 1
    full = v
    for y in b:
        m = masks.get(y, 0)
        u = v & m
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def rouge_l_f1(original: str, paraphrase: str) -> float:
    a, b = words(original), words(paraphrase)
    lcs = lcs_length(a, b)
    if not lcs:
        return 0.0
    p, r = lcs / len(b), lcs / len(a)
    return 2 * p * r / (p + r)


def script_of(text: str) -> str:
    counts: Dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        s = next((k for k, keys in SCRIPTS if any(key in name for key in keys)), "latin")
        counts[s] = counts.get(s, 0) + 1
    return max(counts, key=counts.get) if counts else "none"


def language_of(text: str) -> str:
    """A coarse language guess: the script, and for Latin script the stopword list with the most hits ('und' when
    fewer than three stopwords are found)."""
    s = script_of(text)
    if s != "latin":
        return s
    ws = words(text)
    scores = {lang: sum(1 for w in ws if w in sw) for lang, sw in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 3 else "und"


def form_issues(original: str, paraphrase: str) -> List[str]:
    issues = []
    p = paraphrase.strip()
    if not p:
        return ["empty"]
    if PREAMBLE_RE.search(p) and not PREAMBLE_RE.search(original.strip()):
        issues.append("preamble")
    o = original.strip()
    if len(p) >= 2 and QUOTE_PAIRS.get(p[0]) == p[-1] and not (len(o) >= 2 and QUOTE_PAIRS.get(o[0]) == o[-1]):
        issues.append("quotation marks around the text")
    if REFUSAL_RE.search(p) and not REFUSAL_RE.search(o):
        issues.append("refusal")
    lo, lp = language_of(original), language_of(paraphrase)
    if lo != "und" and lp != lo and (lp != "und" or len(words(paraphrase)) >= MIN_WORDS_FOR_LANGUAGE):
        issues.append(f"language {lp} instead of {lo}")
    return issues


def name_kept(name: str, original: str, paraphrase: str) -> bool:
    """``name`` is in the paraphrase in one of the letter cases it has in the original."""
    if name in paraphrase:
        return True
    variants = {m.group(0) for m in re.finditer(re.escape(name), original, re.IGNORECASE)}
    return any(v in paraphrase for v in variants)


def missing_facts(original: str, paraphrase: str, names: Optional[NameIndex]) -> List[str]:
    have, spelled = set(numbers(paraphrase)), _spelled(paraphrase)
    missing = [n for n in dict.fromkeys(numbers(original)) if not number_kept(n, original, have, spelled)]
    if names:
        missing += [n for n in names.required(original) if not name_kept(n, original, paraphrase)]
    return missing


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


@dataclass
class CheckResult:
    cosine: float
    longest_run: int
    longest_run_text: str
    rouge_l_f1: float
    length_ratio: float
    missing: List[str]
    form: List[str]
    failing: List[str] = field(default_factory=list)
    runs: List[str] = field(default_factory=list)
    languages: Tuple[str, str] = ("und", "und")       # (original, paraphrase)

    @property
    def passed(self) -> bool:
        return not self.failing

    def details(self, original: str, thresholds: Dict) -> Dict:
        from .prompts import length_bounds

        lo, hi = length_bounds(original, thresholds["length_tol"], thresholds["length_tol_short"],
                               thresholds["short_chars"])
        chars = int(round(self.length_ratio * len(original)))
        return {"lexical": {"run": self.longest_run_text, "runs": self.runs}, "facts": {"missing": self.missing},
                "length": {"chars": chars, "min_chars": lo, "max_chars": hi, "original_chars": len(original),
                           "direction": "long" if chars > hi else "short" if chars < lo else "ok"},
                "form": {"issues": "; ".join(self.form), "original_language": self.languages[0],
                         "language": self.languages[1]}}

    def to_dict(self) -> Dict:
        return {"cosine": round(self.cosine, 6), "longest_run": self.longest_run,
                "longest_run_text": self.longest_run_text, "rouge_l_f1": round(self.rouge_l_f1, 6),
                "length_ratio": round(self.length_ratio, 6), "missing": self.missing, "form": self.form,
                "runs": self.runs, "failing": self.failing, "passed": self.passed}


def cosine_min(th: Dict, text_type: Optional[str], chars: Optional[int] = None) -> float:
    """The cosine threshold of a type; an original under ``short_cosine_chars`` characters gets at most
    ``short_cosine_min`` (the review-title threshold)."""
    m = (th.get("cosine_min_by_type") or {}).get(text_type, th["cosine_min"])
    if chars is not None and th.get("short_cosine_chars") and chars < th["short_cosine_chars"]:
        m = min(m, th["short_cosine_min"])
    return m


def score(res: "CheckResult", th: Dict) -> float:
    """The selection score among the candidates that pass every check: high similarity, low overlap."""
    return res.cosine - th["rouge_weight"] * res.rouge_l_f1


def check_pair(original: str, paraphrase: str, cos: float, thresholds: Optional[Dict] = None,
               names: Optional[NameIndex] = None, text_type: Optional[str] = None) -> CheckResult:
    """Run every check on one pair, given the cosine of their embeddings."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    protected = protected_words(original, names)
    spans = verbatim_spans(original, names)
    run, run_text = longest_shared_run(original, paraphrase, protected, spans)
    ratio = len(paraphrase.strip()) / max(1, len(original.strip()))
    tol = th["length_tol_short"] if len(original.strip()) < th["short_chars"] else th["length_tol"]
    res = CheckResult(cosine=cos, longest_run=run, longest_run_text=run_text,
                      rouge_l_f1=rouge_l_f1(original, paraphrase), length_ratio=ratio,
                      missing=missing_facts(original, paraphrase, names), form=form_issues(original, paraphrase),
                      runs=shared_runs(original, paraphrase, protected, spans=spans),
                      languages=(language_of(original), language_of(paraphrase)))
    if cos < cosine_min(th, text_type, len(original.strip())):
        res.failing.append("similarity")
    if run > th["longest_run_max"]:
        res.failing.append("lexical")
    if res.missing:
        res.failing.append("facts")
    if abs(ratio - 1) > tol + 1e-9:
        res.failing.append("length")
    if res.form:
        res.failing.append("form")
    if paraphrase.strip() == original.strip():
        res.failing.append("identical")
    return res


Embed = Callable[[List[str]], np.ndarray]


class BGEEmbedder:
    """``embeddings.text_embedder.TextEmbedder`` with the released settings (BGE-large-EN v1.5, fp16 on the GPU,
    windows of at most 512 tokens with stride 64, mean pooling), one text at a time as in Step 6."""

    def __init__(self, device: Optional[str] = None):
        import torch

        from embeddings.text_embedder import TextEmbedder

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TextEmbedder(device=self.device, dtype="float16" if self.device == "cuda" else "float32",
                                  local_files_only=True)
        self.model.load_model()

    def __call__(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self.model._embed_one(t) for t in texts]) if texts else np.zeros((0, 1024), np.float32)
