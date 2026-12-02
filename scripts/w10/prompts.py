"""The paraphrasing prompt of W10 Part B (handover, item 3) and the generation parameters.

Everything that goes into a request is built here, so that the run manifest can record the exact prompt text, and so
that ``PROMPT_VERSION`` (a hash of the templates and parameters) changes whenever any of them does. A cached response
is reused only for a request with the same version.

One request asks for ``CANDIDATES`` distinct paraphrases as structured output (``OUTPUT_SCHEMA``); the runner checks
each and keeps the best that passes. Rounds ``0 .. HAIKU_ROUNDS-1`` go to ``MODEL``, the next ``SONNET_ROUNDS`` to
``FALLBACK_MODEL``, with the same prompt.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional

# Neither model accepts ``temperature`` ("Extra inputs are not permitted"): no sampling parameter is sent; a re-run is
# deterministic through the store, which caches every response. Both think by default, and a thinking block can use up
# ``max_tokens`` before any text; each takes its own value to turn thinking off.
MODEL = "claude-haiku-5-5"
FALLBACK_MODEL = "claude-sonnet-5-5"
THINKING = {MODEL: {"type": "disabled"}, FALLBACK_MODEL: {"type": "between_tools"}}
HAIKU_ROUNDS = 3
SONNET_ROUNDS = 2
MAX_ROUNDS = HAIKU_ROUNDS + SONNET_ROUNDS - 1      # the last round index
CANDIDATES = 3
MAX_TOKENS_FLOOR = 128
MAX_TOKENS_CEILING = 16384
# For max_tokens only, below the 5th percentile of the characters per output token measured in the full run (Haiku
# 2.02, Sonnet 1.92; median 2.6-2.8), so that three paraphrases of the same length plus the JSON are not cut off.
CHARS_PER_TOKEN = {MODEL: 2.0, FALLBACK_MODEL: 1.5}
CANDIDATE_KEYS = tuple(f"paraphrase_{i}" for i in range(1, CANDIDATES + 1))
OUTPUT_SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in CANDIDATE_KEYS},
                 "required": list(CANDIDATE_KEYS), "additionalProperties": False}

SYSTEM = (
    "You rewrite texts from a film database in your own words, so that the rewritten text can be redistributed. "
    "You never translate: you write in the language of the text you are given."
)

RULES = """\
Rules for each paraphrase:
- Keep every fact of the original: every person name, title, character name, place, number and year, spelled exactly as in the original.
- Add nothing and drop nothing.
- Write in the same language as the original. Never translate it.
- Keep about the same length (between {min_chars} and {max_chars} characters).
- Keep text in quotation marks, and titles or phrases in another language than the text, exactly as they are.
- Use different wording: never copy more than three consecutive words from the original, except names, titles and
  text in quotation marks.
- Plain text only: no preamble, no comment, no quotation marks around the text.
The three paraphrases must differ from each other in wording."""

TYPE_NOTES = {
    "abstract": "The text is the plot outline of a movie.",
    "bio": ("The text is the main part of a short biography of a person (the header with the name, the role and the "
            "best-known title is kept separately and is not part of it)."),
    "review_body": ("The text is a review of a movie, written by a user or as a summary of user reviews. Keep the "
                    "reviewer's opinion and tone, and keep the voice of the original: if it is written in the first "
                    "person, so is your paraphrase."),
    "video_description": "The text is the description of a video (a trailer or a clip).",
    "review_title": "The text is the title of a movie review. Give short titles.",
    "review_paragraph": ("The text is one paragraph of a longer review of a movie, written by a user. Keep the "
                         "reviewer's opinion and tone, and keep the voice of the original: if it is written in the "
                         "first person, so is your paraphrase."),
}

TEMPLATE = """\
Write three distinct paraphrases of the text below. {type_note}

{rules}
{retry}
<original>
{text}
</original>"""

RETRY = """
A previous paraphrase of this text failed the checks below. Fix only these problems, and keep everything else of it
as it is:
{failures}
<previous_paraphrase>
{previous}
</previous_paraphrase>
Write three new paraphrases with these problems fixed.{strict}
"""

# Sonnet rounds (3, 4): the no-copying rule again, more strongly.
STRICT = ("\nImportant: rephrase every quoted run. Never reproduce more than three consecutive words from the "
          "original, except names, titles and text in quotation marks.")

# One line per failing check, naming exactly what failed (the details the check recorded). Copied runs of four or more
# words are quoted whenever the previous paraphrase has them, since the rules allow at most three.
FAILURE_NOTES = {
    "facts": "- Missing or changed facts: {missing}. Put each back exactly as it is written in the original.",
    "lexical": "- Copied wording: these runs repeat the original word for word: {runs}. Rephrase each of them.",
    "length": "- Length: it has {chars} characters, {by} too {direction_word}; the paraphrase must have between "
              "{min_chars} and {max_chars} characters.",
    "language": "- Language: it is written in {language}, but the original is in {original_language}. Write in "
                "{original_language}; do not translate.",
    "refusal": "- Form: it is not a paraphrase (it comments on the request); return only paraphrases of the text, "
               "however short it is.",
    "form": "- Form: {issues}.",
    "similarity": "- Meaning: it drifted from the original (similarity too low); stay closer to what the original "
                  "says.",
    "collision": "- Uniqueness: it is identical to another text of the database; word it differently.",
    "identical": "- Uniqueness: it is identical to the original.",
}
LANGUAGE_NAMES = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian",
                  "pt": "Portuguese", "nl": "Dutch", "und": "an unrecognised language"}


def length_bounds(text: str, tol: float = 0.20, tol_short: float = 0.50, short_chars: int = 40) -> tuple:
    n = len(text)
    t = tol_short if n < short_chars else tol
    return max(1, int(n * (1 - t) + 0.999)), int(n * (1 + t))


def _quote(items: List[str]) -> str:
    return ", ".join(f'"{x}"' for x in items)


def failure_lines(failing: List[str], details: Dict) -> str:
    """The specific feedback of a regeneration prompt: what failed, with the missing tokens, the copied runs (quoted),
    the length deviation or the wrong language."""
    d = {k: (v or {}) for k, v in details.items()}
    lines = []
    runs = d.get("lexical", {}).get("runs") or ([d["lexical"]["run"]] if "lexical" in failing and
                                                d.get("lexical", {}).get("run") else [])
    for name in failing:
        if name == "facts" and d.get("facts", {}).get("missing"):
            lines.append(FAILURE_NOTES["facts"].format(missing=_quote(d["facts"]["missing"])))
        elif name == "length" and "chars" in d.get("length", {}):
            x = d["length"]
            long = x["chars"] > x["max_chars"]
            by = x["chars"] - x["max_chars"] if long else x["min_chars"] - x["chars"]
            lines.append(FAILURE_NOTES["length"].format(chars=x["chars"], by=f"{max(by, 0)} characters",
                                                        direction_word="long" if long else "short",
                                                        min_chars=x["min_chars"], max_chars=x["max_chars"]))
        elif name == "form":
            f = d.get("form", {})
            issues = [i for i in (f.get("issues") or "").split("; ") if i]
            for i in issues:
                if i.startswith("language"):
                    lines.append(FAILURE_NOTES["language"].format(
                        language=LANGUAGE_NAMES.get(f.get("language"), f.get("language")),
                        original_language=LANGUAGE_NAMES.get(f.get("original_language"), f.get("original_language"))))
                elif i == "refusal":
                    lines.append(FAILURE_NOTES["refusal"])
                else:
                    lines.append(FAILURE_NOTES["form"].format(issues=i))
            if not issues:
                lines.append(FAILURE_NOTES["form"].format(issues="no paraphrase in the output"))
        elif name in FAILURE_NOTES and name not in ("lexical",):
            lines.append(FAILURE_NOTES[name])
    if runs:
        lines.append(FAILURE_NOTES["lexical"].format(runs=_quote(runs)))
    return "\n".join(lines)


def user_prompt(text: str, text_type: str, thresholds: Optional[Dict] = None,
                failing: Optional[List[str]] = None, details: Optional[Dict] = None,
                previous: Optional[str] = None, model: str = None) -> str:
    th = thresholds or {}
    lo, hi = length_bounds(text, th.get("length_tol", 0.20), th.get("length_tol_short", 0.50),
                           th.get("short_chars", 40))
    retry = ""
    if failing:
        retry = RETRY.format(failures=failure_lines(failing, details or {}), previous=previous or "",
                             strict=STRICT if model == FALLBACK_MODEL else "")
    return TEMPLATE.format(type_note=TYPE_NOTES[text_type], rules=RULES.format(min_chars=lo, max_chars=hi),
                           retry=retry, text=text)


def max_tokens(text: str, model: str = MODEL) -> int:
    return int(min(MAX_TOKENS_CEILING, max(MAX_TOKENS_FLOOR,
                                           CANDIDATES * 1.5 * len(text) / CHARS_PER_TOKEN[model] + 128)))


def model_for_round(round_: int) -> str:
    return MODEL if round_ < HAIKU_ROUNDS else FALLBACK_MODEL


def request_params(text: str, text_type: str, thresholds: Optional[Dict] = None,
                   failing: Optional[List[str]] = None, details: Optional[Dict] = None,
                   previous: Optional[str] = None, model: str = MODEL) -> Dict:
    """The ``params`` of one Messages request (also one entry of a Message Batch)."""
    return {
        "model": model,
        "max_tokens": max_tokens(text, model),
        "thinking": THINKING[model],
        "output_config": {"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user_prompt(text, text_type, thresholds, failing, details,
                                                            previous, model)}],
    }


def parse_candidates(output: Optional[str]) -> List[str]:
    """The distinct non-empty paraphrases of a structured output, in order; [] if it is not the expected JSON."""
    try:
        data = json.loads(output or "")
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    out: List[str] = []
    for k in CANDIDATE_KEYS:
        v = data.get(k)
        if isinstance(v, str) and v.strip() and v.strip() not in out:
            out.append(v.strip())
    return out


def describe() -> Dict:
    """The prompt and parameters as recorded in the run manifest (templates, not filled with any text)."""
    return {"model": MODEL, "fallback_model": FALLBACK_MODEL, "rounds": {MODEL: HAIKU_ROUNDS,
                                                                         FALLBACK_MODEL: SONNET_ROUNDS},
            "temperature": "not sent (the model's default)", "thinking": THINKING, "candidates": CANDIDATES,
            "output_schema": OUTPUT_SCHEMA, "max_tokens": {
                "rule": f"min({MAX_TOKENS_CEILING}, max({MAX_TOKENS_FLOOR}, {CANDIDATES} * 1.5 * chars / "
                        "chars_per_token[model] + 128))", "chars_per_token": CHARS_PER_TOKEN},
            "system": SYSTEM, "template": TEMPLATE, "rules": RULES, "type_notes": TYPE_NOTES, "retry": RETRY,
            "strict_fallback": STRICT, "failure_notes": FAILURE_NOTES, "language_names": LANGUAGE_NAMES}


PROMPT_VERSION = hashlib.sha256(json.dumps(describe(), sort_keys=True).encode("utf-8")).hexdigest()[:12]
