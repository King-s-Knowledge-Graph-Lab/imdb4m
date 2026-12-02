"""Message Batches clients for W10 Part B: the Anthropic API, and a mock with the same interface for the tests.

The interface (``BatchClient``):

* ``create(requests) -> batch``: ``requests`` = ``[{"custom_id", "params"}]``; returns ``{"id", "created_at",
  "processing_status", "request_counts"}``;
* ``retrieve(batch_id) -> batch``;
* ``results(batch_id) -> iterator of {"custom_id", "status", "text", "usage", "model", "stop_reason", "error"}``;
* ``list_batches(limit) -> [batch]``, newest first (to recover a batch whose ID was lost in an interruption).

The API key is read by the ``anthropic`` SDK from ``ANTHROPIC_API_KEY``; it is never passed, printed or stored here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Callable, Dict, Iterator, List, Optional

API_KEY_ENV = "ANTHROPIC_API_KEY"


def _iso(dt) -> str:
    if dt is None:
        return ""
    if isinstance(dt, str):
        return dt
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


class AnthropicBatchClient:
    def __init__(self, max_retries: int = 8, timeout: float = 600.0):
        if not os.environ.get(API_KEY_ENV):
            raise SystemExit(f"{API_KEY_ENV} is not set; export it in the shell that runs this command")
        import anthropic

        self.sdk_version = anthropic.__version__
        self._client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)

    @staticmethod
    def _batch(b) -> Dict:
        rc = b.request_counts
        return {"id": b.id, "created_at": _iso(b.created_at), "processing_status": b.processing_status,
                "request_counts": {k: getattr(rc, k) for k in ("processing", "succeeded", "errored", "canceled",
                                                               "expired")},
                "ended_at": _iso(b.ended_at), "expires_at": _iso(b.expires_at)}

    def create(self, requests: List[Dict]) -> Dict:
        return self._batch(self._client.messages.batches.create(requests=requests))

    def retrieve(self, batch_id: str) -> Dict:
        return self._batch(self._client.messages.batches.retrieve(batch_id))

    def list_batches(self, limit: int = 100) -> List[Dict]:
        return [self._batch(b) for b in self._client.messages.batches.list(limit=limit)]

    def results(self, batch_id: str) -> Iterator[Dict]:
        for entry in self._client.messages.batches.results(batch_id):
            r = entry.result
            out = {"custom_id": entry.custom_id, "status": r.type, "text": None, "usage": None, "model": None,
                   "stop_reason": None, "error": None, "error_type": None}
            if r.type == "succeeded":
                m = r.message
                out["text"] = "".join(getattr(blk, "text", "") for blk in m.content if blk.type == "text")
                out["usage"] = {"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens}
                out["model"] = m.model
                out["stop_reason"] = m.stop_reason
                out["content_types"] = [blk.type for blk in m.content]
            elif r.type == "errored":
                err = getattr(r, "error", None)
                inner = getattr(err, "error", None)
                out["error"] = str(getattr(inner, "message", None) or err)
                out["error_type"] = getattr(inner, "type", None)
            yield out


# ---------------------------------------------------------------------------
# Mock
# ---------------------------------------------------------------------------

ORIGINAL_RE = re.compile(r"<original>\n(.*)\n</original>", re.DOTALL)


def mock_paraphrase(params: Dict) -> List[str]:
    """A deterministic stand-in for the model: the original of the prompt with every word reversed letter by letter
    except capitalised words, numbers (kept, like names) and English stopwords, so the checks see a text of the same length and facts
    with no shared run of lower-case words; the second and third candidates double one reversed word. A retry prompt
    gets the same output, so failures persist."""
    m = ORIGINAL_RE.search(params["messages"][0]["content"])
    text = m.group(1) if m else ""
    from .checks import STOPWORDS

    first = re.sub(r"\b[a-z][a-z]+\b", lambda w: w.group(0) if w.group(0) in STOPWORDS["en"] else w.group(0)[::-1],
                   text)
    out = [first]
    for nth in (1, 2):
        hits = list(re.finditer(r"\b[a-z][a-z]+\b", first))
        if len(hits) >= nth:
            h = hits[-nth]
            out.append(first[:h.end()] + " " + h.group(0) + first[h.end():])
    return out


def structured(candidates) -> str:
    """The structured output of one response: a string is the same candidate three times."""
    from .prompts import CANDIDATE_KEYS

    cands = [candidates] * len(CANDIDATE_KEYS) if isinstance(candidates, str) else list(candidates)
    cands += [cands[-1]] * (len(CANDIDATE_KEYS) - len(cands))
    return json.dumps(dict(zip(CANDIDATE_KEYS, cands)), ensure_ascii=False)


class MockBatchClient:
    """In-memory Message Batches: a batch ends after ``polls_to_end`` calls of ``retrieve``. ``fail`` (a function of
    the custom ID) makes chosen requests error; a string it returns is the error type. ``generate`` returns the
    candidates (or one string). Every request handed to ``create`` is counted in ``calls``."""

    def __init__(self, generate: Callable[[Dict], object] = mock_paraphrase, polls_to_end: int = 1,
                 fail: Optional[Callable[[str], bool]] = None):
        self.generate = generate
        self.polls_to_end = polls_to_end
        self.fail = fail or (lambda cid: False)
        self.batches: Dict[str, Dict] = {}
        self.calls: List[str] = []
        self.creates = 0
        self.hooks: Dict[str, Callable[[], None]] = {}

    def _hook(self, name: str) -> None:
        if name in self.hooks:
            self.hooks.pop(name)()

    def create(self, requests: List[Dict]) -> Dict:
        self._hook("before_create")
        self.creates += 1
        bid = "msgbatch_mock_" + hashlib.sha1(f"{self.creates}".encode()).hexdigest()[:12]
        self.calls += [r["custom_id"] for r in requests]
        self.batches[bid] = {"requests": list(requests), "polls": 0,
                             "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        out = self.retrieve(bid, count=False)
        self._hook("after_create")
        return out

    def retrieve(self, batch_id: str, count: bool = True) -> Dict:
        b = self.batches[batch_id]
        if count:
            b["polls"] += 1
        ended = b["polls"] >= self.polls_to_end
        n = len(b["requests"])
        return {"id": batch_id, "created_at": b["created_at"],
                "processing_status": "ended" if ended else "in_progress",
                "request_counts": {"processing": 0 if ended else n, "succeeded": n if ended else 0, "errored": 0,
                                   "canceled": 0, "expired": 0}, "ended_at": "", "expires_at": ""}

    def list_batches(self, limit: int = 100) -> List[Dict]:
        return [self.retrieve(b, count=False) for b in reversed(list(self.batches))][:limit]

    def results(self, batch_id: str) -> Iterator[Dict]:
        b = self.batches[batch_id]
        if b["polls"] < self.polls_to_end:
            raise RuntimeError("batch has not ended")
        for i, r in enumerate(b["requests"]):
            if i == len(b["requests"]) // 2:
                self._hook("mid_results")
            fail = self.fail(r["custom_id"])
            if fail:
                yield {"custom_id": r["custom_id"], "status": "errored", "text": None, "usage": None, "model": None,
                       "stop_reason": None, "error": "mock error",
                       "error_type": fail if isinstance(fail, str) else "api_error"}
                continue
            text = structured(self.generate(r["params"]))
            yield {"custom_id": r["custom_id"], "status": "succeeded", "text": text,
                   "usage": {"input_tokens": len(r["params"]["messages"][0]["content"]) // 4,
                             "output_tokens": len(text) // 4},
                   "model": r["params"]["model"], "stop_reason": "end_turn", "content_types": ["text"], "error": None}
