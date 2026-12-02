"""Append-only store of the paraphrasing run (W10 Part B; handover Rules, "Resumable at every step").

One JSON object per line in ``<private>/store/events.jsonl``; each line is flushed and fsynced as soon as it is
written, so that every API request and response survives an interruption. A torn last line (power loss in the middle
of a write) is cut off when the store is opened. Records (``kind``):

* ``intent``: a batch is about to be created, with its ``custom_ids`` (written before the API call);
* ``batch``: the batch was created: ``batch_id``, ``intent``, ``custom_ids``;
* ``request``: one request of a batch: ``custom_id``, ``key``, ``type``, ``round``, ``attempt``, ``params``;
* ``response``: one result: ``custom_id``, ``key``, ``round``, ``attempt``, ``status`` (``succeeded``, ``errored``,
  ``expired``, ``canceled``), ``text``, ``usage``, ``model``, ``stop_reason``, ``content_types``, ``error``,
  ``error_type``;
* ``collected``: every result of ``batch_id`` has been stored;
* ``check``: the check results of ``(key, round)`` under ``thresholds_id``: every candidate with its measures,
  failing checks and score, the passing candidates in score order, and the closest candidate (named in a retry);
* ``accepted``: ``key`` is done with ``text`` (the full new literal) from ``round`` (``source`` = ``api``, with the
  selected ``candidate``, or ``manual``) and the ``check`` of that text.

The state of a text is folded from these records: a restart skips the accepted texts, collects the batches already
submitted, and continues the retry loop at the recorded round.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from .common import now


def custom_id(type_code: str, key: str, round_: int, attempt: int) -> str:
    """At most 64 characters of ``[A-Za-z0-9_-]`` (the Batches API rule)."""
    return f"{type_code}-{key[:40]}-r{round_}-a{attempt}"


@dataclass
class TextState:
    key: str
    requests: Dict[Tuple[int, int], dict] = field(default_factory=dict)     # (round, attempt) -> request record
    responses: Dict[Tuple[int, int], dict] = field(default_factory=dict)    # (round, attempt) -> response record
    checks: Dict[Tuple[int, str], dict] = field(default_factory=dict)       # (round, thresholds_id) -> check
    accepted: Optional[dict] = None

    def succeeded(self, round_: int) -> Optional[dict]:
        """The succeeded response of ``round_`` (the latest attempt), if any."""
        ok = [r for (rd, _), r in sorted(self.responses.items()) if rd == round_ and r["status"] == "succeeded"]
        return ok[-1] if ok else None

    @property
    def rounds(self) -> List[int]:
        return sorted({rd for rd, _ in self.requests})

    @property
    def current_round(self) -> int:
        return max(self.rounds) if self.rounds else -1

    def attempts(self, round_: int) -> int:
        return sum(1 for rd, _ in self.requests if rd == round_)


class Store:
    def __init__(self, root: Path, run: Optional[str] = None):
        """``run``: a separate run with its own file ``store/<run>/events.jsonl`` (None: ``store/events.jsonl``,
        the first pilot)."""
        self.root = Path(root)
        self.path = self.root / "store" / (f"{run}/events.jsonl" if run else "events.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.repaired_bytes = self._repair()
        self.texts: Dict[str, TextState] = {}
        self.batches: Dict[str, dict] = {}
        self.intents: Dict[str, dict] = {}
        self.collected: set = set()
        self.by_custom_id: Dict[str, dict] = {}
        self.n_records = 0
        for rec in self._read():
            self._fold(rec)

    # -- file -----------------------------------------------------------------

    def _repair(self) -> int:
        """Cut a torn last line; return the number of bytes removed."""
        if not self.path.exists():
            return 0
        data = self.path.read_bytes()
        if not data or data.endswith(b"\n"):
            return 0
        cut = data.rfind(b"\n") + 1
        with open(self.path, "r+b") as fh:
            fh.truncate(cut)
            fh.flush()
            os.fsync(fh.fileno())
        return len(data) - cut

    def _read(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    def append(self, rec: dict) -> dict:
        rec = {"ts": now(), **rec}
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self._fold(rec)
        return rec

    # -- state ----------------------------------------------------------------

    def text(self, key: str) -> TextState:
        if key not in self.texts:
            self.texts[key] = TextState(key)
        return self.texts[key]

    def _fold(self, rec: dict) -> None:
        self.n_records += 1
        kind = rec["kind"]
        if kind == "intent":
            self.intents[rec["intent"]] = rec
        elif kind == "batch":
            self.batches[rec["batch_id"]] = rec
            self.intents.pop(rec["intent"], None)
        elif kind == "request":
            self.text(rec["key"]).requests[(rec["round"], rec["attempt"])] = rec
            self.by_custom_id[rec["custom_id"]] = rec
        elif kind == "response":
            self.text(rec["key"]).responses[(rec["round"], rec["attempt"])] = rec
        elif kind == "collected":
            self.collected.add(rec["batch_id"])
        elif kind == "check":
            self.text(rec["key"]).checks[(rec["round"], rec["thresholds_id"])] = rec
        elif kind == "accepted":
            self.text(rec["key"]).accepted = rec
        elif kind == "abandoned_intent":
            self.intents.pop(rec["intent"], None)

    def outstanding_batches(self) -> List[str]:
        return [b for b in self.batches if b not in self.collected]

    def pending_custom_ids(self) -> set:
        """Requests in a submitted batch whose result is not stored yet."""
        out = set()
        for b in self.outstanding_batches():
            for cid in self.batches[b]["custom_ids"]:
                r = self.by_custom_id.get(cid)
                if r and (r["round"], r["attempt"]) not in self.text(r["key"]).responses:
                    out.add(cid)
        return out

    def requests_submitted(self) -> int:
        """Number of requests sent to the API (every request of every created batch)."""
        return sum(len(b["custom_ids"]) for b in self.batches.values())

    def responses_by_status(self) -> Dict[str, int]:
        out: Dict[str, int] = defaultdict(int)
        for t in self.texts.values():
            for r in t.responses.values():
                out[r["status"]] += 1
        return dict(out)
