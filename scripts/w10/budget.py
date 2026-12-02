"""The API budget of W10 Part B: prices, the spend so far, and the estimate of a submission.

The spend is computed from the usage of every response in every store of the private folder (``store/**`` and the
void runs under ``void/**``), priced at the Batch API prices, plus the synchronous calls listed in
``<private>/spend_extra.jsonl`` (standard prices). Before each submission the runner adds the estimate of that
submission and stops if the total would exceed ``BUDGET_USD``.

Prices: USD per million tokens, from https://docs.anthropic.com/en/docs/about-claude/pricing (read on
``PRICES_DATE``; Haiku 5.5 prompts stay far below its 100,000-token price step).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

BUDGET_USD = 40.0
PRICES_DATE = "2026-11-26"
PRICES_SOURCE = "https://docs.anthropic.com/en/docs/about-claude/pricing"
PRICES = {   # model: {mode: (input, output)}
    "claude-haiku-5-5": {"batch": (0.05, 0.25), "standard": (0.10, 0.50)},
    "claude-sonnet-5-5": {"batch": (1.00, 5.00), "standard": (2.00, 10.00)},
}
EXTRA_FILE = "spend_extra.jsonl"
CHARS_PER_TOKEN = 4.0
SCHEMA_TOKENS = 120          # the output schema and the request overhead, per request (measured: about 75)
OUTPUT_FACTOR = 1.15         # each candidate about the original's length, plus the JSON keys


class BudgetExceeded(SystemExit):
    pass


def cost(model: str, input_tokens: int, output_tokens: int, mode: str = "batch") -> float:
    pi, po = PRICES[model][mode]
    return (input_tokens * pi + output_tokens * po) / 1e6


def _store_files(root: Path) -> List[Path]:
    return sorted([*(root / "store").rglob("events.jsonl"), *(root / "void").rglob("events.jsonl")])


def spent(root: Path) -> Dict:
    """``{"usd", "by_model": {model: {"input_tokens", "output_tokens", "usd"}}, "files"}``."""
    by: Dict[str, Dict] = {}

    def add(model, i, o, mode):
        d = by.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        d["input_tokens"] += i
        d["output_tokens"] += o
        d["usd"] += cost(model, i, o, mode)

    files = _store_files(Path(root))
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if '"response"' not in line:
                    continue
                r = json.loads(line)
                if r.get("kind") == "response" and r.get("usage"):
                    add(r.get("model") or "claude-haiku-5-5", r["usage"]["input_tokens"], r["usage"]["output_tokens"],
                        "batch")
    extra = Path(root) / EXTRA_FILE
    if extra.exists():
        for line in extra.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                add(r["model"], r["input_tokens"], r["output_tokens"], "batch" if r.get("batch") else "standard")
    for d in by.values():
        d["usd"] = round(d["usd"], 6)
    return {"usd": round(sum(d["usd"] for d in by.values()), 6), "by_model": by, "files": len(files)}


def estimate(requests: Iterable[Dict], originals: Dict[str, str]) -> Dict:
    """The estimated tokens and cost of ``requests`` (``{"key", "params"}``), at batch prices: the input is the system
    prompt and the message (characters / 4) plus the schema overhead; the output is ``CANDIDATES`` texts of the
    original's length."""
    from .prompts import CANDIDATES

    by: Dict[str, Dict] = {}
    for r in requests:
        p = r["params"]
        i = (len(p["system"]) + len(p["messages"][0]["content"])) / CHARS_PER_TOKEN + SCHEMA_TOKENS
        o = CANDIDATES * OUTPUT_FACTOR * len(originals[r["key"]]) / CHARS_PER_TOKEN + 20
        d = by.setdefault(p["model"], {"requests": 0, "input_tokens": 0, "output_tokens": 0})
        d["requests"] += 1
        d["input_tokens"] += round(i)
        d["output_tokens"] += round(o)
    for m, d in by.items():
        d["usd"] = round(cost(m, d["input_tokens"], d["output_tokens"]), 6)
    return {"usd": round(sum(d["usd"] for d in by.values()), 6), "by_model": by}


def guard(root: Path, est: Dict, budget: float = BUDGET_USD) -> Dict:
    """Raise ``BudgetExceeded`` if the spend so far plus ``est`` exceeds ``budget``; else the numbers."""
    s = spent(root)
    info = {"spent_usd": s["usd"], "estimate_usd": est["usd"], "total_usd": round(s["usd"] + est["usd"], 6),
            "budget_usd": budget}
    if s["usd"] + est["usd"] > budget:
        raise BudgetExceeded(f"budget: spent ${s['usd']:.2f} + estimate ${est['usd']:.2f} > ${budget:.2f}; "
                             "nothing sent")
    return info
