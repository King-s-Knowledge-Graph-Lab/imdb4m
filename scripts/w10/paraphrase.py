#!/usr/bin/env python3
"""W10 Part B: paraphrase the free texts of the graph through the Message Batches API.

    python -m scripts.w10.paraphrase pilot --dry-run       # texts, tokens and cost of the next submission; sends nothing
    python -m scripts.w10.paraphrase pilot --thresholds results/w10/thresholds.json      # the 200 pilot texts
    python -m scripts.w10.paraphrase recheck --thresholds ...      # regeneration rounds again for unresolved pilot texts
    python -m scripts.w10.paraphrase full --thresholds results/w10/thresholds.json [--dry-run]
    python -m scripts.w10.paraphrase regen --thresholds ... [--dry-run]   # revised checks, second stage (``regen``)
    python -m scripts.w10.paraphrase import-manual --thresholds ...   # paraphrases written or approved in manual.csv
    python -m scripts.w10.paraphrase finalize --thresholds ...        # the mapping, the check sheet, the statistics

Run it in the venv with ``torch``, ``transformers`` (BGE, for the similarity check) and ``anthropic``. The API key
comes from ``ANTHROPIC_API_KEY``. The run has its own store, ``<private>/store/<PARAPHRASE_RUN>/``.

Each request asks for ``prompts.CANDIDATES`` paraphrases of a text's body (a biography keeps its header, see
``scope.split``). Every candidate is checked; among those that pass every check (and collide with no literal), the
one with the highest score, BGE cosine - ``rouge_weight`` x ROUGE-L, is kept. A text with no passing candidate goes
to the next round with the failing checks of its closest candidate named in the prompt: rounds 0-2 on Claude Haiku
5.5, rounds 3-4 on Claude Sonnet 5.5 (with the no-copying rule repeated more strongly), then to
``<private>/manual.csv`` - unless more than ``MANUAL_SHARE_MAX`` of a type is unresolved: then the full run stops
before the manual queue and lists the cases in ``<private>/unresolved_v2.md``. A regeneration prompt names exactly
what failed (missing tokens, quoted copied runs, length deviation, wrong language) and asks to fix only that. All candidates and their scores are stored.
No original text is ever used as a fallback.

Before each submission the cost of that submission is estimated (``budget``) and the command stops, sending nothing,
if the spend so far plus the estimate exceeds the budget.

Every step is resumable: the same command continues where an interruption left it (``scripts.w10.store``):

* every request is stored before its batch is created, the batch ID as soon as it exists, every result as soon as
  it is read; a restart first collects the batches already submitted;
* a text with an accepted paraphrase is skipped; a text whose last result failed continues at the next round; an
  errored or expired request is resubmitted (at most ``MAX_ATTEMPTS`` times per round; never after an
  ``invalid_request_error``, which the same parameters would get again);
* every output file is written atomically, and each command writes its completion marker last.

``--stop-after submit`` (or ``collect``) ends the command at that point, to interrupt a run on purpose. ``--no-wait``
returns after submitting instead of polling the batch; run the command again to collect it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import budget  # noqa: E402
from scripts.w10 import common as c  # noqa: E402
from scripts.w10 import prompts  # noqa: E402
from scripts.w10.checks import CHECKS, DEFAULT_THRESHOLDS, check_pair, cosine, score  # noqa: E402
from scripts.w10.scope import Scope, load_scope, pilot_sample  # noqa: E402
from scripts.w10.store import Store, custom_id  # noqa: E402

RUN = c.PARAPHRASE_RUN
MAX_ROUNDS = prompts.MAX_ROUNDS
MAX_ATTEMPTS = 3
NON_RETRYABLE = {"invalid_request_error"}
POLL_SECONDS = 60
MEASURES = ("cosine", "longest_run", "rouge_l_f1", "length_ratio")


def marker(step: str) -> str:
    return f"{step}_{RUN}"


class StopRequested(Exception):
    """Raised by ``--stop-after``: the run stops at a chosen point, as an interruption would."""


def thresholds_id(th: Dict) -> str:
    return hashlib.sha256(json.dumps(th, sort_keys=True).encode()).hexdigest()[:12]


def params_sha(params: Dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


class Runner:
    def __init__(self, store: Store, client, scope: Scope, embed: Callable[[List[str]], np.ndarray],
                 thresholds: Dict, max_rounds: int = MAX_ROUNDS, accept: bool = True, poll_seconds: float = POLL_SECONDS,
                 wait: bool = True, stop_after: Optional[str] = None, sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = print, budget_usd: Optional[float] = budget.BUDGET_USD,
                 schedule: Callable[[int], str] = prompts.model_for_round):
        self.store, self.client, self.scope, self.embed = store, client, scope, embed
        self.schedule = schedule
        self.th = {**DEFAULT_THRESHOLDS, **thresholds}
        self.tid = thresholds_id(self.th)
        self.max_rounds, self.accept_mode = max_rounds, accept
        self.poll_seconds, self.wait, self.stop_after, self.sleep, self.log = poll_seconds, wait, stop_after, sleep, log
        self.budget_usd = budget_usd
        self._orig_emb: Dict[str, np.ndarray] = {}
        self.forbidden = scope.outside_strings | scope.originals()

    # -- batches ----------------------------------------------------------------

    def recover_intents(self) -> None:
        """A batch whose creation was interrupted before its ID was stored: find it among the account's batches
        (created after the intent, with as many requests); if it was never created, its requests are sent again."""
        for intent_id, rec in list(self.store.intents.items()):
            known = set(self.store.batches)
            t0 = rec["ts"]
            cands = [b for b in self.client.list_batches(limit=100) if b["id"] not in known
                     and b["created_at"] >= _shift(t0, -INTENT_MATCH_SECONDS)
                     and sum(b["request_counts"].values()) == len(rec["custom_ids"])]
            if len(cands) == 1:
                b = cands[0]
                self.store.append({"kind": "batch", "batch_id": b["id"], "intent": intent_id,
                                   "custom_ids": rec["custom_ids"], "created_at": b["created_at"],
                                   "run": rec["run"], "recovered": True})
                self.log(f"recovered batch {b['id']} of an interrupted submission")
            elif not cands:
                self.store.append({"kind": "abandoned_intent", "intent": intent_id})
                self.log("an interrupted submission never reached the API; its requests will be sent again")
            else:
                raise SystemExit(f"an interrupted submission matches {len(cands)} batches ("
                                 + ", ".join(b["id"] for b in cands) + "); resolve it by hand in the store")

    def collect(self) -> bool:
        """Store the results of every submitted batch that has ended; with ``wait``, poll until all have.
        Returns False if a batch is still running (``--no-wait``)."""
        while True:
            running = []
            for bid in self.store.outstanding_batches():
                b = self.client.retrieve(bid)
                if b["processing_status"] != "ended":
                    running.append((bid, b["request_counts"]))
                    continue
                n = 0
                for res in self.client.results(bid):
                    req = self.store.by_custom_id.get(res["custom_id"])
                    if req is None:
                        self.log(f"result for an unknown request {res['custom_id']} ignored")
                        continue
                    if (req["round"], req["attempt"]) in self.store.text(req["key"]).responses:
                        continue
                    self.store.append({"kind": "response", "custom_id": res["custom_id"], "key": req["key"],
                                       "round": req["round"], "attempt": req["attempt"], "batch_id": bid,
                                       **{k: res.get(k) for k in ("status", "text", "usage", "model", "stop_reason",
                                                                  "error", "error_type", "content_types")}})
                    n += 1
                self.store.append({"kind": "collected", "batch_id": bid})
                self.log(f"batch {bid}: {n} results stored")
            if not running:
                return True
            if self.stop_after == "submit" or not self.wait:
                return False
            self.log("waiting for " + ", ".join(f"{b} ({rc['processing']} processing)" for b, rc in running))
            self.sleep(self.poll_seconds)

    def submit(self, todo: List[Dict], run: str) -> str:
        est = budget.estimate(todo, {t["key"]: self.scope.body(t["key"]) for t in todo})
        if self.budget_usd is not None:
            info = budget.guard(self.store.root, est, self.budget_usd)
            self.log(f"budget: spent ${info['spent_usd']:.4f}, this submission ~${info['estimate_usd']:.4f} "
                     f"(of ${info['budget_usd']:.0f})")
        intent = uuid.uuid4().hex
        cids = [t["custom_id"] for t in todo]
        self.store.append({"kind": "intent", "intent": intent, "custom_ids": cids, "run": run, "estimate": est})
        for t in todo:
            self.store.append({"kind": "request", **t, "params_sha": params_sha(t["params"]),
                               "prompt_version": prompts.PROMPT_VERSION, "run": run})
        b = self.client.create([{"custom_id": t["custom_id"], "params": t["params"]} for t in todo])
        self.store.append({"kind": "batch", "batch_id": b["id"], "intent": intent, "custom_ids": cids,
                           "created_at": b["created_at"], "run": run})
        models = Counter(t["params"]["model"] for t in todo)
        self.log(f"submitted batch {b['id']} with {len(todo)} requests ({dict(models)})")
        return b["id"]

    # -- checks -----------------------------------------------------------------

    def _embed_originals(self, keys: List[str]) -> None:
        need = [k for k in keys if k not in self._orig_emb]
        if need:
            for k, v in zip(need, self.embed([self.scope.body(k) for k in need])):
                self._orig_emb[k] = v

    def check_all(self, keys: List[str]) -> int:
        """Check every candidate of every stored, succeeded, unchecked response of the current round of ``keys``."""
        todo = []
        for k in keys:
            st = self.store.text(k)
            r = st.current_round
            if st.accepted or r < 0 or (r, self.tid) in st.checks:
                continue
            resp = st.succeeded(r)
            if resp is not None:
                todo.append((k, r, resp, prompts.parse_candidates(resp["text"])))
        if not todo:
            return 0
        self._embed_originals([k for k, _, _, _ in todo])
        flat = [cand for _, _, _, cands in todo for cand in cands]
        embs = iter(self.embed(flat)) if flat else iter(())
        for k, r, resp, cands in todo:
            body = self.scope.body(k)
            ttype = self.scope.unit(k)["type"]
            out = []
            for cand in cands:
                res = check_pair(body, cand, cosine(self._orig_emb[k], next(embs)), self.th, self.scope.name_index,
                                 ttype)
                if resp.get("stop_reason") == "max_tokens" and "length" not in res.failing:
                    res.failing.append("length")
                out.append({"text": cand, **res.to_dict(), "score": round(score(res, self.th), 6),
                            "details": res.details(body, self.th)})
            self.store.append(check_record(k, r, self.tid, self.th, resp, out))
        return len(todo)

    # -- decisions --------------------------------------------------------------

    def accepted_texts(self) -> Dict[str, str]:
        return {st.accepted["text"].strip(): k for k, st in self.store.texts.items() if st.accepted}

    def accept(self, keys: List[str]) -> int:
        """Accept, in key order, the best passing candidate of every key that does not collide with a literal."""
        taken = self.accepted_texts()
        n = 0
        for k in sorted(keys):
            st = self.store.text(k)
            r = st.current_round
            chk = st.checks.get((r, self.tid))
            if st.accepted or chk is None or not chk["passed"]:
                continue
            prefix = self.scope.split(k)[0]
            chosen = None
            for i in chk["passing"]:
                full = (prefix + chk["candidates"][i]["text"]).strip()
                if full in self.forbidden or (full in taken and taken[full] != k):
                    continue
                chosen = (i, full)
                break
            if chosen is None:
                self.store.append({**{kk: v for kk, v in chk.items() if kk != "ts"}, "passed": False,
                                   "failing": ["collision"], "closest": chk["passing"][0],
                                   "collision": "an original, an out-of-scope literal or another paraphrase"})
                continue
            i, full = chosen
            cand = {kk: v for kk, v in chk["candidates"][i].items() if kk not in ("text", "details")}
            self.store.append({"kind": "accepted", "key": k, "round": r, "source": "api", "candidate": i,
                               "custom_id": chk["custom_id"], "model": chk.get("model"), "text": full, "check": cand})
            taken[full] = k
            n += 1
        return n

    def next_requests(self, keys: List[str]) -> List[Dict]:
        pending = self.store.pending_custom_ids()
        submitted = {cid for b in self.store.batches.values() for cid in b["custom_ids"]}
        out = []
        for k in keys:
            st = self.store.text(k)
            if st.accepted:
                continue
            u = self.scope.unit(k)
            code = u.get("code") or c.TYPE_CODES[u["type"]]
            r = st.current_round
            if r < 0:
                out.append(self._request(k, u, code, 0, 0))
                continue
            last_attempt = max(a for rd, a in st.requests if rd == r)
            last = st.requests[(r, last_attempt)]
            if last["custom_id"] in pending:
                continue
            if (r, last_attempt) not in st.responses:
                if last["custom_id"] not in submitted:      # stored, but its batch was never created
                    out.append({**{kk: last[kk] for kk in ("custom_id", "key", "type", "round", "attempt",
                                                            "params")}})
                continue
            resp = st.succeeded(r)
            if resp is None:
                if retryable(st, r) and st.attempts(r) < MAX_ATTEMPTS:
                    out.append(self._request(k, u, code, r, st.attempts(r), base=last))
                continue
            chk = st.checks.get((r, self.tid))
            if chk is None or chk["passed"] or r >= self.max_rounds:
                continue
            closest = chk["candidates"][chk["closest"]]["text"] if chk.get("closest") is not None else ""
            out.append(self._request(k, u, code, r + 1, 0, failing=chk["failing"], details=chk.get("details", {}),
                                     previous=closest))
        return out

    def _request(self, key, u, code, round_, attempt, failing=None, details=None, previous=None, base=None) -> Dict:
        params = base["params"] if base else prompts.request_params(
            self.scope.body(key), u["type"], self.th, failing, details, previous, model=self.schedule(round_))
        return {"custom_id": custom_id(code, key, round_, attempt), "key": key, "type": u["type"], "round": round_,
                "attempt": attempt, "params": params}

    # -- the loop ---------------------------------------------------------------

    def run(self, keys: List[str], run: str) -> Dict:
        while True:
            self.recover_intents()
            if not self.collect():
                return {"status": "waiting"}
            if self.stop_after == "collect":
                self.check_all(keys)
                raise StopRequested("collect")
            self.check_all(keys)
            if self.accept_mode:
                self.accept(keys)
            todo = self.next_requests(keys)
            if not todo:
                return {"status": "done"}
            self.submit(todo, run)
            if self.stop_after == "submit":
                raise StopRequested("submit")


INTENT_MATCH_SECONDS = 120


def check_record(key: str, round_: int, tid: str, th: Dict, resp: Dict, cands: List[Dict]) -> Dict:
    """The check of one response: all candidates; ``passing`` in score order; ``closest`` = the candidate with the
    fewest failing checks (then the highest score), whose failures a retry names. The top-level measures are those
    of the best passing candidate, else of the closest."""
    passing = sorted((i for i, x in enumerate(cands) if x["passed"]), key=lambda i: -cands[i]["score"])
    closest = min(range(len(cands)), key=lambda i: (len(cands[i]["failing"]), -cands[i]["score"])) if cands else None
    rep = cands[passing[0]] if passing else (cands[closest] if cands else None)
    rec = {"kind": "check", "key": key, "round": round_, "thresholds_id": tid, "thresholds": th,
           "custom_id": resp["custom_id"], "model": resp.get("model"), "candidates": cands, "passing": passing,
           "closest": closest, "passed": bool(passing)}
    if rep is None:
        return {**rec, "failing": ["form"], "details": {"form": {"issues": "no paraphrase in the output"}},
                "cosine": 0.0, "longest_run": 0, "rouge_l_f1": 0.0, "length_ratio": 0.0, "missing": [],
                "form": ["no paraphrase in the output"], "score": None}
    return {**rec, "failing": [] if passing else rep["failing"], "details": rep["details"],
            **{m: rep[m] for m in (*MEASURES, "missing", "form", "score")}}


def retryable(st, round_: int) -> bool:
    """False if the last attempt of ``round_`` was rejected as an invalid request: the same parameters would be
    rejected again."""
    last = max((a for rd, a in st.responses if rd == round_), default=None)
    return last is None or st.responses[(round_, last)].get("error_type") not in NON_RETRYABLE


def _shift(ts: str, seconds: int) -> str:
    from datetime import datetime, timedelta

    return (datetime.fromisoformat(ts) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def final_results(store: Store, scope: Scope, keys: List[str], tid: str, max_rounds: int) -> Dict[str, Dict]:
    """Per key: the last round with its check under ``tid``, the accepted record, and whether it goes to manual."""
    out = {}
    for k in keys:
        st = store.text(k)
        r = st.current_round
        chk = st.checks.get((r, tid))
        out[k] = {"type": scope.unit(k)["type"], "round": r, "check": chk, "accepted": st.accepted,
                  "manual": (not st.accepted and chk is not None and not chk["passed"] and r >= max_rounds)
                  or (not st.accepted and st.succeeded(r) is None
                      and (st.attempts(r) >= MAX_ATTEMPTS or not retryable(st, r)))}
    return out


def pct(values, q) -> Optional[float]:
    return float(np.percentile(values, q)) if len(values) else None


def quantiles(values) -> Dict:
    return {"n": len(values), "p5": pct(values, 5), "median": pct(values, 50), "p95": pct(values, 95)}


def selected(chk: Optional[Dict]) -> Optional[Dict]:
    """The candidate a check stands for: the best passing one, else the closest."""
    if not chk or not chk.get("candidates"):
        return None
    i = chk["passing"][0] if chk["passing"] else chk["closest"]
    return chk["candidates"][i]


def is_translation(x: Dict) -> bool:
    return any(f.startswith("language") for f in x.get("form", []))


def is_refusal(x: Dict) -> bool:
    return "refusal" in x.get("form", [])


def run_report(store: Store, scope: Scope, keys: List[str], tid: str) -> Dict:
    """Per type: pass rates by stage, the distributions of round 0 (the selected candidate of each text) and of the
    final paraphrase (the accepted one; for a text not accepted, the closest candidate of its last round), the
    translations and refusals among the final paraphrases and among all candidates, and the spend by round."""
    by_type = defaultdict(list)
    for k in keys:
        by_type[scope.unit(k)["type"]].append(k)
    stages = {"haiku_round_0": 0, "haiku_rounds_0_2": prompts.HAIKU_ROUNDS - 1, "sonnet_rounds_3_4": MAX_ROUNDS}
    out = {}
    for t in [*c.PARAPHRASE_TYPES]:
        ks = by_type.get(t)
        if not ks:
            continue
        sts = [store.text(k) for k in ks]
        acc_round = [st.accepted["round"] if st.accepted else None for st in sts]
        d = {"n": len(ks), "pass_rate": {s: sum(1 for r in acc_round if r is not None and r <= lim) / len(ks)
                                         for s, lim in stages.items()},
             "manual": sum(1 for r in acc_round if r is None)}
        r0 = [selected(st.checks.get((0, tid))) for st in sts]
        r0 = [x for x in r0 if x]
        acc = [st.accepted["check"] for st in sts if st.accepted]
        fin = []
        for st in sts:
            if st.accepted:
                fin.append(st.accepted["check"])
            else:
                x = selected(st.checks.get((st.current_round, tid)))
                if x:
                    fin.append(x)
        d["round_0"] = {m: quantiles([x[m] for x in r0]) for m in MEASURES[:3]}
        d["final"] = {m: quantiles([x[m] for x in fin]) for m in MEASURES[:3]}
        d["accepted"] = {m: quantiles([x[m] for x in acc]) for m in MEASURES[:3]}
        allc = [cd for st in sts for (rd, ti), chk in st.checks.items() if ti == tid for cd in chk["candidates"]]
        d["translations"] = {"final": sum(map(is_translation, fin)), "accepted": sum(map(is_translation, acc)),
                             "all_candidates": sum(map(is_translation, allc))}
        d["refusals"] = {"final": sum(map(is_refusal, fin)), "accepted": sum(map(is_refusal, acc)),
                         "all_candidates": sum(map(is_refusal, allc))}
        d["candidates_checked"] = len(allc)
        d["failure_rate_round_0"] = {ch: sum(ch in x["failing"] for x in r0) / max(1, len(r0))
                                     for ch in (*CHECKS, "identical")}
        out[t] = d
    return out


def go_criteria(rep: Dict, th: Dict) -> Dict:
    """The rule for going on to the full run, on the accepted paraphrases (decision of 2026-11-26):
    5th-percentile cosine >= 0.85 (0.70 for review titles), median longest shared run <= 3, no translation, no
    refusal."""
    res = {}
    for t, d in rep.items():
        need = 0.70 if t == "review_title" else 0.85
        p5, run = d["accepted"]["cosine"]["p5"], d["accepted"]["longest_run"]["median"]
        res[t] = {"cosine_p5": p5, "cosine_p5_min": need, "longest_run_median": run,
                  "translations": d["translations"]["accepted"], "refusals": d["refusals"]["accepted"],
                  "ok": p5 is not None and run is not None and p5 >= need and run <= 3
                  and not d["translations"]["accepted"] and not d["refusals"]["accepted"]}
    return {"per_type": res, "go": all(v["ok"] for v in res.values())}


def spend_by_round(store: Store, keys: Optional[set] = None) -> Dict:
    out: Dict[str, Dict] = {}
    for k, st in store.texts.items():
        if keys is not None and k not in keys:
            continue
        for (rd, _), r in st.responses.items():
            if not r.get("usage"):
                continue
            d = out.setdefault(str(rd), {"model": r.get("model"), "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
            d["input_tokens"] += r["usage"]["input_tokens"]
            d["output_tokens"] += r["usage"]["output_tokens"]
            d["usd"] += budget.cost(r.get("model") or prompts.MODEL, r["usage"]["input_tokens"],
                                    r["usage"]["output_tokens"])
    for d in out.values():
        d["usd"] = round(d["usd"], 6)
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def usage_totals(store: Store, keys: Optional[set] = None) -> Dict:
    tot = Counter()
    for k, st in store.texts.items():
        if keys is not None and k not in keys:
            continue
        for r in st.responses.values():
            if r.get("usage"):
                tot["input_tokens"] += r["usage"]["input_tokens"]
                tot["output_tokens"] += r["usage"]["output_tokens"]
    return dict(tot)


def store_dates(store: Store) -> Dict:
    ts = [r["ts"] for st in store.texts.values() for r in [*st.requests.values(), *st.responses.values()]]
    return {"first": min(ts), "last": max(ts)} if ts else {}


def manifest(cmd: str, store: Store, scope: Scope, th: Dict, extra: Dict, sdk: Optional[str]) -> Dict:
    return {
        "task": "w10-paraphrase", "run": RUN, "git_commit": c.git_commit(), "command": cmd,
        "inputs": [{"path": c.rel(c.KG), "sha256": scope.kg_sha256}],
        "model": prompts.MODEL, "fallback_model": prompts.FALLBACK_MODEL, "prompt": prompts.describe(),
        "prompt_version": prompts.PROMPT_VERSION,
        "generation_parameters": {"temperature": prompts.describe()["temperature"], "thinking": prompts.THINKING,
                                  "candidates": prompts.CANDIDATES, "max_tokens": prompts.describe()["max_tokens"],
                                  "api": "Message Batches API"},
        "thresholds": th, "dates": store_dates(store),
        "requests_submitted": store.requests_submitted(), "batches": len(store.batches),
        "responses_by_status": store.responses_by_status(), "usage": usage_totals(store),
        "spend": {"run_by_round": spend_by_round(store), "all_w10_usd": budget.spent(store.root)["usd"],
                  "budget_usd": budget.BUDGET_USD, "prices": budget.PRICES, "prices_source": budget.PRICES_SOURCE,
                  "prices_date": budget.PRICES_DATE},
        "store": {"path": f"<private>/store/{RUN}/events.jsonl", "records": store.n_records,
                  "sha256": c.sha256_file(store.path) if store.path.exists() else None},
        "machine": platform.node(), "library_versions": {"python": platform.python_version(), "anthropic": sdk},
        "seeds": {"pilot_sample": 0}, **extra,
    }


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------

def dry_run(store: Store, scope: Scope, keys: List[str], th: Dict, label: str) -> Dict:
    """What the command would send now as round 0: texts per type, the estimated tokens and cost (``budget``), and
    the spend so far. Nothing is sent, and no client is created."""
    th = {**DEFAULT_THRESHOLDS, **th}
    todo = []
    for k in keys:
        st = store.text(k)
        if st.accepted or st.current_round >= 0:
            continue
        u = scope.unit(k)
        todo.append({"key": k, "type": u["type"], "params": prompts.request_params(scope.body(k), u["type"], th)})
    rows = {}
    for t in c.PARAPHRASE_TYPES:
        sub = [r for r in todo if r["type"] == t]
        if sub:
            e = budget.estimate(sub, {r["key"]: scope.body(r["key"]) for r in sub})
            m = e["by_model"][prompts.MODEL]
            rows[t] = {"texts": len(sub), "input_tokens_est": m["input_tokens"], "output_tokens_est": m["output_tokens"],
                       "usd_est": e["usd"]}
    total = {k: sum(v[k] for v in rows.values()) for k in ("texts", "input_tokens_est", "output_tokens_est")}
    total["usd_est"] = round(sum(v["usd_est"] for v in rows.values()), 6)
    s = budget.spent(store.root)
    started = sum(1 for k in keys if store.text(k).current_round >= 0)
    return {"run": label, "model": prompts.MODEL, "api": "Message Batches API", "per_type": rows, "total": total,
            "texts_already_requested_in_store": started, "spent_usd": s["usd"], "budget_usd": budget.BUDGET_USD,
            "kept_short": dict(Counter(scope.unit(k)["type"] for k in scope.kept_short)),
            "estimate": f"round 0 only (regenerations add to it); tokens = characters / {budget.CHARS_PER_TOKEN:.0f} "
                        f"plus {budget.SCHEMA_TOKENS} per request; output = {prompts.CANDIDATES} x "
                        f"{budget.OUTPUT_FACTOR} x the body; batch prices of {budget.PRICES_DATE}", "sent": 0}


def print_dry_run(d: Dict) -> None:
    print(f"DRY RUN ({d['run']}): nothing is sent. Model {d['model']}, {d['api']}.")
    print(f"{'type':20s} {'texts':>6s} {'input tok':>10s} {'output tok':>11s} {'USD':>8s}")
    for t, v in [*d["per_type"].items(), ("total", d["total"])]:
        print(f"{t:20s} {v['texts']:6d} {v['input_tokens_est']:10,d} {v['output_tokens_est']:11,d} "
              f"{v['usd_est']:8.3f}")
    if d["texts_already_requested_in_store"]:
        print(f"({d['texts_already_requested_in_store']} texts of this run already have requests in the store and "
              "are not counted)")
    print(f"spent so far (all W10 API calls): ${d['spent_usd']:.4f}; budget ${d['budget_usd']:.0f}")
    print(f"kept as they are (at most 3 words): {d['kept_short']}")
    print(d["estimate"])


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def make_client(mock: bool):
    if mock:
        from scripts.w10.client import MockBatchClient

        return MockBatchClient(), None
    from scripts.w10.client import AnthropicBatchClient

    cl = AnthropicBatchClient()
    return cl, cl.sdk_version


def make_embed(mock: bool):
    if mock:
        return mock_embed
    from scripts.w10.checks import BGEEmbedder

    return BGEEmbedder()


def mock_embed(texts: List[str]) -> np.ndarray:
    """Letter counts: invariant under the mock client's word reversal (cosine 1 for an unchanged text)."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for ch in t.lower():
            out[i, ord(ch) % 64] += 1
    return out + 1e-6


def load_thresholds(path: Path) -> Dict:
    data = json.loads(Path(path).read_text())
    if "decided" not in data:
        raise SystemExit(f"{path} must record who decided the thresholds and when (key 'decided')")
    return {**DEFAULT_THRESHOLDS, **data["thresholds"]}


def run_or_stop(runner: Runner, keys: List[str], label: str) -> Optional[int]:
    try:
        status = runner.run(keys, label)
    except StopRequested as e:
        print(f"stopped after {e} (--stop-after); run the same command to resume")
        return 3
    except budget.BudgetExceeded as e:
        print(f"STOPPED: {e}")
        return 4
    if status["status"] == "waiting":
        print("batch submitted and still running; run the same command again to collect it")
        return 2
    return None


def pilot_keys(scope: Scope) -> List[str]:
    send = set(scope.to_paraphrase())
    return [k for k in pilot_sample(scope) if k in send]


def cmd_pilot(args, root: Path) -> int:
    scope = load_scope(args.kg, root)
    store = Store(root, RUN)
    keys = pilot_keys(scope)
    th = load_thresholds(args.thresholds) if args.thresholds else dict(DEFAULT_THRESHOLDS)
    if args.dry_run:
        print_dry_run(dry_run(store, scope, keys, th, "pilot"))
        return 0
    if not args.thresholds:
        raise SystemExit("--thresholds <file> is required (results/w10/thresholds.json)")
    client, sdk = make_client(args.mock)
    runner = Runner(store, client, scope, make_embed(args.mock), th, max_rounds=MAX_ROUNDS, accept=True,
                    poll_seconds=args.poll, wait=not args.no_wait, stop_after=args.stop_after)
    code = run_or_stop(runner, keys, "pilot")
    if code is not None:
        return code
    res = final_results(store, scope, keys, runner.tid, MAX_ROUNDS)
    if not any(v["check"] for v in res.values()):
        errors = Counter((r.get("error_type"), (r.get("error") or "")[:200]) for k in keys
                         for r in store.text(k).responses.values() if r["status"] != "succeeded")
        print("PILOT FAILED: no response succeeded, so nothing was checked; no marker written. Errors:")
        for (etype, msg), n in errors.most_common():
            print(f"  {n} x {etype}: {msg}")
        return 1
    rep = run_report(store, scope, keys, runner.tid)
    go = go_criteria(rep, runner.th)
    sample = set(pilot_sample(scope))
    report = {"run": RUN, "texts_in_sample": len(sample), "texts_sent": len(keys),
              "kept_short_in_sample": dict(Counter(scope.unit(k)["type"] for k in sample if k not in set(keys))),
              "requests_submitted": store.requests_submitted(), "responses_by_status": store.responses_by_status(),
              "usage": usage_totals(store, set(keys)), "spend_by_round": spend_by_round(store, set(keys)),
              "spend_all_w10_usd": budget.spent(root)["usd"], "per_type": rep, "go_criteria": go,
              "manual": sum(1 for v in res.values() if v["manual"])}
    out_dir = args.out_dir / f"pilot_{RUN}"
    write_tables(out_dir, rep)
    c.atomic_write_json(out_dir / "pilot_report.json", report)
    c.atomic_write_json(out_dir / "run_manifest.json", manifest(" ".join(sys.argv), store, scope, runner.th,
                                                                 {"stage": "pilot"}, sdk))
    write_examples(root / f"pilot_{RUN}_examples.md", scope, store, keys, runner.tid, per_type=10)
    c.write_marker(marker("pilot"), {"texts": len(keys), "requests_submitted": store.requests_submitted(),
                                     "go": go["go"], "outputs": [c.rel(out_dir)],
                                     "examples": f"<private>/pilot_{RUN}_examples.md"}, root)
    print(json.dumps({k: report[k] for k in ("texts_sent", "requests_submitted", "responses_by_status",
                                             "spend_by_round", "spend_all_w10_usd", "manual")}, indent=1))
    print(json.dumps(go, indent=1))
    print("PILOT DONE: " + ("the criteria hold: go on to the full run" if go["go"] else
                            "the criteria do not hold: stop and report"))
    return 0


def write_tables(out_dir: Path, rep: Dict) -> None:
    rows = []
    for t, d in rep.items():
        for stage in ("round_0", "final"):
            for m in MEASURES[:3]:
                q = d[stage][m]
                rows.append([t, stage, m, q["n"], *(None if q[x] is None else round(q[x], 6)
                                                    for x in ("p5", "median", "p95"))])
    c.atomic_write_csv(out_dir / "distributions.csv", ["type", "stage", "measure", "n", "p5", "median", "p95"], rows)
    c.atomic_write_csv(out_dir / "pass_rates.csv",
                       ["type", "n", "haiku_round_0", "haiku_rounds_0_2", "sonnet_rounds_3_4", "manual",
                        "translations_final", "refusals_final", "translations_all_candidates",
                        "refusals_all_candidates"],
                       [[t, d["n"], *(round(d["pass_rate"][s], 4) for s in ("haiku_round_0", "haiku_rounds_0_2",
                                                                            "sonnet_rounds_3_4")), d["manual"],
                         d["translations"]["final"], d["refusals"]["final"], d["translations"]["all_candidates"],
                         d["refusals"]["all_candidates"]] for t, d in rep.items()])
    c.atomic_write_csv(out_dir / "failure_rates_round_0.csv", ["type", *CHECKS, "identical"],
                       [[t, *(round(d["failure_rate_round_0"][ch], 4) for ch in (*CHECKS, "identical"))]
                        for t, d in rep.items()])


def write_examples(path: Path, scope: Scope, store: Store, keys: List[str], tid: str, per_type: int,
                   seed: int = 0) -> None:
    """Private: per type, ``per_type`` texts with the original, every candidate of every round with its measures and
    score, and the accepted text."""
    rng = random.Random(seed)
    lines = ["# Pilot examples (private: originals; never commit)", ""]
    by_type = defaultdict(list)
    for k in sorted(keys):
        by_type[scope.unit(k)["type"]].append(k)
    for t in c.PARAPHRASE_TYPES:
        lines += [f"## {t}", ""]
        for k in rng.sample(by_type.get(t, []), min(per_type, len(by_type.get(t, [])))):
            st = store.text(k)
            prefix, body = scope.split(k)
            lines += [f"### {k[:12]}", ""]
            if prefix:
                lines += [f"Header kept: `{prefix.strip()}`", ""]
            lines += ["Original:", "", "> " + body.replace("\n", "\n> "), ""]
            for (rd, ti), chk in sorted(st.checks.items()):
                if ti != tid:
                    continue
                lines += [f"Round {rd} ({chk.get('model')}):", ""]
                for i, cd in enumerate(chk["candidates"]):
                    mark = " **selected**" if st.accepted and st.accepted["round"] == rd and \
                        st.accepted.get("candidate") == i else ""
                    lines += [f"{i + 1}. cosine {cd['cosine']:.3f}, run {cd['longest_run']}, ROUGE-L "
                              f"{cd['rouge_l_f1']:.3f}, length {cd['length_ratio']:.2f}, score {cd['score']:.3f}, "
                              f"failing {cd['failing'] or '-'}{mark}", "", "   > " + cd["text"].replace("\n", " "), ""]
            lines += [f"Result: {'accepted, round ' + str(st.accepted['round']) if st.accepted else 'not accepted'}",
                      ""]
    c.atomic_write_text(path, "\n".join(lines) + "\n")


def cmd_full(args, root: Path) -> int:
    from scripts.w10 import mapping

    scope = load_scope(args.kg, root)
    store = Store(root, RUN)
    keys = scope.to_paraphrase()
    th = load_thresholds(args.thresholds) if args.thresholds else dict(DEFAULT_THRESHOLDS)
    if args.dry_run:
        print_dry_run(dry_run(store, scope, keys, th, "full"))
        return 0
    c.require_marker(marker("pilot"), root)
    if not args.thresholds:
        raise SystemExit("--thresholds <file> is required for the full run (the thresholds fixed after the pilot)")
    client, sdk = make_client(args.mock)
    runner = Runner(store, client, scope, make_embed(args.mock), th, max_rounds=MAX_ROUNDS, accept=True,
                    poll_seconds=args.poll, wait=not args.no_wait, stop_after=args.stop_after)
    code = run_or_stop(runner, keys, "full")
    if code is not None:
        return code
    res = final_results(store, scope, keys, runner.tid, MAX_ROUNDS)
    manual = {k: v for k, v in res.items() if v["manual"]}
    open_keys = [k for k, v in res.items() if not v["accepted"] and not v["manual"]]
    rep = run_report(store, scope, keys, runner.tid)
    n_type = Counter(v["type"] for v in res.values())
    unresolved_share = {t: sum(1 for v in manual.values() if v["type"] == t) / n for t, n in n_type.items()}
    over = {t: x for t, x in unresolved_share.items() if x > MANUAL_SHARE_MAX}
    report = {"run": RUN, "texts": len(keys), "accepted": sum(1 for v in res.values() if v["accepted"]),
              "manual": len(manual), "open": len(open_keys), "unresolved_share": unresolved_share,
              "unresolved_by_check": unresolved_counts(manual),
              "kept_short": dict(Counter(scope.unit(k)["type"] for k in scope.kept_short)),
              "requests_submitted": store.requests_submitted(), "responses_by_status": store.responses_by_status(),
              "spend_by_round": spend_by_round(store), "spend_all_w10_usd": budget.spent(root)["usd"],
              "per_type": rep}
    c.atomic_write_json(args.out_dir / f"full_{RUN}_report.json", report)
    write_tables(args.out_dir / f"full_{RUN}", rep)
    c.atomic_write_json(args.out_dir / "run_manifest_paraphrase.json",
                        manifest(" ".join(sys.argv), store, scope, runner.th, {"stage": "full"}, sdk))
    info = {k: report[k] for k in ("texts", "accepted", "manual", "open", "requests_submitted", "spend_all_w10_usd")}
    info["thresholds_id"] = runner.tid
    if open_keys:
        print(json.dumps(info, indent=1))
        raise SystemExit(f"{len(open_keys)} texts neither accepted nor manual; run the command again")
    if over:
        write_unresolved(root / f"unresolved_{RUN}.md", scope, manual)
        print(json.dumps({**info, "unresolved_share": unresolved_share}, indent=1))
        print(f"STOPPED before the manual queue: more than {MANUAL_SHARE_MAX:.0%} unresolved in "
              + ", ".join(f"{t} ({x:.1%})" for t, x in over.items()) + f"; cases in <private>/unresolved_{RUN}.md")
        return 5
    write_manual(root / "manual.csv", scope, manual)
    pairs, _ = mapping.accepted_pairs(store, scope, keys)
    c.atomic_write_csv(root / mapping.CHECK_SHEET, mapping.CHECK_SHEET_HEADER, mapping.check_sheet(pairs))
    c.write_marker(marker("full"), info, root)
    print(json.dumps(info, indent=1))
    print(f"FULL RUN DONE: {len(manual)} pairs in <private>/manual.csv" if manual else "FULL RUN DONE: no manual case")
    return 0


MANUAL_SHARE_MAX = 0.01


def unresolved_counts(manual: Dict[str, Dict]) -> Dict:
    """Number-only: unresolved texts per type and failing check (of the closest candidate of the last round)."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for v in manual.values():
        for ch in ((v["check"] or {}).get("failing") or ["api error"]):
            out[v["type"]][ch] += 1
    return {t: dict(cn) for t, cn in out.items()}


def write_unresolved(path: Path, scope: Scope, manual: Dict[str, Dict]) -> None:
    """Private: the unresolved texts grouped by their failing checks, with the missing tokens, the copied runs, the
    length and the languages of the closest candidate, to tell real failures from false positives of the checks."""
    groups = defaultdict(list)
    for k, v in manual.items():
        groups[tuple(sorted((v["check"] or {}).get("failing") or ["api error"]))].append((k, v))
    lines = ["# Unresolved texts after all rounds (private: originals; never commit)", ""]
    for g, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        lines += [f"## {' + '.join(g)} ({len(items)})", ""]
        for k, v in sorted(items, key=lambda kv: (kv[1]["type"], kv[0])):
            x = selected(v["check"]) or {}
            det = x.get("details", {})
            lines += [f"### {v['type']} {k[:12]} (round {v['round']})",
                      f"- cosine {x.get('cosine')}, longest run {x.get('longest_run')}, length ratio "
                      f"{x.get('length_ratio')}, failing {x.get('failing')}"]
            if x.get("missing"):
                lines.append("- missing: " + ", ".join(f"`{m}`" for m in x["missing"]))
            if x.get("runs"):
                lines.append("- copied runs: " + ", ".join(f"\"{r}\"" for r in x["runs"]))
            if det.get("length", {}).get("direction") not in (None, "ok"):
                d = det["length"]
                lines.append(f"- length: {d['chars']} characters for {d.get('original_chars')} "
                             f"(allowed {d['min_chars']}-{d['max_chars']})")
            if det.get("form", {}).get("issues"):
                lines.append(f"- form: {det['form']['issues']}")
            lines += ["", "Original:", "", "> " + scope.body(k).replace("\n", "\n> "), "",
                      "Closest candidate:", "", "> " + (x.get("text") or "").replace("\n", "\n> "), ""]
    c.atomic_write_text(path, "\n".join(lines) + "\n")


def cmd_recheck(args, root: Path) -> int:
    """Rerun the regeneration rounds (1-4) of the pilot texts left unresolved, in a store of their own seeded with
    their round-0 requests and responses (no usage: already counted). A text accepted there is recorded as accepted
    in the main store (``from_run``)."""
    if not args.thresholds:
        raise SystemExit("--thresholds <file> is required")
    c.require_marker(marker("pilot"), root)
    th = load_thresholds(args.thresholds)
    scope = load_scope(args.kg, root)
    main = Store(root, RUN)
    tid = thresholds_id({**DEFAULT_THRESHOLDS, **th})
    res = final_results(main, scope, pilot_keys(scope), tid, MAX_ROUNDS)
    keys = sorted(k for k, v in res.items() if v["manual"] or (v["accepted"] or {}).get("from_run"))
    run_name = f"{RUN}_recheck"
    rs = Store(root, run_name)
    if rs.n_records == 0:
        for k in keys:
            st = main.text(k)
            for (rd, a), q in sorted(st.requests.items()):
                if rd == 0:
                    rs.append({kk: v for kk, v in q.items() if kk != "ts"})
            for (rd, a), r in sorted(st.responses.items()):
                if rd == 0:
                    rs.append({**{kk: v for kk, v in r.items() if kk != "ts"}, "usage": None, "seeded_from": RUN})
    client, sdk = make_client(args.mock)
    runner = Runner(rs, client, scope, make_embed(args.mock), th, max_rounds=MAX_ROUNDS, accept=True,
                    poll_seconds=args.poll, wait=not args.no_wait, stop_after=args.stop_after)
    runner.forbidden |= {st.accepted["text"].strip() for kk, st in main.texts.items()
                         if st.accepted and kk not in keys}
    code = run_or_stop(runner, keys, "recheck")
    if code is not None:
        return code
    for k in keys:
        a = rs.text(k).accepted
        if a and not main.text(k).accepted:
            main.append({**{kk: v for kk, v in a.items() if kk != "ts"}, "from_run": run_name})
    after = final_results(rs, scope, keys, runner.tid, MAX_ROUNDS)
    report = {"run": run_name, "texts": len(keys), "by_type": dict(Counter(scope.unit(k)["type"] for k in keys)),
              "accepted": sum(1 for v in after.values() if v["accepted"]),
              "accepted_round": dict(Counter(str(v["accepted"]["round"]) for v in after.values() if v["accepted"])),
              "still_unresolved": sum(1 for v in after.values() if v["manual"]),
              "still_unresolved_by_check": unresolved_counts({k: v for k, v in after.items() if v["manual"]}),
              "requests_submitted": rs.requests_submitted(), "spend_by_round": spend_by_round(rs),
              "spend_all_w10_usd": budget.spent(root)["usd"]}
    c.atomic_write_json(args.out_dir / f"recheck_{RUN}.json", report)
    write_unresolved(root / f"recheck_{RUN}_unresolved.md", scope, {k: v for k, v in after.items() if v["manual"]})
    c.write_marker(f"recheck_{RUN}", {k: report[k] for k in ("texts", "accepted", "still_unresolved")}, root)
    print(json.dumps(report, indent=1))
    return 0


MANUAL_HEADER = ["type", "key", "original", "kept_header", "closest_candidate", "failing_checks",
                 "paraphrase_approved"]


def write_manual(path: Path, scope: Scope, manual: Dict[str, Dict]) -> None:
    """The failed pairs for the reviewer, who writes (or approves) ``paraphrase_approved``, the full new text (a biography
    with its header). Existing answers are kept."""
    import csv

    old = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            old = {r["key"]: r for r in csv.DictReader(fh)}
    rows = []
    for k, v in sorted(manual.items(), key=lambda kv: (kv[1]["type"], kv[0])):
        x = selected(v["check"])
        rows.append([v["type"], k, scope.unit(k)["text"], scope.split(k)[0].strip(), (x or {}).get("text", ""),
                     "|".join((v["check"] or {}).get("failing", ["api error"])),
                     old.get(k, {}).get("paraphrase_approved", "")])
    c.atomic_write_csv(path, MANUAL_HEADER, rows)


def cmd_import_manual(args, root: Path) -> int:
    """Record the paraphrases of ``manual.csv`` (column ``paraphrase_approved``). A paraphrase must be non-empty,
    differ from the original and from every other literal; it is checked and its results kept for the statistics,
    but accepted as written."""
    import csv

    if not args.thresholds:
        raise SystemExit("--thresholds <file> is required (the thresholds of the full run)")
    th = load_thresholds(args.thresholds)
    scope = load_scope(args.kg, root)
    store = Store(root, RUN)
    path = root / "manual.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    embed = make_embed(args.mock)
    forbidden = scope.outside_strings | scope.originals()
    taken = {st.accepted["text"]: k for k, st in store.texts.items() if st.accepted}
    done = 0
    for r in rows:
        k, text = r["key"], (r["paraphrase_approved"] or "").strip()
        if not text or store.text(k).accepted:
            continue
        original = scope.unit(k)["text"]
        if text == original.strip() or text in forbidden or (text in taken and taken[text] != k):
            raise SystemExit(f"manual paraphrase of {k[:12]} equals the original or another literal")
        prefix, body = scope.split(k)
        new_body = text[len(prefix.strip()):].strip() if prefix and text.startswith(prefix.strip()) else text
        e = embed([body, new_body])
        res = check_pair(body, new_body, cosine(e[0], e[1]), th, scope.name_index, scope.unit(k)["type"])
        store.append({"kind": "accepted", "key": k, "round": store.text(k).current_round, "source": "manual",
                      "text": text, "check": {**res.to_dict(), "score": round(score(res, {**DEFAULT_THRESHOLDS,
                                                                                          **th}), 6)}})
        taken[text] = k
        done += 1
    left = [r["key"] for r in rows if not store.text(r["key"]).accepted]
    print(f"{done} manual paraphrases recorded; {len(left)} rows still without one")
    if not left:
        c.write_marker(marker("manual"), {"rows": len(rows)}, root)
    return 0 if not left else 1


def cmd_finalize(args, root: Path) -> int:
    from scripts.w10 import mapping

    return mapping.finalize(args, root)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "recheck", "full", "regen", "import-manual", "finalize"):
        p = sub.add_parser(name)
        p.add_argument("--kg", type=Path, default=c.KG)
        p.add_argument("--out-dir", type=Path, default=c.RESULTS)
        p.add_argument("--mock", action="store_true", help="mock client and embedder (tests; never for the release)")
        p.add_argument("--thresholds", type=Path, help="the thresholds fixed after the first pilot")
        if name in ("pilot", "full", "regen"):
            p.add_argument("--dry-run", action="store_true",
                           help="print the texts per type, the estimated tokens and cost; send nothing")
        if name in ("pilot", "recheck", "full", "regen"):
            p.add_argument("--poll", type=float, default=POLL_SECONDS, help="seconds between batch status polls")
            p.add_argument("--no-wait", action="store_true", help="return after submitting a batch")
            p.add_argument("--stop-after", choices=("submit", "collect"), help="interrupt on purpose")
        if name == "finalize":
            p.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    args = ap.parse_args(argv)
    if args.mock and not os.environ.get(c.PRIVATE_ENV):
        raise SystemExit(f"--mock needs a separate private folder: set {c.PRIVATE_ENV}")
    root = c.private_dir()
    if args.cmd == "regen":
        from scripts.w10 import regen

        return regen.cmd_regen(args, root)
    return {"pilot": cmd_pilot, "recheck": cmd_recheck, "full": cmd_full, "import-manual": cmd_import_manual,
            "finalize": cmd_finalize}[args.cmd](args, root)


if __name__ == "__main__":
    sys.exit(main())
