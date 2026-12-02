"""W10 Part B after the full run: the revised checks and a second regeneration stage (decision of 2026-11-26).

    python -m scripts.w10.paraphrase regen --thresholds results/w10/thresholds.json [--dry-run]

For the texts the full run left without an accepted paraphrase:

1. ``recheck`` (no API call): every stored candidate of every round is checked again under the revised checks (the
   stored BGE cosine is reused: original and candidate are unchanged); the best passing candidate is accepted.
2. ``regen_whole``: a text that still fails (except a review body with copied runs) starts a second ladder in the
   store ``v2_regen``: round 0 is the stored response holding its closest candidate (seeded, no new call), rounds
   1-2 go to Haiku and 3-4 to Sonnet, each with the specific feedback of ``prompts.failure_lines``.
3. ``regen_paragraphs``: a review body whose closest candidate still has copied runs (after the recheck, or at the
   end of the second ladder) is regenerated paragraph by
   paragraph (store ``v2_para``; a paragraph over ``SPLIT_CHARS`` characters in chunks of whole sentences of about
   ``CHUNK_CHARS``; pieces of at most three words are kept): best of three per piece with the same checks and
   feedback, rounds 0-1 on Haiku and 2 on Sonnet. After each round the pieces are joined (each: its passing
   paraphrase, else its closest candidate) and the whole text is checked; it is accepted when it passes.

Then, if at most ``MANUAL_SHARE_MAX`` of every type is unresolved, the manual queue (``<private>/manual.csv``) and the
50-pair check sheet are written and the full run's marker ``full_v2``; otherwise the command lists the cases in
``<private>/unresolved_v2_regen.md`` and stops (exit 5). Accepted texts are recorded in the main store ``v2`` with
their ``stage``. The final distributions are those of every accepted paraphrase under the revised checks.
Resumable like every step: the same command continues where it stopped; its marker is ``regen_v2``.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scripts.w10 import budget
from scripts.w10 import common as c
from scripts.w10 import prompts
from scripts.w10.checks import DEFAULT_THRESHOLDS, check_pair, cosine, score, words
from scripts.w10 import paraphrase as pp
from scripts.w10.paraphrase import (MANUAL_SHARE_MAX, MEASURES, RUN, Runner, check_record, load_thresholds, manifest,
                                    marker, quantiles, run_or_stop, selected, spend_by_round, thresholds_id,
                                    unresolved_counts, write_manual, write_unresolved)
from scripts.w10.scope import Scope, load_scope
from scripts.w10.store import Store

WHOLE_RUN = f"{RUN}_regen"
PARA_RUN = f"{RUN}_para"
WHOLE_MAX_ROUND = prompts.MAX_ROUNDS           # rounds 1-2 Haiku, 3-4 Sonnet after the seeded round 0
PARA_HAIKU_ROUNDS = 2
PARA_ROUNDS = 3                                # rounds 0-1 Haiku, 2 Sonnet
SPLIT_CHARS = 1200
CHUNK_CHARS = 800
SENTENCE_END_RE = re.compile(r"[.!?][\"')\]\u201d\u2019]*(?=\s)")
STAGE_OFFSET = {"regen_whole": prompts.MAX_ROUNDS, "regen_paragraphs": prompts.MAX_ROUNDS + 1}


def para_model(round_: int) -> str:
    return prompts.MODEL if round_ < PARA_HAIKU_ROUNDS else prompts.FALLBACK_MODEL


# ---------------------------------------------------------------------------
# Paragraphs
# ---------------------------------------------------------------------------

def pieces(body: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of the pieces of a text: its non-blank lines, stripped; a line over ``SPLIT_CHARS``
    characters split after sentence ends into chunks of about ``CHUNK_CHARS``. The text between pieces (white
    space) is kept as it is."""
    out = []
    for m in re.finditer(r"[^\n]*\S[^\n]*", body):
        line = m.group(0)
        a = m.start() + len(line) - len(line.lstrip())
        b = m.start() + len(line.rstrip())
        if b - a <= SPLIT_CHARS:
            out.append((a, b))
            continue
        ends = [a + e.end() for e in SENTENCE_END_RE.finditer(body[a:b])] + [b]
        start = a
        for i, e in enumerate(ends):
            nxt = ends[i + 1] if i + 1 < len(ends) else None
            if e == b or (e - start >= CHUNK_CHARS * 0.5 and (nxt is None or nxt - start > CHUNK_CHARS)):
                out.append((start, e))
                start = e + len(body[e:b]) - len(body[e:b].lstrip())
                if start >= b:
                    break
    return out


def join(body: str, spans: List[Tuple[int, int]], texts: List[str]) -> str:
    out, pos = [], 0
    for (a, b), t in zip(spans, texts):
        out += [body[pos:a], t]
        pos = b
    return "".join(out + [body[pos:]])


def piece_key(key: str, i: int) -> str:
    return f"{key[:32]}p{i:03d}"


class ParaScope:
    """The pieces of the review bodies, in the interface the runner reads from a ``Scope``."""

    def __init__(self, base: Scope, units: Dict[str, Dict]):
        self.units, self.name_index = units, base.name_index
        self.outside_strings: set = set()

    def unit(self, k: str) -> Dict:
        return self.units[k]

    def body(self, k: str) -> str:
        return self.units[k]["text"]

    def split(self, k: str) -> Tuple[str, str]:
        return "", self.body(k)

    def originals(self) -> set:
        return set()


def plan_pieces(scope: Scope, keys: List[str]) -> Tuple[Dict[str, List], Dict[str, Dict]]:
    """Per text: its spans and, per piece, the piece key (None: kept, at most three words); and the piece units."""
    plan, units = {}, {}
    for k in keys:
        body = scope.body(k)
        spans = pieces(body)
        pks = []
        for i, (a, b) in enumerate(spans):
            t = body[a:b]
            if len(words(t)) <= 3:
                pks.append(None)
                continue
            pk = piece_key(k, i)
            units[pk] = {"key": pk, "type": "review_paragraph", "code": "rp", "text": t, "parent": k}
            pks.append(pk)
        plan[k] = [spans, pks]
    return plan, units


def latest_candidate(st, tid: str) -> Optional[str]:
    """The accepted text of a piece, else the selected candidate of its latest round that has one."""
    if st.accepted:
        return st.accepted["text"]
    for r in sorted(st.rounds, reverse=True):
        x = selected(st.checks.get((r, tid)))
        if x:
            return x["text"]
    return None


# ---------------------------------------------------------------------------
# Stage 1: the stored candidates under the revised checks
# ---------------------------------------------------------------------------

def recheck_candidates(scope: Scope, main: Store, k: str, th: Dict, tid: str, write: bool) -> List[Tuple]:
    """``[(round, check record)]`` of every round of ``k`` with candidates, under ``tid`` (``write``: the records
    are appended to the store, once)."""
    st = main.text(k)
    body, ttype = scope.body(k), scope.unit(k)["type"]
    out = []
    for r in sorted(st.rounds):
        if (r, tid) in st.checks:
            out.append((r, st.checks[(r, tid)]))
            continue
        old = [chk for (rd, t), chk in st.checks.items() if rd == r and t != tid]
        if not old:
            continue
        chk, resp = old[-1], st.succeeded(r)
        cands = []
        for cd in chk["candidates"]:
            res = check_pair(body, cd["text"], cd["cosine"], th, scope.name_index, ttype)
            if resp is not None and resp.get("stop_reason") == "max_tokens" and "length" not in res.failing:
                res.failing.append("length")
            cands.append({"text": cd["text"], **res.to_dict(), "score": round(score(res, th), 6),
                          "details": res.details(body, th)})
        rec = {**check_record(k, r, tid, th, {"custom_id": chk["custom_id"], "model": chk.get("model")}, cands),
               "recheck_of": chk["thresholds_id"]}
        if write:
            rec = main.append(rec)
        out.append((r, rec))
    return out


def best_passing(recs: List[Tuple]) -> List[Tuple[float, int, int, Dict]]:
    return sorted(((-cd["score"], r, i, rec) for r, rec in recs for i, cd in enumerate(rec["candidates"])
                   if cd["passed"]), key=lambda x: (x[0], x[1], x[2]))


def closest(recs: List[Tuple]) -> Optional[Tuple[int, int, Dict]]:
    allc = [(len(cd["failing"]), -cd["score"], r, i, rec) for r, rec in recs for i, cd in enumerate(rec["candidates"])]
    if not allc:
        return None
    _, _, r, i, rec = min(allc, key=lambda x: x[:4])
    return r, i, rec


def accepted_texts(store: Store) -> Dict[str, str]:
    return {st.accepted["text"].strip(): k for k, st in store.texts.items() if st.accepted}


def full_text(scope: Scope, k: str, body_text: str) -> str:
    return (scope.split(k)[0] + body_text).strip()


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

def cmd_regen(args, root: Path) -> int:
    from scripts.w10 import mapping

    if not args.thresholds:
        raise SystemExit("--thresholds <file> is required (results/w10/thresholds.json)")
    c.require_marker(marker("pilot"), root)
    th = {**DEFAULT_THRESHOLDS, **load_thresholds(args.thresholds)}
    tid = thresholds_id(th)
    scope = load_scope(args.kg, root)
    main = Store(root, RUN)
    keys = scope.to_paraphrase()
    open_keys = [k for k in keys if not main.text(k).accepted or main.text(k).accepted.get("stage")]
    forbidden = scope.outside_strings | scope.originals()
    write = not args.dry_run

    # 1. recheck
    taken = accepted_texts(main)
    rechecked, closest_of = {}, {}
    for k in open_keys:
        recs = recheck_candidates(scope, main, k, th, tid, write)
        rechecked[k] = recs
        a = main.text(k).accepted
        if a and a["stage"] == "recheck":
            continue
        for _, r, i, rec in ([] if a else best_passing(recs)):
            full = full_text(scope, k, rec["candidates"][i]["text"])
            if full in forbidden or (full in taken and taken[full] != k):
                continue
            cand = {kk: v for kk, v in rec["candidates"][i].items() if kk not in ("text", "details")}
            if write:
                main.append({"kind": "accepted", "key": k, "round": r, "source": "api", "candidate": i,
                             "custom_id": rec["custom_id"], "model": rec.get("model"), "text": full, "check": cand,
                             "stage": "recheck", "thresholds_id": tid})
            taken[full] = k
            break
        else:
            closest_of[k] = closest(recs)
    after_recheck = sorted(closest_of)
    para_keys = [k for k in after_recheck if scope.unit(k)["type"] == "review_body" and closest_of[k]
                 and "lexical" in closest_of[k][2]["candidates"][closest_of[k][1]]["failing"]]
    whole_keys = [k for k in after_recheck if k not in set(para_keys)]
    plan, units = plan_pieces(scope, para_keys)
    if args.dry_run:
        return print_dry_run(scope, th, rechecked, open_keys, whole_keys, para_keys, units, root)

    client, sdk = pp.make_client(args.mock)
    embed = pp.make_embed(args.mock)

    # 2. whole texts: a second ladder
    rs = Store(root, WHOLE_RUN)
    if rs.n_records == 0:
        for k in whole_keys:
            cl = closest_of[k]
            if not cl:
                continue
            r, _, rec = cl
            st = main.text(k)
            resp = next(x for (rd, _a), x in sorted(st.responses.items()) if x["custom_id"] == rec["custom_id"])
            req = st.requests[(resp["round"], resp["attempt"])]
            cid = req["custom_id"] + "s"
            rs.append({**{kk: v for kk, v in req.items() if kk != "ts"}, "custom_id": cid, "round": 0, "attempt": 0,
                       "seeded_from": RUN})
            rs.append({**{kk: v for kk, v in resp.items() if kk != "ts"}, "custom_id": cid, "round": 0, "attempt": 0,
                       "usage": None, "seeded_from": RUN})
    runner = Runner(rs, client, scope, embed, th, max_rounds=WHOLE_MAX_ROUND, accept=True, poll_seconds=args.poll,
                    wait=not args.no_wait, stop_after=args.stop_after)
    runner.forbidden |= {t for t, kk in accepted_texts(main).items() if kk not in set(whole_keys)}
    code = run_or_stop(runner, whole_keys, "regen_whole")
    if code is not None:
        return code
    for k in whole_keys:
        a = rs.text(k).accepted
        if a and not main.text(k).accepted:
            main.append({**{kk: v for kk, v in a.items() if kk != "ts"}, "round": STAGE_OFFSET["regen_whole"] + a["round"],
                         "stage": "regen_whole", "stage_round": a["round"], "from_run": WHOLE_RUN,
                         "thresholds_id": tid})

    # 3. review bodies with copied runs (after the recheck, or at the end of the second ladder): paragraph by paragraph
    late = []
    for k in whole_keys:
        st = rs.text(k)
        chk = st.checks.get((st.current_round, runner.tid)) if st.current_round >= 0 else None
        if scope.unit(k)["type"] == "review_body" and not main.text(k).accepted and chk and \
                "lexical" in chk["failing"]:
            late.append(k)
    para_keys = para_keys + late
    plan, units = plan_pieces(scope, para_keys)
    ps = Store(root, PARA_RUN)
    pscope = ParaScope(scope, units)
    prunner = Runner(ps, client, pscope, embed, th, max_rounds=0, accept=True, poll_seconds=args.poll,
                     wait=not args.no_wait, stop_after=args.stop_after, schedule=para_model)
    prunner.forbidden = set()
    whole_checks: Dict[str, Dict] = {}
    active = [k for k in para_keys if not main.text(k).accepted]
    for r in range(PARA_ROUNDS):
        prunner.max_rounds = r
        pks = [pk for k in active for pk in plan[k][1] if pk]
        code = run_or_stop(prunner, pks, "regen_paragraphs")
        if code is not None:
            return code
        taken = accepted_texts(main)
        for k in list(active):
            spans, pks_k = plan[k]
            body = scope.body(k)
            texts = [body[a:b] if pk is None else latest_candidate(ps.text(pk), prunner.tid)
                     for (a, b), pk in zip(spans, pks_k)]
            if any(t is None for t in texts):
                continue
            new = join(body, spans, texts)
            e = embed([body, new])
            res = check_pair(body, new, cosine(e[0], e[1]), th, scope.name_index, "review_body")
            full = full_text(scope, k, new)
            if res.passed and (full in forbidden or (full in taken and taken[full] != k)):
                res.failing.append("collision")
            cand = {"text": new, **res.to_dict(), "score": round(score(res, th), 6), "details": res.details(body, th)}
            whole_checks[k] = {"failing": res.failing, "candidates": [cand], "passing": [], "closest": 0,
                               "pieces": len(spans), "pieces_sent": sum(1 for p in pks_k if p)}
            if res.passed:
                models = Counter((ps.text(pk).accepted or {}).get("model") or para_model(r) for pk in pks_k if pk)
                main.append({"kind": "accepted", "key": k, "round": STAGE_OFFSET["regen_paragraphs"] + r,
                             "source": "api", "model": "+".join(sorted(m for m in models if m)), "text": full,
                             "check": {kk: v for kk, v in cand.items() if kk not in ("text", "details")},
                             "stage": "regen_paragraphs", "stage_round": r, "from_run": PARA_RUN,
                             "pieces": len(spans), "thresholds_id": tid})
                taken[full] = k
                active.remove(k)

    # 4. the 1 % rule
    left = [k for k in keys if not main.text(k).accepted]
    manual = {}
    for k in left:
        if k in whole_checks:
            chk, rnd = whole_checks[k], STAGE_OFFSET["regen_paragraphs"] + PARA_ROUNDS - 1
        else:
            st = rs.text(k)
            chk = st.checks.get((st.current_round, runner.tid)) if st.current_round >= 0 else None
            rnd = STAGE_OFFSET["regen_whole"] + max(st.current_round, 0)
            if chk is None and closest_of.get(k):
                chk = closest_of[k][2]
        manual[k] = {"type": scope.unit(k)["type"], "round": rnd, "check": chk}
    n_type = Counter(scope.unit(k)["type"] for k in keys)
    share = {t: sum(1 for v in manual.values() if v["type"] == t) / n for t, n in n_type.items()}
    over = {t: x for t, x in share.items() if x > MANUAL_SHARE_MAX}
    rep = final_report(scope, main, keys, th)
    stage_counts = Counter((scope.unit(k)["type"], (main.text(k).accepted or {}).get("stage", "full_run"))
                           for k in keys if main.text(k).accepted)
    report = {"run": RUN, "thresholds_id": tid, "texts": len(keys), "open_after_full_run": len(open_keys),
              "open_by_type": dict(Counter(scope.unit(k)["type"] for k in open_keys)),
              "accepted_by_stage": {t: {s: n for (tt, s), n in stage_counts.items() if tt == t}
                                    for t in c.PARAPHRASE_TYPES},
              "to_regen_whole": len(whole_keys), "to_regen_paragraphs": len(para_keys),
              "to_regen_paragraphs_after_the_second_ladder": len(late),
              "pieces_sent": len(units), "unresolved": len(manual), "unresolved_share": share,
              "unresolved_by_check": unresolved_counts(manual),
              "spend": {"recheck_usd": 0.0, "regen_whole_by_round": spend_by_round(rs),
                        "regen_paragraphs_by_round": spend_by_round(ps),
                        "requests": {"regen_whole": rs.requests_submitted(),
                                     "regen_paragraphs": ps.requests_submitted()},
                        "all_w10_usd": budget.spent(root)["usd"], "budget_usd": budget.BUDGET_USD},
              "per_type": rep}
    c.atomic_write_json(args.out_dir / f"regen_{RUN}.json", report)
    write_final_tables(args.out_dir / f"final_{RUN}", rep)
    c.atomic_write_json(args.out_dir / "run_manifest_paraphrase.json",
                        manifest(" ".join(sys.argv), main, scope, th, {"stage": "regen", "regen_stores": [
                            f"<private>/store/{WHOLE_RUN}/events.jsonl", f"<private>/store/{PARA_RUN}/events.jsonl"]},
                            sdk))
    info = {"texts": len(keys), "accepted": len(keys) - len(manual), "manual": len(manual),
            "unresolved_share": share, "spend_all_w10_usd": report["spend"]["all_w10_usd"], "thresholds_id": tid}
    if over:
        write_unresolved(root / f"unresolved_{RUN}_regen.md", scope, manual)
        print(json.dumps(info, indent=1))
        print(f"STOPPED before the manual queue: more than {MANUAL_SHARE_MAX:.0%} unresolved in "
              + ", ".join(f"{t} ({x:.1%})" for t, x in over.items())
              + f"; cases in <private>/unresolved_{RUN}_regen.md")
        return 5
    write_unresolved(root / f"unresolved_{RUN}_regen.md", scope, manual)
    write_manual(root / "manual.csv", scope, manual)
    pairs, _ = mapping.accepted_pairs(main, scope, keys)
    c.atomic_write_csv(root / mapping.CHECK_SHEET, mapping.CHECK_SHEET_HEADER, mapping.check_sheet(pairs))
    c.write_marker(marker("regen"), info, root)
    c.write_marker(marker("full"), {**info, "after": "regen"}, root)
    print(json.dumps(info, indent=1))
    print(f"REGEN DONE: {len(manual)} pairs in <private>/manual.csv" if manual else "REGEN DONE: no manual case")
    return 0


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def accepted_under(scope: Scope, k: str, a: Dict, th: Dict) -> Dict:
    """The check of an accepted paraphrase under ``th`` (its stored cosine reused)."""
    if a.get("thresholds_id") == thresholds_id(th):
        return a["check"]
    prefix, body = scope.split(k)
    new = a["text"].strip()
    if prefix.strip() and new.startswith(prefix.strip()):
        new = new[len(prefix.strip()):].strip()
    res = check_pair(body, new, a["check"]["cosine"], th, scope.name_index, scope.unit(k)["type"])
    return {**res.to_dict(), "score": round(score(res, th), 6)}


def final_report(scope: Scope, main: Store, keys: List[str], th: Dict) -> Dict:
    """Per type: the distributions (median, 5th and 95th percentiles) of cosine, longest copied run and ROUGE-L over
    every accepted paraphrase under the revised checks, how many of them fail a revised check, and the unresolved
    share."""
    by_type = defaultdict(list)
    for k in keys:
        by_type[scope.unit(k)["type"]].append(k)
    out = {}
    for t in c.PARAPHRASE_TYPES:
        ks = by_type.get(t)
        if not ks:
            continue
        acc = [accepted_under(scope, k, main.text(k).accepted, th) for k in ks if main.text(k).accepted]
        out[t] = {"n": len(ks), "accepted": len(acc), "unresolved": len(ks) - len(acc),
                  "accepted_share": len(acc) / len(ks),
                  "accepted_distributions": {m: quantiles([x[m] for x in acc]) for m in MEASURES[:3]},
                  "accepted_failing_a_revised_check": dict(Counter(f for x in acc for f in x["failing"]))}
    return out


def write_final_tables(out_dir: Path, rep: Dict) -> None:
    rows = []
    for t, d in rep.items():
        for m in MEASURES[:3]:
            q = d["accepted_distributions"][m]
            rows.append([t, m, q["n"], *(None if q[x] is None else round(q[x], 6) for x in ("p5", "median", "p95"))])
    c.atomic_write_csv(out_dir / "distributions_accepted.csv", ["type", "measure", "n", "p5", "median", "p95"], rows)
    c.atomic_write_csv(out_dir / "accepted.csv", ["type", "n", "accepted", "unresolved", "accepted_share"],
                       [[t, d["n"], d["accepted"], d["unresolved"], round(d["accepted_share"], 4)]
                        for t, d in rep.items()])


def print_dry_run(scope, th, rechecked, open_keys, whole_keys, para_keys, units, root) -> int:
    """What the command would do now: the texts the recheck accepts, the texts and pieces it would send, and the
    cost of every API round if every text failed every round. Nothing is written or sent."""
    n_type = Counter(scope.unit(k)["type"] for k in open_keys)
    acc = Counter(scope.unit(k)["type"] for k in open_keys if k not in set(whole_keys) | set(para_keys))
    est = 0.0
    for model, rounds in ((prompts.MODEL, 2), (prompts.FALLBACK_MODEL, 2)):
        todo = [{"key": k, "params": prompts.request_params(scope.body(k), scope.unit(k)["type"], th, model=model)}
                for k in whole_keys]
        est += rounds * budget.estimate(todo, {t["key"]: scope.body(t["key"]) for t in todo})["usd"] if todo else 0
    for model, rounds in ((prompts.MODEL, PARA_HAIKU_ROUNDS), (prompts.FALLBACK_MODEL, PARA_ROUNDS - PARA_HAIKU_ROUNDS)):
        todo = [{"key": pk, "params": prompts.request_params(u["text"], "review_paragraph", th, model=model)}
                for pk, u in units.items()]
        est += rounds * budget.estimate(todo, {pk: u["text"] for pk, u in units.items()})["usd"] if todo else 0
    s = budget.spent(root)
    print("DRY RUN (regen): nothing is written or sent.")
    print(f"texts without an accepted paraphrase: {dict(n_type)}")
    print(f"accepted by the recheck under the revised checks (no API call): {dict(acc)}")
    print(f"to the second ladder (whole texts): {dict(Counter(scope.unit(k)['type'] for k in whole_keys))}")
    print(f"review bodies paragraph by paragraph: {len(para_keys)} ({len(units)} pieces sent)")
    print(f"upper bound of the cost (every text failing every round): ${est:.3f}; spent so far ${s['usd']:.4f}; "
          f"budget ${budget.BUDGET_USD:.0f}")
    return 0
