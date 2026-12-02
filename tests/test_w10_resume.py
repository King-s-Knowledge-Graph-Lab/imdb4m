"""W10 Part B: the store, the retry loop and the interruption and resume, on the mock Batches API (no network)."""
from __future__ import annotations

import json
import re

import pytest

from _w10_fake import fake_graph, write_fake
from scripts.w10 import common as c
from scripts.w10 import paraphrase as pp
from scripts.w10.client import MockBatchClient, mock_paraphrase
from scripts.w10.scope import Scope, build_scope
from scripts.w10.store import Store, custom_id


class Boom(Exception):
    """An interruption (a crash, Ctrl-C, a lost connection)."""


def boom():
    raise Boom()


@pytest.fixture
def scope():
    return Scope(build_scope(fake_graph(), "f" * 64))


def original_of(params):
    return re.search(r"<original>\n(.*)\n</original>", params["messages"][0]["content"], re.DOTALL).group(1)


def stubborn(params):
    """Round 0 of the texts with an even length comes back unchanged (it fails: identical, lexical); a retry is
    paraphrased."""
    content = params["messages"][0]["content"]
    if "<previous_paraphrase>" not in content and len(original_of(params)) % 2 == 0:
        return original_of(params)
    return mock_paraphrase(params)


def errors_once(cid):
    return cid.startswith("rb-") and cid.endswith("-r0-a0")


def runner(root, client, scope, **kw):
    kw.setdefault("budget_usd", None)
    return pp.Runner(Store(root), client, scope, pp.mock_embed, {}, max_rounds=pp.MAX_ROUNDS, accept=True,
                     poll_seconds=0, sleep=lambda s: None, log=lambda m: None, **kw)


def final_state(root, keys):
    st = Store(root)
    out = {}
    for k in keys:
        t = st.text(k)
        a = t.accepted
        out[k] = (a["round"], a["text"]) if a else None
    return out


def test_scope_of_the_fake_graph(scope):
    types = sorted(u["type"] for u in scope.units.values())
    assert types.count("abstract") == 2 and types.count("bio") == 2 and types.count("username") == 2
    assert types.count("review_body") == 4 and types.count("review_title") == 3      # "Summary" of the AI review kept
    assert types.count("video_description") == 2
    shared = [scope.units[k]["text"] for k in scope.shared]
    assert shared == ["Official Trailer"]                                             # also the video's name: kept
    keys = scope.to_paraphrase()
    assert all(scope.units[k]["type"] != "username" for k in keys) and len(keys) == 2 + 2 + 4 + 2 + 1
    assert [scope.unit(k)["text"] for k in scope.kept_short] == ["Great film"]          # at most three words: kept
    bio = next(k for k in keys if scope.unit(k)["text"].startswith("John Carter."))
    assert scope.split(bio) == ("John Carter. Director: Beta Story. ",
                                "John Carter is a director known for quiet dramas about family life.")


def test_uninterrupted_run_accepts_everything(tmp_path, scope):
    client = MockBatchClient(generate=stubborn, polls_to_end=2, fail=errors_once)
    keys = scope.to_paraphrase()
    assert runner(tmp_path, client, scope).run(keys, "full") == {"status": "done"}
    state = final_state(tmp_path, keys)
    assert all(v is not None for v in state.values())
    assert {r for r, _ in state.values()} == {0, 1}                  # the stubborn ones needed a regeneration
    assert len(client.calls) == len(set(client.calls))
    assert sum(cid.endswith("-a1") for cid in client.calls) == sum(1 for k in keys if scope.units[k]["type"] == "review_body")


def test_interruptions_and_resume_equal_the_uninterrupted_run(tmp_path, scope):
    keys = scope.to_paraphrase()
    ref_client = MockBatchClient(generate=stubborn, polls_to_end=2, fail=errors_once)
    runner(tmp_path / "ref", ref_client, scope).run(keys, "full")
    reference = final_state(tmp_path / "ref", keys)

    root = tmp_path / "run"
    client = MockBatchClient(generate=stubborn, polls_to_end=2, fail=errors_once)
    with pytest.raises(pp.StopRequested):                               # 1. stop right after the first submission
        runner(root, client, scope, stop_after="submit").run(keys, "full")
    client.hooks["mid_results"] = boom                                  # 2. crash while reading the results
    with pytest.raises(Boom):
        runner(root, client, scope).run(keys, "full")
    partial = Store(root).responses_by_status()
    assert 0 < sum(partial.values()) < len(keys)
    client.hooks["after_create"] = boom                                 # 3. crash before the batch ID is stored
    with pytest.raises(Boom):
        runner(root, client, scope).run(keys, "full")
    assert Store(root).intents                                          # an open intent, no batch record
    client.hooks["before_create"] = boom                                # 4. crash before the batch is created
    with pytest.raises(Boom):
        runner(root, client, scope).run(keys, "full")
    assert runner(root, client, scope).run(keys, "full") == {"status": "done"}

    assert final_state(root, keys) == reference
    assert len(client.calls) == len(set(client.calls)), "a request was sent twice"
    assert sorted(client.calls) == sorted(ref_client.calls)
    assert runner(root, client, scope).run(keys, "full") == {"status": "done"}   # nothing left: no new call
    assert sorted(client.calls) == sorted(ref_client.calls)


def test_no_wait_returns_and_the_next_call_collects(tmp_path, scope):
    keys = scope.to_paraphrase()
    client = MockBatchClient(polls_to_end=3)
    assert runner(tmp_path, client, scope, wait=False).run(keys, "full") == {"status": "waiting"}
    assert runner(tmp_path, client, scope, wait=False).run(keys, "full") == {"status": "waiting"}
    assert runner(tmp_path, client, scope).run(keys, "full") == {"status": "done"}
    assert len(client.calls) == len(set(client.calls)) == len(keys)


def test_failures_go_to_manual_after_the_last_round(tmp_path, scope):
    keys = scope.to_paraphrase()
    client = MockBatchClient(generate=original_of, polls_to_end=1)     # always the original: never passes
    r = runner(tmp_path, client, scope)
    r.run(keys, "full")
    res = pp.final_results(Store(tmp_path), scope, keys, r.tid, pp.MAX_ROUNDS)
    assert all(v["manual"] and not v["accepted"] for v in res.values())
    assert {cid.rsplit("-", 2)[1] for cid in client.calls} == {"r0", "r1", "r2", "r3", "r4"}
    models = {(q["round"], q["params"]["model"], q["params"]["thinking"]["type"])
              for st in Store(tmp_path).texts.values() for q in st.requests.values()}
    assert models == {(0, "claude-haiku-5-5", "disabled"), (1, "claude-haiku-5-5", "disabled"),
                      (2, "claude-haiku-5-5", "disabled"), (3, "claude-sonnet-5-5", "between_tools"),
                      (4, "claude-sonnet-5-5", "between_tools")}


def test_invalid_requests_are_not_resubmitted(tmp_path, scope):
    keys = scope.to_paraphrase()
    client = MockBatchClient(fail=lambda cid: "invalid_request_error")
    r = runner(tmp_path, client, scope)
    assert r.run(keys, "full") == {"status": "done"}
    assert len(client.calls) == len(keys)                               # one attempt each, no retry
    assert all(v["manual"] for v in pp.final_results(Store(tmp_path), scope, keys, r.tid, pp.MAX_ROUNDS).values())


def test_the_best_passing_candidate_is_kept_and_all_are_stored(tmp_path, scope):
    keys = scope.to_paraphrase()
    r = runner(tmp_path, MockBatchClient(), scope)
    assert r.run(keys, "full") == {"status": "done"}
    st = Store(tmp_path)
    for k in keys:
        t = st.text(k)
        chk = t.checks[(0, r.tid)]
        assert len(chk["candidates"]) == 3 and all("score" in x and "text" in x for x in chk["candidates"])
        best = max(chk["passing"], key=lambda i: chk["candidates"][i]["score"])
        assert t.accepted["candidate"] == best
        prefix = scope.split(k)[0]
        assert t.accepted["text"] == (prefix + chk["candidates"][best]["text"]).strip()
        assert t.accepted["text"].startswith(prefix.strip())


def test_the_budget_stops_before_sending(tmp_path, scope):
    keys = scope.to_paraphrase()
    (tmp_path / "spend_extra.jsonl").write_text(json.dumps(
        {"model": "claude-sonnet-5-5", "batch": False, "input_tokens": 1_000_000, "output_tokens": 0}) + "\n")
    client = MockBatchClient()
    with pytest.raises(pp.budget.BudgetExceeded, match="nothing sent"):
        runner(tmp_path, client, scope, budget_usd=2.0).run(keys, "full")
    assert client.calls == [] and Store(tmp_path).n_records == 0
    assert runner(tmp_path, client, scope, budget_usd=40.0).run(keys, "full") == {"status": "done"}


def test_pilot_with_no_succeeded_response_writes_no_marker(tmp_path, monkeypatch, capsys):
    kg = write_fake(tmp_path / "kg.ttl.gz")
    priv = tmp_path / "private"
    monkeypatch.setenv(c.PRIVATE_ENV, str(priv))
    monkeypatch.setattr(pp, "make_client", lambda mock: (MockBatchClient(fail=lambda cid: "invalid_request_error"),
                                                         None))
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"decided": "test", "thresholds": {}}))
    assert pp.main(["pilot", "--mock", "--kg", str(kg), "--out-dir", str(tmp_path / "out"), "--poll", "0",
                    "--thresholds", str(th)]) == 1
    assert "PILOT FAILED" in capsys.readouterr().out
    assert not (priv / "markers" / "pilot_v2.done.json").exists()
    assert not (tmp_path / "out").exists()


def test_store_repairs_a_torn_last_line(tmp_path, scope):
    st = Store(tmp_path)
    st.append({"kind": "intent", "intent": "x", "custom_ids": [], "run": "t"})
    with open(st.path, "a", encoding="utf-8") as fh:
        fh.write('{"kind": "batch", "batch_')
    st2 = Store(tmp_path)
    assert st2.n_records == 1
    assert all(json.loads(line) for line in st2.path.read_text().splitlines())


def test_custom_ids_are_valid_for_the_api():
    cid = custom_id("vd", "a" * 64, 3, 2)
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid)


def test_pilot_dry_run_sends_nothing_and_needs_no_key(tmp_path, monkeypatch, capsys):
    import scripts.w10.client as client_mod

    kg = write_fake(tmp_path / "kg.ttl.gz")
    priv = tmp_path / "private"
    monkeypatch.setenv(c.PRIVATE_ENV, str(priv))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(client_mod, "AnthropicBatchClient", lambda *a, **k: pytest.fail("a client was created"))
    assert pp.main(["pilot", "--dry-run", "--kg", str(kg), "--out-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN (pilot): nothing is sent" in out
    for t in ("abstract", "bio", "review_body", "video_description", "review_title"):
        assert re.search(rf"^{t}\s+\d+\s+[\d,]+\s+[\d,]+", out, re.MULTILINE), t
    assert Store(priv, "v2").n_records == 0 and not (priv / "store" / "v2" / "events.jsonl").exists()
    assert not (tmp_path / "out").exists()
    assert pp.main(["full", "--dry-run", "--kg", str(kg), "--out-dir", str(tmp_path / "out")]) == 0
    assert "DRY RUN (full)" in capsys.readouterr().out


def test_mock_needs_a_separate_private_folder(monkeypatch):
    monkeypatch.delenv(c.PRIVATE_ENV, raising=False)
    with pytest.raises(SystemExit, match="separate private folder"):
        pp.main(["pilot", "--mock"])


def test_real_client_requires_the_key_and_never_prints_it(monkeypatch):
    from scripts.w10.client import AnthropicBatchClient

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        AnthropicBatchClient()
    assert "ANTHROPIC_API_KEY" in str(e.value)


def test_mock_pipeline_pilot_full_finalize(tmp_path, monkeypatch):
    """pilot -> thresholds -> full -> finalize on the mock: the mapping is one to one and only numbers leave the
    private folder."""
    kg = write_fake(tmp_path / "kg.ttl.gz")
    priv, out = tmp_path / "private", tmp_path / "out"
    monkeypatch.setenv(c.PRIVATE_ENV, str(priv))
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"decided": "test", "thresholds": {}}))
    with pytest.raises(SystemExit, match="thresholds"):
        pp.main(["pilot", "--mock", "--kg", str(kg), "--out-dir", str(out)])
    assert pp.main(["pilot", "--mock", "--kg", str(kg), "--out-dir", str(out), "--poll", "0",
                    "--thresholds", str(th)]) == 0
    assert c.read_marker("pilot_v2", priv)
    with pytest.raises(SystemExit, match="thresholds"):
        pp.main(["full", "--mock", "--kg", str(kg), "--out-dir", str(out)])
    assert pp.main(["full", "--mock", "--kg", str(kg), "--out-dir", str(out), "--thresholds", str(th),
                    "--poll", "0"]) == 0
    calls_after_full = Store(priv, "v2").requests_submitted()
    assert pp.main(["full", "--mock", "--kg", str(kg), "--out-dir", str(out), "--thresholds", str(th),
                    "--poll", "0"]) == 0
    assert Store(priv, "v2").requests_submitted() == calls_after_full    # a rerun sends nothing
    assert (priv / "manual_check_50.csv").exists()
    assert pp.main(["finalize", "--kg", str(kg), "--out-dir", str(out), "--thresholds", str(th)]) == 0
    m = json.loads((priv / "mapping.json").read_text())
    news = [e["new"] for e in m["entries"]]
    assert len(news) == len(set(news)) == 11
    assert [e["original"] for e in m["kept_shared"]] == ["Official Trailer"]
    assert [e["original"] for e in m["kept_short"]] == ["Great film"]
    bio = next(e for e in m["entries"] if e["kept_prefix"])
    assert bio["new"].startswith("John Carter. Director: Beta Story. ") and bio["new"] != bio["original"]
    summary = json.loads((out / "mapping_summary.json").read_text())
    assert summary["bijection"]["new_texts_distinct"] and summary["texts"] == 11
    originals = {e["original"] for e in m["entries"]}
    for p in out.rglob("*"):
        if p.is_file():
            text = p.read_text(encoding="utf-8")
            assert not any(o in text for o in originals), p


def _cli(kg, out, th, *extra):
    return ["--mock", "--kg", str(kg), "--out-dir", str(out), "--poll", "0", "--thresholds", str(th), *extra]


def test_full_run_stops_before_the_manual_queue_above_one_percent(tmp_path, monkeypatch):
    kg = write_fake(tmp_path / "kg.ttl.gz")
    priv, out = tmp_path / "private", tmp_path / "out"
    monkeypatch.setenv(c.PRIVATE_ENV, str(priv))
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"decided": "test", "thresholds": {}}))

    def gen(params):        # the biography of Maria Lopez never passes
        o = original_of(params)
        return o if o.startswith("Maria Lopez") else mock_paraphrase(params)

    monkeypatch.setattr(pp, "make_client", lambda mock: (MockBatchClient(generate=gen), None))
    assert pp.main(["pilot", *_cli(kg, out, th)]) == 0
    assert pp.main(["full", *_cli(kg, out, th)]) == 5
    assert not (priv / "manual.csv").exists() and not (priv / "manual_check_50.csv").exists()
    assert not c.read_marker("full_v2", priv)
    text = (priv / "unresolved_v2.md").read_text()
    assert "identical" in text and "Maria Lopez" in text
    rep = json.loads((out / "full_v2_report.json").read_text())
    assert rep["unresolved_by_check"]["bio"]["identical"] == 1 and "Maria Lopez" not in json.dumps(rep)


def test_recheck_reruns_the_regeneration_rounds_of_unresolved_pilot_texts(tmp_path, monkeypatch):
    kg = write_fake(tmp_path / "kg.ttl.gz")
    priv, out = tmp_path / "private", tmp_path / "out"
    monkeypatch.setenv(c.PRIVATE_ENV, str(priv))
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"decided": "test", "thresholds": {}}))

    def stuck(params):
        o = original_of(params)
        return o if o.startswith("Maria Lopez") else mock_paraphrase(params)

    def fixed_on_retry(params):
        o = original_of(params)
        first = "<previous_paraphrase>" not in params["messages"][0]["content"]
        return o if (o.startswith("Maria Lopez") and first) else mock_paraphrase(params)

    monkeypatch.setattr(pp, "make_client", lambda mock: (MockBatchClient(generate=stuck), None))
    assert pp.main(["pilot", *_cli(kg, out, th)]) == 0
    client = MockBatchClient(generate=fixed_on_retry)
    monkeypatch.setattr(pp, "make_client", lambda mock: (client, None))
    assert pp.main(["recheck", *_cli(kg, out, th)]) == 0
    assert len(client.calls) == 1 and client.calls[0].endswith("-r1-a0")     # round 0 reused, one regeneration
    rep = json.loads((out / "recheck_v2.json").read_text())
    assert rep["texts"] == 1 and rep["accepted"] == 1 and rep["still_unresolved"] == 0
    main = Store(priv, "v2")
    acc = [st.accepted for st in main.texts.values() if st.accepted and st.accepted.get("from_run")]
    assert len(acc) == 1 and acc[0]["from_run"] == "v2_recheck"
    assert pp.main(["recheck", *_cli(kg, out, th)]) == 0 and len(client.calls) == 1     # a rerun sends nothing


def test_regen_rechecks_then_regenerates_whole_texts_and_review_paragraphs(tmp_path, monkeypatch):
    kg = write_fake(tmp_path / "kg.ttl.gz")
    priv, out = tmp_path / "private", tmp_path / "out"
    monkeypatch.setenv(c.PRIVATE_ENV, str(priv))
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"decided": "test", "thresholds": {}}))
    stuck = ("Maria Lopez", "The hotel looks wonderful")

    def full_gen(params):           # two texts come back unchanged in every round of the full run
        o = original_of(params)
        return o if o.startswith(stuck) else mock_paraphrase(params)

    def regen_gen(params):          # the biography is fixed by the feedback; the review piece at once
        o, content = original_of(params), params["messages"][0]["content"]
        if o.startswith("Maria Lopez") and "<previous_paraphrase>" not in content:
            return o
        return mock_paraphrase(params)

    monkeypatch.setattr(pp, "make_client", lambda mock: (MockBatchClient(generate=full_gen), None))
    assert pp.main(["pilot", *_cli(kg, out, th)]) == 0
    assert pp.main(["full", *_cli(kg, out, th)]) == 5
    assert pp.main(["regen", *_cli(kg, out, th, "--dry-run")]) == 0
    assert not (priv / "store" / "v2_regen").exists()                    # a dry run writes nothing
    client = MockBatchClient(generate=regen_gen)
    monkeypatch.setattr(pp, "make_client", lambda mock: (client, None))
    assert pp.main(["regen", *_cli(kg, out, th)]) == 0
    assert sorted(cid.split("-")[0] + "-" + cid.rsplit("-", 2)[1] for cid in client.calls) == ["bi-r1", "rp-r0"]
    main = Store(priv, "v2")
    stages = {st.accepted["text"][:11]: st.accepted.get("stage") for st in main.texts.values() if st.accepted}
    assert "regen_whole" in stages.values() and "regen_paragraphs" in stages.values()
    rep = json.loads((out / "regen_v2.json").read_text())
    assert rep["unresolved"] == 0 and rep["to_regen_whole"] == 1 and rep["to_regen_paragraphs"] == 1
    assert c.read_marker("full_v2", priv) and c.read_marker("regen_v2", priv)
    assert (priv / "manual_check_50.csv").exists() and (out / "final_v2" / "distributions_accepted.csv").exists()
    assert not any(s in json.dumps(rep) for s in stuck)
    n = len(client.calls)
    assert pp.main(["regen", *_cli(kg, out, th)]) == 0 and len(client.calls) == n      # a rerun sends nothing
    assert pp.main(["finalize", "--kg", str(kg), "--out-dir", str(out), "--thresholds", str(th)]) == 0


def test_pieces_split_lines_and_long_paragraphs_and_join_back():
    from scripts.w10 import regen

    body = "First line here.\n\n  Second line, a little longer.\n" + "A sentence of words. " * 80
    spans = regen.pieces(body)
    assert [body[a:b] for a, b in spans[:2]] == ["First line here.", "Second line, a little longer."]
    assert len(spans) > 3 and all(b - a <= regen.CHUNK_CHARS + 30 for a, b in spans[2:])
    assert regen.join(body, spans, [body[a:b] for a, b in spans]) == body
    assert regen.join("a\n\nb", regen.pieces("a\n\nb"), ["X", "Y"]) == "X\n\nY"
