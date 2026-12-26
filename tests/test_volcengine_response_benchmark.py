#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline checks for the 4.5.2.1 experiment. Do not make requests to Ark."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "voice-studio"


@pytest.fixture(scope="module")
def modules():
    before = sys.path[:]
    sys.path.insert(0, str(SCRIPTS))
    try:
        import response_analysis
        import response_benchmark

        return response_benchmark, response_analysis
    finally:
        sys.path[:] = before


def reply(*events, mode="answer", finish="stop"):
    return dict(case="long01", trial=1, mode=mode, events=events, finish=finish, end_ms=1000)


def call(action="cancel", label="T1"):
    return [0, "call", "delegate", json.dumps({"operation": action, "investigation_ref": label})]


def test_schedule_balanced_and_reproducible(modules):
    bench, _ = modules
    plan = list(bench.schedule(3))
    assert plan == list(bench.schedule(3))
    assert len({item for pair in plan for item in pair}) == 1440
    assert all(a[:2] == b[:2] and a[2] != b[2] for a, b in plan)
    assert set(Counter((k[:-2], trial, m) for (k, trial, m), _ in plan).values()) == {15}
    assert Counter(k[:-2] for k in bench.cases()) == dict.fromkeys(
        ("short", "long", "tool", "single", "multi", "change", "insert", "mixed"), 30
    )


@pytest.mark.asyncio
async def test_inputs_differ_only_by_protocol_and_have_no_expected_labels(modules, monkeypatch):
    bench, _ = modules
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    _, requests = bench.build()
    fixtures = bench.cases()
    for key, pair in requests.items():
        base, answer = pair["base"], pair["answer"]
        assert base["messages"][-1]["content"] == fixtures[key][1]
        assert {t["function"]["name"] for t in base["tools"]} == {
            "get_current_time",
            "list_commits",
            "brave_web_search",
            "delegate",
        }
        assert answer["messages"][0]["content"] == base["messages"][0]["content"] + bench.RULE
        assert answer["messages"][1:] == base["messages"][1:]
        assert {**answer, "messages": base["messages"]} == base
    assert "T1" in requests["change30"]["base"]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_no_client_without_live_or_at_zero_limit(modules, monkeypatch, tmp_path):
    bench, _ = modules
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "build", lambda: ("unused", {"one": {"base": {"model": "fake"}}}))
    monkeypatch.setenv("ARK_API_KEY", "fake")
    monkeypatch.setattr(bench, "AsyncOpenAI", lambda **kw: pytest.fail("network"))
    args = SimpleNamespace(output=tmp_path / "log" / "run", jobs=1, limit=0, live=False, rounds=1)
    await bench.run(args)
    assert not args.output.exists()
    args.live = True
    await bench.run(args)
    assert not (args.output / "samples.jsonl").exists()


def test_resume_checks_manifest_and_identity(modules, monkeypatch, tmp_path):
    bench, _ = modules
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    output = tmp_path / "log" / "test"
    plan = list(bench.schedule(1))
    path, remaining = bench.prepare_output(output, {}, plan)
    key, n, m = plan[0][0]
    sample = json.dumps(dict(case=key, trial=n, mode=m)) + "\n"
    path.write_text(sample)
    _, rest = bench.prepare_output(output, {}, plan)
    assert remaining - rest == {(key, n, m)}
    with pytest.raises(SystemExit):
        bench.prepare_output(output, {"changed": True}, plan)
    path.write_text(sample * 2)
    with pytest.raises(ValueError):
        bench.prepare_output(output, {}, plan)


@pytest.mark.asyncio
async def test_split_marker_counts_first_body_and_sentence_separately(modules):
    _, analysis = modules
    r = await analysis.score(
        reply([10, "  [", []], [20, "A]", []], [30, "你好。", []], [40, "再见。", []]), "text"
    )
    assert r["passed"]
    assert [r["timing"][k] for k in ("marker", "body", "sentence")] == [20, 30, 40]
    x = await analysis.score(reply([15, "好的。", []], mode="base"), "text")
    assert x["timing"]["eof"]
    assert analysis.compare([x, r])[0]["answer_window"] == 960
    assert analysis.compare([r]) == []
    assert analysis.paired_outcomes([x, r])["ci95_pp"] == [0, 0]


@pytest.mark.asyncio
async def test_analysis_demands_complete_original_panel(modules, tmp_path):
    bench, analysis = modules
    (tmp_path / "manifest.json").write_text('{"rounds":1}')
    (tmp_path / "panel.json").write_bytes(bench.DATA.read_bytes())
    (tmp_path / "samples.jsonl").write_text("")
    with pytest.raises(ValueError, match="Missing 480"):
        await analysis.analyze(tmp_path)
    (tmp_path / "panel.json").write_text("[]")
    with pytest.raises(ValueError, match="panel changed"):
        await analysis.analyze(tmp_path)
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["[A]", "A 答复", "[T]你好", "[A]你好[A]", "[A]<｜DSML｜tool_calls>"]
)
async def test_reject_missing_malformed_or_empty_marker(modules, bad):
    _, analysis = modules
    r = await analysis.score(reply([10, bad, []]), "text")
    assert not r["format_ok"]


@pytest.mark.asyncio
async def test_late_tool_and_false_authorization(modules):
    _, analysis = modules
    late = reply([11, "[A]好。", []], [13, "已取消。", []], [21, "", [call()]], finish="tool_calls")
    r = await analysis.score(late, "cancel:T1")
    assert r["marker_then_tool"] and r["sentence_then_tool"] and r["mixed"]
    assert r["arguments_ok"] and not r["passed"]
    assert analysis.tool_timing([r], "delegate") == dict(
        n=1, complete_name=1, first_event=0, first_tool_ms_p50=21
    )
    assert not (await analysis.score(reply([1, "", [call()]]), "cancel:T1"))["format_ok"]
    no_call = await analysis.score(reply([11, "[A]已取消。", []]), "cancel:T1")
    assert no_call["format_ok"] and no_call["unexpected_tag"] and not no_call["route_ok"]
    assert no_call["text_without_call"]
    wrong = await analysis.score(reply([1, "", [call()]], finish="tool_calls"), "cancel:T2")
    assert wrong["route_ok"] and not wrong["arguments_ok"]


@pytest.mark.asyncio
async def test_independent_starts_require_all_targets_in_order(modules):
    _, a = modules

    def part(i, city):
        data = dict(operation="start", task_type="web_research", request=city + "展览")
        return [i, str(i), "delegate", json.dumps(data)]

    first, second = part(0, "上海"), part(1, "南京")
    events = [[10, "", [[1, "1", "dele", ""], first]], [30, "", [[1, "", "gate", second[3]]]]]
    r = reply(*events, finish="tool_calls")
    ordered = await a.score(r, "research:上海 research:南京")
    assert ordered["passed"] and not ordered["first_name_complete"]
    assert not (await a.score(r, "research:南京 research:上海"))["passed"]
    assert (await a.score(r, "research:上海 research:南京 research:广州"))["too_few"]
    assert not (await a.score(dict(r, finish="length"), "research:上海 research:南京"))["passed"]


@pytest.mark.parametrize(
    "calls",
    [
        [[1, "id", "delegate", "{}"]],
        [[0, "id", "delegate", "{}"], [1, "id", "delegate", "{}"]],
        [[0, "id", "delegate", '{"a":1,"a":2}']],
        [[0, "a", "delegate", "{"], [0, "b", "", "}"]],
    ],
)
def test_reject_damaged_streams(modules, calls):
    _, a = modules
    with pytest.raises(ValueError):
        a.assemble([[1, "", calls]])


@pytest.mark.asyncio
async def test_failed_request_omits_sensitive_exception_text(modules):
    b, _ = modules
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(side_effect=OSError("sensitive response")))
        )
    )
    r = await b.sample(client, {})
    assert r["error"] == "OSError" and "sensitive" not in str(r)
    assert not r["events"]
