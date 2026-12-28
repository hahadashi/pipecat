#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the empty-turn comparison without network, speech or tool execution."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pipecat.turns.empty_user_turn import DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT
from tests.test_volcengine_routing import app as app
from tests.test_volcengine_task_query import say
from tests.test_volcengine_task_query import voice as voice


@pytest.fixture(scope="module")
def modules():
    before = sys.path[:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/voice-studio"))
    try:
        import empty_turn_analysis
        import empty_turn_benchmark

        yield empty_turn_benchmark, empty_turn_analysis
    finally:
        sys.path[:] = before


@pytest.mark.asyncio
async def test_native_empty_turn_is_not_a_status_query(voice):
    voice.out.start_user_input()
    context = voice.out._context
    context.add_message({"role": "user", "content": "刚才的调查怎么样了？"})
    context.add_message({"role": "assistant", "content": "这里是完整的文字稿。"})
    prompt = DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT
    context.add_message({"role": "developer", "content": prompt})
    await voice.infer(say("再说一遍好吗？"))
    (sent,) = voice.requests
    assert sent["messages"][-1] == {"role": "developer", "content": prompt}
    assert [t["function"]["name"] for t in sent["tools"]] == ["delegate"]
    voice.llm.run_function_calls.assert_not_called()


@pytest.mark.asyncio
async def test_paired_requests_and_dry_run(modules, monkeypatch):
    pytest.importorskip("aiortc")
    b, _ = modules
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    client = Mock(side_effect=AssertionError("Unexpected model client"))
    monkeypatch.setattr("response_benchmark.AsyncOpenAI", client)
    await b.run(SimpleNamespace(rounds=1, live=False, phase="compare"))
    client.assert_not_called()
    requests = b.build_requests(*b.load_app())
    assert len(requests) == 12
    for key, group in requests.items():
        assert tuple(group) == b.PHASES["compare"]
        native, brief, facts, isolated = group.values()
        assert native["messages"][-1]["content"] == DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT
        assert {t["function"]["name"] for t in native["tools"]} == {
            "brave_web_search",
            "delegate",
            "list_commits",
            "get_current_time",
        }
        for req in (brief, facts, isolated):
            assert "tools" not in req and "tool_choice" not in req
            assert key not in str(req) and "仅供测试的私有报告正文" not in str(req)
        assert native["messages"][:-1] == brief["messages"][:-1] == facts["messages"][:-1]
        rule, event = isolated["messages"]
        assert rule["content"] == brief["messages"][-1]["content"] == b.RULE
        assert facts["messages"][-1]["content"] == b.RULE + "\n" + event["content"]
    for a, c in (("model_cut", "model_unknown"), ("story", "before_reply")):
        for mode in b.PHASES["compare"]:
            assert (requests[a][mode] == requests[c][mode]) == (mode in ("native", "brief"))
    groups = list(b.schedule(requests, b.PHASES["compare"], 4))
    assert Counter(g[0][2] for g in groups) == {mode: 12 for mode in b.PHASES["compare"]}
    assert len({item for group in groups for item in group}) == 192


@pytest.mark.parametrize("mode", ["selective", "handoff"])
def test_only_confirmed_report_can_expose_report_event(modules, mode):
    b, _ = modules
    base = {"messages": [{"role": "user", "content": "私有问题"}], "tools": ["delegate"]}
    requests = {k: b.variants("test", base, k)[mode] for k in b.FACTS}
    assert requests["before"] == requests["unknown"] == requests["reply"]
    assert "调查结果" in str(requests["report"])
    assert "调查结果" not in str(requests["reply"])
    for req in requests.values():
        assert "tools" not in req and "tool_choice" not in req
        assert "私有问题" not in str(req)
        assert len(req["messages"]) == 2


@pytest.mark.parametrize(
    "fragment,finish,expected",
    [
        ("", "stop", "invalid"),
        ("嗯" * 49, "stop", "invalid"),
        ("刚才", None, "invalid"),
        ("再说一遍？", "length", "invalid"),
        ("再说一遍？", "tool_calls", "tool"),
        ("<｜｜DSML｜｜function_calls>", "stop", "markup"),
        ("刚才<|DS", "stop", "markup"),
        ("刚才没听清，能再说一遍吗？", "stop", "review"),
        # Wrong facts still need semantic review even when the protocol is valid.
        ("报告已播完。", "stop", "review"),
    ],
)
def test_stream_review_boundary(modules, fragment, finish, expected):
    _, a = modules
    events = [[1, fragment[:4], []], [3, fragment[4:], []]]
    row = dict(events=events, finish=finish)
    assert a.protocol(row) == expected
    events.append([4, "", [[0, "id", "delegate", "{}"]]])
    assert a.protocol(row) == "tool"
    assert a.protocol(dict(row, error="TimeoutError")) == "error"


def test_blind_review_excludes_incomplete_groups_only(modules, tmp_path):
    b, a = modules
    (tmp_path / "manifest.json").write_text('{"rounds":2,"jobs":1}')
    (tmp_path / "panel.json").write_text('{"cases":[["case1","chat",[],"reply"]]}')
    rows = [
        dict(
            case="case1",
            mode=m,
            trial=t,
            finish="stop",
            end_ms=50,
            events=[[1, "能再说一遍吗？", []]],
        )
        for m in b.PHASES["compare"]
        for t in (1, 2)
    ]
    rows[0]["error"] = "TimeoutError"
    rows[1]["finish"] = "length"
    samples = tmp_path / "samples.jsonl"
    samples.write_text("\n".join(map(json.dumps, rows)))
    meta, excluded, paired, sheet = a.read_batch(tmp_path)
    assert excluded == 1 and len(paired) == 4
    (key,) = sheet
    assert set(sheet[key]) == {"case", "state", "text", "natural", "label"}
    with pytest.raises(ValueError):
        a.summarize(meta, paired, sheet, sheet)
    labels = {key: dict(sheet[key], label="repeat", natural=True)}
    report = a.summarize(meta, paired, sheet, labels)
    assert report["native"]["accepted"] == 0
    assert report["native"]["natural"] == 0
    assert report["facts"]["accepted"] == 1
    labels[key]["text"] = "篡改"
    with pytest.raises(ValueError):
        a.summarize(meta, paired, sheet, labels)
    with samples.open("a") as out:
        out.write("\n" + json.dumps(rows[0]))
    with pytest.raises(ValueError):
        a.read_batch(tmp_path)


@pytest.mark.parametrize("phase", ["selective", "handoff"])
def test_followups_have_two_balanced_arms(modules, tmp_path, phase):
    b, a = modules
    (tmp_path / "manifest.json").write_text('{"rounds":2,"jobs":1}')
    (tmp_path / "panel.json").write_text('{"cases":[["case1","model",[],"report"]]}')
    modes = b.PHASES[phase]
    plan = list(b.schedule(["case1"], modes, 2))
    assert [g[0][2] for g in plan] == list(modes)
    rows = [
        dict(case=case, trial=t, mode=m, end_ms=50, finish="stop", events=[[1, "再说一遍？", []]])
        for group in plan
        for case, t, m in group
    ]
    (tmp_path / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)))
    meta, excluded, paired, sheet = a.read_batch(tmp_path, phase)
    assert excluded == 0 and len(paired) == 4 and len(sheet) == 1
    labels = {key: dict(item, label="repeat", natural=True) for key, item in sheet.items()}
    stats = a.summarize(meta, paired, sheet, labels)
    assert set(stats) == set(modes)
    assert all(s["accepted"] == 2 and s["median_ms"] == 50 for s in stats.values())
