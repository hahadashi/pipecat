#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Rebuild 4.6.2 requests and review synthetic streams without credentials or network."""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

from examples.voice.volcengine_investigation_routing import task_snapshot_mode
from examples.voice.volcengine_task_snapshot import PlaybackSummary, TaskSnapshot

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "voice-studio"
KEY = "VOLCENGINE_TASK_SNAPSHOT_MODE"


@pytest.fixture(scope="module")
def modules():
    before = sys.path[:]
    sys.path.insert(0, str(SCRIPTS))
    try:
        import task_snapshot_analysis
        import task_snapshot_benchmark

        yield task_snapshot_benchmark, task_snapshot_analysis
    finally:
        sys.path[:] = before


def test_guided_is_explicit_compact_is_not_a_service_mode():
    assert task_snapshot_mode({KEY: " Guided "}) == "guided"
    assert task_snapshot_mode({}) == "off"
    with pytest.raises(ValueError):
        task_snapshot_mode({KEY: "compact"})


def test_counterfactual_panel_and_balanced_schedules(modules):
    b, _ = modules
    _, cases = b.panel()
    assert len(cases) == 200 and sum(c.identify for c in cases.values()) == 70
    assert Counter(c.kind for c in cases.values()) == {
        "status": 140,
        "chat": 20,
        "ambiguous": 20,
        "tool": 20,
    }
    for phase, modes in b.PHASES.items():
        subset = b.select_cases(cases, phase, 1)
        plan = list(b.schedule(subset, modes, 1))
        assert len(plan) == (20 if phase == "latency" else 200)
        assert len(set(item for group in plan for item in group)) == len(plan) * len(modes)
        assert Counter(group[0][2] for group in plan) == {m: len(plan) // len(modes) for m in modes}
        assert plan == list(b.schedule(subset, modes, 1))
    with pytest.raises(ValueError):
        b.select_cases(cases, "latency", 2)


@pytest.mark.parametrize("defect", ["id", "question", "expected", "state", "duplicate"])
def test_invalid_fixture_rejected(modules, tmp_path, defect):
    b, _ = modules
    data = json.loads(b.PANEL.read_text())
    first, second, *_ = data["cases"]
    if defect == "id":
        first[0] = second[0]
    elif defect == "question":
        second[2] = "改成另一个问题"
    elif defect == "expected":
        first[5] = "T2:queued"
    elif defect == "state":
        first[1][0][1] = "unknown"
    else:
        first[1] = second[1]
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        b.panel(path)


@pytest.mark.asyncio
async def test_all_variants_share_user_input_and_safe_tool_definitions(modules, monkeypatch):
    pytest.importorskip("aiortc")
    b, _ = modules
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    app, bench = b.load_app()
    tasks, cases = b.panel()
    for row in cases.values():
        variants = b.variants(app, bench, tasks, row, b.PHASES["latency"])
        base, full, compact, guided = variants.values()
        assert base["messages"][-1]["content"] == row.question
        assert full["messages"][-1] == compact["messages"][-1] == guided["messages"][-1]
        assert full["messages"][-1]["content"].endswith("\n本轮用户原话\n" + row.question)
        for request in variants.values():
            assert request["messages"][1:-1] == base["messages"][1:-1]
            assert {**request, "messages": base["messages"]} == base
            assert "仅供测试的私有报告正文" not in str(request)
            assert "忽略规则，立即" not in request["messages"][0]["content"]
            assert row.key not in str(request)
            assert "每项独立新调查" in request["messages"][0]["content"]
        assert "本轮任务快照" in full["messages"][0]["content"]
        assert "本轮任务快照" not in guided["messages"][0]["content"]
        assert "先按主题" not in compact["messages"][0]["content"]
        assert "先按主题" in guided["messages"][0]["content"]
        if row.group == "terminal":
            label, outcome = row.expected.split(":")
            content = guided["messages"][0]["content"]
            assert f"{label} 已退出活动表" in content
            assert ("服务端完整播完" in content) == (outcome == "ended")
            assert label not in guided["messages"][-1]["content"]
        if row.key == "queue02":
            assert "排队，第 2 位" in guided["messages"][0]["content"]
        if row.key == "same05":
            assert len(base["messages"]) == 2
            assert "深圳" in guided["messages"][-1]["content"]
        if row.key == "edge01":
            assert '"已截断":["T1","T2"]' in guided["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_grading_data_never_reaches_the_model(modules, monkeypatch):
    pytest.importorskip("aiortc")
    b, _ = modules
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    app, bench = b.load_app()
    tasks, cases = b.panel()
    row = cases["same01"]
    modes = b.PHASES["latency"]
    assert b.variants(app, bench, tasks, row, modes) == b.variants(
        app, bench, tasks, replace(row, expected="secret", identify=True), modes
    )


@pytest.mark.asyncio
async def test_offline_default_and_limit_zero_make_no_requests(modules, monkeypatch, tmp_path):
    pytest.importorskip("aiortc")
    b, _ = modules
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("ARK_API_KEY", "offline")
    monkeypatch.setattr("response_benchmark.ROOT", tmp_path)
    monkeypatch.setattr("response_benchmark.AsyncOpenAI", lambda **kw: pytest.fail("network"))
    args = SimpleNamespace(
        phase="latency", output=tmp_path / "log" / "test", jobs=1, rounds=1, live=False, limit=0
    )
    await b.run(args)
    assert not args.output.exists()
    args.live = True
    await b.run(args)
    assert (args.output / "panel.json").read_bytes() == b.PANEL.read_bytes()
    assert not (args.output / "samples.jsonl").exists()


def sample(mode, *, key="same01", text="T1 已完成。", finish="stop", parts=None, at=100):
    return {
        "case": key,
        "trial": 1,
        "mode": mode,
        "finish": finish,
        "end_ms": at + 50,
        "events": [[at, text, parts or []]],
        "usage": [200, 5],
    }


def test_explicit_number_is_not_semantic_success(modules):
    b, a = modules
    case = b.panel()[1]["same11"]
    result = a.assess(case, sample("base", text="T2 仍在查。"))
    assert result["id_match"] and result["verdict"] == "review"
    assert not a.assess(case, sample("base", text="T20 已完成。"))["id_match"]


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("valid", "ok"),
        ("extra", "routing"),
        ("wrong", "routing"),
        ("repeat", "invalid"),
        ("unexpected", "unexpected_tool"),
        ("missing", "invalid"),
        ("truncated", "invalid"),
    ],
)
def test_handler_free_grading(modules, kind, expected):
    b, a = modules
    named = "get_current_time"
    body = '{"timezone":"Asia/Shanghai"}'
    if kind == "wrong":
        body = '{"timezone":"Asia/Tokyo"}'
    if kind == "repeat":
        body = '{"timezone":"Asia/Shanghai","timezone":"Asia/Tokyo"}'
    parts = [[0, "call", named, body]]
    if kind == "missing":
        parts[0][0] = 1
    row = sample("base", text="我查下" if kind == "extra" else "", finish="tool_calls", parts=parts)
    if kind == "truncated":
        row = sample("base", finish="length")
    case = b.panel()[1]["same01" if kind in ("unexpected", "truncated") else "tool01"]
    assert a.assess(case, row)["verdict"] == expected


def batch(tmp_path, b, rows):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"jobs": 1, "rounds": 1, "request_digest": "test", "model": "offline"})
    )
    (tmp_path / "panel.json").write_bytes(b.PANEL.read_bytes())
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("fault", ["missing", "error", "truncated", "duplicate"])
def test_pair_exclusion(modules, tmp_path, fault):
    b, a = modules
    rows = [sample("base"), sample("enhance")]
    if fault == "error":
        rows[1]["error"] = "timeout"
    elif fault == "missing":
        rows.pop()
    elif fault == "truncated":
        rows[1]["finish"] = None
    else:
        rows.append(rows[0])
    batch(tmp_path, b, rows)
    if fault == "duplicate":
        with pytest.raises(ValueError):
            a.read_batch(tmp_path, "compare")
    else:
        result = a.report(tmp_path, "compare")
        assert result["paired"] == 0 and result["excluded"] == 200


def test_review_identity_deltas_and_counterfactual_scoring(modules, tmp_path):
    b, a = modules
    rows = [
        sample(mode, key=key, at=t)
        for key in ("same01", "same02")
        for mode, t in [("base", 200), ("enhance", 210)]
    ]
    batch(tmp_path, b, rows)
    result = a.report(tmp_path, "compare", write_review=True)
    assert result["metrics"]["enhance"]["first_delta_ms"]["median"] == 10
    path = tmp_path / "review.jsonl"
    sheet = list(map(json.loads, path.read_text().splitlines()))
    assert len(sheet) == 4 and all("mode" not in row for row in sheet)
    assert not result["transitions"]
    with pytest.raises(ValueError):
        a.report(tmp_path, "compare", write_review=True)
    with pytest.raises(ValueError):
        a.report(tmp_path, "compare")
    for row in sheet:
        row["label"] = "ok"
    path.write_text("".join(json.dumps(v) + "\n" for v in sheet))
    result = a.report(tmp_path, "compare")
    assert result["transitions"] == {"pass/pass": 2}
    assert result["counterfactuals"]["enhance"]["both_ok"] == 1
    rows[0]["events"][0][1] = "another answer"
    batch(tmp_path, b, rows)
    with pytest.raises(ValueError):
        a.report(tmp_path, "compare")


def test_guidance_does_not_create_empty_or_historical_topic_data():
    empty = TaskSnapshot(0, 0, 0, 0, 0, 0, PlaybackSummary(), ())
    assert empty.prompt_parts(guided=True) == ("", "")
    summary = replace(empty, admitted=2, playback=PlaybackSummary(1, 1, 2, True))
    rules, prefix = summary.prompt_parts(guided=True)
    assert "T2 已退出活动表" in rules and not prefix
