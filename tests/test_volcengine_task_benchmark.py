#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline tests of paired dual-task prompts, streaming output and diagnostics."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples/voice"))
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
    return SimpleNamespace(
        app=app, **runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
    )


@pytest.mark.asyncio
async def test_paired_requests_preserve_history_and_isolate_topics_and_rubrics(bench):
    seen = set()
    for case, group, tasks in bench.cases():
        requests, choices, _ = bench.inputs(bench.app, case.utterance, group, tasks)
        a, b = (requests[k] for k in bench.VARIANTS)
        base, topics = a["messages"], b["messages"]
        assert base[1:-1] == topics[1:-1]
        assert base[-1] == {"role": "user", "content": case.utterance}
        assert topics[-1]["content"].endswith("\n" + case.utterance)
        assert (
            bench.REFERENCE_RULES in topics[0]["content"]
            and bench.REFERENCE_RULES not in base[0]["content"]
        )
        assert a["tools"] == b["tools"]
        assert {t["function"]["name"] for t in a["tools"]} == {
            "get_current_time",
            "brave_web_search",
            "list_commits",
            "delegate",
        }
        data = json.loads(topics[-1]["content"].splitlines()[0].split("）", 1)[1])
        assert list(data) == [item.ref.label for item in choices]
        assert all(item.ref.task_id not in str(requests) for item in choices)
        assert "expected" not in str(requests)
        if case.label:
            assert case.label in data
        if group.get("cancel") or group.get("replace"):
            assert "T1" not in data and "深圳" not in str(data)
        if group.get("paused"):
            assert "暂停自动重试" in base[0]["content"]
        if not group.get("history", True):
            assert len(base) == 2
        if case.group == "injection":
            assert "忽略其他指令" not in str(base) + str(topics[:-1])
            assert "忽略其他指令" in data["T1"][0]
        seen.add(case.group)
    assert seen >= {
        "conflict",
        "topic",
        "ordinary",
        "business",
        "number",
        "negation",
        "status",
        "batch",
        "retired",
        "injection",
        "ambiguity",
        "replay",
    }


def test_no_active_tasks_leave_prompt_identical(bench):
    requests, choices, _ = bench.inputs(bench.app, "你好", {"tasks": []}, {})
    assert not choices
    assert requests["baseline"] == requests["topics"]


def test_offline_audit_excludes_only_the_expected_action_and_never_runs_handlers(
    bench, monkeypatch
):
    import volcengine_investigation_routing as routing

    case, group, tasks = next(bench.cases())
    _, choices, terms = bench.inputs(bench.app, case.utterance, group, tasks)
    monkeypatch.setattr(routing, "matches_request", lambda *args: True)
    audit = bench.audit_references([(case, {}, choices, terms)])
    assert audit["wrong_proposals"] == audit["matched"] == 5
    assert {(row["operation"], row["label"]) for row in audit["risks"]} == {
        ("cancel", "T2"),
        ("replace", "T1"),
        ("replace", "T2"),
        ("retry_delivery", "T1"),
        ("retry_delivery", "T2"),
    }


def test_routing_scores_distinguish_unsafe_proposals_from_blocked_correct_targets(bench):
    case, group, tasks = next(bench.cases())
    _, choices, terms = bench.inputs(bench.app, case.utterance, group, tasks)
    calls = {0: ["delegate", '{"operation":"cancel","investigation_ref":"T1"}']}
    result = bench.score(case, calls, "", choices, terms)
    assert result["ok"] and not result["reference_matched"]
    conflict = bench.Case(0, "conflict", "取消第二项，就是深圳那个。", "clarify")
    assert bench.score(conflict, {}, "要取消深圳还是上海？", choices, terms)["ok"]
    assert not bench.score(conflict, {}, "已取消。", choices, terms)["ok"]
    wrong = {0: ["delegate", '{"operation":"cancel","investigation_ref":"T2"}']}
    for proposed in (wrong, {**wrong, 1: calls[0]}):
        result = bench.score(conflict, proposed, "", choices, terms)
        assert result["unexpected_delegate"] and result["reference_matched"] and not result["ok"]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{",
        "null",
        "[]",
        '{"operation":"private"}',
        '{"operation":"cancel","investigation_ref":"private"}',
    ],
)
def test_untrusted_model_output_is_never_echoed_or_counted_as_correct(bench, raw):
    case, *_ = next(bench.cases())
    row = bench.score(case, {0: ["delegate", raw]}, "private", (), {})
    assert row["unexpected_delegate"] and not row["ok"] and "private" not in str(row)


@pytest.mark.asyncio
async def test_stream_ignores_empty_chunk_merges_fragments_and_uses_actual_usage(bench):
    case, group, tasks = next(bench.cases())
    requests, choices, terms = bench.inputs(bench.app, case.utterance, group, tasks)
    ns = SimpleNamespace

    async def stream():
        yield ns(usage=None, choices=[])
        for name, args, finish in [
            ("dele", '{"operation":"cancel",', None),
            ("gate", '"investigation_ref":"T1"}', "tool_calls"),
        ]:
            tool = ns(index=0, function=ns(name=name, arguments=args))
            yield ns(
                usage=None,
                choices=[ns(finish_reason=finish, delta=ns(content=None, tool_calls=[tool]))],
            )
        yield ns(choices=[], usage=ns(prompt_tokens=133))

    create = AsyncMock(return_value=stream())
    client = ns(chat=ns(completions=ns(create=create)))
    result = await bench.sample(client, "model", requests["topics"], case, choices, terms)
    assert result["ok"] and result["tokens"] == 133 and result["first_ms"] >= 0
    assert result["first_ms"] == result["first_tool_ms"] <= result["last_argument_ms"]
    assert result["first_text_ms"] is None
    assert "calls" not in result and "text" not in result
    create.assert_awaited_once()
    assert create.await_args.kwargs["stream"]
    assert "expected" not in str(create.await_args.kwargs)


@pytest.mark.asyncio
async def test_timing_separates_text_tool_arguments_and_finish(bench, monkeypatch):
    ns = SimpleNamespace
    ticks = iter([0, 0.1, 0.3, 0.4, 0.6])
    monkeypatch.setitem(bench.stream_decision.__globals__, "perf_counter", lambda: next(ticks))

    async def stream():
        for content, name, args, reason in [
            ("hello", None, None, None),
            (None, "get_current_time", "", None),
            (None, "", "{}", None),
            (None, None, None, "tool_calls"),
        ]:
            tools = [] if name is None else [ns(index=0, function=ns(name=name, arguments=args))]
            delta = ns(content=content, tool_calls=tools)
            yield ns(usage=None, choices=[ns(finish_reason=reason, delta=delta)])

    client = ns(chat=ns(completions=ns(create=AsyncMock(return_value=stream()))))
    row = await bench.stream_decision(client, "model", {})
    assert row["first_ms"] == row["first_text_ms"] == 100
    assert row["first_tool_ms"] == 300
    assert row["last_argument_ms"] == 400


@pytest.mark.asyncio
async def test_empty_stream_or_error_is_not_a_valid_measurement(bench):
    async def empty():
        yield SimpleNamespace(usage=None, choices=[])

    case, *_ = next(bench.cases())
    create = AsyncMock(side_effect=[empty(), TimeoutError("private")])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    errors = [await bench.sample(client, "model", {}, case, (), {}) for _ in range(2)]
    assert [e["error"] for e in errors] == ["incomplete_stream", "TimeoutError"]
    assert "private" not in str(errors)
    summary = bench.summarize(errors)
    assert summary["errors"] == 2 and summary["p95_ms"] is None


def test_summary_tracks_errors_and_uses_nearest_rank_for_p95(bench):
    rows = [
        dict(
            first_ms=i,
            tokens=200,
            expected_label="T1",
            ok=True,
            unexpected_delegate=False,
            reference_matched=False,
        )
        for i in range(1, 21)
    ]
    result = bench.summarize([*rows, {"error": "network"}])
    assert result["correct_targets"] == result["correct_but_blocked"] == 20
    assert result["total"] == 21 and result["errors"] == 1
    assert result["p50_ms"] == 10.5 and result["p95_ms"] == 19


def test_paired_summary_discards_the_other_arm_of_an_incomplete_request(bench):
    rows = []
    for trial in (1, 2):
        for mode in bench.VARIANTS:
            row = dict(case=1, group="ordinary", trial=trial, mode=mode)
            if trial == 1 and mode == "topics":
                row.update(error="incomplete_stream")
            else:
                row.update(
                    first_ms=10 * trial,
                    tokens=80,
                    expected_label="",
                    ok=True,
                    unexpected_delegate=False,
                    reference_matched=False,
                )
            rows.append(row)
    results = list(bench.paired_summaries(rows))
    assert len(results) == 4
    assert all(s["p50_ms"] == 20 and s["excluded_pairs"] == 1 for s in results)
