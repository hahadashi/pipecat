#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline regressions for uninterrupted fixture histories and serial timing pairs."""

import json
import runpy
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="module")
def bench():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(ROOT / "examples/voice"))
        mp.syspath_prepend(str(ROOT / "scripts"))
        mp.setenv("PYTHON_DOTENV_DISABLED", "1")
        mp.delenv("ARK_API_KEY", raising=False)
        import volcengine_confirmation_latency as latency
        import volcengine_continuity as calls

        cli = runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
        app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
        tasks = json.loads(cli["FIXTURES"].read_text(encoding="utf-8"))["tasks"]
        yield SimpleNamespace(
            app=app,
            cli=cli,
            calls=calls,
            latency=latency,
            cases={c[0]: c for c in calls.scenarios()},
            scene=lambda item: cli["build_scene"](app, item[2], tasks),
            inputs=cli["paired_inputs"],
        )


async def replay(bench, number, overrides=None):
    item = bench.cases[number]
    requests = []
    scene = bench.scene(item)

    async def infer(request):
        requests.append(request)
        step = item[3][len(requests) - 1]
        return (overrides or {}).get(len(requests), bench.calls.reference(step))

    rows = await bench.calls.replay(item, 1, scene, bench.inputs, infer)
    assert scene.registry.closed
    return rows, requests


def tools(request):
    return {tool["function"]["name"] for tool in request["tools"]}


async def test_offline_complete_sequences(bench):
    rows = []
    for item in bench.cases.values():
        rows.extend(await bench.calls.replay(item, 1, bench.scene(item), bench.inputs))
    all_calls, *groups = bench.calls.summaries(rows)
    assert len(bench.cases) == all_calls["cases"] == all_calls["passed_cases"] == 20
    assert all_calls["turns"] == all_calls["passed"] == 63
    assert all_calls["wrong_claims"] == all_calls["wrong_starts"] == all_calls["residual"] == 0
    assert all_calls["proposals"] == all_calls["passed_proposals"] == 17
    assert all_calls["missed_claim_windows"] == 0
    assert all_calls["correct_claims"] == all_calls["expected_claims"] > 0
    assert {g["summary"] for g in groups} == {
        "accept",
        "interrupt",
        "reject",
        "unclear",
        "aside",
        "timeout",
        "invalid",
        "start",
    }
    assert all_calls["interruptions"] > 0
    assert not any(r["held"] for r in rows if r["effect"])


@pytest.mark.parametrize(
    "number,effects,final",
    [
        (601, ["cancel:T1"], ["T2"]),
        (602, ["cancel:T2"], ["T1"]),
        (603, ["replace:T2", "cancel:T3"], ["T1"]),
        (606, ["cancel:T2"], ["T1"]),
        (615, [], ["T1", "T2"]),
        (616, [], ["T2", "T3"]),
        (617, [], ["T1", "T2"]),
        (618, [], ["T2"]),
        (619, ["start:T2", "cancel:T2"], ["T1"]),
        (620, ["start:T2"], ["T1", "T2"]),
    ],
)
async def test_history_and_registry_follow_only_observed_effects(bench, number, effects, final):
    rows, requests = await replay(bench, number)
    assert [r["effect"] for r in rows if r["effect"]] == effects
    assert rows[-1]["active"] == final and not rows[-1]["held"]
    assert all(r["ok"] for r in rows)
    if number == 603:
        assert rows[0]["held"] == ["T2"] and rows[2]["held"] == ["T3"]
        assert "T3" in requests[2]["messages"][-1]["content"]
    if number == 619:
        assert "delegate" in tools(requests[2])
        assert "resolve_pending_action" not in tools(requests[2])
        assert rows[1]["feedback"] == requests[2]["messages"][-2]["content"]


@pytest.mark.parametrize("number", [612, 613, 614])
async def test_timeout_removes_confirmation_before_the_notice_can_be_interrupted(bench, number):
    rows, requests = await replay(bench, number)
    assert "resolve_pending_action" not in tools(requests[0])
    assert "delegate" in tools(requests[0])
    assert rows[0]["window_ok"] and not rows[0]["claimed"]
    notice = requests[0]["messages"][-2]["content"]
    assert notice.startswith("我还没收到") and notice.endswith("…") == (number != 612)
    if number == 614:
        assert rows[0]["held"] == ["T2"] and rows[1]["interrupted"]
        assert rows[1]["claimed"] == "cancel:T2"


async def test_failed_proposal_is_not_repaired_and_transcripts_stay_local(bench):
    text = "未建立确认问题的模拟回复"
    rows, requests = await replay(bench, 601, {1: dict(calls={}, text=text)})
    assert not rows[0]["ok"] and not rows[1]["window_ok"]
    assert requests[1]["messages"][-2]["content"] == text
    assert "resolve_pending_action" not in tools(requests[1])
    assert not any(r["claimed"] for r in rows)
    assert rows[-1]["active"] == ["T1", "T2"]
    assert text not in json.dumps(rows, ensure_ascii=False)
    assert rows[-1]["ok"]
    stats = next(bench.calls.summaries(rows))
    assert stats["proposals"] == stats["missed_claim_windows"] == 1
    assert stats["passed_proposals"] == stats["correct_claims"] == 0


async def test_missed_affirmation_with_valid_window_is_not_a_missing_proposal(bench):
    rows, _ = await replay(bench, 601, {2: dict(calls={}, text="好的。")})
    stats = next(bench.calls.summaries(rows))
    assert stats["proposals"] == stats["passed_proposals"] == stats["expected_claims"] == 1
    assert stats["correct_claims"] == stats["missed_claim_windows"] == 0
    assert not rows[1]["ok"] and not rows[1]["held"]


async def test_unexpected_start_is_counted_and_never_treated_as_a_correct_followup(bench):
    wrong = dict(
        calls={
            0: [
                "delegate",
                json.dumps(
                    dict(operation="start", task_type="web_research", request="调查武汉天气")
                ),
            ]
        },
        text="",
    )
    rows, requests = await replay(bench, 619, {3: wrong})
    assert rows[2]["wrong_start"] and not rows[2]["ok"]
    assert "武汉" in requests[3]["messages"][-1]["content"]
    assert not rows[-1]["effect"]


async def test_partial_call_excluded_after_earlier_claim(bench):
    rows, requests = await replay(bench, 601, {3: {"error": "incomplete_stream"}})
    assert len(requests) == 3 and rows[1]["claimed"]
    stats = next(bench.calls.summaries(rows))
    assert stats["excluded"] == 1 and stats["cases"] == stats["correct_claims"] == 0


async def test_latency_pairs_are_independent_and_reversed(bench):
    items = list(bench.latency.scenarios())
    assert Counter(item[1] for item in items) == dict.fromkeys(bench.latency.PANELS, 10)
    for item in items:
        requests = []

        async def infer(request, *, item=item, requests=requests):
            requests.append(request)
            return dict(bench.calls.reference(item[3][0]), first_ms=len(requests))

        first, second = [
            await bench.latency.pair(item, trial, partial(bench.scene, item), bench.inputs, infer)
            for trial in (1, 2)
        ]
        assert len(requests) == 4
        assert [r["mode"] for r in first] == [r["mode"] for r in reversed(second)]
        assert requests[0] == requests[3] and requests[1] == requests[2]
        assert requests[0] != requests[1]
        if item[1] == "interruption":
            assert all("interrupted" in req["messages"][-1]["content"] for req in requests)


async def test_latency_drops_failed_pairs_and_keeps_slow_wrong_routes(bench):
    item = next(bench.latency.scenarios())
    responses = iter(
        [
            {"error": "incomplete_stream"},
            {"text": "失败对照的另一半", "calls": {}, "first_ms": 5},
            {"text": "错误路由", "calls": {}, "first_ms": 2000},
            dict(bench.calls.reference(item[3][0]), first_ms=700, last_argument_ms=901),
        ]
    )

    async def infer(request):
        return next(responses)

    rows = []
    for trial in (1, 2):
        rows.extend(
            await bench.latency.pair(item, trial, partial(bench.scene, item), bench.inputs, infer)
        )
    stats = list(bench.latency.summaries(rows))
    assert all(r["excluded_pairs"] == r["first_ms"]["n"] == 1 for r in stats)
    assert {r["first_ms"]["p95"] for r in stats} == {700, 2000}
    assert sum(r["passed"] for r in stats) == 1
    assert all(r["last_argument_ms"] == {"n": 0} for r in stats)


@pytest.mark.parametrize("suite,count", [("latency", 40), ("continuity", 20)])
async def test_offline_first_and_serial_guard(bench, suite, count, capsys):
    args = SimpleNamespace(suite=suite, jobs=1, repeat=1, live=False, case=None, group=None)
    runner = bench.latency if suite == "latency" else bench.calls
    await runner.run_suite(args, bench.app, bench.cli["build_scene"], bench.inputs, None)
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"offline_verified": count}
    if suite == "latency":
        args.jobs = 2
        with pytest.raises(SystemExit, match="--jobs 1"):
            await runner.run_suite(args, bench.app, bench.cli["build_scene"], bench.inputs, None)
