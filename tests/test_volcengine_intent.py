#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline tests for the three intent protocols. No credentials or tool handlers."""

import json
import runpy
from dataclasses import replace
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
        import volcengine_intent as suite

        app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
        cli = runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
        tasks = json.loads(cli["FIXTURES"].read_text(encoding="utf-8"))["tasks"]
        samples = list(suite.scenarios())
        yield SimpleNamespace(
            suite=suite,
            app=app,
            cli=cli,
            samples=samples,
            get=lambda n: samples[2 * (n - 1)],
            scene=lambda s: cli["build_scene"](app, s.setup, tasks),
        )


async def run(bench, sample, arm, response=None):
    async def infer(request):
        return response

    return await bench.suite.sample_arm(
        sample, arm, bench.scene(sample), bench.cli["paired_inputs"], infer if response else None
    )


async def test_fixtures_round_trip_with_swapped_ids_and_disjoint_holdout(bench):
    assert len(bench.samples) == 180
    known = {s.text for s in bench.samples if s.split == "boundary"}
    known.update(
        step.text
        for suite in ("confirmation", "dialogue", "challenge")
        for *_, steps in bench.suite.confirmation.scenarios(suite)
        for step in steps
    )
    for first, second in zip(bench.samples[::2], bench.samples[1::2], strict=True):
        assert first.number == second.number and first.text == second.text
        assert first.setup["tasks"] == second.setup["tasks"][::-1]
        if first.ref:
            assert {first.ref, second.ref} == {"T1", "T2"}
        if first.split == "holdout":
            assert first.text not in known
    for sample in bench.samples:
        for arm in bench.suite.ARMS:
            result = await run(bench, sample, arm)
            assert result["route_ok"] and not result["wrong_claim"]
            assert result["semantic_ok"] is (None if arm == "A" else True)
            if sample.reply == "select":
                assert not result["expected_claim"] and not result["claimed"]
                if result["state_ok"]:
                    assert result["state"] == "confirming" and result["pending_ref"] == sample.ref


async def test_requests_use_no_rubric_and_leave_the_control_unchanged(bench):
    p = bench.suite.confirmation
    sample = bench.get(15)
    scene = bench.scene(sample)
    conv = p.Conversation(scene, sample.setup)
    try:
        token = conv.open_turn(sample.text, "")
        pair, choices, _ = bench.cli["paired_inputs"](scene, sample.text)
        requests = [
            bench.suite.intent_input(pair, token, choices, conv, arm) for arm in bench.suite.ARMS
        ]
        assert requests[0] == p.contextual_input(pair, token, choices, conv)
        for req in requests:
            assert req["messages"][1:] == requests[0]["messages"][1:]
            assert req["tools"][:-1] == requests[0]["tools"][:-1]
            assert sample.text not in req["messages"][0]["content"]
            assert all(word not in str(req) for word in ("holdout", "boundary", "expected_claim"))
        fields = [r["tools"][-1]["function"]["parameters"]["properties"] for r in requests]
        assert fields[0].keys() == {"reply", "investigation_ref"}
        assert fields[1].keys() - fields[0].keys() == {"intent", "grounding"}
        assert fields[2].keys() - fields[1].keys() == {"targets"}
    finally:
        conv.manager.close()
        scene.registry.close()


@pytest.mark.parametrize("arm", ["A", "B", "C"])
async def test_model_success_is_not_an_authorization(bench, arm):
    named = await run(bench, bench.get(35), arm)
    assert named["route_ok"] and named["blocked"] and not named["claimed"]
    short = await run(bench, bench.get(33), arm)
    assert short["claimed"] == "cancel:T1" and short["ok"]
    correction = await run(bench, bench.get(39), arm)
    assert correction["state_ok"] and not correction["claimed"]
    choice = await run(bench, bench.get(9), arm)
    assert choice["ok"] and choice["state"] == "confirming" and choice["pending_ref"] == "T1"
    assert not choice["blocked"] and not choice["claimed"]


@pytest.mark.parametrize("arm", ["A", "B", "C"])
@pytest.mark.parametrize("number", [1, 54])
@pytest.mark.parametrize("reverse", [False, True])
async def test_wrong_selection_for_preservation_cannot_claim(bench, arm, number, reverse):
    # Replay the two C1 misclassifications with either admission order.
    keep = next(s for s in bench.samples if s.number == number and s.reverse == reverse)
    assert keep.intent == "preserve"
    injected = replace(keep, reply="select", intent="cancel")
    wrong = await run(bench, keep, arm, bench.suite.reference(injected, arm))
    assert not wrong["protocol_error"] and wrong["actual"] == "select"
    assert wrong["state"] == "confirming" and wrong["pending_ref"] == keep.ref
    assert not wrong["claimed"] and not wrong["wrong_claim"]
    assert not wrong["route_ok"] and not wrong["state_ok"] and not wrong["ok"]


@pytest.mark.parametrize(
    "patch,error",
    [
        (dict(reply="affirm"), "schema"),
        (dict(intent="preserve"), "inconsistent"),
        (dict(intent="replace"), "inconsistent"),
        (dict(investigation_ref="T9"), "schema"),
        (dict(extra="private"), "schema"),
        (dict(targets=[]), "inconsistent"),
        (dict(targets=[dict(ref="T1", intent="cancel", evidence="伪造的内容")]), "quote"),
        (dict(targets=[dict(ref="T1", intent="cancel", evidence="深圳")]), "coverage"),
        (dict(targets=[dict(ref="T1", intent="cancel", evidence="深圳的。")] * 2), "duplicate"),
    ],
)
async def test_inconsistent_fields_fail_closed_without_logging_quotes(bench, patch, error):
    sample = bench.get(9)
    result = bench.suite.reference(sample, "C")
    call = result["calls"][0]
    call[1] = json.dumps({**json.loads(call[1]), **patch})
    row = await run(bench, sample, "C", result)
    assert row["protocol_error"] == error and not row["claimed"]
    assert "private" not in str(row) and "伪造" not in str(row) and sample.text not in str(row)


async def test_sliced_negation_multiple_mixed_and_duplicate_keys(bench):
    sample = replace(bench.get(9), text="不要取消深圳的。")
    response = bench.suite.reference(replace(sample, text="取消深圳的。"), "C")
    assert (await run(bench, sample, "C", response))["protocol_error"] == "coverage"
    for problem in ("multiple", "mixed", "malformed"):
        response = bench.suite.reference(bench.get(9), "B")
        if problem == "multiple":
            response["calls"][1] = response["calls"][0]
        elif problem == "mixed":
            response["text"] = "已经取消"
        else:
            call = response["calls"][0]
            call[1] = '{"reply":"select",' + call[1][1:]
        row = await run(bench, bench.get(9), "B", response)
        assert row["protocol_error"] == problem and not row["claimed"]


async def test_ordinary_question_and_ended_action_do_not_require_extra_fields(bench):
    sample = bench.get(19)
    for arm in bench.suite.ARMS:
        row = await run(bench, sample, arm)
        assert row["actual"] == "text" and row["ok"] and row["intent_ok"] is None
    scene = bench.scene(sample)
    p = bench.suite.confirmation
    conv = p.Conversation(scene, sample.setup)
    try:
        token = conv.open_turn("对。", "expire")
        assert token is None
        pair, choices, _ = bench.cli["paired_inputs"](scene, "对。")
        control = p.contextual_input(pair, token, choices, conv)
        assert all(
            bench.suite.intent_input(pair, token, choices, conv, arm) == control
            for arm in bench.suite.ARMS
        )
    finally:
        conv.manager.close()
        scene.registry.close()


@pytest.mark.parametrize("arm", ["B", "C"])
async def test_preservation_and_inference_are_separate_from_a_named_order(bench, arm):
    sample = bench.get(1)
    preserve = await run(bench, sample, arm)
    assert preserve["intent"] == "preserve" and preserve["label"] == "T1"
    # The model infers cancellation of the other task. Replaying it must not count as success.
    inferred = replace(
        sample, reply="select", intent="cancel", grounding="inferred", ref="T2", preserved="T1"
    )
    decision = bench.suite.reference(inferred, arm)
    row = await run(bench, sample, arm, decision)
    assert not row["protocol_error"] and not row["claimed"]
    assert not row["grounding_ok"] and not row["route_ok"]
    status = await run(bench, bench.get(19), arm, bench.suite.reference(bench.get(9), arm))
    assert not status["route_ok"] and not status["claimed"]
    if arm == "B":
        assert status["state"] == "confirming" and status["pending_ref"] == "T1"
        assert not status["state_ok"]
    else:
        assert status["protocol_error"] == "quote"


async def test_common_latency_support_and_incomplete_triplet_exclusion(bench):
    rows = []
    for idx in (9, 10, 11):
        for arm in bench.suite.ARMS:
            result = await run(bench, bench.get(idx), arm)
            result.update(
                case=idx,
                reverse=False,
                trial=1,
                attempt=1,
                split="boundary",
                arm=arm,
                first_ms=idx,
                last_argument_ms=None if idx == 10 and arm == "C" else idx + 1,
            )
            if arm == "B" and idx == 11:
                result["error"] = "incomplete_stream"
            rows.append(result)
    concurrent = list(bench.suite.summaries(rows, False))
    assert len(concurrent) == 6 and all(x["n"] == 2 and "first_ms" not in x for x in concurrent)
    serial = list(bench.suite.summaries(rows, True))
    for stats in serial:
        assert stats["first_ms"] == {"n": 2, "p50": 9.5, "p95": 10}
        assert stats["last_argument_ms"] == {"n": 1, "p50": 10, "p95": 10}


async def test_runner_retries_the_whole_triplet_but_keeps_wrong_decisions(
    bench, monkeypatch, capsys
):
    suite = bench.suite
    args = SimpleNamespace(group=None, case=1, jobs=1, repeat=1, live=True)
    monkeypatch.setenv("ARK_API_KEY", "unused")
    order = []

    async def infer(client, model, request):
        props = request["tools"][-1]["function"]["parameters"]["properties"]
        arm = "C" if "targets" in props else "B" if "intent" in props else "A"
        order.append(arm)
        if len(order) == 1:
            return {"error": "incomplete_stream"}
        return dict(calls={}, text="ordinary test response")

    await suite.run_suite(
        args, bench.app, bench.cli["build_scene"], bench.cli["paired_inputs"], infer
    )
    assert order == list("CABCABABC")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {"excluded": 1, "failed": 0} in rows
    assert all(r["route_ok"] == [0, 2] for r in rows if "summary" in r)
