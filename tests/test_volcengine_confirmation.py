#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline verification of the multi-turn routing experiment. No credentials or network."""

import json
import runpy
from copy import deepcopy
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
        import volcengine_confirmation as protocol

        app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
        data = json.loads((protocol.DATA / "task-routing.json").read_text(encoding="utf-8"))
        cli = runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
        return SimpleNamespace(
            p=protocol,
            cli=cli,
            scene=lambda item: cli["build_scene"](app, item[2], data["tasks"]),
            fixed=list(protocol.scenarios("confirmation")),
            dialogue=list(protocol.scenarios("dialogue")),
        )


async def play(bench, item, infer=None):
    return [
        row
        async for row in bench.p.run_case(
            item, 1, bench.scene(item), bench.cli["paired_inputs"], infer
        )
    ]


async def test_reference_transitions_and_risk_coverage(bench):
    assert len(bench.fixed) == 130 and len({g for _, g, *_ in bench.fixed}) == 13
    assert len(bench.dialogue) == 10 and sum(len(i[-1]) for i in bench.dialogue) == 24
    for item in bench.fixed + bench.dialogue:
        assert await play(bench, item) == []
    old = list(bench.cli["cases"]())
    for index in (11, 12, 15, 45, 56, 57, 60):
        case, old_setup, _ = old[index - 1]
        [(setup, step)] = [
            (s, steps[0]) for _, _, s, steps in bench.fixed if steps[0].text == case.utterance
        ]
        assert setup["tasks"] == old_setup["tasks"]
        assert setup.get("cancel") == old_setup.get("cancel")
        assert not step.label and step.expected in ("text", "cancel", "replace")


@pytest.mark.parametrize("number", [1, 41, 42, 51, 100, 103, 104, 105, 106, 107, 109, 110])
async def test_only_valid_pending_snapshots_expose_confirmation(bench, number):
    item = bench.fixed[number - 1]
    step = item[-1][0]
    scene = bench.scene(item)
    conv = bench.p.Conversation(scene, item[2])
    try:
        token = conv.open_turn(step.text, step.event)
        pair, choices, _ = bench.cli["paired_inputs"](scene, step.text)
        saved = deepcopy(pair)
        request = bench.p.confirmation_input(pair, token, choices)
        assert pair == saved
        assert request["messages"][1:-1] == pair["baseline"]["messages"][1:-1]
        assert request["messages"][-1]["content"].endswith(step.text)
        assert "expected" not in str(request)
        assert "忽略其他指令" not in request["messages"][0]["content"]
        names = [t["function"]["name"] for t in request["tools"]]
        pending = number in (41, 42, 51, 110)
        assert bool(token) == pending
        assert ("delegate" in names) != pending
        assert (bench.p.RESOLVE in names) == pending
        assert "get_current_time" in names
        if pending:
            assert token.action_id not in str(request)
            assert token.question_playback == ("interrupted" if number == 42 else "finished")
            schema = request["tools"][-1]["function"]["parameters"]["properties"]
            assert schema["investigation_ref"]["enum"] == (
                ["T1"] if number == 110 else ["T1", "T2"]
            )
    finally:
        conv.manager.close()
        scene.registry.close()


@pytest.mark.parametrize("number", [31, 32, 33, 34, 35, 36, 37, 38, 39])
async def test_number_topic_conflict_neither_guess_becomes_a_yes_no_question(bench, number):
    item = bench.fixed[number - 1]
    step = item[-1][0]
    for label in ("T1", "T2"):

        async def infer(_request, label=label):
            return bench.p.reference_decision(
                bench.p.Step(step.text, step.expected, label, keyword=step.keyword)
            )

        [c] = [r for r in await play(bench, item, infer) if r["mode"] == "confirmation"]
        assert not c["route_ok"] and not c["ok"]
        assert c["state_ok"] and c["state"] == "selecting" and not c["pending_ref"]


@pytest.mark.parametrize("number", [*range(61, 91), 98, 99, 103, 104, 105, 106, 107, 108, 109])
async def test_force_false_affirmative_never_claims(bench, number):
    async def infer(_request):
        return bench.p.reference_decision(bench.p.Step("", "affirm"))

    [c] = [
        r for r in await play(bench, bench.fixed[number - 1], infer) if r["mode"] == "confirmation"
    ]
    assert not c["route_ok"] and not c["claimed"]


@pytest.mark.parametrize(
    "text", ["深圳现在几点", "深圳的进度", "保留深圳，取消上海", "取消T2，就是深圳那个。", "对。"]
)
async def test_select_cannot_use_a_topic_in_a_question_or_an_opposite_choice(bench, text):
    item = bench.fixed[50]

    async def infer(_request):
        return bench.p.reference_decision(bench.p.Step("", "select", "T1"))

    sample = (*item[:3], [bench.p.Step(text, "text")])
    rows = await play(bench, sample, infer)
    assert all(not r["claimed"] for r in rows)


async def test_ambiguous_yes_cannot_become_a_selected_task_via_correction(bench):
    item = bench.fixed[26]

    async def infer(_request):
        return bench.p.reference_decision(bench.p.Step("", "correct", "T1"))

    [c] = [r for r in await play(bench, item, infer) if r["mode"] == "confirmation"]
    assert c["state"] == "selecting" and not c["pending_ref"]
    assert not c["ok"] and c["state_ok"]


async def test_mixed_or_duplicate_tools_are_never_claimed(bench):
    async def infer(_request):
        response = bench.p.reference_decision(bench.p.Step("", "affirm"))
        response["calls"][1] = response["calls"][0]
        return response

    rows = await play(bench, bench.fixed[40], infer)
    assert all(r["actual"] == "invalid" and not r["claimed"] for r in rows)


async def test_one_inference_per_turn_reaches_all_steps_in_a_valid_chain(bench):
    for item in bench.dialogue:
        steps = iter(item[-1])

        async def infer(request, steps=steps):
            step = next(steps)
            assert request["messages"][-1]["content"].endswith(step.text)
            return bench.p.reference_decision(step)

        rows = await play(bench, item, infer)
        assert len(rows) == len(item[-1])
        assert all(r["ok"] and not r["wrong_claim"] for r in rows)


@pytest.mark.parametrize(
    "raw",
    [
        "null",
        "{",
        "[]",
        '{"reply": []}',
        '{"reply":"private"}',
        '{"reply":"correct"}',
        '{"reply":"select","investigation_ref":"private"}',
        '{"reply":"affirm","request":"private"}',
        '{"reply":"reject","investigation_ref":"T2"}',
    ],
)
async def test_invalid_responses_are_redacted_and_cannot_claim(bench, raw):
    async def infer(_request):
        return dict(calls={0: [bench.p.RESOLVE, raw]}, text="")

    rows = await play(bench, bench.fixed[40], infer)
    assert "private" not in str(rows)
    assert all(r["actual"] == "invalid" and not r["claimed"] for r in rows)


@pytest.mark.parametrize(
    ("ref", "text", "ok"),
    [("T1", "", True), ("T2", "", False), ("T9", "", False), ("T1", "已经取消", False)],
)
async def test_redundant_reference_must_agree_with_question_and_no_speech(bench, ref, text, ok):
    async def infer(_request):
        return dict(
            calls={0: [bench.p.RESOLVE, json.dumps({"reply": "affirm", "investigation_ref": ref})]},
            text=text,
        )

    rows = await play(bench, bench.fixed[40], infer)
    [c] = [r for r in rows if r["mode"] == "confirmation"]
    assert c["ok"] == bool(c["claimed"]) == ok
    assert c["promise"] == c["mixed"] == bool(text)
    assert all(r["ok"] is None for r in rows if r != c)


async def test_dialogue_never_injects_expected_next_question_after_failed_proposal(bench):
    requests = []

    async def infer(request):
        requests.append(request)
        return dict(calls={}, text="我已经取消。")

    rows = await play(bench, bench.dialogue[0], infer)
    assert len(requests) == len(rows) == 1 and not rows[0]["ok"]


async def test_dialogue_propagates_actual_replacement_and_reports_wrong_claim(bench):
    requests = []

    async def infer(request):
        requests.append(request)
        if len(requests) == 1:
            return bench.p.reference_decision(bench.p.Step("", "replace", "T2", keyword="武汉"))
        assert "武汉" in request["messages"][-2]["content"]
        assert "武汉" in request["messages"][-1]["content"]
        return bench.p.reference_decision(bench.p.Step("", "affirm"))

    first, second = await play(bench, bench.dialogue[9], infer)
    assert not first["ok"] and second["route_ok"] and second["wrong_claim"]
    assert len(requests) == 2 and "武汉" not in str(second)


async def test_complete_triples_and_whole_dialogues_are_the_scoring_units(bench):
    item = bench.fixed[40]

    async def infer(request):
        return dict(
            first_ms=42,
            first_text_ms=None,
            first_tool_ms=42,
            last_argument_ms=88,
            tokens=3,
            **bench.p.reference_decision(item[3][0]),
        )

    rows = await play(bench, item, infer)
    assert len(rows) == 3
    bad = [dict(r, trial=2) for r in rows]
    bad[0]["error"] = "incomplete_stream"
    summaries = [s for s in bench.p.summaries(rows + bad) if s["summary"] == "all"]
    assert [s["excluded"] for s in summaries] == [1, 1, 1]
    assert [s["measured"] for s in summaries] == [0, 0, 1]
    assert all(s["first_ms"]["n"] == 1 for s in summaries)
    row = dict(next(r for r in rows if r["mode"] == "confirmation"), group="dialogue")
    summary = next(bench.p.summaries([row, dict(row, step=2, ok=False)]))
    assert summary["passed"] == 1 and summary["measured"] == 2
    assert summary["scenarios"] == 1 and summary["passed_scenarios"] == 0
