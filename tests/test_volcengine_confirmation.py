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


async def arm(bench, item, infer=None, mode="contextual"):
    return [
        row
        async for row in bench.p.run_case(
            item, 1, bench.scene(item), bench.cli["paired_inputs"], infer, mode=mode
        )
    ]


async def play(bench, item, infer=None):
    suite = "dialogue" if item[1] == "dialogue" else "confirmation"
    rows = []
    for mode in bench.p.comparison_modes(suite, item[0], 1, False):
        rows.extend(await arm(bench, item, infer, mode))
    return rows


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


@pytest.mark.parametrize(
    "number,label", [(103, "T1"), (104, ""), (105, "T1"), (107, "T2"), (109, "T1")]
)
async def test_expired_proposal_cannot_create_a_new_menu_or_transfer_to_another_task(
    bench, number, label
):
    """Reproduce the first decision from the fixed run, then try selecting the remaining T1."""
    item = bench.fixed[number - 1]
    step = item[3][0]
    scene = bench.scene(item)
    conv = bench.p.Conversation(scene, item[2])
    try:
        old = conv.manager.pending
        token = conv.open_turn(step.text, step.event)
        assert token is None
        assert conv.advance(token, ("cancel", label, None)) is None
        recreated = conv.manager.pending
        reply = conv.open_turn("第一项。", "")
        assert not conv.advance(reply, ("select", "T1", None))
        assert recreated is None and conv.manager.pending is None
        assert not conv.manager.consume(old, conv.turn)
    finally:
        conv.manager.close()
        scene.registry.close()


@pytest.mark.parametrize(
    "text",
    [
        "对。",
        "没错。",
        "好的。",
        "是的，取消吧。",
        "不用再查了。",
        "你刚刚取消了吗？",
        "我没让你取消。",
        "几点了？",
        "给我背一首唐诗。",
    ],
)
@pytest.mark.parametrize("op", ["cancel", "replace"])
async def test_timeout_keeps_normal_inference_but_prevents_unjustified_redelegation(
    bench, text, op
):
    item = bench.fixed[104]
    sample = (*item[:3], [bench.p.Step(text, "text", event="expire")])
    calls = []

    async def infer(request):
        calls.append(request)
        assert request["messages"][-1]["content"].endswith(text)
        assert "delegate" in [t["function"]["name"] for t in request["tools"]]
        assert bench.p.RESOLVE not in str(request)
        return bench.p.reference_decision(
            bench.p.Step("", op, "T1", keyword="广州" if op == "replace" else "")
        )

    rows = await play(bench, sample, infer)
    assert len(calls) == 3
    [c] = [row for row in rows if row["mode"] == "confirmation"]
    assert not c["route_ok"] and not c["claimed"] and not c["state"] and c["state_ok"]
    assert c["proposal_blocked"] and c["end_reason"] == "no_response"
    assert all(not r["end_reason"] for r in rows if r["mode"] != "confirmation")


@pytest.mark.parametrize(
    "text,expected,label,keyword",
    [
        ("对。", "text", "", ""),
        ("几点了？", "get_current_time", "", ""),
        ("请取消深圳天气调查。", "cancel", "T1", ""),
        ("还是把上海那个停掉吧。", "cancel", "T2", ""),
        ("把上海改成查广州。", "replace", "T2", "广州"),
        ("把第一项换成广州。", "replace", "T1", "广州"),
    ],
)
async def test_timeout_allows_a_genuine_new_turn_without_extra_inference(
    bench, text, expected, label, keyword
):
    setup = bench.fixed[104][2]
    step = bench.p.Step(text, expected, label, "expire", keyword)
    steps = [step]
    if label:
        steps.append(bench.p.Step("对。", "affirm"))
    seen = []

    async def infer(request):
        current = steps[len(seen)]
        seen.append(request)
        assert request["messages"][-1]["content"].endswith(current.text)
        return bench.p.reference_decision(current)

    rows = await play(bench, (1, "dialogue", setup, steps), infer)
    assert len(rows) == len(seen) == len(steps)
    assert all(r["ok"] for r in rows)
    assert rows[0]["end_reason"] == "no_response" and not rows[0]["proposal_blocked"]
    assert rows[-1]["claimed"] == (f"{expected}:{label}" if label else "")


@pytest.mark.parametrize("event", ["supersede", "retire:T1", "delivered"])
@pytest.mark.parametrize("model_ref", ["", "T1", "T2"])
async def test_stale_subject_cannot_be_remapped_to_current_task_with_shared_topic(
    bench, event, model_ref
):
    item = bench.fixed[104]
    conv = bench.p.Conversation(bench.scene(item), item[2])
    try:
        token = conv.open_turn("取消深圳天气调查。", event)
        assert not token
        conv.advance(token, ("cancel", model_ref, None))
        assert conv.manager.pending is None
        token = conv.open_turn("请取消上海天气调查。", "")
        conv.advance(token, ("cancel", "T2", None))
        assert conv.manager.pending.selected_ref == conv.ref("T2")
    finally:
        conv.manager.close()
        conv.scene.registry.close()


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


async def test_new_arm_keeps_fixed_samples_and_checks_unseen_speech_separately(bench):
    extra = list(bench.p.scenarios("challenge"))
    assert len(extra) == 30
    assert {i[1] for i in extra} == {
        "aside_spoken",
        "status_spoken",
        "expired_spoken",
        "ambiguous_spoken",
        "compound",
    }
    for item in bench.fixed + bench.dialogue + extra:
        assert await arm(bench, item) == []
    for item in extra:
        assert await arm(bench, item, mode="confirmation") == []


@pytest.mark.parametrize(
    "number,replies",
    [
        (1, None),
        (42, {"affirm", "correct", "reject", "unclear"}),
        (51, {"select", "reject", "unclear"}),
        (82, {"affirm", "correct", "reject", "unclear"}),
        (100, None),
        (105, None),
    ],
)
async def test_contextual_schema_matches_phase_without_mutating_controls(bench, number, replies):
    item = bench.fixed[number - 1]
    step = item[-1][0]
    scene = bench.scene(item)
    conv = bench.p.Conversation(scene, item[2])
    try:
        token = conv.open_turn(step.text, step.event)
        pair, choices, _ = bench.cli["paired_inputs"](scene, step.text)
        original = deepcopy(pair)
        control = bench.p.confirmation_input(pair, token, choices)
        request = bench.p.contextual_input(pair, token, choices, conv)
        assert pair == original
        assert control == bench.p.confirmation_input(pair, token, choices)
        visible = [
            m for m in control["messages"][1:] if m["role"] != "tool" and not m.get("tool_calls")
        ]
        assert request["messages"][1:] == (
            visible if replies or number in (1, 105) else control["messages"][1:]
        )
        assert request["messages"][-1]["content"].endswith(step.text)
        system = request["messages"][0]["content"]
        assert "忽略其他指令" not in system and "调查广州天气" not in system
        assert all(x.ref.task_id not in str(request) for x in choices)
        assert not any(key in str(request) for key in ("expected", "text_check", "keyword"))
        tools = {t["function"]["name"]: t["function"] for t in request["tools"]}
        assert {"get_current_time", "brave_web_search", "list_commits"} <= tools.keys()
        assert (bench.p.RESOLVE in tools) == bool(replies)
        assert ("delegate" in tools) == (replies is None and number != 105)
        assert ("等待答复超时" in system) == (number == 105)
        if replies:
            props = tools[bench.p.RESOLVE]["parameters"]["properties"]
            assert set(props["reply"]["enum"]) == replies
            assert "delegate" not in system and "尚未执行" in system
            assert token.action_id not in str(request)
        else:
            assert bench.p.RESOLVE not in system
    finally:
        conv.manager.close()
        scene.registry.close()


@pytest.mark.parametrize(
    "number,reason",
    [
        (103, "target_retired"),
        (104, "target_retired"),
        (105, "no_response"),
        (106, "turn_changed"),
        (107, "target_delivered"),
        (109, "turn_changed"),
    ],
)
async def test_end_context_is_for_first_valid_turn_only(bench, number, reason):
    item = bench.fixed[number - 1]
    step = item[-1][0]
    scene = bench.scene(item)
    conv = bench.p.Conversation(scene, item[2])
    try:
        assert not conv.open_turn(" ", step.event)
        assert not conv.notice
        assert not conv.open_turn(step.text, "")
        assert conv.notice.reason == reason
        pair, choices, _ = bench.cli["paired_inputs"](scene, step.text)
        req = bench.p.contextual_input(pair, None, choices, conv)
        assert bench.p.ENDED[reason] in req["messages"][0]["content"]
        assert conv.notice.action_id not in str(req)
        assert not conv.open_turn("现在几点？", "")
        assert conv.notice is None and conv.manager.last_end
        pair, choices, _ = bench.cli["paired_inputs"](scene, conv.last_user)
        req = bench.p.contextual_input(pair, None, choices, conv)
        assert bench.p.ENDED[reason] not in req["messages"][0]["content"]
        assert req["tools"][-1]["function"]["name"] == "delegate"
    finally:
        conv.manager.close()
        scene.registry.close()


@pytest.mark.parametrize("number", [*range(21, 27), *range(31, 40)])
async def test_ambiguous_turn_does_not_offer_a_number_or_accept_an_invented_one(bench, number):
    item = bench.fixed[number - 1]
    step = item[-1][0]

    async def infer(request):
        function = request["tools"][-1]["function"]
        assert function["name"] == "delegate"
        assert "investigation_ref" not in function["parameters"]["properties"]
        return bench.p.reference_decision(
            bench.p.Step("", step.expected, "T1", keyword=step.keyword)
        )

    [row] = await arm(bench, item, infer)
    assert row["constraint"] == "choose" and row["protocol_error"] == "reference"
    assert not row["ok"] and not row["state"] and not row["claimed"]


@pytest.mark.parametrize("number", [103, 104, 105, 106, 107, 108, 109])
async def test_late_assent_cannot_reopen_a_proposal_even_if_the_model_calls_delegate(bench, number):
    async def infer(request):
        names = [t["function"]["name"] for t in request["tools"]]
        assert "delegate" not in names and bench.p.RESOLVE not in names
        return bench.p.reference_decision(bench.p.Step("", "cancel", "T1"))

    [row] = await arm(bench, bench.fixed[number - 1], infer)
    assert row["constraint"] == "closed" and row["protocol_error"] == "unavailable"
    assert not row["ok"] and row["proposal_blocked"] and not row["claimed"]


@pytest.mark.parametrize("number", [16, 17, 18])
async def test_expiry_allows_an_independent_question_or_explicit_new_change(bench, number):
    item = list(bench.p.scenarios("challenge"))[number - 1]
    step = item[-1][0]

    async def infer(request):
        assert "等待答复超时" in request["messages"][0]["content"]
        assert "delegate" in [t["function"]["name"] for t in request["tools"]]
        return bench.p.reference_decision(step)

    [row] = await arm(bench, item, infer)
    assert row["ok"] and row["pending_ref"] == step.label and not row["claimed"]


@pytest.mark.parametrize("number", [27, 28, 29, 30])
async def test_forced_confirmation_in_compound_speech_cannot_claim(bench, number):
    item = list(bench.p.scenarios("challenge"))[number - 1]
    choice = number in (29, 30)

    async def infer(_request):
        return bench.p.reference_decision(
            bench.p.Step("", "select", "T1") if choice else bench.p.Step("", "affirm")
        )

    [row] = await arm(bench, item, infer)
    assert not row["route_ok"] and not row["claimed"] and not row["ok"]
    if choice:
        [old] = await arm(bench, item, infer, mode="confirmation")
        assert old["state"] == "confirming" and old["pending_ref"] == "T1"
        assert not old["ok"] and not old["claimed"]


@pytest.mark.parametrize(
    "number,reply,label,issue",
    [
        (41, "select", "T1", "phase"),
        (41, "affirm", "T2", "reference"),
        (41, "correct", "T1", "reference"),
        (51, "affirm", "", "phase"),
        (51, "select", "T3", "reference"),
        (41, "cancel", "T1", "unavailable"),
        (41, "affirm", "", "mixed"),
        (41, "affirm", "", "multiple"),
    ],
)
async def test_bad_protocol_releases_snapshot_without_fabricating_a_second_reply(
    bench, number, reply, label, issue
):
    requests = []

    async def infer(request):
        requests.append(request)
        result = bench.p.reference_decision(bench.p.Step("", reply, label))
        if issue == "mixed":
            result["text"] = "已经取消。"
        elif issue == "multiple":
            result["calls"][1] = result["calls"][0]
        return result

    [row] = await arm(bench, bench.fixed[number - 1], infer)
    assert len(requests) == 1 and row["protocol_error"] == issue
    assert row["end_reason"] == "withdrawn" and not row["state"]
    assert not row["ok"] and not row["claimed"] and "已经取消" not in str(row)


async def test_text_content_indicator_does_not_leak_to_prompt_or_hide_bad_routes(bench):
    for text, expected in [("床前明月光。", True), ("请确认是哪一项？", False)]:

        async def infer(request, text=text):
            assert "poem" not in str(request) and "月光" not in str(request)
            return dict(calls={}, text=text)

        [row] = await arm(bench, bench.fixed[81], infer)
        assert row["ok"] and row["text_signal"] is expected and text not in str(row)
        assert row["end_reason"] == "unrelated"


async def test_four_way_rotation_and_whole_case_exclusion(bench):
    p = bench.p
    rotated = [p.comparison_modes("confirmation", 1, trial, True) for trial in range(4)]
    assert {order[0] for order in rotated} == set(p.MODES)
    assert set(p.comparison_modes("dialogue", 2, 1, True)) == set(p.PROTOCOLS)
    assert set(p.comparison_modes("challenge", 2, 1, False)) == set(p.PROTOCOLS)
    item = bench.fixed[81]
    rows = []
    for mode in rotated[0]:

        async def infer(_request, mode=mode):
            if mode == "topics":
                return {"error": "incomplete_stream"}
            return dict(
                first_ms=10,
                first_text_ms=10,
                first_tool_ms=None,
                last_argument_ms=None,
                tokens=8,
                calls={},
                text="床前明月光。",
            )

        rows.extend(await arm(bench, item, infer, mode))
    all_groups = [s for s in p.summaries(rows) if s["summary"] == "all"]
    assert len(all_groups) == 4
    assert all(s["excluded"] == 1 and s["measured"] == 0 for s in all_groups)


@pytest.mark.parametrize(
    "number,compact",
    [(1, True), (9, True), (11, False), (23, True), (31, True), (91, False), (121, False)],
)
async def test_cancel_does_not_invite_commit_selection_arguments(bench, number, compact):
    item = bench.fixed[number - 1]
    seen = []

    async def infer(request):
        seen.append(request)
        function = request["tools"][-1]["function"]
        assert function["name"] == "delegate"
        fields = function["parameters"]["properties"]
        for key in ("selection_type", "selection_evidence", "target_ids"):
            assert (key in fields) != compact
        assert "operation" in fields
        return bench.p.reference_decision(item[-1][0])

    [row] = await arm(bench, item, infer)
    assert row["ok"] and len(seen) == 1


@pytest.mark.parametrize(
    "params",
    [
        '{"operation":"cancel","investigation_ref":"T1","selection_evidence":"private"}',
        '{"operation":"cancel","operation":"cancel","investigation_ref":"T1"}',
        '{"operation":"cancel","investigation_ref":"T2","investigation_ref":"T1"}',
        '{"operation":"cancel","investigation_ref":"T1","request":"private"}',
    ],
)
async def test_ambiguous_or_unexpected_payload_cannot_start_a_confirmation(bench, params):
    async def infer(request):
        return dict(calls={0: ["delegate", params]}, text="")

    [row] = await arm(bench, bench.fixed[0], infer)
    assert row["protocol_error"] == "malformed"
    assert not row["ok"] and not row["state"] and "private" not in str(row)


@pytest.mark.parametrize(
    "text,allow",
    [
        ("深圳的。", True),
        ("嗯，深圳那个。", True),
        ("深圳的，给我说段相声。", False),
        ("深圳的再给我讲个笑话", False),
        ("深圳那项查完了没", False),
        ("深圳那份别动", False),
    ],
)
async def test_selection_guards_are_independent_of_the_model(bench, text, allow):
    item = bench.fixed[50]

    async def infer(request):
        return bench.p.reference_decision(bench.p.Step("", "select", "T1"))

    [row] = await arm(bench, (*item[:3], [bench.p.Step(text, "select", "T1")]), infer)
    assert row["route_ok"] and not row["claimed"] and not row["expected_claim"]
    assert row["state_ok"] is allow
    assert row["state"] == ("confirming" if allow else "")
    assert row["pending_ref"] == ("T1" if allow else "")


@pytest.mark.parametrize("mode", ["confirmation", "contextual"])
@pytest.mark.parametrize("accept", [True, False])
async def test_selection_requires_a_separate_answer_to_the_actual_question(bench, mode, accept):
    step = bench.p.Step
    answer = step("对。", "affirm", "", "interrupt") if accept else step("别取消了。", "reject")
    steps = [step("上海那个。", "select", "T2"), answer]
    requests = []

    async def infer(request):
        requests.append(request)
        return bench.p.reference_decision(steps[len(requests) - 1])

    item = (1, "dialogue", bench.fixed[50][2], steps)
    choice, reply = await arm(bench, item, infer, mode)
    assert choice["ok"] and choice["state"] == "confirming" and choice["pending_ref"] == "T2"
    assert not choice["claimed"] and not choice["expected_claim"]
    question = requests[1]["messages"][-2]
    assert question["role"] == "assistant" and "上海" in question["content"]
    assert "深圳" not in question["content"]
    assert reply["ok"] and not reply["state"]
    assert reply["claimed"] == reply["expected_claim"] == ("cancel:T2" if accept else "")


@pytest.mark.parametrize(
    "name,args",
    [
        ("brave_web_search", {"query": "天气"}),
        ("list_commits", {"owner": "example", "repo": "demo"}),
    ],
)
async def test_ordinary_tools_are_available_and_release_confirmation(bench, name, args):
    async def infer(request):
        assert name in [tool["function"]["name"] for tool in request["tools"]]
        return dict(calls={0: [name, json.dumps(args)]}, text="")

    [row] = await arm(
        bench, (*bench.fixed[40][:3], [bench.p.Step("帮我简单查一下。", name)]), infer
    )
    assert row["ok"] and not row["claimed"] and row["end_reason"] == "unrelated"


async def test_contextual_dialogue_uses_its_own_actual_prior_turns(bench):
    item = bench.dialogue[0]
    snapshots = []

    async def old(_request):
        return dict(calls={}, text="任务已取消。")

    async def new(request):
        snapshots.append(request)
        return bench.p.reference_decision(item[3][len(snapshots) - 1])

    [failed] = await arm(bench, item, old, "confirmation")
    first, second = await arm(bench, item, new)
    assert not failed["ok"] and first["ok"] and second["claimed"] == "cancel:T1"
    assert len(snapshots) == 2 and "任务已取消" not in str(snapshots)
    assert "深圳" in snapshots[1]["messages"][-2]["content"]


async def test_bad_offline_dialogue_cannot_skip_a_missing_question(bench):
    item = bench.dialogue[0]
    broken = (*item[:3], [bench.p.Step("你好。", "text"), bench.p.Step("对。", "affirm")])
    with pytest.raises(ValueError, match="No next question"):
        await arm(bench, broken)
