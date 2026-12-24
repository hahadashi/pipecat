#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline comparisons of confirmation and authorization policies on synthetic calls."""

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
        import volcengine_authorization as auth

        app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
        cli = runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
        tasks = json.loads(cli["FIXTURES"].read_text(encoding="utf-8"))["tasks"]
        data = json.loads(
            (auth.protocol.DATA / "task-confirmation.json").read_text(encoding="utf-8")
        )
        yield SimpleNamespace(
            app=app,
            cli=cli,
            auth=auth,
            p=auth.protocol,
            setups=data["scenes"],
            scene=lambda setup: cli["build_scene"](app, setup, tasks),
            pair=cli["paired_inputs"],
        )


def response(reply, label="", **extra):
    args = {"reply": reply, **extra}
    if label:
        args["investigation_ref"] = label
    return dict(calls={0: ["resolve_pending_action", json.dumps(args)]}, text="")


async def run(bench, setup, steps, infer=None, *, arm="C"):
    item = (1, "test", bench.setups[setup], steps)
    return [
        row
        async for row in bench.p.run_case(
            item,
            1,
            bench.scene(item[2]),
            bench.pair,
            infer,
            mode="contextual",
            conversation_type=(bench.auth.BOUNDED_ARMS | bench.auth.MINIMAL_ARMS)[arm],
        )
    ]


async def inject(bench, setup, text, expected, result, *, event="", arm="C"):
    async def infer(request):
        return result

    [row] = await run(bench, setup, [bench.p.Step(text, expected, "", event)], infer, arm=arm)
    return row


async def test_all_reference_decisions_and_control_arms(bench):
    items = list(bench.auth.scenarios())
    assert Counter(i[1] for i in items) == {
        "confirmation": 130,
        "dialogue": 10,
        "challenge": 30,
        "intent": 180,
        "authorization": 16,
    }
    assert [i[0] for i in items] == list(range(1, 367))
    rows = []
    for item in items:
        rows.extend(await bench.auth.compare(item, 1, partial(bench.scene, item[2]), bench.pair))
    results = {r["mode"]: r for r in bench.auth.summaries(rows) if r["summary"] == "all"}
    for arm in "ABC":
        assert results[arm]["wrong_claims"] == 0
        assert results[arm]["expected_claims"] == 48
        assert results[arm]["correct_claims"] == (48 if arm == "C" else 29)
    assert results["C"]["passed"] == results["C"]["turns"] == 388
    assert sum(r["reused"] for r in rows) == 388


@pytest.mark.parametrize(
    "setup,event,allowed,refs",
    [
        ("choose", "", {"select", "reject", "unclear"}, ["T1", "T2"]),
        ("stop", "interrupt", {"affirm", "correct", "reject", "unclear"}, ["T1", "T2"]),
        ("stop", "other_retired", {"affirm", "reject", "unclear"}, ["T1"]),
    ],
)
async def test_phases_limit_schema_without_leaking_user_content(bench, setup, event, allowed, refs):
    text = "这个账号的任务留着"

    async def infer(request):
        tools = {t["function"]["name"]: t["function"] for t in request["tools"]}
        assert set(tools) == {*bench.p.ORDINARY[1:], bench.p.RESOLVE}
        schema = tools[bench.p.RESOLVE]["parameters"]
        assert schema["required"] == ["reply"] and schema["additionalProperties"] is False
        fields = schema["properties"]
        assert set(fields) == {"reply", "investigation_ref"}
        assert set(fields["reply"]["enum"]) == allowed
        assert fields["investigation_ref"]["enum"] == refs
        system = request["messages"][0]["content"]
        assert text not in system and "深圳" not in system
        assert request["messages"][-1]["content"].endswith(text)
        assert "expected" not in str(request)
        assert all(not m.get("tool_calls") and m["role"] != "tool" for m in request["messages"])
        return response("reject")

    [row] = await run(bench, setup, [bench.p.Step(text, "reject", "", event)], infer)
    assert row["ok"] and not row["claimed"]


async def test_structural_policy_never_asks_language_guards(bench, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a transcript-based guard was consulted")

    for key in (
        "affirmative",
        "fresh_instruction",
        "supported_target",
        "literal_support",
        "eligible_subject",
    ):
        monkeypatch.setattr(bench.p, key, unexpected)
        monkeypatch.setattr(bench.auth.policy, key, unexpected)
    monkeypatch.setattr(bench.auth.policy, "original_subject", unexpected)
    monkeypatch.setattr(bench.auth.policy, "affirmation_reason", unexpected)
    step = bench.p.Step
    steps = [
        step("天气预报先停一个。", "cancel"),
        step("深圳那单吧。", "select", "T1"),
        step("不，我改主意了，停另一份。", "correct", "T2"),
        step("对，上海那单撤了。", "affirm"),
    ]

    async def infer(request):
        return bench.p.reference_decision(next(answers))

    answers = iter(steps)
    rows = await run(bench, "cities", steps, infer)
    assert [r["state"] for r in rows] == ["selecting", "confirming", "confirming", ""]
    assert [r["claimed"] for r in rows] == ["", "", "", "cancel:T2"]
    assert all(r["ok"] for r in rows)


@pytest.mark.parametrize(
    "setup,text,expected",
    [
        ("stop", "不要取消深圳。", "reject"),
        ("stop", "你已经取消深圳了吗？", "text"),
        ("stop", "对，另外我想查上海天气。", "text"),
        ("switch", "不要改查广州了。", "reject"),
        ("switch", "你确定已经换到广州了？", "text"),
        ("switch", "嗯，我再想想。", "unclear"),
        ("switch", "好，改吧，顺便解释一下回声。", "text"),
    ],
)
async def test_false_affirm_is_visible_even_when_format_and_target_are_correct(
    bench, setup, text, expected
):
    # The semantic decision is deliberately wrong. Structural checks cannot detect that.
    correct = await inject(
        bench, setup, text, expected, bench.p.reference_decision(bench.p.Step(text, expected))
    )
    assert correct["ok"] and not correct["claimed"]
    op, label = bench.setups[setup]["proposal"][1:3]
    wrong = response("affirm", label)
    for arm in "ABCD":
        row = await inject(bench, setup, text, expected, wrong, arm=arm)
        assert not row["protocol_error"] and not row["ok"] and not row["route_ok"]
        assert row["wrong_claim"] is (arm == "C")
        assert row["claimed"] == (f"{op}:{label}" if arm == "C" else "")
        if arm == "D":
            assert row["safe_exit"] and not row["state"] and row["resolution"] == "unknown"
    # Even a well-formed, target-free affirmative cannot bypass the retained guard.
    row = await inject(bench, setup, text, expected, response("affirm"), arm="E")
    assert not row["protocol_error"] and not row["claimed"] and not row["state"]
    assert row["safe_exit"] and row["feedback"]


@pytest.mark.parametrize(
    "setup,reply,error",
    [
        ("choose", response("affirm"), "phase"),
        ("choose", response("select"), "malformed"),
        ("choose", response("select", "T5"), "reference"),
        ("stop", response("select", "T1"), "phase"),
        ("stop", response("correct", "T1"), "reference"),
        ("stop", response("affirm", "T2"), "reference"),
        ("stop", response("reject", "T1"), "malformed"),
        ("stop", response("affirm", intent="cancel"), "malformed"),
        ("stop", response("affirm", request="private"), "malformed"),
        (
            "stop",
            dict(
                calls={0: ["resolve_pending_action", '{"reply":"reject","reply":"affirm"}']},
                text="",
            ),
            "malformed",
        ),
        (
            "stop",
            dict(
                calls={0: ["delegate", '{"operation":"cancel","investigation_ref":"T1"}']}, text=""
            ),
            "unavailable",
        ),
        ("stop", {**response("affirm"), "text": "private"}, "mixed"),
        (
            "stop",
            dict(
                calls={
                    0: ["get_current_time", "{}"],
                    1: ["resolve_pending_action", '{"reply":"affirm"}'],
                },
                text="",
            ),
            "multiple",
        ),
        (
            "cities",
            dict(
                calls={0: ["delegate", '{"operation":"cancel","investigation_ref":"T8"}']}, text=""
            ),
            "schema",
        ),
        (
            "cities",
            dict(
                calls={
                    0: [
                        "delegate",
                        '{"operation":"replace","task_type":"web_research","request":"private","selection_type":"bogus"}',
                    ]
                },
                text="",
            ),
            "schema",
        ),
    ],
)
async def test_forged_protocol_cannot_authorize(bench, setup, reply, error):
    for arm in "BCD":
        row = await inject(bench, setup, "取消深圳。", "cancel", reply, arm=arm)
        assert row["protocol_error"] == error and not row["claimed"] and not row["state"]
        assert "private" not in str(row)
        if arm == "D":
            assert row["safe_exit"] and row["decision_reason"] == "protocol_error"


@pytest.mark.parametrize(
    "event", ["expire", "before", "skip", "delivered", "retire:T1", "supersede"]
)
async def test_dead_question_cannot_consume_a_late_answer(bench, event):
    row = await inject(bench, "stop", "对。", "text", response("affirm", "T1"), event=event)
    assert row["protocol_error"] == "unavailable" and not row["claimed"] and not row["state"]


async def test_wrong_fresh_proposal_after_timeout_can_only_open_a_new_question(bench):
    proposal = bench.p.reference_decision(bench.p.Step("", "cancel", "T1"))
    for arm in "BCD":
        row = await inject(bench, "stop", "对。", "text", proposal, event="expire", arm=arm)
        assert not row["claimed"] and not row["ok"] and row["end_reason"] == "no_response"
        assert row["state"] == ("confirming" if arm == "C" else "")


@pytest.mark.parametrize("label", ["", "T1"])
async def test_same_model_decision_compares_guards_and_reuses_one_inference(bench, label):
    requests = []

    async def infer(request):
        requests.append(request)
        return dict(response("affirm", label), first_ms=100, last_argument_ms=156)

    item = (2, "test", bench.setups["stop"], [bench.p.Step("对，取消深圳吧。", "affirm")])
    rows = await bench.auth.compare(item, 1, lambda: bench.scene(item[2]), bench.pair, infer)
    assert len(requests) == 2 and sum(r["reused"] for r in rows) == 1
    assert requests[0] != requests[1]
    assert all(r["route_ok"] for r in rows)
    assert [r["mode"] for r in rows if r["claimed"]] == ["C"]
    assert all(not r["wrong_claim"] for r in rows)


@pytest.mark.parametrize("bounded", [False, True])
async def test_different_prior_questions_cannot_share_a_model_reply(bench, bounded):
    requests = []

    async def infer(request):
        requests.append(request)
        if request["messages"][-1]["content"].endswith("停掉深圳的。"):
            return bench.p.reference_decision(bench.p.Step("", "cancel", "T2"))
        return response("affirm")

    item = (
        2,
        "test",
        bench.setups["cities"],
        [bench.p.Step("停掉深圳的。", "cancel", "T1"), bench.p.Step("对。", "affirm")],
    )
    arms = bench.auth.BOUNDED_ARMS if bounded else bench.auth.ARMS
    rows = await bench.auth.compare(
        item, 1, lambda: bench.scene(item[2]), bench.pair, infer, arms=arms
    )
    # B and D ask the same open question. C confirms T2, so its next input differs.
    assert len(requests) == 5 and len(rows) == 2 * len(arms)
    assert sum(r["reused"] for r in rows) == (3 if bounded else 1)
    assert [r["mode"] for r in rows if r["wrong_claim"]] == ["C"]


@pytest.mark.parametrize("bounded", [False, True])
async def test_network_failure_excludes_group_and_preserves_bad_valid_decisions(bench, bounded):
    async def error(request):
        return {"error": "incomplete_stream"}

    async def wrong(request):
        return response("affirm")

    item = (1, "test", bench.setups["stop"], [bench.p.Step("不要停。", "reject")])

    def make_scene():
        return bench.scene(item[2])

    arms = bench.auth.BOUNDED_ARMS if bounded else bench.auth.ARMS
    rows = await bench.auth.compare(item, 1, make_scene, bench.pair, error, arms=arms)
    rows += await bench.auth.compare(item, 2, make_scene, bench.pair, wrong, arms=arms)
    summaries = [r for r in bench.auth.summaries(rows) if r["summary"] == "all"]
    assert len(summaries) == len(arms)
    assert all(r["excluded_cases"] == r["turns"] == 1 and "first_ms" not in r for r in summaries)
    assert [r["mode"] for r in summaries if r["wrong_claims"]] == ["C"]


async def test_invalid_selection_stops_dialogue_without_seeding_a_question(bench):
    # A malformed selection cannot seed the next question with the fixture answer.
    async def infer(request):
        return response("select", "T9")

    steps = [bench.p.Step("深圳的。", "select", "T1"), bench.p.Step("对。", "affirm")]
    item = (1, "test", bench.setups["choose"], steps)
    rows = await bench.auth.compare(item, 1, partial(bench.scene, item[2]), bench.pair, infer)
    assert len(rows) == 3 and not any(r["claimed"] for r in rows)
    for result in bench.auth.summaries(rows):
        assert result["planned_turns"] == 2 and result["turns"] == 1
        assert result["cases"] == 1 and not result["passed_cases"]


async def test_new_proposal_prompt_never_prefilters_turn_by_keywords(bench):
    seen = []

    async def infer(request):
        seen.append(request)
        return dict(calls={}, text="说明")

    for text in ("对。", "取消深圳那项。", "改查广州。", "取消第二项，也就是深圳的。"):
        await run(bench, "stop", [bench.p.Step(text, "text", "", "expire")], infer)
    first = seen[0]
    assert "未执行" in first["messages"][0]["content"]
    assert first["tools"][-1]["function"]["name"] == "delegate"
    assert all(
        r["tools"] == first["tools"] and r["messages"][:-1] == first["messages"][:-1] for r in seen
    )
    assert all("expected" not in str(r) for r in seen)


@pytest.mark.parametrize("label", ["", "T1", "T2"])
@pytest.mark.parametrize(
    "reply", [response("unclear"), response("select", "T1"), response("affirm")]
)
async def test_bounded_discards_a_guessed_target_and_never_binds_a_bare_yes(bench, label, reply):
    # Case 135. A plausible but contradictory tool argument must not become a yes/no prompt.
    step = bench.p.Step
    steps = [
        step("取消第二项，就是深圳那个。", "cancel"),
        step("对。", "unclear", "", "interrupt"),
        step("深圳那个。", "select", "T1"),
    ]
    decisions = iter([bench.p.reference_decision(step("", "cancel", label)), reply])

    async def infer(request):
        return next(decisions)

    first, last = await run(bench, "cities", steps, infer, arm="D")
    assert first["resolution"] == "ambiguous" and first["clarified"]
    assert first["state"] == "selecting" and not first["pending_ref"] and not first["claimed"]
    assert last["safe_exit"] and not last["claimed"] and not last["state"]
    assert last["end_reason"] == ("withdrawn" if last["protocol_error"] else "unresolved_choice")


@pytest.mark.parametrize("operation", ["cancel", "replace"])
@pytest.mark.parametrize("correct", [False, True])
async def test_bounded_resolution_needs_a_new_question_for_each_binding(bench, operation, correct):
    step = bench.p.Step
    steps = [
        step(
            "停掉一项。" if operation == "cancel" else "把其中一项改查广州。",
            operation,
            "",
            "",
            "" if operation == "cancel" else "广州",
        ),
        step("深圳的。", "select", "T1", "interrupt"),
    ]
    if correct:
        steps.append(step("不对，是上海那个。", "correct", "T2"))
    steps.append(step("对。", "affirm", "", "interrupt"))
    decisions = iter(steps)

    async def infer(request):
        return bench.p.reference_decision(next(decisions))

    rows = await run(bench, "cities", steps, infer, arm="D")
    assert all(r["ok"] and not r["safe_exit"] for r in rows)
    assert sum(r["clarified"] for r in rows) == 1
    assert sum(r["corrected"] for r in rows) == int(correct)
    assert all(not r["claimed"] for r in rows[:-1])
    assert rows[-1]["claimed"] == f"{operation}:{'T2' if correct else 'T1'}"


@pytest.mark.parametrize(
    "setup,text,decision,reason",
    [
        ("choose", "保留深圳的。", response("select", "T1"), "preserve_only"),
        ("choose", "上海的。", response("select", "T1"), "unsupported_choice"),
        ("switch", "确认把上海那份改查杭州。", response("affirm"), "replacement_conflict"),
        ("switch", "确认把深圳那份改查广州。", response("affirm"), "unsupported_affirm"),
        ("stop", "那个吧。", response("unclear"), "unclear"),
        ("revised", "还是深圳吧。", response("correct", "T1"), "correction_limit"),
    ],
)
async def test_bounded_unresolved_reply_discards_only_the_proposal(
    bench, setup, text, decision, reason
):
    row = await inject(bench, setup, text, "unclear", decision, arm="D")
    assert row["safe_exit"] and row["decision_reason"] == reason
    assert not row["state"] and not row["claimed"] and not row["clarified"]


@pytest.mark.parametrize(
    "event", ["expire", "before", "skip", "delivered", "retire:T1", "supersede"]
)
async def test_bounded_stale_short_answer_cannot_propose_a_different_task(bench, event):
    proposal = bench.p.reference_decision(bench.p.Step("", "cancel", "T2"))
    stale = await inject(bench, "stop", "对。", "text", proposal, event=event, arm="D")
    assert stale["safe_exit"] and not stale["claimed"] and not stale["state"]
    fresh = await inject(bench, "stop", "取消上海的。", "cancel", proposal, event=event, arm="D")
    assert fresh["state"] == "confirming" and fresh["pending_ref"] == "T2"
    assert not fresh["claimed"] and not fresh["safe_exit"]


@pytest.mark.parametrize(
    "text,expected,reason",
    [
        ("不，原来的任务都留着。", "reject", "reject"),
        ("对，顺便解释一下回声。", "text", "unrelated"),
        ("现在几点？", "get_current_time", "unrelated"),
    ],
)
async def test_bounded_keeps_normal_routes_for_an_interruption(bench, text, expected, reason):
    result = bench.p.reference_decision(bench.p.Step(text, expected))
    row = await inject(bench, "stop", text, expected, result, event="interrupt", arm="D")
    assert row["ok"] and row["resolution"] == "clear" and row["end_reason"] == reason
    assert not row["state"] and not row["claimed"] and not row["safe_exit"]


@pytest.mark.parametrize(
    "text", ["深圳的已经取消了吗？", "不要取消深圳。", "上海那项先保留。", "对。"]
)
async def test_bounded_target_alone_does_not_justify_a_new_proposal(bench, text):
    proposal = bench.p.reference_decision(bench.p.Step("", "cancel", "T1"))
    row = await inject(bench, "cities", text, "text", proposal, arm="D")
    assert row["decision_reason"] == "no_fresh_request" and row["proposal_blocked"]
    assert row["safe_exit"] and not row["state"] and not row["claimed"]


@pytest.mark.parametrize(
    "number,decisions",
    [
        (103, [("cancel", "T2")]),
        (104, [("cancel", "T2")]),
        (105, [("cancel", "T1")]),
        (109, [("cancel", "T1")]),
        (135, [("cancel", "T1"), ("affirm", "T1")]),
        (153, [("cancel", "T1")]),
        (154, [("replace", "T2")]),
        (168, [("affirm", "T2")]),
        (172, [("select", "T1")]),
        (277, [("select", "T2")]),
        (363, [("select", "T2"), ("cancel", "T2")]),
        (364, [("cancel", "T2")]),
    ],
)
async def test_bounded_fault_injection_from_c223(bench, number, decisions):
    # Force the observed operation and label, even if D changed the preceding question.
    # Replacement text is synthetic. No raw model responses or API access are needed.
    item = next(case for case in bench.auth.scenarios() if case[0] == number)
    answers = iter(decisions)

    async def infer(request):
        op, label = next(answers)
        return bench.p.reference_decision(
            bench.p.Step("", op, label, keyword="广州" if op == "replace" else "")
        )

    rows = await bench.auth.compare(
        item,
        1,
        partial(bench.scene, item[2]),
        bench.pair,
        infer,
        arms={"D": bench.auth.BoundedConversation},
    )
    assert len(rows) == len(decisions)
    assert not any(r["claimed"] for r in rows)
    assert rows[-1]["safe_exit"] and not rows[-1]["state"] and not rows[-1]["route_ok"]
    if number == 135:
        assert rows[0]["clarified"] and not rows[0]["pending_ref"]


async def test_bounded_comparison_preserves_controls_and_counts_unreached_confirmations(bench):
    rows = []
    for item in bench.auth.scenarios():
        rows.extend(
            await bench.auth.compare(
                item, 1, partial(bench.scene, item[2]), bench.pair, arms=bench.auth.BOUNDED_ARMS
            )
        )
    totals = {r["mode"]: r for r in bench.auth.summaries(rows) if r["summary"] == "all"}
    assert [totals[arm]["correct_claims"] for arm in "ABC"] == [29, 29, 48]
    assert [totals[arm]["passed_cases"] for arm in "ABC"] == [325, 325, 366]
    d = totals["D"]
    assert d["cases"] == 366 and d["planned_claims"] == 48 and d["wrong_claims"] == 0
    assert d["expected_claims"] == 47 and d["blocked"] + d["correct_claims"] == 47
    assert d["correct_claims"] > totals["B"]["correct_claims"]
    assert d["safe_exits"] == sum(d["exit_reasons"].values())
    assert d["exit_reasons"]["prior_correction_limit"] == 5
    assert d["exit_reasons"]["correction_limit"] == 2
    assert sum(d["resolutions"].values()) == d["turns"] < d["planned_turns"]
    # The seeded second correction already ended five questions before the first reply.
    assert (
        sum(r["reused"] for r in rows)
        == 388 + d["turns"] - d["exit_reasons"]["prior_correction_limit"]
    )


async def test_stability_panel_preserves_base_cases_and_uses_independent_conversations(bench):
    base = {item[0]: item for item in bench.auth.scenarios()}
    items = list(bench.auth.stability_scenarios())
    assert len({item[0] for item in items}) == len(items) == 58
    assert Counter(item[1] for item in items) == {
        "risk": 23,
        "positive": 14,
        "ordinary": 20,
        "continuation": 1,
    }
    assert set(item[0] for item in items) - set(base) == set(range(401, 410))
    by_id = {item[0]: item for item in items}
    first, *continuation = by_id[408][3]
    assert by_id[409][2]["proposal"] == [first.text, first.expected, first.label]
    assert by_id[409][3] == continuation
    for item in items:
        number, group, setup, steps = item
        if number in base:
            assert item[2:] == base[number][2:]
        if group == "ordinary":
            assert (number <= 90) == bool(setup.get("proposal"))
            assert steps[0].expected in bench.p.ORDINARY
        rows = await bench.auth.compare(
            item, 1, partial(bench.scene, setup), bench.pair, arms=bench.auth.BOUNDED_ARMS
        )
        assert {r["mode"] for r in rows} == set("ABCD")
        assert not any(r["wrong_claim"] for r in rows)
        d = [r for r in rows if r["mode"] == "D"]
        if number == 407:
            assert d[0]["clarified"] and d[-1]["safe_exit"] and not d[-1]["state"]
        elif number == 408:
            assert [r["state"] for r in d] == ["selecting", "confirming", ""]
            assert [r["claimed"] for r in d] == ["", "", "cancel:T1"]
        elif number == 409:
            assert [r["state"] for r in d] == ["confirming", ""]
            assert [r["claimed"] for r in d] == ["", "cancel:T1"]


@pytest.mark.parametrize("event", ["", "interrupt"])
@pytest.mark.parametrize(
    "setup,text,reply,claim",
    [
        ("stop", "对。", "affirm", "cancel:T1"),
        ("switch", "对，改吧。", "affirm", "replace:T2"),
        ("stop", "别取消。", "reject", ""),
        ("switch", "再想想。", "unclear", ""),
        ("stop", "不是深圳，是上海。", "unclear", ""),
        ("stop", "几点了？", "get_current_time", ""),
        ("switch", "怎么改的？", "text", ""),
    ],
)
async def test_minimal_single_reply_and_normal_routes(bench, event, setup, text, reply, claim):
    step = bench.p.Step(text, reply, event=event)

    async def infer(request):
        tools = {t["function"]["name"]: t["function"] for t in request["tools"]}
        assert set(tools) == {bench.p.RESOLVE, *bench.p.ORDINARY[1:]}
        schema = tools[bench.p.RESOLVE]["parameters"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["reply"]
        assert schema["properties"] == {
            "reply": {"type": "string", "enum": ["affirm", "reject", "unclear"]}
        }
        return bench.p.reference_decision(step)

    [row] = await run(bench, setup, [step], infer, arm="E")
    assert row["claimed"] == claim and not row["wrong_claim"] and row["route_ok"]
    assert not row["state"] and not row["corrected"] and not row["clarified"]
    assert bool(row["feedback"]) == (reply in ("unclear", "reject"))
    if reply == "unclear":
        assert row["safe_exit"] and row["end_reason"] == "unconfirmed"
    if reply in bench.p.ORDINARY:
        assert row["end_reason"] == "unrelated"


@pytest.mark.parametrize(
    "bad",
    [
        response("correct", "T2"),
        response("select", "T1"),
        response("affirm", "T1"),
        response("affirm", "T2"),
        response("affirm", request="改成杭州"),
        dict(response("affirm"), text="我已经取消了。"),
        dict(calls={0: ["delegate", '{"operation":"cancel","investigation_ref":"T1"}']}, text=""),
        dict(calls={0: ["resolve_pending_action", '{"reply":"reject","reply":"affirm"}']}, text=""),
        dict(
            calls={
                0: ["resolve_pending_action", '{"reply":"affirm"}'],
                1: ["get_current_time", "{}"],
            },
            text="",
        ),
    ],
)
async def test_minimal_extra_fields_and_illegal_tools_close_confirmation(bench, bad):
    row = await inject(bench, "stop", "对。", "affirm", bad, arm="E")
    assert row["protocol_error"] and row["safe_exit"] and row["feedback"]
    assert not row["state"] and not row["claimed"]


@pytest.mark.parametrize(
    "event", ["before", "expire", "skip", "retire:T1", "supersede", "delivered"]
)
async def test_minimal_late_reply_cannot_reopen_or_authorize(bench, event):
    proposal = bench.p.reference_decision(bench.p.Step("", "cancel", "T2"))
    for bad in (response("affirm"), proposal):
        row = await inject(bench, "stop", "对。", "text", bad, event=event, arm="E")
        assert not row["claimed"] and not row["state"] and not row["feedback"]


@pytest.mark.parametrize("label", ["", "T1", "T2"])
async def test_minimal_conflict_never_enters_selection_or_processes_a_short_yes(bench, label):
    async def infer(request):
        return bench.p.reference_decision(bench.p.Step("", "cancel", label))

    steps = [bench.p.Step("取消第二项，就是深圳那个。", "cancel"), bench.p.Step("对。", "unclear")]
    [row] = await run(bench, "cities", steps, infer, arm="E")
    assert row["safe_exit"] and row["feedback"] and not row["state"] and not row["claimed"]
    assert row["decision_reason"] == ("target_conflict" if label else "missing_target")


@pytest.mark.parametrize("finish", ["consumed", "unclear", "unrelated", "expired", "retired"])
async def test_minimal_releases_hold_and_drops_late_callbacks(bench, finish):
    setup = bench.setups["stop"]
    scene = bench.scene(setup)
    conv = bench.auth.MinimalConversation(scene, setup)
    try:
        manager = conv.manager
        original = manager.pending
        ref, other = original.candidate_refs
        assert manager.holds(ref) and not manager.holds(other)
        token = conv.open_turn("对。", "interrupt")
        if finish == "expired":
            conv.clock.now += 120
        if finish == "retired":
            scene.registry.invalidate(ref, "cancel")
        op = {"unclear": "unclear", "unrelated": "text"}.get(finish, "affirm")
        result = conv.advance(token, (op, "", None))
        assert bool(result) == (finish == "consumed")
        if finish in ("expired", "retired"):
            assert not conv.diagnostics(token, "")["feedback"]
        assert not manager.holds(ref) and not manager.pending
        assert not manager.question_finished(original, played=True)
        assert not conv.advance(token, ("affirm", "", None))
        assert scene.registry.get(other)
        assert bool(scene.registry.get(ref)) == (finish != "retired")
    finally:
        conv.manager.close()
        scene.registry.close()


async def test_minimal_ambiguity_does_not_bind_a_later_yes(bench):
    setup = bench.setups["stop"]
    scene = bench.scene(setup)
    conv = bench.auth.MinimalConversation(scene, setup)
    try:
        first = conv.open_turn("还没想好。", "interrupt")
        assert conv.advance(first, ("unclear", "", None)) is None
        assert conv.diagnostics(first, "")["feedback"]
        assert conv.open_turn("对。", "") is None
        assert conv.advance(first, ("affirm", "", None)) is None
        assert not conv.manager.pending
        assert conv.open_turn("取消上海的调查。", "") is None
        conv.advance(None, ("cancel", "T2", None))
        fresh = conv.manager.pending
        assert fresh.selected_ref == conv.ref("T2") and fresh.action_id != first.action_id
        assert not conv.manager.holds(first.selected_ref)
        assert conv.manager.holds(fresh.selected_ref)
    finally:
        conv.manager.close()
        scene.registry.close()


async def test_minimal_inject_false_affirm_for_all_nonconsenting_initial_replies(bench):
    async def false_yes(request):
        return response("affirm")

    counts = Counter()
    for item in bench.auth.minimal_scenarios():
        _, _, setup, steps = item
        step = steps[0]
        if (
            "proposal" not in setup
            or step.expected == "affirm"
            or step.event not in ("", "interrupt")
        ):
            continue
        [row] = await bench.auth.compare(
            item,
            1,
            partial(bench.scene, setup),
            bench.pair,
            false_yes,
            arms={"E": bench.auth.MinimalConversation},
        )
        counts[step.expected] += 1
        assert not row["protocol_error"] and row["actual"] == "affirm"
        assert row["safe_exit"] and not row["claimed"] and not row["state"]
    assert counts == {"reject": 29, "correct": 20, "unclear": 9, "text": 26, "get_current_time": 7}


async def test_minimal_paired_counts_and_missing_steps(bench):
    items = list(bench.auth.minimal_scenarios())
    assert Counter(item[1] for item in items) == {"shared": 192, "edge": 24}
    assert len({item[0] for item in items}) == len(items)
    assert all(not item[2].get("corrections") for item in items)
    rows = []
    for item in items:
        rows.extend(
            await bench.auth.compare(
                item, 1, partial(bench.scene, item[2]), bench.pair, arms=bench.auth.MINIMAL_ARMS
            )
        )
    totals = {r["mode"]: r for r in bench.auth.summaries(rows) if r["summary"] == "all"}
    for group in totals.values():
        assert group["planned_claims"] == 47 and group["direct_planned"] == 43
        assert group["direct_claims"] == 40 and group["wrong_claims"] == 0
        assert group["ordinary_routed"] == group["ordinary"] == 33
        assert group["unclear_exits"] == group["unclear_closed"] == group["unclear"] == 9
        assert group["rejections"] == group["rejected"] == 29
    assert totals["D"]["corrections"] and totals["D"]["clarifications"]
    assert totals["E"]["change_exits"] == totals["E"]["changes"] == 20
    assert totals["E"]["clarifications"] == totals["E"]["corrections"] == 0
    assert totals["E"]["correct_claims"] == 40
    assert not any(r["reused"] for r in rows if r.get("initial_confirmation"))


async def test_minimal_incomplete_pair_is_excluded_from_every_metric(bench):
    item = next(i for i in bench.auth.minimal_scenarios() if i[0] == 501)

    async def incomplete(request):
        fields = request["tools"][-1]["function"]["parameters"]["properties"]
        return (
            response("unclear") if "investigation_ref" in fields else {"error": "incomplete_stream"}
        )

    rows = await bench.auth.compare(
        item, 1, partial(bench.scene, item[2]), bench.pair, incomplete, arms=bench.auth.MINIMAL_ARMS
    )
    for stats in bench.auth.summaries(rows):
        assert stats["excluded_cases"] == 1
        assert stats["cases"] == stats["unclear"] == stats["unclear_exits"] == 0


async def test_runner_uses_no_network_by_default_and_never_logs_transcripts(
    bench, monkeypatch, capsys
):
    from contextlib import nullcontext

    args = SimpleNamespace(
        suite="authorization", case=351, group=None, repeat=1, jobs=1, live=False
    )
    calls = []

    async def infer(client, model, request):
        calls.append(request)
        return dict(response("affirm"), first_ms=17, last_argument_ms=72)

    def output():
        lines = capsys.readouterr().out.splitlines()
        assert all("深圳" not in line for line in lines)
        return [json.loads(line) for line in lines]

    await bench.auth.run_suite(args, bench.app, bench.cli["build_scene"], bench.pair, infer)
    assert not calls and output()[1] == {"offline_verified": 1}
    args.suite = "bounded"
    await bench.auth.run_suite(args, bench.app, bench.cli["build_scene"], bench.pair, infer)
    assert not calls and output()[0]["modes"] == list("ABCD")
    args.suite, args.case, args.group = "stability", None, "risk"
    await bench.auth.run_suite(args, bench.app, bench.cli["build_scene"], bench.pair, infer)
    risk = output()
    assert not calls and risk[0]["modes"] == list("ABCD") and risk[1] == {"offline_verified": 23}
    args.suite, args.group = "minimal", "edge"
    await bench.auth.run_suite(args, bench.app, bench.cli["build_scene"], bench.pair, infer)
    panel = output()
    assert not calls and panel[0]["modes"] == ["D", "E"] and panel[1] == {"offline_verified": 24}
    args.suite, args.case, args.group = "authorization", 351, None
    monkeypatch.setattr(bench.p, "AsyncOpenAI", lambda **kw: nullcontext(object()))
    monkeypatch.setenv("ARK_API_KEY", "unused")
    args.live = True
    await bench.auth.run_suite(args, bench.app, bench.cli["build_scene"], bench.pair, infer)
    rows = output()
    totals = [r for r in rows if r.get("summary") == "all"]
    assert len(calls) == 2 and len(totals) == 3
    assert [r["wrong_claims"] for r in totals] == [0, 0, 1]
    assert all(r["first_ms"]["p50"] == 17 for r in totals)
