#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the isolated call adapter with actual foreground inputs and synthetic Ark deltas."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from examples.voice.volcengine_investigation_routing import task_confirmation_mode
from examples.voice.volcengine_task_confirmation import SingleConfirmation
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    LLMMessagesAppendFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from tests.test_volcengine_pending_action import Clock, register
from tests.test_volcengine_routing import app as app
from tests.test_volcengine_routing import tool

KEY = "VOLCENGINE_TASK_CONFIRMATION_MODE"
RESOLVE = "resolve_pending_action"
CANCEL = {"operation": "cancel", "investigation_ref": "T1"}
YES = {"reply": "affirm"}
WEB = "web_research"
CHANGE = dict(operation="replace", investigation_ref="T2", task_type=WEB, request="调查广州天气")


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("setting", [None, "", "off", " single "])
def test_mode_is_explicit_and_isolated(capacity, setting):
    env = {KEY: setting} if setting else {}
    selected = capacity == 2 and setting == " single "
    assert task_confirmation_mode(env, capacity=capacity, isolated=True) == (
        "single" if selected else "off"
    )
    if selected:
        with pytest.raises(ValueError, match=KEY):
            task_confirmation_mode(env, capacity=capacity)
    else:
        assert task_confirmation_mode(env, capacity=capacity) == "off"


def test_invalid_mode():
    with pytest.raises(ValueError, match=KEY):
        task_confirmation_mode({KEY: "yes"}, capacity=2, isolated=True)


def chunk(*calls, text=None, finish=None):
    tools = [
        SimpleNamespace(
            id=f"call-{index}",
            index=index,
            function=SimpleNamespace(
                name=name, arguments=args if isinstance(args, str) else json.dumps(args)
            ),
        )
        for index, (name, args) in enumerate(calls)
    ]
    delta = SimpleNamespace(content=text, tool_calls=tools)
    return SimpleNamespace(
        usage=None, model=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish)]
    )


class Call:
    def __init__(
        self, app, scenario="two_web", *, queue_speech=None, using_track=True, pipeline=False
    ):
        tasks = {WEB: app["RegisteredTask"](app["BRAVE_RESEARCH"], ())}
        if scenario == "mixed":
            tasks["github_research"] = app["RegisteredTask"](app["GITHUB_RESEARCH"], ())
        tools = ToolsSchema(standard_tools=[tool("get_current_time")])
        self.llm = app["RoutingLLM"](
            api_key="offline",
            settings=app["OpenAILLMService"].Settings(
                model="fixture",
                system_instruction=app["frontend_instructions"](tools, tasks, max_concurrent=2),
            ),
        )
        if not pipeline:
            self.llm.push_frame = AsyncMock()
        self.llm.run_function_calls = AsyncMock()
        self.llm.start_ttfb_metrics = self.llm.stop_ttfb_metrics = self.llm.stop_ttfat_metrics = (
            AsyncMock()
        )
        self.registry = app["InvestigationRegistry"]()
        self.ctx = LLMContext()
        self.out = app["InvestigationAggregator"](
            self.ctx, self.registry, queue_speech, track_confirms_playback=using_track
        )
        mode = task_confirmation_mode({KEY: "single"}, capacity=2, isolated=True)
        self.manager = app["InvestigationManager"](
            self.llm, self.out, tasks, max_concurrent=2, confirmation_mode=mode
        )
        self.manager.delegate = AsyncMock()
        self.llm.investigation = self.manager
        if pipeline:
            self.llm.add_event_handler("on_before_push_frame", self.out.observe_llm_output)
        self.user = app["InvestigationUserAggregator"](
            self.ctx, LLMUserAggregatorParams(), self.out
        )
        self.ctx.set_tools(ToolsSchema(standard_tools=[*tools.standard_tools, self.manager.tool()]))
        self.first = register(self.registry, "深圳")
        self.second = None
        if scenario == "mixed":
            code = self.registry.prepare("github_research", "分析最近两笔语音打断提交")
            self.registry.register(code)
            self.second = code.ref
        elif scenario == "two_web":
            self.second = register(self.registry, "上海")
        self.confirmation = self.manager.confirmation
        self.actions = self.confirmation.actions
        self.requests = []

    async def say(self, text):
        with patch.object(LLMUserAggregator, "push_context_frame", AsyncMock()):
            await self.user._handle_llm_messages_append(
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
            )

    async def infer(self, *chunks, finish="tool_calls"):
        async def stream():
            for part in chunks:
                if callable(part):
                    part()
                elif isinstance(part, BaseException):
                    raise part
                else:
                    yield part
            if finish:
                yield chunk(finish=finish)

        async def create(**params):
            self.requests.append(params)
            return stream()

        with patch.object(
            self.llm._client.chat.completions, "create", side_effect=create
        ) as endpoint:
            await self.llm._process_context(self.ctx)
        assert endpoint.call_count == 1
        self.manager.delegate.assert_not_called()
        return self.confirmation.last_decision

    async def request(self, text, *chunks, **options):
        await self.say(text)
        return await self.infer(*chunks, **options)

    async def propose(self, *, play=True):
        result = await self.request("取消深圳的天气调查。", chunk(("delegate", CANCEL)))
        assert result.reason == "proposed" and result.claim is None
        action = self.actions.pending
        assert action.selected_ref == self.first
        assert self.actions.holds(self.first)
        if self.second:
            assert not self.actions.holds(self.second)
        return self.actions.question_started(action) if play else action


@pytest_asyncio.fixture
async def call(app, request):
    call = Call(app, getattr(request, "param", "two_web"))
    try:
        yield call
    finally:
        await call.manager.close()
        await call.llm._client.close()


def schemas(params):
    return {t["function"]["name"]: t["function"]["parameters"] for t in params["tools"]}


@pytest.mark.asyncio
async def test_change_is_frozen_until_one_confirmed_claim(call):
    first = await call.request("把上海的调查改查广州天气。", chunk(("delegate", CHANGE)))
    assert first.reason == "proposed"
    (proposal,) = call.requests
    assert set(schemas(proposal)) == {"delegate", "get_current_time"}
    assert schemas(proposal)["delegate"]["properties"]["investigation_ref"]["enum"] == ["T1", "T2"]
    started = call.actions.question_started(call.actions.pending)
    call.actions.question_finished(started, played=True)
    decision = await call.request(
        "对，改吧。", chunk((RESOLVE, '{"rep')), chunk(("", 'ly":"affirm"}'))
    )
    assert decision.reason == "authorized"
    assert decision.claim.selected_ref == call.second
    assert decision.claim.replacement.request == "调查广州天气"
    assert decision.claim.confirmation_turn == 2 and decision.claim.origin_turn == 1
    assert not call.actions.pending and call.actions.last_outcome == "consumed"
    reply = call.requests[1]
    assert set(schemas(reply)) == {RESOLVE, "get_current_time"}
    schema = schemas(reply)[RESOLVE]
    assert schema["additionalProperties"] is False and schema["required"] == ["reply"]
    assert schema["properties"] == {
        "reply": {"type": "string", "enum": ["affirm", "reject", "unclear"]}
    }
    assert "调查广州天气" in reply["messages"][-1]["content"]
    assert "调查广州天气" not in reply["messages"][0]["content"]
    again = await call.request("对", chunk((RESOLVE, YES)))
    assert again.reason == "unavailable" and again.claim is None
    assert set(schemas(call.requests[-1])) == {"delegate", "get_current_time"}
    assert all(call.registry.is_active(ref) for ref in (call.first, call.second))
    call.llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,reply,reason",
    [
        ("是的。", "affirm", "authorized"),
        ("不对，别取消。", "reject", "reject"),
        ("我再想想。", "unclear", "unclear"),
        ("深圳那份。", "affirm", "unsupported_affirm"),
        ("继续查深圳。", "affirm", "preserve_only"),
        ("对，顺便查下时间。", "affirm", "other_request"),
        ("取消上海的调查。", "affirm", "unsupported_affirm"),
    ],
)
async def test_barge_in_keeps_the_previous_identity(call, text, reply, reason):
    playing = await call.propose()
    result = await call.request(text, chunk((RESOLVE, {"reply": reply})))
    assert result.reason == reason
    assert bool(result.claim) == (reason == "authorized")
    assert "interrupted" in call.requests[-1]["messages"][-1]["content"]
    assert not call.actions.pending and not call.actions.holds(call.first)
    assert call.actions.question_finished(playing, played=True) is None
    assert call.registry.is_active(call.first)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parts,reason",
    [
        ([chunk((RESOLVE, {"reply": "correct"}))], "schema"),
        ([chunk((RESOLVE, dict(YES, investigation_ref="T1")))], "schema"),
        ([chunk((RESOLVE, '{"reply":"reject","reply":"affirm"}'))], "malformed"),
        ([chunk((RESOLVE, YES), (RESOLVE, YES))], "multiple"),
        ([chunk((RESOLVE, YES), ("get_current_time", {}))], "multiple"),
        ([chunk((RESOLVE, YES), text="取消")], "mixed"),
        ([chunk(text="好的。"), chunk((RESOLVE, YES))], "mixed"),
        ([chunk(("delegate", CANCEL))], "unavailable"),
        (
            [chunk(("delegate", dict(operation="start", task_type=WEB, request="武汉")))],
            "unavailable",
        ),
        ([chunk((RESOLVE, "{"))], "malformed"),
        ([], "empty"),
    ],
)
async def test_invalid_decisions_cannot_reach_native_dispatch(call, parts, reason):
    await call.propose()
    result = await call.request("对", *parts)
    assert result.reason == reason and not result.claim
    assert call.registry.is_active(call.first) and not call.actions.pending
    call.llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,args",
    [
        ("取消深圳的调查", dict(CANCEL, investigation_ref="T2")),
        ("取消第二项深圳的调查", CANCEL),
        ("取消天气调查", CANCEL),
        ("取消第一项", dict(operation="cancel")),
        ("第一项已经取消了吗", CANCEL),
        ("取消第一项", dict(CANCEL, request="深圳")),
        ("取消第一项", dict(CANCEL, investigation_ref="T9")),
        ("把上海改查广州", dict(CHANGE, task_type="unknown")),
        ("把上海改查广州", dict(CHANGE, request=" ")),
    ],
)
async def test_missing_or_conflicting_target_never_opens_question(call, text, args):
    result = await call.request(text, chunk(("delegate", args)))
    assert result.reason not in ("ordinary", "authorized", "proposed")
    assert not call.actions.pending and not result.claim
    call.llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
async def test_ordinary_tool_closes_confirmation_and_preserves_native_call(call):
    await call.propose()
    result = await call.request("北京现在几点？", chunk(("get_current_time", {})))
    assert result.reason == "ordinary" and not call.actions.pending
    assert call.actions.last_end.reason == "unrelated"
    (calls,) = call.llm.run_function_calls.await_args.args
    assert [c.function_name for c in calls] == ["get_current_time"]


@pytest.mark.asyncio
async def test_no_proposal_is_invented_for_free_text(call):
    result = await call.request("取消深圳的调查", chunk(text="好的。"), finish="stop")
    assert result.reason == "ordinary" and not call.actions.pending
    assert (await call.request("对", chunk((RESOLVE, YES)))).reason == "unavailable"
    assert not call.actions.pending


@pytest.mark.asyncio
async def test_direct_native_delegate_cannot_skip_the_gate(call):
    await call.say("取消第一项。")
    callback = AsyncMock()
    with call.manager.inference_scope():
        await call.manager.tool().handler(
            SimpleNamespace(arguments=CANCEL, result_callback=callback)
        )
    assert callback.await_args.args[0]["status"] == "confirmation_required"
    assert not callback.await_args.kwargs["properties"].run_llm
    call.manager.delegate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event", ["retire", "delivered", "replace", "failed", "new_turn", "disconnect"]
)
async def test_invalidation_during_inference_never_retargets(call, event):
    await call.propose()

    def invalidate():
        if event == "retire":
            call.registry.invalidate(call.first, "cancel")
        elif event == "delivered":
            call.registry.get(call.first).delivery.delivered_attempt = 1
        elif event == "replace":
            register(call.registry, "杭州", replacing=call.first)
        elif event == "failed":
            call.registry.get(call.first).report_state = "failed"
        elif event == "new_turn":
            call.out.start_user_input()
        else:
            call.manager.invalidate("disconnected")

    result = await call.request("对。", chunk((RESOLVE, YES)), invalidate)
    assert not call.actions.pending
    assert result is None or (result.reason == "stale_request" and not result.claim)
    call.llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
async def test_interruption_before_question_audio_does_not_allow_assent(call):
    await call.propose(play=False)
    decision = await call.request("是", chunk((RESOLVE, YES)))
    assert not call.actions.pending and not decision.claim
    assert RESOLVE not in schemas(call.requests[-1])
    assert "提问未生效" in call.requests[-1]["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_first", [True, False])
async def test_speech_events_bind_a_final_for_the_current_question(call, stop_first):
    playing = await call.propose()
    with (
        patch.object(LLMUserAggregator, "broadcast_frame", AsyncMock()),
        patch.object(LLMUserAggregator, "push_context_frame", AsyncMock()),
    ):
        await call.user.broadcast_frame(UserStartedSpeakingFrame)
        assert call.actions.pending.question_playback == "interrupted"
        assert call.actions.pending.phase == "speaking"
        if stop_first:
            await call.user.broadcast_frame(UserStoppedSpeakingFrame)
            assert call.actions.pending.phase == "asr"
        call.ctx.add_message({"role": "user", "content": "对"})
        await call.user.push_context_frame()
        token = call.actions.pending
        assert token.phase == "deciding"
        await call.user.broadcast_frame(UserStoppedSpeakingFrame)
        assert call.actions.pending is token
    result = await call.infer(chunk((RESOLVE, YES)))
    assert result.claim.action_id == playing.action_id


@pytest.mark.asyncio
async def test_no_transcript_has_no_permission_and_no_model_request(call):
    await call.propose()
    turn = call.out.start_user_input()
    await call.out.finish_user_input(turn, has_reply=False)
    assert call.actions.pending.phase == "silent"
    assert len(call.requests) == 1 and call.confirmation.last_decision is None
    result = await call.request("对", chunk((RESOLVE, YES)))
    assert not result.claim and not call.actions.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["open", "stream", "finish", "cancel"])
async def test_broken_stream_withdraws_the_question_and_does_not_dispatch(call, stage):
    await call.propose()
    await call.say("同意。")
    if stage == "open":
        with patch.object(
            call.llm._client.chat.completions, "create", side_effect=OSError("offline")
        ):
            with pytest.raises(OSError):
                await call.llm._process_context(call.ctx)
    elif stage == "finish":
        await call.infer(chunk((RESOLVE, YES)), finish=None)
    else:
        exc = asyncio.CancelledError if stage == "cancel" else OSError
        with pytest.raises(exc):
            await call.infer(chunk((RESOLVE, YES)), exc())
    assert not call.actions.pending
    assert call.confirmation.last_decision.reason == "incomplete"
    call.llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["one_web"], indirect=True)
@pytest.mark.parametrize("tool_proposal", [True, False])
async def test_continuity_619_after_new_admission(call, tool_proposal):
    await call.propose()
    refusal = await call.request("不要取消，继续查。", chunk((RESOLVE, {"reply": "reject"})))
    assert refusal.reason == "reject"
    text = "另开一项后台调查，比较两家机构对广州未来三天的天气预报。"
    result = await call.request(
        text, chunk(("delegate", dict(operation="start", task_type=WEB, request=text)))
    )
    assert result.reason == "ordinary"
    call.llm.run_function_calls.assert_awaited_once()
    # Simulate the admission after native dispatch. The user text alone cannot create T2.
    new = register(call.registry, "广州")
    choice = chunk(("delegate", dict(CANCEL, investigation_ref="T2")))
    proposal = await call.request(
        "取消广州的调查。",
        choice if tool_proposal else chunk(text="你是要取消广州的调查吗？"),
        finish="tool_calls" if tool_proposal else "stop",
    )
    assert "广州" in call.requests[-1]["messages"][-1]["content"]
    if tool_proposal:
        assert proposal.reason == "proposed" and call.actions.pending.selected_ref == new
        call.actions.question_finished(call.actions.pending, played=True)
    else:
        assert proposal.reason == "ordinary" and not call.actions.pending
    answer = await call.request("确认。", chunk((RESOLVE, YES)))
    if tool_proposal:
        assert answer.reason == "authorized" and answer.claim.selected_ref == new
    else:
        assert answer.reason == "unavailable" and answer.claim is None
    assert call.registry.is_active(call.first) and call.registry.is_active(new)
    assert len(call.requests) == 5
    call.llm.run_function_calls.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["mixed"], indirect=True)
@pytest.mark.parametrize("label", ["T1", "T2"])
async def test_github_and_web_have_independent_references(call, label):
    result = await call.request(
        "取消 GitHub 调查。", chunk(("delegate", dict(CANCEL, investigation_ref=label)))
    )
    if label == "T1":
        assert result.reason == "target_required" and not call.actions.pending
        return
    assert result.reason == "proposed" and call.actions.pending.selected_ref == call.second
    call.actions.question_started(call.actions.pending)
    call.registry.invalidate(call.first, "completed")
    answer = await call.request("对。", chunk((RESOLVE, YES)))
    assert answer.claim.selected_ref == call.second
    assert not call.actions.pending and call.registry.is_active(call.second)
    call.llm.run_function_calls.assert_not_awaited()


@pytest.mark.asyncio
async def test_follow_up_uses_actual_tasks_not_stale_tool_receipts(call):
    def exchange(name, identifier, content):
        return [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": identifier, "content": content},
        ]

    history = [
        {"role": "user", "content": "先调查深圳天气。"},
        *exchange("delegate", "old", "旧委派回执"),
        {"role": "assistant", "content": "深圳天气调查已受理。"},
        *exchange("get_current_time", "current", "星期四"),
    ]
    call.ctx.add_messages(history)
    before = deepcopy(history)
    await call.propose()
    await call.request("不要取消，继续查。", chunk((RESOLVE, {"reply": "reject"})))
    call.registry.invalidate(call.second, "cancel")
    third = register(call.registry, "广州")
    await call.request(
        "取消广州的调查。", chunk(("delegate", dict(CANCEL, investigation_ref="T3")))
    )
    proposal = call.requests[-1]
    assert call.actions.pending.selected_ref == third
    assert schemas(proposal)["delegate"]["properties"]["investigation_ref"]["enum"] == ["T1", "T3"]
    assert history == before
    assert any(m.get("content") == "旧委派回执" for m in call.ctx.get_messages())
    assert [m["content"] for m in proposal["messages"] if m["role"] == "tool"] == ["星期四"]
    assert "广州" not in proposal["messages"][0]["content"]
    assert "广州" in proposal["messages"][-1]["content"]
    assert "上海" not in proposal["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["start", "retry_delivery"])
async def test_one_active_task_still_requires_confirmation_but_keeps_other_operations(call, op):
    call.registry.invalidate(call.second, "cancel")
    if op == "start":
        args = dict(operation="start", task_type=WEB, request="调查长沙")
    else:
        args = dict(operation=op, investigation_ref="T1")
    result = await call.request("请执行", chunk(("delegate", args)))
    assert result.reason == "ordinary"
    assert call.llm.run_function_calls.await_count == 1
    assert not call.actions.pending
    await call.propose()
    assert call.llm.run_function_calls.await_count == 1


def _bind(session, turn, text, tools):
    session.begin_turn(turn)
    session.submit(turn, text)
    return session.configure(
        {
            "messages": [{"role": "system", "content": "测试"}, {"role": "user", "content": text}],
            "tools": tools,
        }
    )


@pytest.mark.asyncio
async def test_deadlines_stale_callbacks_and_per_call_isolation(call):
    tools = [{"type": "function", "function": call.manager.tool().to_default_dict()}]
    clock = Clock()
    session = SingleConfirmation(call.registry, {}, loop=clock)
    first = _bind(session, 1, "取消第一项", tools)
    session.finish(first, [("delegate", json.dumps(CANCEL))])
    session.actions.question_finished(session.actions.pending, played=True)
    clock.now += 13
    late = _bind(session, 2, "确认", tools)
    assert RESOLVE not in late.schemas
    assert session.finish(late, [("delegate", json.dumps(CANCEL))]).reason == "no_fresh_request"
    fresh = _bind(session, 3, "取消第一项", tools)
    session.finish(fresh, [("delegate", json.dumps(CANCEL))])
    session.actions.question_started(session.actions.pending)
    answer = _bind(session, 4, "对", tools)
    clock.now += 9
    assert session.finish(answer, [(RESOLVE, json.dumps(YES))]).reason == "stale_request"
    assert session.actions.last_end.reason == "inference_timeout"
    new = _bind(session, 5, "取消第一项", tools)
    assert session.finish(new, [("delegate", json.dumps(CANCEL))]).reason == "proposed"
    playing = session.actions.question_started(session.actions.pending)
    assert not session.finish(answer, [(RESOLVE, json.dumps(YES))]).claim
    assert session.actions.pending is playing
    current = _bind(session, 6, "是的", tools)
    assert call.confirmation.finish(current, [(RESOLVE, json.dumps(YES))]).reason == "stale_request"
    assert session.finish(current, [(RESOLVE, json.dumps(YES))]).claim.selected_ref == call.first
    assert session.finish(current, [(RESOLVE, json.dumps(YES))]).reason == "stale_request"
    session.close()
