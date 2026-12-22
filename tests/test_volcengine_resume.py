#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Replay GitHub pre-delegation interruptions through real tracker and manager boundaries."""

import asyncio
import json
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from examples.voice.volcengine_delegation_coordinator import DelegationCoordinator
from examples.voice.volcengine_github_research import coordination_choices, coordination_target
from examples.voice.volcengine_intent_arbitration import ArbitrationObserver, ArbitrationSettings
from examples.voice.volcengine_investigation_harness import InvestigationConclusion
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from tests.test_volcengine_targets import ROWS, A, B, Call
from tests.volcengine_frames import end_reply, output_frame

pytestmark = pytest.mark.asyncio
SOURCE = {"owner": "org", "repo": "project"}
QUESTION = "帮我深入分析一下最近第二笔提交。"
ASIDE = "对了，现在上海几点了？"


def setup(monkeypatch, mode="resume", *, queue_speech=None):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    monkeypatch.setenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", mode)
    call = Call(queue_speech=queue_speech)
    t = call.out.tracker
    t.observer = Mock()
    call.parent = object()
    c = t.coordinator = DelegationCoordinator.from_env(
        t.session, "github_research", "list_commits", coordination_choices, coordination_target
    )
    if c:
        c.on_resume = Mock(
            side_effect=lambda w, target: call.manager.resume(call.parent, w, target)
        )
    return call, c


async def interrupt(call, original=QUESTION, incoming=ASIDE):
    await call.say(original)
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    with call.manager.inference_scope():
        await call.out.observe_llm_output(
            None,
            FunctionCallsStartedFrame([FunctionCallFromLLM("list_commits", "list", SOURCE, None)]),
        )
    await call.say(incoming)


async def lookup(call, rows=ROWS, arguments=SOURCE, followup=False):
    with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
        await call.out.process_frame(
            FunctionCallResultFrame(
                "list_commits",
                "list",
                arguments,
                json.dumps(rows),
                properties=FunctionCallResultProperties(run_llm=followup),
            ),
            FrameDirection.DOWNSTREAM,
        )


async def answer(call):
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    with call.manager.inference_scope():
        await call.out.observe_llm_output(None, LLMTextFrame("现在是两点。"))


@pytest.mark.parametrize("order", list(permutations(("lookup", "answer", "decision"))))
async def test_resume_admits_once_when_all_signals_arrive(monkeypatch, order):
    call, c = setup(monkeypatch)
    await interrupt(call)
    w = c.window
    for step in order:
        assert call.manager.registry.current is None
        if step == "lookup":
            await lookup(call)
        elif step == "answer":
            await answer(call)
        else:
            c.arbitration(1, 2, "decision", "CONTINUE")
    task = call.manager.registry.current
    assert task.version == w.intent.resumed_version == 1
    assert task.origin_turn == 2 and task.resumed_from == 1
    assert call.out.tracker.pending is None and c.counts["resume_accepted"] == 1
    assert w.intent.proposed is None
    await task.task
    call.worker.run.assert_awaited_once()
    parent, request = call.worker.run.await_args.args
    assert parent is call.parent and QUESTION in request and f"org/project，目标提交 {B}" in request
    assert ASIDE not in request and A not in request
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert call.manager.resume(parent, w, c.last_plan.target) == "stale"
    assert (
        await call.delegate(request="重复委派", operation="replace") == "investigation_in_progress"
    )
    assert call.manager.registry.current is task
    call.worker.run.assert_awaited_once()


@pytest.mark.parametrize("mode", ["observe", "off", "enforce", "invalid"])
async def test_unarmed_modes_never_start_a_worker(monkeypatch, mode):
    call, c = setup(monkeypatch, mode)
    await interrupt(call)
    await lookup(call)
    await answer(call)
    if mode == "observe":
        intent = c.window.intent
        c.arbitration(1, 2, "decision", "CONTINUE")
        assert intent.proposed == "RESUME" and intent.resumed_version is None
        c.on_resume.assert_not_called()
    else:
        assert c is None
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("decision", ["AUGMENT", "CANCEL", "REPLACE", "CLARIFY", "NO_ACTION"])
async def test_other_plans_cannot_execute_or_reappear_on_later_aside(monkeypatch, decision):
    call, c = setup(monkeypatch)
    await interrupt(call, incoming="改查第一笔")
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", decision)
    assert c.last_plan.action != "RESUME"
    await call.say(ASIDE)
    await answer(call)
    c.arbitration(1, 3, "decision", "CONTINUE")
    c.on_resume.assert_not_called()
    assert call.manager.registry.current is None


@pytest.mark.parametrize(
    "original,incoming",
    [
        ("列出第二笔提交", ASIDE),
        ("不用分析第二笔提交", ASIDE),
        (QUESTION, "算了，不用查了"),
        (QUESTION, "不查了"),
        (QUESTION, "换仓库看看 other/project"),
        (QUESTION, "改为最新提交"),
        (QUESTION, "改成第一笔"),
        (QUESTION, "还是第二笔吧"),
        ("分析那一笔", ASIDE),
        ("分析第九笔", ASIDE),
        ("分析 other/repo 第二笔", ASIDE),
        ("比较这两笔提交", ASIDE),
    ],
)
async def test_mistaken_continue_is_insufficient(monkeypatch, original, incoming):
    call, c = setup(monkeypatch)
    await interrupt(call, original, incoming)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert call.manager.registry.current is None
    assert c.last_plan.action == "CLARIFY" or c.counts["resume_unverified"] == 1


@pytest.mark.parametrize(
    "event",
    [
        "new_speech",
        "disconnect",
        "cancel",
        "deadline",
        "error",
        "timeout",
        "changed",
        "clarification",
        "different_order",
        "superseded",
    ],
)
async def test_newer_state_fences_late_authorization(monkeypatch, event):
    call, c = setup(monkeypatch)
    await interrupt(call)
    await lookup(call)
    await answer(call)
    w = c.window
    if event == "new_speech":
        call.out.start_user_input()
    elif event == "disconnect":
        call.manager.invalidate("disconnected")
    elif event == "cancel":
        call.manager.invalidate("cancel")
    elif event == "deadline":
        w.deadline = 0
    elif event in ("error", "timeout"):
        c.arbitration(1, 2, event, "-")
    elif event == "changed":
        w.intent.revision += 1
    elif event == "clarification":
        call.manager.targets["github_research"].clarify("ambiguous")
    elif event == "different_order":
        call.manager.targets["github_research"].present(coordination_choices(SOURCE, ROWS[1::-1]))
    elif event == "superseded":
        call.out.tracker.clarify()
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert call.manager.registry.current is None
    assert w.intent.resumed_version is None
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("accepted_first", [False, True])
async def test_normal_acceptance_wins_in_either_order(monkeypatch, accepted_first):
    call, c = setup(monkeypatch)
    await interrupt(call)
    await lookup(call)
    if not accepted_first:
        c.arbitration(1, 2, "decision", "CONTINUE")
    assert await call.delegate(request="分析 org/project " + B, target_ids=[B]) == "delegated"
    if accepted_first:
        c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.last_plan.action == "KEEP"
    assert call.manager.registry.current.resumed_from is None
    c.on_resume.assert_not_called()
    call.worker.run.assert_awaited_once()


@pytest.mark.parametrize("stage", ["running", "queued", "started_running", "delivered"])
async def test_protect_another_investigation_through_delivery(monkeypatch, stage):
    call, c = setup(monkeypatch, queue_speech=AsyncMock())
    call.out.queue_frame = AsyncMock()
    done = asyncio.Event()

    async def run(*args, emit, version, **kwargs):
        if version == 1:
            if stage != "running":
                await emit(InvestigationConclusion("原结论", spoken_text="原结论。"))
            if stage in ("running", "started_running"):
                await done.wait()

    call.worker.run.side_effect = run
    await call.say("先调查另外一个问题")
    assert await call.delegate() == "delegated"
    prior = call.manager.registry.current
    try:
        await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
        await end_reply(call.out)
        if stage in ("delivered", "started_running"):
            report = call.out.queue_frame.await_args.args[0]
            assert await call.out.accept_speech(report)
            report.metadata["audio_playback"].mark_started()
            assert prior.delivery.delivered
        if stage == "queued":
            assert prior.execution_done and not prior.delivery.delivered
            call.out.queue_frame.assert_awaited_once()
        await interrupt(call)
        await lookup(call)
        await answer(call)
        c.arbitration(2, 3, "decision", "CONTINUE")
        if stage == "delivered":
            assert call.manager.registry.current.version == 2
            await call.manager.registry.current.task
            assert call.worker.run.await_count == 2
        else:
            assert call.manager.registry.current is prior
            assert c.counts["resume_occupied"] == 1
            call.frontend.cancel_task.assert_not_called()
            call.worker.run.assert_awaited_once()
    finally:
        done.set()
        await prior.task


async def test_failure_to_schedule_does_not_mark_accepted_or_change_version(monkeypatch):
    call, c = setup(monkeypatch)
    await interrupt(call)
    await lookup(call)
    await answer(call)
    intent = c.window.intent
    schedule = call.frontend.create_task
    call.frontend.create_task = Mock(side_effect=RuntimeError("closed"))
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.counts["resume_failed"] == 1 and call.manager.registry.current is None
    assert intent.resumed_version is intent.proposed is None
    call.frontend.create_task = schedule
    assert await call.delegate() == "delegated"
    assert call.manager.registry.current.version == 1


async def test_real_observer_after_foreground_and_held_speech(monkeypatch):
    queue_speech = AsyncMock()
    call, c = setup(monkeypatch, queue_speech=queue_speech)
    observer = call.out.tracker.observer = ArbitrationObserver(
        call.frontend, AsyncMock(), "model", ArbitrationSettings(), c.session
    )
    observer.on_result = c.arbitration
    gate = asyncio.Event()

    async def classify(**kwargs):
        await gate.wait()
        raw = '{"old":"INVESTIGATE","decision":"CONTINUE","quote":""}'
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))],
            usage=None,
        )

    async def finish(*args, emit, **kwargs):
        await emit(InvestigationConclusion("结论", spoken_text="结论"))

    observer.client.chat.completions.create.side_effect = classify
    call.worker.run.side_effect = finish
    call.out.queue_frame = AsyncMock()
    try:
        await interrupt(call)
        await lookup(call)
        await answer(call)
        await output_frame(call.out, BotStartedSpeakingFrame())
        gate.set()
        await asyncio.wait_for(observer.task, 1)
        await call.manager.registry.current.task
        observer.client.chat.completions.create.assert_awaited_once()
        call.worker.run.assert_awaited_once()
        call.out.queue_frame.assert_awaited_once()
        frame = call.out.queue_frame.await_args.args[0]
        await call.out._handle_llm_messages_append(frame)
        queue_speech.assert_not_called()
        assert call.manager.registry.current.delivery.pending_result is frame
        await end_reply(call.out)
        call.out.queue_frame.assert_awaited_once()
        await output_frame(call.out, BotStoppedSpeakingFrame())
        assert call.out.queue_frame.await_count == 2
        await call.out._handle_llm_messages_append(call.out.queue_frame.await_args.args[0])
        queue_speech.assert_awaited_once_with(frame)
    finally:
        call.manager.invalidate("disconnected")
        await observer.close()


async def test_tool_result_requiring_followup_cannot_race_next_inference(monkeypatch):
    call, c = setup(monkeypatch)
    await interrupt(call)
    c.arbitration(1, 2, "decision", "CONTINUE")
    await answer(call)
    await lookup(call, followup=True)
    assert c.window.frontend == "followup"
    c.on_resume.assert_not_called()
    await answer(call)
    await call.manager.registry.current.task
    call.worker.run.assert_awaited_once()


async def test_native_cancellation_request_fences_wrong_continue(monkeypatch):
    call, c = setup(monkeypatch)
    await interrupt(call)
    await lookup(call)
    t = call.out.tracker
    t.tools_started(2, [FunctionCallFromLLM("cancel_list_commits", "cancel", {}, None)])
    t.result("cancel", "tool_returned", receipt={"reason": "no list_commits call is running"})
    await answer(call)
    c.arbitration(1, 2, "decision", "CONTINUE")
    c.on_resume.assert_not_called()
    call.worker.run.assert_not_called()


async def test_new_aside_cannot_revive_cancel_that_was_misclassified(monkeypatch):
    call, c = setup(monkeypatch)
    await interrupt(call, incoming="不查了")
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "CONTINUE")
    await call.say(ASIDE)
    await answer(call)
    c.arbitration(1, 3, "decision", "CONTINUE")
    assert c.counts["resume_unverified"] == 1
    assert c.counts["resume_stale_intent"] == 1
    call.worker.run.assert_not_called()


async def test_late_frontend_replacement_is_stale_and_next_turn_can_cancel(monkeypatch):
    call, c = setup(monkeypatch)
    await interrupt(call)
    await lookup(call)
    release = asyncio.Event()
    receipt = AsyncMock()

    async def delayed():
        await release.wait()
        await call.manager.tool().handler(
            SimpleNamespace(
                arguments={"operation": "replace", "request": "旧委派"}, result_callback=receipt
            )
        )

    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    with call.manager.inference_scope():
        late = asyncio.create_task(delayed())
        await call.out.observe_llm_output(None, LLMTextFrame("时间已查到。"))
    c.arbitration(1, 2, "decision", "CONTINUE")
    release.set()
    await late
    assert receipt.await_args.args[0]["status"] == "stale_request"
    call.worker.run.assert_awaited_once()
    old = call.manager.registry.current.ref
    await call.say("取消调查")
    assert await call.delegate(operation="cancel") == "cancelled"
    assert not call.manager.registry.is_active(old)
    call.out.queue_frame = AsyncMock()
    await call.manager._deliver(old, "已作废")
    call.out.queue_frame.assert_not_called()


async def test_resumed_investigation_pins_lookup_order_for_later_replacement(monkeypatch):
    call, coordinator = setup(monkeypatch)
    await interrupt(call)
    await lookup(call)
    await answer(call)
    coordinator.arbitration(1, 2, "decision", "CONTINUE")
    await call.manager.registry.current.task
    target = call.manager.targets["github_research"]
    assert target.selected.key == B
    await call.reply("好，我来分析第二笔 78588c0。")
    await call.say("改为分析第一笔")
    assert await call.delegate(request=f"改查 org/project {A}", target_ids=[A]) == "delegated"
    assert target.selected.key == A and call.manager.registry.current.version == 2
    (snapshot,) = call.manager.registry.history
    assert snapshot.origin_turn == 2 and snapshot.resumed_from == 1
    assert B in snapshot.request and snapshot.targets == (("org/project", B),)
    assert call.manager.registry.current.targets == (("org/project", A),)
    assert call.worker.run.await_count == 2


def dual_task_call(monkeypatch, mode="revise", *, max_concurrent=1):
    from examples.voice.volcengine_investigations import InvestigationManager
    from examples.voice.volcengine_web_research import BRAVE_RESEARCH

    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    monkeypatch.setenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", mode)
    call = Call()
    call.web = SimpleNamespace(definition=BRAVE_RESEARCH, run=AsyncMock())
    call.manager = InvestigationManager(
        call.frontend,
        call.out,
        {"web_research": call.web, "github_research": call.worker},
        max_concurrent=max_concurrent,
    )
    tracker = call.out.tracker
    tracker.attach_observer(
        Mock(), lambda window, target: call.manager.resume(None, window, target)
    )
    return call


@pytest.mark.parametrize("mode", ["observe", "resume", "revise"])
async def test_github_recovery_with_web_research_enabled(monkeypatch, mode):
    call = dual_task_call(monkeypatch, mode)
    t = call.out.tracker
    assert t.coordinator.task_type == "github_research"
    await interrupt(call)
    await lookup(call)
    await answer(call)
    t.observer.on_result(1, 2, "decision", "CONTINUE")
    if mode == "observe":
        assert call.manager.registry.current is None
    else:
        await call.manager.registry.current.task
        assert call.manager.registry.current.task_type == "github_research"
        assert call.manager.registry.current.resumed_from == 1
        call.worker.run.assert_awaited_once()
        assert B in call.worker.run.await_args.args[1]
    call.web.run.assert_not_awaited()
    call.manager.invalidate("disconnected")


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("brave_web_search", {"query": "天气"}),
        ("delegate", {"operation": "start", "task_type": "web_research"}),
        ("delegate", {"operation": "replace", "task_type": "web_research"}),
        ("delegate", {"operation": "start"}),
    ],
)
async def test_web_and_untyped_calls_cannot_authorize_github_recovery(monkeypatch, name, arguments):
    call = dual_task_call(monkeypatch)
    await call.introduce()
    await call.say("查一下深圳天气")
    t = call.out.tracker
    t.tools_started(t.turn, [FunctionCallFromLLM(name, "search", arguments, None)])
    await call.say(ASIDE)
    assert t.pending is None
    t.observer.observe.assert_not_called()
    assert t.coordinator.window is None
    call.manager.invalidate("disconnected")


async def test_web_acceptance_blocks_late_github_recovery(monkeypatch):
    call = dual_task_call(monkeypatch)
    await interrupt(call, incoming="改成在后台调研网上的语音打断方案")
    await lookup(call)
    assert (
        await call.delegate(request="调研语音打断方案", operation="start", task_type="web_research")
        == "delegated"
    )
    call.out.tracker.observer.on_result(1, 2, "decision", "CONTINUE")
    assert call.manager.registry.current.task_type == "web_research"
    call.worker.run.assert_not_awaited()
    call.web.run.assert_awaited_once()
    call.manager.invalidate("disconnected")


async def test_web_only_no_arbiter_and_old_delegate_blocked_after_speech_start(monkeypatch):
    from examples.voice.volcengine_investigations import InvestigationManager
    from examples.voice.volcengine_web_research import BRAVE_RESEARCH

    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    call = Call()
    web = SimpleNamespace(definition=BRAVE_RESEARCH, run=AsyncMock())
    call.manager = InvestigationManager(call.frontend, call.out, {"web_research": web})
    assert call.out.tracker is None
    await call.say("帮我调研两款开源语音模型")
    receipt = AsyncMock()
    params = SimpleNamespace(
        arguments={"operation": "start", "request": "调研两款开源语音模型"},
        tool_call_id="web",
        result_callback=receipt,
        pipeline_worker=None,
    )
    with call.manager.inference_scope():
        call.out.start_user_input()
        await call.manager.tool().handler(params)
    assert receipt.await_args.args[0]["status"] == "stale_request"
    assert call.manager.registry.current is None
    web.run.assert_not_called()
    await call.say("查一下开源部署要求")
    with call.manager.inference_scope():
        await call.manager.tool().handler(params)
    assert receipt.await_args.args[0]["status"] == "delegated"
    await call.manager.registry.current.task
    web.run.assert_awaited_once()
    call.manager.invalidate("disconnected")
