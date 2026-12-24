#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise confirmed changes against the real registry, scheduler and speech gate offline."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from examples.voice.volcengine_target_context import Candidate
from pipecat.frames.frames import LLMFullResponseStartFrame, LLMTextFrame
from tests.test_volcengine_confirmation_playback import play, provider_stop, synthesize
from tests.test_volcengine_pending_action import Clock, register
from tests.test_volcengine_routing import app as app
from tests.test_volcengine_task_confirmation import (
    CANCEL,
    CHANGE,
    RESOLVE,
    WEB,
    YES,
    Call,
    chunk,
)
from tests.volcengine_frames import end_reply, output_frame

pytestmark = pytest.mark.asyncio
GITHUB = "github_research"


@pytest_asyncio.fixture
async def live(app, request):
    """Only network I/O, external tools and the parent worker are stubbed."""
    speech = AsyncMock()
    call = Call(app, getattr(request, "param", "two_web"), queue_speech=speech)
    call.speech = speech
    call.clock = call.actions._loop = Clock()
    call.tts = app["InvestigationTTS"](call.out, api_key="offline", speaker="offline")
    call.parent = object()
    call.publish = AsyncMock()
    call.manager.attach_confirmation_worker(call.parent, publish=call.publish)
    call.started = asyncio.Queue()

    async def run(parent, text, **kw):
        call.started.put_nowait((parent, text, kw))
        await asyncio.Event().wait()

    async def stop(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    call.llm.create_task = lambda coro, name: asyncio.create_task(coro, name=name)
    call.out.create_task = call.llm.create_task
    call.llm.cancel_task = AsyncMock(side_effect=stop)
    for name in call.manager._harnesses:
        call.manager._harnesses[name] = SimpleNamespace(run=run)
    try:
        yield call
    finally:
        await call.manager.close()
        await call.llm._client.close()


async def respond(call, text, *parts, finish="tool_calls"):
    before = call.speech.await_count
    await call.say(text)
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    result = await call.infer(*parts, finish=finish)
    assert call.speech.await_count == before
    await end_reply(call.out)
    await asyncio.sleep(0)
    if call.speech.await_count == before:
        return result, None
    assert call.speech.await_count == before + 1
    frame = call.speech.await_args.args[0]
    if result.receipt:
        assert frame.text_type == "task-confirmation-feedback" and frame.interruptible
        call.publish.assert_awaited_with(
            {
                "type": "voice-task-receipt",
                "turn": call.out.current_turn,
                "result": result.receipt,
                "text": frame.text,
            }
        )
    return result, frame


async def ask(call, text="取消深圳的调查。", args=CANCEL, *, interrupt=False):
    decision, question = await respond(call, text, chunk(("delegate", args)))
    assert decision.reason == "proposed" and decision.receipt is None
    assert question.text_type == "task-confirmation-question"
    call.publish.assert_not_awaited()
    assert not call.registry.history
    if interrupt:
        audio = await synthesize(call, question)
        audio.metadata["audio_playback"].mark_started()
        return audio
    await play(call, question)
    assert call.actions.pending.phase == "waiting"


def model_text(call):
    return "".join(
        frame.text
        for invocation in call.llm.push_frame.await_args_list
        if isinstance(frame := invocation.args[0], LLMTextFrame)
    )


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("live", ["one_web", "two_web", "mixed"], indirect=True)
async def test_cancel_only_the_confirmed_worker_and_speak_its_receipt(live, interrupt):
    old = live.registry.get(live.first)
    old.task = asyncio.create_task(asyncio.Event().wait())
    audio = await ask(live, interrupt=interrupt)
    decision, feedback = await respond(live, "对。", chunk((RESOLVE, YES)))
    assert decision.claim is None and decision.receipt == {
        "status": "cancelled",
        "version": 1,
        "investigation_ref": "T1",
        "task_type": WEB,
    }
    assert live.actions.last_end.reason == "consumed"
    assert not live.actions.pending and not live.registry.is_active(live.first)
    assert live.second is None or live.registry.is_active(live.second)
    live.llm.cancel_task.assert_awaited_once_with(old.task)
    await asyncio.wait_for(asyncio.gather(old.task, return_exceptions=True), 1)
    assert old.task.cancelled()
    assert live.registry.history[0].reason == "cancel"
    assert feedback.text == "已取消第1项调查。"
    assert not model_text(live) and len(live.requests) == 2
    if interrupt:
        await output_frame(live.out, await provider_stop(live, audio))
    await play(live, feedback)
    assert live.ctx.get_messages()[-1]["content"] == feedback.text
    assert live.publish.await_count == 1


@pytest.mark.parametrize("live", ["two_web", "mixed"], indirect=True)
async def test_replace_once_at_capacity_and_ignore_late_report(live):
    text = "把第二项调查改查广州天气。"
    await ask(live, text, CHANGE)
    assert live.registry.version == 2 and live.started.empty()
    decision, feedback = await respond(live, "就按你说的改。", chunk((RESOLVE, YES)))
    assert decision.receipt == {
        "status": "delegated",
        "version": 3,
        "task_type": WEB,
        "investigation_ref": "T3",
        "replaced_ref": "T2",
    }
    assert "第2项" in feedback.text and "第3项" in feedback.text
    assert live.registry.is_active(live.first) and not live.registry.is_active(live.second)
    assert live.registry.history[0].reason == "replace"
    new = live.registry.active_tasks()[-1]
    parent, request, args = await asyncio.wait_for(live.started.get(), 1)
    assert parent is live.parent and request == CHANGE["request"]
    assert args["task_id"] == new.task_id and args["version"] == 3 and args["is_current"]()
    with patch.object(live.out, "queue_frame", new_callable=AsyncMock) as queue:
        await live.manager._deliver(live.second, "过期的汇报")
        queue.assert_not_awaited()
    await play(live, feedback)
    duplicate, _ = await respond(live, "对。", chunk((RESOLVE, YES)))
    assert duplicate.receipt["status"] == "not_executed"
    assert (
        live.registry.active_tasks()[-1] is new
        and live.started.empty()
        and not live.actions.pending
    )


@pytest.mark.parametrize("stage", ["schedule", "register"])
async def test_failed_admission_keeps_old_investigation_and_consumes_claim(live, stage):
    await ask(live, "把第二项改查广州天气。", CHANGE)
    real_create = live.llm.create_task

    def create(coro, name):
        if name == "investigation-3" and stage == "schedule":
            raise RuntimeError("offline")
        return real_create(coro, name)

    live.llm.create_task = create
    with patch.object(live.registry, "register", side_effect=ValueError("offline")):
        decision, feedback = await respond(live, "好。", chunk((RESOLVE, YES)))
    assert live.actions.last_end.reason == "consumed" and decision.claim is None
    assert decision.receipt == {"status": "execution_failed"}
    assert "没有变更" in feedback.text
    assert live.registry.version == 2 and not live.registry.history
    assert live.registry.is_active(live.second) and live.started.empty()


@pytest.mark.parametrize("live", ["mixed"], indirect=True)
@pytest.mark.parametrize("event", ["valid", "wrong_id", "wrong_quote", "reorder", "reject"])
async def test_commit_proof_is_checked_on_original_turn_and_bound_only_after_success(live, event):
    target = live.manager.targets[GITHUB]
    first, second = (
        Candidate("org/project", sha, title)
        for sha, title in (("abc1234", "播放"), ("def5678", "打断"))
    )
    target.present((first, second))
    target.selected = first
    args = dict(
        CHANGE,
        task_type=GITHUB,
        request="分析第二笔提交",
        selection_type="explicit",
        target_ids=[first.key if event == "wrong_id" else second.key],
        selection_evidence="第三笔" if event == "wrong_quote" else "第二笔",
    )
    decision, frame = await respond(live, "把第二项调查改查第二笔提交。", chunk(("delegate", args)))
    assert target.selected == first and not target.pending
    if event.startswith("wrong"):
        assert decision.receipt == {"status": "target_required"}
        assert frame.text_type == "task-confirmation-feedback" and not live.actions.pending
    else:
        assert decision.reason == "proposed"
        await play(live, frame)
        if event == "reorder":
            target.present((second, first))
        decision, _ = await respond(
            live,
            "不" if event == "reject" else "对",
            chunk((RESOLVE, {"reply": "reject"} if event == "reject" else YES)),
        )
        if event == "valid":
            assert decision.receipt["replaced_ref"] == "T2"
            assert live.registry.active_tasks()[-1].targets == ((second.source, second.key),)
            assert (
                second.key in live.registry.active_tasks()[-1].request and target.selected == second
            )
            assert target.candidates == (first, second)
            return
        assert decision.receipt["status"] == ("stale_request" if event == "reorder" else "rejected")
    assert live.registry.is_active(live.second) and not live.registry.history
    assert not target.pending and live.started.empty() and live.manager._verified_selection is None


@pytest.mark.parametrize(
    ("text", "parts", "status"),
    [
        ("不要取消", [chunk((RESOLVE, {"reply": "reject"}))], "rejected"),
        ("还没想好", [chunk((RESOLVE, {"reply": "unclear"}))], "unclear"),
        ("继续查", [chunk((RESOLVE, YES))], "unclear"),
        ("对", [chunk((RESOLVE, YES), (RESOLVE, YES))], "unclear"),
        ("是的", [chunk(text="已取消！"), chunk((RESOLVE, YES))], "unclear"),
        ("是的", [chunk(text="已取消！")], "unclear"),
        ("是的", [chunk((RESOLVE, dict(YES, investigation_ref="T2")))], "unclear"),
    ],
)
async def test_non_authorizing_reply_gets_one_neutral_feedback(live, text, parts, status):
    await ask(live)
    decision, feedback = await respond(live, text, *parts)
    assert decision.receipt == {"status": status} and decision.claim is None
    assert not live.actions.pending and not live.registry.history
    assert not model_text(live) and "已取消" not in feedback.text
    live.llm.run_function_calls.assert_not_awaited()
    await asyncio.gather(*(live.out.recheck_delivery() for _ in range(5)))
    assert live.speech.await_count == 2 and live.publish.await_count == 1


@pytest.mark.parametrize("event", ["delivered", "retired", "failed", "expired", "other"])
async def test_invalidation_during_reply_never_retargets(live, event):
    await ask(live)

    def update():
        if event == "delivered":
            live.registry.get(live.first).delivery.delivered_attempt = 1
        elif event == "retired":
            register(live.registry, "深圳", replacing=live.first)
        elif event == "failed":
            live.registry.mark_failed(live.first)
        elif event == "expired":
            live.clock.now += 9
        else:
            live.registry.get(live.second).delivery.delivered_attempt = 1

    decision, frame = await respond(live, "是。", chunk((RESOLVE, YES)), update)
    if event == "other":
        assert decision.receipt["status"] == "cancelled" and live.registry.is_active(live.second)
    else:
        assert decision.receipt["status"] == "stale_request" and "失效" in frame.text
        assert all(snapshot.reason != "cancel" for snapshot in live.registry.history)
        assert live.registry.is_active(live.second)
        assert len(live.registry.active_tasks()) == 2


@pytest.mark.parametrize(
    "parts",
    [
        [chunk(text="确认取消吗？")],
        [chunk(text="已取消。"), chunk(("delegate", CANCEL))],
        [chunk(("delegate", dict(CANCEL, investigation_ref="T2")))],
    ],
)
async def test_no_spoken_success_or_fake_question_on_unverified_proposal(live, parts):
    decision, frame = await respond(live, "取消第一项。", *parts)
    assert decision.receipt["status"] in ("target_required", "not_executed")
    assert not model_text(live) and "已取消" not in frame.text
    assert not live.actions.pending and not live.registry.history


@pytest.mark.parametrize("tool", [True, False])
async def test_independent_question_enters_native_path_without_receipt(live, tool):
    await ask(live)
    part = chunk(("get_current_time", {})) if tool else chunk(text="春眠不觉晓。")
    decision, frame = await respond(live, "几点了？" if tool else "背一首唐诗。", part)
    assert decision.reason == "ordinary" and not frame and not live.actions.pending
    assert not live.registry.history
    live.publish.assert_not_awaited()
    if tool:
        live.llm.run_function_calls.assert_awaited_once()
    else:
        assert "春眠不觉晓" in model_text(live)


@pytest.mark.parametrize("point", ["queued", "playing", "failed", "lost_stop", "disconnect"])
async def test_feedback_revocation_cannot_undo_or_repeat_a_successful_change(live, point):
    await ask(live)
    live.publish.side_effect = OSError("offline")
    decision, feedback = await respond(live, "是的", chunk((RESOLVE, YES)))
    assert decision.receipt["status"] == "cancelled"
    token = feedback.metadata["audio_playback"]
    if point == "disconnect":
        await live.manager.close()
        assert token.cancelled and not live.out.accept_prompt(token)
        return
    if point == "failed":
        live.out.finish_prompt(token, failed=True)
    elif point == "lost_stop":
        live.out._expire_notice(token)
    else:
        audio = await synthesize(live, feedback) if point == "playing" else None
        if audio:
            token.mark_started()
        turn = live.out.start_user_input()
        await live.out.finish_user_input(turn, has_reply=False)
        if audio:
            await output_frame(live.out, await provider_stop(live, audio))
        else:
            assert await synthesize(live, feedback) is None
    assert token.cancelled and not live.out.accept_prompt(token)
    assert live.registry.is_active(live.second) and not live.registry.is_active(live.first)
    assert len(live.registry.history) == 1 and live.publish.await_count == 1
    assert feedback.text not in str(live.ctx.get_messages())
    assert live.speech.await_count == 2


async def test_declined_change_cannot_be_announced_as_success_across_text_deltas(live):
    await ask(live)
    decision, feedback = await respond(
        live, "不要取消。", chunk(text="已经取"), chunk(text="消了。"), finish="stop"
    )
    assert decision.reason == "unverified_reply" and decision.receipt["status"] == "unclear"
    assert not model_text(live) and "已取消" not in feedback.text
    assert live.registry.is_active(live.first) and not live.actions.pending


async def test_new_task_cannot_bypass_a_requested_replacement(live):
    live.registry.invalidate(live.second, "completed")
    start = {"operation": "start", "task_type": WEB, "request": "调查广州天气"}
    result, feedback = await respond(live, "把第一项改查广州天气。", chunk(("delegate", start)))
    assert result.reason == "missing_call" and "没有执行" in feedback.text
    assert live.registry.is_active(live.first) and live.registry.version == 2
    live.llm.run_function_calls.assert_not_awaited()


@pytest.mark.parametrize("event", ["retired", "failed", "delivered", "close"])
async def test_last_check_between_consumption_and_commit(live, event):
    await ask(live)
    consume = live.actions.consume

    def race(*args):
        claim = consume(*args)
        assert claim and claim.selected_ref == live.first
        if event == "retired":
            register(live.registry, "深圳", replacing=live.first)
        elif event == "failed":
            live.registry.mark_failed(live.first)
        elif event == "delivered":
            live.registry.get(live.first).delivery.delivered_attempt = 1
        else:
            live.manager.invalidate("disconnected")
        return claim

    with patch.object(live.actions, "consume", side_effect=race):
        decision, feedback = await respond(live, "是。", chunk((RESOLVE, YES)))
    if event == "close":
        assert not feedback and live.registry.closed
        live.publish.assert_not_awaited()
    else:
        assert decision.receipt == {"status": "stale_request"} and "失效" in feedback.text
        assert live.registry.is_active(live.second)
        assert all(item.reason != "cancel" for item in live.registry.history)


async def test_late_completion_cannot_publish_feedback_in_new_turn(live):
    await ask(live)
    await live.say("是的。")
    await live.infer(chunk((RESOLVE, YES)), live.out.start_user_input)
    assert live.registry.is_active(live.first) and not live.actions.pending
    await live.out.finish_user_input(live.out.current_turn, has_reply=False)
    assert live.speech.await_count == 1
    live.publish.assert_not_awaited()


async def test_replacement_and_receipt_scheduling_both_fail_safely(live):
    await ask(live, "把第二项改查广州天气。", CHANGE)
    with patch.object(live.llm, "create_task", side_effect=RuntimeError("offline")):
        await live.say("好。")
        await live.out.observe_llm_output(None, LLMFullResponseStartFrame())
        decision = await live.infer(chunk((RESOLVE, YES)))
        await end_reply(live.out)
    assert decision.receipt == {"status": "execution_failed"}
    assert live.speech.await_args.args[0].text_type == "task-confirmation-feedback"
    live.publish.assert_not_awaited()
    assert live.registry.is_active(live.second) and not live.registry.history


async def test_timeout_releases_turn_for_new_tool_while_notice_is_playing(live):
    await ask(live)
    live.clock.now += 12
    live.clock.handles[-1].fire()
    await asyncio.sleep(0)
    notice = live.speech.await_args.args[0]
    assert notice.text_type == "task-confirmation-timeout"
    audio = await synthesize(live, notice)
    token = audio.metadata["audio_playback"]
    token.mark_started()
    result, feedback = await respond(live, "现在几点？", chunk(("get_current_time", {})))
    assert result.reason == "ordinary" and not feedback and token.cancelled
    live.llm.run_function_calls.assert_awaited_once()
    assert not live.registry.history and not live.actions.pending
    live.publish.assert_not_awaited()


@pytest.mark.parametrize("text", ["把这句话改成英文。", "我想听一首诗。"])
async def test_unrelated_text_is_still_streamed_before_model_stop(live, text):
    def during():
        assert "到了" in model_text(live)

    decision, frame = await respond(live, text, chunk(text="收到了。"), during, finish="stop")
    assert not frame and decision.reason == "ordinary" and not decision.receipt
    live.publish.assert_not_awaited()


@pytest.mark.parametrize("live", ["one_web"], indirect=True)
@pytest.mark.parametrize("structured", [False, True])
async def test_619_reject_add_then_cancel_new_task_only_on_real_proposal(live, structured):
    await ask(live)
    refusal, frame = await respond(
        live, "不要取消，继续查。", chunk((RESOLVE, {"reply": "reject"}))
    )
    assert refusal.receipt["status"] == "rejected"
    await play(live, frame)
    args = {"operation": "start", "task_type": WEB, "request": "调查广州天气"}
    start, _ = await respond(
        live,
        "另开一项后台调查，比较两家机构对广州未来三天的天气预报。",
        chunk(("delegate", args)),
    )
    assert start.reason == "ordinary"
    live.llm.run_function_calls.assert_awaited_once()
    # Dispatch the actual native handler for this turn instead of a simulated registry insertion.
    handler = type(live.manager).delegate.__get__(live.manager)
    callback = AsyncMock()
    params = SimpleNamespace(
        arguments=args, result_callback=callback, pipeline_worker=live.parent, tool_call_id="start"
    )
    with patch.object(live.manager, "delegate", handler), live.manager.inference_scope():
        await live.manager._delegate_from_inference(params)
    assert callback.await_args.args[0]["investigation_ref"] == "T2"
    await asyncio.wait_for(live.started.get(), 1)
    second = live.registry.active_tasks()[-1]
    cancel = chunk(("delegate", dict(CANCEL, investigation_ref="T2")))
    proposal, frame = await respond(
        live,
        "取消广州的调查。",
        cancel if structured else chunk(text="你是要取消广州的调查吗？"),
        finish="tool_calls" if structured else "stop",
    )
    assert proposal.reason == ("proposed" if structured else "missing_call")
    assert ("确认取消" in frame.text) == structured
    await play(live, frame)
    outcome, feedback = await respond(
        live, "确认。", chunk((RESOLVE, YES)) if structured else cancel
    )
    assert outcome.receipt["status"] == ("cancelled" if structured else "not_executed")
    assert ("已取消" in feedback.text) == structured
    assert live.registry.is_active(live.first) and live.registry.is_active(second.ref) != structured
    assert not live.actions.pending and len(live.requests) == 5


@pytest.mark.parametrize("when", ["before_first_frame", "retired", "delivered", "timeout"])
async def test_invalidated_short_answer_cannot_reopen_a_change(live, when):
    proposal, frame = await respond(live, "取消深圳的调查。", chunk(("delegate", CANCEL)))
    assert proposal.reason == "proposed"
    if when != "before_first_frame":
        await play(live, frame)
        if when == "retired":
            live.registry.invalidate(live.first, "completed")
        elif when == "delivered":
            live.registry.get(live.first).delivery.delivered_attempt = 1
        else:
            live.clock.now += 12
    decision, feedback = await respond(live, "确认。", chunk(("delegate", CANCEL)))
    assert not live.actions.pending and not decision.claim
    assert decision.receipt["status"] == "not_executed" and "没有执行" in feedback.text
    assert live.registry.is_active(live.second) and not live.llm.cancel_task.await_count
