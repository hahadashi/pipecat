#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise confirmation speech through frontend turns, synthesis and output, offline."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.volcengine import tts as provider
from pipecat.workers.runner import WorkerRunner
from tests.test_volcengine_pending_action import Clock, register
from tests.test_volcengine_routing import app as app
from tests.test_volcengine_task_confirmation import (
    CANCEL,
    CHANGE,
    RESOLVE,
    YES,
    Call,
    chunk,
    schemas,
)
from tests.volcengine_frames import end_reply, output_frame

pytestmark = pytest.mark.asyncio
DOWN = FrameDirection.DOWNSTREAM


@pytest_asyncio.fixture
async def voice(app):
    queue = AsyncMock()
    call = Call(app, queue_speech=queue)
    call.speech = queue
    call.tts = app["InvestigationTTS"](call.out, api_key="offline", speaker="offline")
    call.clock = Clock()
    call.actions._loop = call.clock
    call.llm.create_task = asyncio.create_task
    try:
        yield call
    finally:
        await call.manager.close()
        await call.llm._client.close()


async def propose(call, *, change=False):
    await call.say("把上海改查广州天气" if change else "取消深圳的调查。")
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    result = await call.infer(chunk(("delegate", CHANGE if change else CANCEL)))
    assert result.reason == "proposed"
    assert not call.speech.await_count
    await end_reply(call.out)
    call.speech.assert_awaited_once()
    frame = call.speech.await_args.args[0]
    assert isinstance(frame, TTSSpeakFrame) and frame.interruptible
    assert not frame.append_to_context
    assert frame.text_type == "task-confirmation-question"
    return frame


async def synthesize(call, frame):
    """Run the real speak-frame handler and associate provider frames with its context."""
    service = provider.VolcengineTTSService
    with (
        patch.object(service, "_handle_aggregated_text", new_callable=AsyncMock) as submit,
        patch.object(service, "push_frame", new_callable=AsyncMock),
        patch.object(call.tts._audio_context_manager, "put_frame", new_callable=AsyncMock),
    ):
        await call.tts.process_frame(frame, DOWN)
        if not submit.await_count:
            return None
        context_id = submit.await_args.args[1]
        audio = TTSAudioRawFrame(bytes(960), 24000, 1, context_id=context_id)
        await call.tts.push_frame(audio)
        assert audio.metadata["audio_playback"] is frame.metadata["audio_playback"]
        return audio


async def provider_stop(call, audio):
    stop = TTSStoppedFrame(context_id=audio.context_id)
    with patch.object(provider.VolcengineTTSService, "push_frame", new_callable=AsyncMock):
        await call.tts.push_frame(stop)
    assert stop.metadata["audio_playback"] is audio.metadata["audio_playback"]
    return stop


async def play(call, frame):
    audio = await synthesize(call, frame)
    audio.metadata["audio_playback"].mark_started()
    await output_frame(call.out, await provider_stop(call, audio))


async def expire(call, *, seconds=12):
    timer = call.clock.handles[-1]
    call.clock.now += seconds
    timer.fire()
    await asyncio.sleep(0)
    return timer


@pytest.mark.parametrize("change", [False, True])
async def test_own_first_frame_and_output_stop_control_confirmation(voice, change):
    call = voice
    frame = await propose(call, change=change)
    assert frame.text == (
        "上海天气，确认改为调查广州天气吗？" if change else "深圳天气，确认取消吗？"
    )
    await asyncio.gather(*(call.out.recheck_delivery() for _ in range(4)))
    call.speech.assert_awaited_once()
    audio = await synthesize(call, frame)
    await output_frame(call.out, audio)
    await output_frame(call.out, TTSStoppedFrame(context_id="greeting"))
    await output_frame(call.out, BotStoppedSpeakingFrame())
    assert call.actions.pending.question_playback == "pending"
    call.clock.now += 1
    audio.metadata["audio_playback"].mark_started()
    playing = call.actions.pending
    assert playing.question_playback == "playing"
    stop = await provider_stop(call, audio)
    assert call.actions.pending is playing
    assert not any(m["role"] == "assistant" for m in call.ctx.get_messages())
    call.clock.now += 2
    await output_frame(call.out, stop)
    deadline = call.clock.now + 12
    assert call.actions.pending.phase == "waiting" and call.actions.pending.expires_at == deadline
    call.clock.now += 1
    await output_frame(call.out, stop)
    assert call.actions.pending.expires_at == deadline
    assert [m["content"] for m in call.ctx.get_messages() if m["role"] == "assistant"] == [
        frame.text
    ]
    result = await call.request("确认。", chunk((RESOLVE, YES)))
    assert result.claim.selected_ref == (call.second if change else call.first)
    assert not call.actions.pending and len(call.requests) == 2
    assert call.registry.is_active(call.first) and call.registry.is_active(call.second)


async def test_identical_topics_speak_the_bound_number(voice):
    call = voice
    register(call.registry, "深圳", replacing=call.second)
    await call.say("取消第一项。")
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    await call.infer(chunk(("delegate", CANCEL)))
    await end_reply(call.out)
    assert call.speech.await_args.args[0].text == "第1项调查深圳天气，确认取消吗？"


@pytest.mark.parametrize("started", [False, True])
async def test_track_consumption_decides_barge_in_and_discards_remaining_audio(voice, started):
    from pipecat.transports.smallwebrtc.transport import RawAudioTrack

    call = voice
    frame = await propose(call)
    audio = await synthesize(call, frame)
    token = audio.metadata["audio_playback"]
    track = RawAudioTrack(24000)
    try:
        write = track.add_audio_bytes(audio.audio, interruptible_tts=True, playback=token)
        assert not token.started
        if started:
            await track.recv()
            assert token.started and not write.done()
        with (
            patch.object(LLMUserAggregator, "broadcast_frame", AsyncMock()),
            patch.object(LLMUserAggregator, "push_context_frame", AsyncMock()),
        ):
            await call.user.broadcast_frame(UserStartedSpeakingFrame)
            assert token.cancelled
            await track.recv()
            assert write.done() and not write.result()
            await output_frame(call.out, await provider_stop(call, audio))
            await call.user.broadcast_frame(UserStoppedSpeakingFrame)
            call.ctx.add_message({"role": "user", "content": "是的。"})
            await call.user.push_context_frame()
        decision = await call.infer(chunk((RESOLVE, YES)))
        assert bool(decision.claim) == started
        assert (RESOLVE in schemas(call.requests[-1])) == started
        assert not any(m["role"] == "assistant" for m in call.ctx.get_messages())
        call.speech.assert_awaited_once()
    finally:
        track.stop()


@pytest.mark.parametrize("event", ["speech", "timeout", "retire", "replace", "disconnect"])
async def test_question_already_queued_can_be_revoked_before_tts(voice, event):
    call = voice
    frame = await propose(call)
    if event == "speech":
        call.out.start_user_input()
    elif event == "timeout":
        await expire(call)
    elif event == "retire":
        call.registry.invalidate(call.first, "cancel")
    elif event == "replace":
        register(call.registry, "杭州", replacing=call.first)
    else:
        call.manager.invalidate("disconnected")
    assert await synthesize(call, frame) is None
    assert frame.metadata["audio_playback"].cancelled
    assert not call.actions.pending
    call.speech.assert_awaited_once()


@pytest.mark.parametrize("event", ["empty", "partial", "timeout"])
async def test_failure_or_missing_stop_cannot_open_a_reply_window(voice, event):
    call = voice
    frame = await propose(call)
    audio = await synthesize(call, frame)
    if event != "empty":
        audio.metadata["audio_playback"].mark_started()
    if event == "partial":
        call.tts._on_synthesis_error(audio.context_id)
    if event == "timeout":
        await expire(call)
    await output_frame(call.out, await provider_stop(call, audio))
    assert call.actions.last_end.reason == (
        "playback_timeout" if event == "timeout" else "playback_failed"
    )
    assert not call.actions.pending and frame.metadata["audio_playback"].cancelled
    call.speech.assert_awaited_once()
    assert not (await call.request("确认", chunk((RESOLVE, YES)))).claim


@pytest.mark.parametrize("point", ["before_queue", "queued", "before_audio", "playing", "finished"])
async def test_timeout_reopens_ordinary_routing_before_speaking(voice, point):
    call = voice
    await play(call, await propose(call))
    timer = call.clock.handles[-1]
    call.clock.now += 12
    timer.fire()
    assert not call.actions.pending and call.actions.last_end.reason == "no_response"
    if point == "before_queue":
        await call.say("现在几点了？")
        await asyncio.sleep(0)
        call.speech.assert_awaited_once()
    else:
        await asyncio.sleep(0)
        timer.fire()
        await call.out.recheck_delivery()
        assert call.speech.await_count == 2
        notice = call.speech.await_args.args[0]
        assert notice.text == "我还没收到你的确认，先保持原来的安排。"
        token = notice.metadata["audio_playback"]
        if point != "queued":
            audio = await synthesize(call, notice)
            if point in ("playing", "finished"):
                token.mark_started()
            stop = await provider_stop(call, audio)
            if point == "finished":
                await output_frame(call.out, stop)
        await call.say("现在几点了？")
        if point == "queued":
            assert await synthesize(call, notice) is None
        else:
            await output_frame(call.out, stop)
        assert token.cancelled == (point != "finished")
        assert sum(m.get("content") == notice.text for m in call.ctx.get_messages()) == (
            point == "finished"
        )
    decision = await call.infer(chunk(("get_current_time", {})))
    assert decision.reason == "ordinary" and not decision.claim
    assert set(schemas(call.requests[-1])) == {"delegate", "get_current_time"}
    call.llm.run_function_calls.assert_awaited_once()
    assert len(call.requests) == 2 and not call.actions.pending


async def test_empty_interruption_of_notice_never_replays_or_triggers_inference(voice):
    call = voice
    await play(call, await propose(call))
    await expire(call)
    notice = call.speech.await_args.args[0]
    audio = await synthesize(call, notice)
    audio.metadata["audio_playback"].mark_started()
    turn = call.out.start_user_input()
    await call.out.finish_user_input(turn, has_reply=False)
    await output_frame(call.out, await provider_stop(call, audio))
    await output_frame(call.out, BotStoppedSpeakingFrame())
    assert audio.metadata["audio_playback"].cancelled
    assert len(call.requests) == 1 and call.speech.await_count == 2
    assert not call.actions.pending


@pytest.mark.parametrize("started", [True, False])
async def test_empty_reply_uses_existing_deadline_and_only_announces_once(voice, started):
    call = voice
    frame = await propose(call)
    audio = await synthesize(call, frame)
    audio.metadata["audio_playback"].mark_started()
    stop = await provider_stop(call, audio)
    if not started:
        await output_frame(call.out, stop)
    call.clock.now += 5
    turn = call.out.start_user_input()
    if started:
        await output_frame(call.out, stop)
    await call.out.finish_user_input(turn, has_reply=False)
    remaining = 12 if started else 7
    assert call.actions.pending.expires_at == call.clock.now + remaining
    timer = await expire(call, seconds=remaining)
    timer.fire()
    await asyncio.sleep(0)
    assert not call.actions.pending and call.actions.last_end.reason == "no_response"
    assert len(call.requests) == 1 and call.speech.await_count == 2
    assert call.speech.await_args.args[0].text_type == "task-confirmation-timeout"


@pytest.mark.parametrize("boundary", ["just_before", "at_deadline"])
async def test_onset_wins_over_late_asr_and_delayed_timer_never_announces_over_input(
    voice, boundary
):
    call = voice
    await play(call, await propose(call))
    old = call.clock.handles[-1]
    call.clock.now += 11.8 if boundary == "just_before" else 12
    with (
        patch.object(LLMUserAggregator, "broadcast_frame", AsyncMock()),
        patch.object(LLMUserAggregator, "push_context_frame", AsyncMock()),
    ):
        await call.user.broadcast_frame(UserStartedSpeakingFrame)
        call.clock.now += 0.8
        old.fire()
        await call.user.broadcast_frame(UserStoppedSpeakingFrame)
        call.ctx.add_message({"role": "user", "content": "是的。"})
        await call.user.push_context_frame()
    answer = await call.infer(chunk((RESOLVE, YES)))
    assert bool(answer.claim) == (boundary == "just_before")
    await asyncio.sleep(0)
    call.speech.assert_awaited_once()


@pytest.mark.parametrize("stage", ["send", "flush"])
async def test_failed_provider_submission_does_not_wait_for_a_stop(voice, stage):
    call = voice
    audio = await synthesize(call, await propose(call))
    with (
        patch.object(call.tts, "push_error", AsyncMock()),
        patch.object(provider, "_send", side_effect=OSError("offline")),
        patch.object(call.tts, "remove_audio_context", AsyncMock()),
    ):
        if stage == "send":
            with patch.object(call.tts, "_open", side_effect=OSError("offline")):
                async for _ in call.tts.run_tts("深圳天气，确认取消吗？", audio.context_id):
                    pass
        else:
            call.tts._sessions[audio.context_id] = provider._Synthesis(AsyncMock(), "offline")
            await call.tts.flush_audio(audio.context_id)
    assert audio.metadata["audio_playback"].cancelled
    assert call.actions.last_end.reason == "playback_failed"
    await output_frame(call.out, await provider_stop(call, audio))
    assert not call.actions.pending


async def test_retired_task_suppresses_a_queued_notice(voice):
    call = voice
    await play(call, await propose(call))
    await expire(call)
    notice = call.speech.await_args.args[0]
    call.registry.get(call.first).delivery.delivered_attempt = 1
    assert await synthesize(call, notice) is None
    assert not call.actions.pending


async def test_busy_output_defers_timeout_until_free_then_accepts_new_operation(voice):
    call = voice
    await play(call, await propose(call))
    await output_frame(call.out, BotStartedSpeakingFrame())
    await expire(call)
    call.speech.assert_awaited_once()
    await output_frame(call.out, BotStoppedSpeakingFrame())
    notice = call.speech.await_args.args[0]
    assert notice.text_type == "task-confirmation-timeout"
    await play(call, notice)
    await call.request("取消上海调查", chunk(("delegate", dict(CANCEL, investigation_ref="T2"))))
    assert call.actions.pending.selected_ref == call.second


async def test_duplicate_synthesis_and_late_stop_cannot_finish_a_new_question(voice):
    call = voice
    frame = await propose(call)
    audio = await synthesize(call, frame)
    assert await synthesize(call, frame) is None
    audio.metadata["audio_playback"].mark_started()
    old_stop = await provider_stop(call, audio)
    await call.request("别取消。", chunk((RESOLVE, {"reply": "reject"})))
    call.speech.reset_mock()
    newer = await propose(call, change=True)
    await output_frame(call.out, old_stop)
    assert call.actions.pending.question_playback == "pending"
    await play(call, newer)
    assert call.actions.pending.phase == "waiting"
    assert call.actions.pending.selected_ref == call.second


@pytest.mark.parametrize("other", [False, True])
async def test_question_and_report_share_channel_but_have_distinct_first_frames(voice, other):
    from volcengine_investigations import InvestigationResultFrame

    call = voice
    question = await propose(call)
    target = call.second if other else call.first
    report = InvestigationResultFrame(
        messages=[],
        task_id=target.task_id,
        version=target.version,
        origin_turn=call.out.current_turn,
        spoken_text="调查结论。",
    )
    await output_frame(call.out, report)
    call.speech.assert_awaited_once()
    with patch.object(call.out, "queue_frame", AsyncMock()) as pending:
        await play(call, question)
        assert call.actions.pending.question_played
        if not other:
            pending.assert_not_awaited()
            assert call.registry.get(target).delivery.pending_result is report
            assert not await call.out.accept_speech(report)
            assert "audio_playback" not in report.metadata
            call.actions.invalidate(call.actions.pending)
            await asyncio.sleep(0)
        pending.assert_awaited_once_with(report)
        await output_frame(call.out, report)
    assert call.speech.await_count == 2
    assert call.speech.await_args.args[0] is report
    assert await call.out.accept_speech(report)
    assert not call.registry.get(target).delivery.delivered
    report.metadata["audio_playback"].mark_started()
    assert call.registry.get(target).delivery.delivered
    if other:
        assert call.actions.pending.selected_ref == call.first
    else:
        assert not call.actions.pending and call.actions.last_end.reason == "withdrawn"


async def test_lost_timeout_stop_releases_channel_once_and_cannot_reopen_question(voice):
    call = voice
    await play(call, await propose(call))
    await expire(call)
    notice = call.speech.await_args.args[0]
    audio = await synthesize(call, notice)
    token = audio.metadata["audio_playback"]
    token.mark_started()
    with patch.object(call.out, "create_task", asyncio.create_task):
        call.out._expire_notice(token)
        await asyncio.sleep(0)
    assert token.cancelled
    call.speech.reset_mock()
    fresh = await propose(call)
    call.out._expire_notice(token)
    await output_frame(call.out, await provider_stop(call, audio))
    await play(call, fresh)
    assert call.actions.pending.phase == "waiting"
    assert call.actions.pending.question_turn == 2


@pytest.mark.parametrize("point", ["question", "notice"])
async def test_hangup_cancels_queued_output_and_stale_timer(voice, point):
    call = voice
    frame = await propose(call)
    if point == "notice":
        await play(call, frame)
        await expire(call)
        frame = call.speech.await_args.args[0]
    timer = call.clock.handles[-1]
    audio = await synthesize(call, frame)
    token = audio.metadata["audio_playback"]
    token.mark_started()
    call.manager.invalidate("disconnected")
    timer.fire()
    await output_frame(call.out, await provider_stop(call, audio))
    assert token.cancelled and not call.actions.pending
    assert call.speech.await_count == (1 if point == "question" else 2)


@pytest.mark.parametrize(
    "mode", ["timeout", "answer", "empty", "receive_failure", "execute", "late"]
)
async def test_native_pipeline_proposal_to_playout_and_reply(app, mode):
    """Use native processor queues and provider sessions with only network I/O stubbed."""
    queued = []
    stopped = asyncio.Queue()

    async def queue(frame):
        queued.append(frame)
        if mode == "execute" and len(queued) == 1:
            await call.manager._deliver(call.first, "这份结论应当暂存，取消后不再播报。")
        await service.queue_frame(frame)

    call = Call(app, queue_speech=queue, using_track=False, pipeline=True)
    clock = Clock()
    call.actions._loop = clock
    service = app["InvestigationTTS"](call.out, api_key="offline", speaker="offline")
    worker = PipelineWorker(Pipeline([call.user, call.llm, service, call.out]), enable_rtvi=False)
    if mode in ("execute", "late"):
        call.manager.attach_confirmation_worker(worker)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    def request(text):
        return LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)

    @worker.event_handler("on_pipeline_started")
    async def start(worker, frame):
        await worker.queue_frame(request("取消深圳的调查。"))

    @call.out.event_handler("on_after_process_frame")
    async def observe(processor, frame):
        if isinstance(frame, TTSStoppedFrame) and "audio_playback" in frame.metadata:
            stopped.put_nowait(frame.metadata["audio_playback"])

    async def stream(**params):
        if mode == "late" and call.actions.last_end:
            yield chunk(text="T1 已取")
            yield chunk(text="消。")
            yield chunk(finish="stop")
            return
        if RESOLVE in schemas(params):
            yield chunk((RESOLVE, YES))
        else:
            yield chunk(("delegate", CANCEL))
        yield chunk(finish="tool_calls")

    sockets = [AsyncMock(), AsyncMock()]
    events = []
    for sid in ("question", "notice"):
        events += [
            (provider._CONNECTION_STARTED, "connection", b""),
            (provider._SESSION_STARTED, sid, b""),
        ]
        if mode != "empty":
            events.append((provider._AUDIO, sid, bytes(960)))
        if mode == "receive_failure":
            events.append(OSError("offline"))
        else:
            events.append((provider._SESSION_FINISHED, sid, b""))

    async def drive():
        try:
            first = await asyncio.wait_for(stopped.get(), 3)
            assert first is queued[0].metadata["audio_playback"]
            if mode in ("empty", "receive_failure"):
                assert call.actions.last_end.reason == "playback_failed"
                assert not call.actions.pending and first.cancelled
            else:
                assert call.actions.pending.phase == "waiting"
                if mode == "timeout":
                    clock.now += 12
                    clock.handles[-1].fire()
                    notice = await asyncio.wait_for(stopped.get(), 3)
                    assert notice.kind == "timeout" and notice.started
                    assert call.actions.last_end.reason == "no_response"
                else:
                    if mode == "execute":
                        delivery = call.registry.get(call.first).delivery
                        assert delivery.pending_result and not delivery.delivered
                        clock.now += 4.878
                    elif mode == "late":
                        call.registry.mark_failed(call.first)
                        assert not call.actions.pending
                    await worker.queue_frame(request("是的。"))
                    async with asyncio.timeout(3):
                        while not call.actions.last_end:
                            await asyncio.sleep(0.01)
                    if mode == "execute":
                        feedback = await asyncio.wait_for(stopped.get(), 3)
                        assert feedback.kind == "feedback" and feedback.started
                        assert feedback.text == "已取消第1项调查。"
                        assert not call.registry.is_active(call.first)
                        assert call.registry.is_active(call.second)
                        assert call.confirmation.last_decision.receipt["status"] == "cancelled"
                        assert not delivery.pending_result and not delivery.delivered
                    elif mode == "late":
                        feedback = await asyncio.wait_for(stopped.get(), 3)
                        assert feedback.kind == "feedback" and "没有执行" in feedback.text
                        assert call.confirmation.last_decision.receipt["status"] == "not_executed"
                        assert not call.registry.history
                    else:
                        assert call.confirmation.last_decision.claim.selected_ref == call.first
                assert not call.actions.pending
            await worker.queue_frame(EndFrame())
        except BaseException:
            await runner.cancel()
            raise

    with (
        patch.object(
            call.llm._client.chat.completions, "create", new=AsyncMock(side_effect=stream)
        ) as model,
        patch.object(provider, "connect_voice", new=AsyncMock(side_effect=sockets)),
        patch.object(provider, "uuid4", side_effect=["conn1", "question", "conn2", "notice"]),
        patch.object(provider, "_receive", side_effect=events),
    ):
        try:
            await asyncio.wait_for(asyncio.gather(runner.run(), drive()), 8)
            assert model.await_count == (2 if mode in ("answer", "execute", "late") else 1)
            assert len(queued) == (2 if mode in ("timeout", "execute", "late") else 1)
            expected = [] if mode in ("empty", "receive_failure") else [q.text for q in queued]
            assert [
                m["content"] for m in call.ctx.get_messages() if m["role"] == "assistant"
            ] == expected
            call.manager.delegate.assert_not_called()
        finally:
            await call.manager.close()
            await call.llm._client.close()
