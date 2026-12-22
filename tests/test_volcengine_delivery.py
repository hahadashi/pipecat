#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the shared report channel, including the gaps between asynchronous queues."""

import asyncio
from collections import deque
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from examples.voice.volcengine_investigation_harness import (
    InvestigationConclusion,
    InvestigationSpeech,
)
from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigations import (
    InvestigationAggregator,
    InvestigationResultFrame,
    InvestigationTTS,
)
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.workers.runner import WorkerRunner
from tests.test_volcengine_admission import GITHUB, WEB, Session
from tests.test_volcengine_concurrency import operate
from tests.volcengine_frames import end_reply, output_frame

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def call():
    """Collect the two original reports, then deliver them in a controlled order."""

    async def run(*args, version, emit, **kwargs):
        await emit(InvestigationConclusion(f"结论{version}", spoken_text=f"汇报{version}。"))

    speech = AsyncMock()
    session = Session(run, max_concurrent=2, queue_speech=speech)
    session.speech = speech
    try:
        for kind in (GITHUB, WEB):
            assert await session.submit(kind) == "delegated"
            await session.manager.registry.active_tasks()[-1].task
        session.a, session.b = (item.args[0] for item in session.out.queue_frame.await_args_list)
        session.out.queue_frame.reset_mock()
        yield session
    finally:
        await session.manager.close()


def queued(call):
    return [item.args[0].ref for item in call.out.queue_frame.await_args_list]


async def play(call, frame):
    assert await call.out.accept_speech(frame)
    frame.metadata["audio_playback"].mark_started()


@pytest.mark.parametrize("reverse", [False, True])
async def test_held_results_play_in_ready_order_without_an_extra_user_turn(call, reverse):
    out = call.out
    first, second = (call.b, call.a) if reverse else (call.a, call.b)
    await output_frame(out, BotStartedSpeakingFrame())
    for report in (first, second):
        await output_frame(out, report)
    call.speech.assert_not_awaited()
    await output_frame(out, BotStoppedSpeakingFrame())
    await output_frame(out, BotStoppedSpeakingFrame())
    assert queued(call) == [first.ref]
    await output_frame(out, first)
    await play(call, first)
    assert queued(call) == [first.ref]
    await call.stop_audio(first)
    await call.stop_audio(first)
    assert queued(call) == [first.ref, second.ref]
    await output_frame(out, second)
    await play(call, second)
    await call.stop_audio(first)
    await call.stop_audio(second)
    assert [e.ref for e in out.registry.history] == [first.ref, second.ref]
    assert not out.registry.active_tasks()
    assert call.speech.await_count == 2


@pytest.mark.parametrize("bot_first", [True, False])
async def test_both_playback_and_speaking_must_end_before_next_report(call, bot_first):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, a)
    await play(call, a)
    await output_frame(out, BotStartedSpeakingFrame())
    await output_frame(out, b)
    if bot_first:
        await output_frame(out, BotStoppedSpeakingFrame())
        assert not queued(call)
        await call.stop_audio(a)
    else:
        await call.stop_audio(a)
        assert not queued(call)
        await output_frame(out, BotStoppedSpeakingFrame())
    await output_frame(out, BotStoppedSpeakingFrame())
    await call.stop_audio(a)
    assert queued(call) == [b.ref]


async def test_cancelling_a_waiting_result_preserves_the_current_playback(call):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, a)
    await play(call, a)
    await output_frame(out, b)
    result = await operate(call.manager, "cancel", b.ref, task_type=WEB)
    assert result["status"] == "cancelled"
    assert not a.metadata["audio_playback"].cancelled
    await call.stop_audio(a)
    await output_frame(out, b)
    assert not queued(call)
    assert not await out.accept_speech(b)
    assert not out.registry.active_tasks()


async def test_reserves_before_yielding_to_the_tts_queue(call):
    out, a, b = call.out, call.a, call.b
    entered, resume = asyncio.Event(), asyncio.Event()

    async def send(frame):
        entered.set()
        await resume.wait()

    call.speech.side_effect = send
    first = asyncio.create_task(out._handle_llm_messages_append(b))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        # A requires a model turn. It must not enter the context ahead of queued B.
        a.spoken_text = ""
        with patch.object(LLMAssistantAggregator, "push_frame", new_callable=AsyncMock) as push:
            await out._handle_llm_messages_append(a)
            await out._handle_llm_messages_append(b)
            assert out._context.get_messages() == []
            push.assert_not_awaited()
        call.speech.assert_awaited_once_with(b)
    finally:
        resume.set()
        await first
    await play(call, b)
    await call.stop_audio(b)
    assert queued(call) == [a.ref]
    with patch.object(LLMAssistantAggregator, "push_frame", new_callable=AsyncMock) as push:
        await out._handle_llm_messages_append(a)
        upstream = push.await_args.args[0]
        assert isinstance(upstream, LLMContextFrame)
        assert upstream.metadata["audio_playback"] is a.metadata["audio_playback"]
        assert out._context.get_messages() == a.messages


async def test_a_held_result_reserves_the_channel_before_reentering_the_aggregator(call):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, BotStartedSpeakingFrame())
    await output_frame(out, b)
    await output_frame(out, BotStoppedSpeakingFrame())
    assert queued(call) == [b.ref]
    await output_frame(out, a)
    await output_frame(out, UserStoppedSpeakingFrame())
    call.speech.assert_not_awaited()
    assert queued(call) == [b.ref]
    await output_frame(out, b)
    call.speech.assert_awaited_once_with(b)
    await play(call, b)
    await call.stop_audio(b)
    assert queued(call) == [b.ref, a.ref]


@pytest.mark.parametrize("started", [False, True])
async def test_interruption_keeps_only_unheard_results_behind_the_new_reply(call, started):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, b)
    assert await out.accept_speech(b)
    old = b.metadata["audio_playback"]
    if started:
        old.mark_started()
    await output_frame(out, a)
    await call.interrupt()
    assert old.cancelled
    await call.stop_audio(b)
    await output_frame(out, BotStoppedSpeakingFrame())
    assert not queued(call)
    await call.finish_reply()
    assert queued(call) == [a.ref if started else b.ref]
    if not started:
        retry = out.queue_frame.await_args.args[0]
        assert retry.retry and retry.spoken_text == b.spoken_text
        await play(call, retry)
        await call.stop_audio(b)
        assert queued(call) == [b.ref]
        await call.stop_audio(retry)
        assert queued(call) == [b.ref, a.ref]
    assert call.run.await_count == 2


async def test_no_audio_yields_to_the_next_report_without_waiting_for_bot_stopped(call):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, a)
    assert await out.accept_speech(a)
    await output_frame(out, b)
    await call.stop_audio(a)
    assert queued(call) == [b.ref]
    await output_frame(out, b)
    await play(call, b)
    await call.stop_audio(b)
    await output_frame(out, BotStoppedSpeakingFrame())
    assert queued(call) == [b.ref]
    assert out.registry.get(a.ref).delivery.no_audio_attempts == 1
    await call.interrupt()
    await call.finish_reply()
    assert queued(call) == [b.ref, a.ref]


@pytest.mark.parametrize("operation", ["cancel", "replace"])
@pytest.mark.parametrize("accepted", [False, True])
async def test_revocation_frees_only_the_matching_reservation_or_attempt(call, operation, accepted):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, a)
    if accepted:
        assert await out.accept_speech(a)
    await output_frame(out, b)
    woken = asyncio.Event()

    async def on_queue(frame):
        if frame is b:
            woken.set()

    out.queue_frame.side_effect = on_queue
    assert (await operate(call.manager, operation, a.ref))["status"] in ("delegated", "cancelled")
    await asyncio.wait_for(woken.wait(), 1)
    if operation == "replace":
        await out.registry.active_tasks()[-1].task
    assert queued(call).count(b.ref) == 1
    assert not await out.accept_speech(a)
    await output_frame(out, b)
    await play(call, b)
    if accepted:
        assert a.metadata["audio_playback"].cancelled
        await call.stop_audio(a)
    assert out.registry.get(b.ref).delivery.playback_state == "playing"
    assert queued(call).count(b.ref) == 1


async def test_waiting_for_a_stream_final_does_not_block_the_other_report(call):
    out, a, b = call.out, call.a, call.b
    a.speech = InvestigationSpeech(deque(["首句。"]))
    await output_frame(out, a)
    assert await out.accept_speech(a)
    await output_frame(out, b)
    await call.interrupt()
    await call.finish_reply()
    assert queued(call) == [b.ref]
    a.speech.final_text = "已复核的结论。"
    a.speech.finished = True
    await out.update_speech(a)
    assert queued(call) == [b.ref]
    with patch.object(LLMAssistantAggregator, "push_frame", new_callable=AsyncMock):
        await out._handle_llm_messages_append(b)
    await out.observe_llm_output(None, LLMFullResponseStartFrame())
    b.metadata["audio_playback"].mark_started()
    await call.stop_audio(b)
    assert queued(call) == [b.ref]
    await end_reply(out)
    assert queued(call) == [b.ref, a.ref]
    assert out.queue_frame.await_args.args[0].spoken_text == "已复核的结论。"


@pytest.mark.parametrize("first", ["speech", "silence"])
async def test_native_queues_chain_two_reports_without_another_input(first):
    """Run the real aggregator, TTS context queues and output frames, offline."""
    registry = InvestigationRegistry()
    reports = []
    for task_type in (GITHUB, WEB):
        entry = registry.prepare(task_type, task_type)
        registry.register(entry)
        reports.append(
            InvestigationResultFrame(
                messages=[],
                task_id=entry.task_id,
                version=entry.version,
                origin_turn=0,
                spoken_text=f"汇报{entry.version}。",
            )
        )
    a, b = reports
    synthesis = []
    ready, finished = asyncio.Event(), asyncio.Event()

    class OfflineTTS(InvestigationTTS):
        async def run_tts(self, text, context_id):
            synthesis.append((text, context_id))
            if first == "silence" and len(synthesis) == 1:
                await self.remove_audio_context(context_id)
                yield None
            else:
                yield TTSAudioRawFrame(bytes(960), 24000, 1, context_id=context_id)

    async def send_to_tts(frame):
        await tts.queue_frame(frame)

    out = InvestigationAggregator(
        LLMContext(), registry, send_to_tts, track_confirms_playback=False
    )
    tts = OfflineTTS(out, api_key="test", speaker="test")
    worker = PipelineWorker(Pipeline([tts, out]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    @worker.event_handler("on_pipeline_started")
    async def started(worker, frame):
        ready.set()

    @out.event_handler("on_after_process_frame")
    async def completed(processor, frame):
        if (
            isinstance(frame, TTSStoppedFrame)
            and registry.get(a.ref).delivery.playback_state == "ended"
        ):
            finished.set()

    async def drive():
        try:
            await asyncio.wait_for(ready.wait(), 3)
            await asyncio.gather(out.queue_frame(b), out.queue_frame(a))
            await asyncio.wait_for(finished.wait(), 3)
        finally:
            if finished.is_set():
                await worker.queue_frame(EndFrame())
            else:
                await runner.cancel()

    await asyncio.wait_for(asyncio.gather(runner.run(), drive()), 8)
    assert [text for text, _ in synthesis] == [b.spoken_text, a.spoken_text]
    assert synthesis[0][1] != synthesis[1][1]
    assert registry.get(b.ref).delivery.playback_state == (
        "ended" if first == "speech" else "unplayed"
    )
    assert registry.get(a.ref).delivery.delivered_attempt == 2


async def test_empty_foreground_restatement_cannot_strand_the_second_report(call):
    out, a, b = call.out, call.a, call.b
    a.spoken_text = ""
    with patch.object(LLMAssistantAggregator, "push_frame", new_callable=AsyncMock):
        await out._handle_llm_messages_append(a)
    start = LLMFullResponseStartFrame()
    start.metadata.update(a.metadata)
    await out.observe_llm_output(None, start)
    await output_frame(out, b)
    # An empty model turn creates no synthesis, so there will be no TTS stop.
    await end_reply(out)
    assert queued(call) == [b.ref]
    assert out.registry.get(a.ref).delivery.no_audio_attempts == 1
    await end_reply(out)
    assert queued(call) == [b.ref]


async def test_unrelated_empty_reply_cannot_release_another_restatement(call):
    out, a, b = call.out, call.a, call.b
    a.spoken_text = ""
    with patch.object(LLMAssistantAggregator, "push_frame", new_callable=AsyncMock):
        await out._handle_llm_messages_append(a)
    await output_frame(out, b)
    await out.observe_llm_output(None, LLMFullResponseStartFrame())
    await end_reply(out)
    assert not queued(call)
    assert out.registry.get(a.ref).delivery.no_audio_attempts == 0
    a.metadata["audio_playback"].mark_started()
    await call.stop_audio(a)
    assert queued(call) == [b.ref]


async def test_a_new_report_cannot_inherit_a_rejected_drafts_position(call):
    out, a, b = call.out, call.a, call.b
    draft = InvestigationResultFrame(
        messages=[],
        task_id=a.task_id,
        version=a.version,
        origin_turn=a.origin_turn,
        spoken_text="待复核的首句。",
        speech=InvestigationSpeech(deque(["待复核的首句。"])),
    )
    await output_frame(out, BotStartedSpeakingFrame())
    await output_frame(out, draft)
    await output_frame(out, b)
    draft.speech.finished = True  # A new tool call invalidates the first draft.
    await output_frame(out, a)
    await output_frame(out, BotStoppedSpeakingFrame())
    assert queued(call) == [b.ref]
    await output_frame(out, b)
    await play(call, b)
    await call.stop_audio(b)
    assert out.queue_frame.await_args.args[0] is a


async def test_a_rejected_stream_does_not_block_or_reorder_verified_results(call):
    out, a, b = call.out, call.a, call.b
    a.speech = InvestigationSpeech(deque(["首句。"]))
    await output_frame(out, a)
    await output_frame(out, b)
    a.speech.finished = True
    assert not await out.accept_speech(a)
    assert queued(call) == [b.ref]
    assert not await out.accept_speech(a)
    assert out.registry.get(a.ref).delivery.pending_result is None
    await output_frame(out, b)
    await play(call, b)
    await call.stop_audio(b)
    assert queued(call) == [b.ref]


@pytest.mark.parametrize("accepted", [False, True])
async def test_hangup_while_both_reports_exist_rejects_late_events(call, accepted):
    out, a, b = call.out, call.a, call.b
    await output_frame(out, a)
    if accepted:
        await play(call, a)
    await output_frame(out, b)
    await call.manager.close()
    await call.stop_audio(a)
    await output_frame(out, BotStoppedSpeakingFrame())
    assert not await out.accept_speech(a)
    assert not await out.accept_speech(b)
    assert not queued(call)
    assert not out.registry.active_tasks() and not out.registry.history
