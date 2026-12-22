#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Verify report delivery at the WebRTC audio boundary."""

import asyncio
import runpy
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from examples.voice.volcengine_investigation_harness import InvestigationSpeech
from examples.voice.volcengine_investigation_registry import Investigation, InvestigationRef
from examples.voice.volcengine_investigations import (
    InvestigationAggregator,
    InvestigationManager,
    InvestigationResultFrame,
    InvestigationTTS,
)
from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.volcengine.tts import VolcengineTTSService


def make_delivery():
    delivery = InvestigationAggregator(LLMContext(), lambda ref: ref.version == 1, AsyncMock())
    delivery.queue_frame = AsyncMock()
    return delivery


def conclusion():
    frame = InvestigationResultFrame(
        messages=[{"role": "developer", "content": "原始结论"}],
        run_llm=True,
        version=1,
        task_id="one",
        origin_turn=0,
        spoken_text="原始结论。",
    )
    frame.interruptible = False
    return frame


async def interrupt_with_poem(delivery):
    turn = delivery.start_user_input()
    await delivery.finish_user_input(turn, has_reply=True)
    delivery.queue_frame.assert_not_awaited()
    await delivery.observe_llm_output(None, LLMFullResponseStartFrame())
    await delivery.observe_llm_output(None, LLMTextFrame("空山不见人，但闻人语响。"))
    end = LLMFullResponseEndFrame()
    await delivery.observe_llm_output(None, end)
    delivery._bot_speaking = True
    with patch.object(LLMAssistantAggregator, "process_frame", new_callable=AsyncMock):
        await delivery.process_frame(end, FrameDirection.DOWNSTREAM)
    delivery.queue_frame.assert_not_awaited()
    delivery._bot_speaking = False
    await delivery._queue_pending_result()
    await delivery._queue_pending_result()
    delivery.queue_frame.assert_awaited_once()
    return delivery.queue_frame.await_args.args[0]


@pytest.mark.asyncio
async def test_interruption_before_first_frame_keeps_unheard_conclusion():
    delivery = make_delivery()
    report = conclusion()
    assert await delivery.accept_speech(report)
    retry = await interrupt_with_poem(delivery)
    assert retry.spoken_text == report.spoken_text
    assert delivery.delivered_version is None


@pytest.mark.asyncio
async def test_stream_acceptance_is_not_playout():
    delivery = make_delivery()
    report = conclusion()
    report.speech = InvestigationSpeech(deque(["首句。"]))
    assert await delivery.accept_speech(report)
    assert report.speech.accepted
    assert delivery.delivered_version is None


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["before_interrupt", "during_poem", "after_poem"])
async def test_stream_retains_only_reviewed_final_text(finish):
    delivery = make_delivery()
    report = conclusion()
    report.speech = InvestigationSpeech(deque(["首句。"]))
    assert await delivery.accept_speech(report)
    report.speech.sentences.clear()  # consumed by the first TTS context

    async def finish_report():
        report.speech.final_text = "首句。已核实的完整结论。"
        report.speech.finished = True
        await delivery.update_speech(report)

    if finish == "before_interrupt":
        await finish_report()
    turn = delivery.start_user_input()
    if finish == "during_poem":
        await finish_report()
    await delivery.finish_user_input(turn, has_reply=True)
    delivery.queue_frame.assert_not_awaited()
    delivery._waiting_for_reply = False
    await delivery._queue_pending_result()
    if finish == "after_poem":
        delivery.queue_frame.assert_not_awaited()
        await finish_report()
    await delivery.update_speech(report)
    await delivery._queue_pending_result()
    delivery.queue_frame.assert_awaited_once()
    retry = delivery.queue_frame.await_args.args[0]
    assert retry.speech is None and retry.spoken_text == report.speech.final_text
    assert retry.version == report.version and retry.task_id == report.task_id
    assert not retry.interruptible
    await delivery._handle_llm_messages_append(retry)
    assert delivery._queue_speech.await_args.args[0] is retry
    assert await delivery.accept_speech(retry)
    assert not await delivery.accept_speech(retry)
    report.metadata["audio_playback"].mark_started()
    assert delivery.delivered_version is None
    retry.metadata["audio_playback"].mark_started()
    assert delivery.delivered_version == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("interruptions", [0, 1, 2, 4])
async def test_only_first_frame_of_live_attempt_commits_delivery(interruptions):
    delivery = make_delivery()
    report = conclusion()
    tokens = []
    for _ in range(interruptions):
        assert await delivery.accept_speech(report)
        tokens.append(report.metadata["audio_playback"])
        report = await interrupt_with_poem(delivery)
        delivery.queue_frame.reset_mock()
    assert await delivery.accept_speech(report)
    for stale in tokens:
        assert stale.cancelled
        stale.mark_started()
    assert delivery.delivered_version is None
    token = report.metadata["audio_playback"]
    token.mark_started()
    token.mark_started()
    assert delivery.delivered_version == 1
    turn = delivery.start_user_input()
    assert token.cancelled
    await delivery.finish_user_input(turn, has_reply=False)
    assert "打断" in delivery.playback_hint(1)
    delivery.queue_frame.assert_not_awaited()
    assert not await delivery.accept_speech(report)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["accepted", "awaiting_final", "pending", "retry", "playing"])
@pytest.mark.parametrize("reason", ["replace", "cancel", "disconnected"])
async def test_invalidation_rejects_late_audio_and_results(stage, reason):
    delivery = make_delivery()
    manager = InvestigationManager(Mock(), delivery, {})
    delivery._is_current = manager.registry.is_active
    manager.registry.register(Investigation(InvestigationRef("one", 1), "github", "test"))
    report = conclusion()
    if stage == "awaiting_final":
        report.speech = InvestigationSpeech(deque(["首句。"]))
    assert await delivery.accept_speech(report)
    token = report.metadata["audio_playback"]
    if stage == "playing":
        token.mark_started()
    if stage in ("pending", "awaiting_final"):
        delivery.start_user_input()
    if stage == "retry":
        report = await interrupt_with_poem(delivery)
        assert await delivery.accept_speech(report)
        token = report.metadata["audio_playback"]
        delivery.queue_frame.reset_mock()
    manager.invalidate(reason)
    assert token.cancelled
    if reason == "replace":
        manager.registry.register(Investigation(InvestigationRef("two", 2), "github", "test"))
    if report.speech:
        report.speech.finished = True
        report.speech.final_text = "旧结论"
        await delivery.update_speech(report)
    token.mark_started()
    await delivery.finish_user_input(delivery.current_turn, has_reply=False)
    assert delivery.delivered_version == (1 if stage == "playing" else None)
    delivery.queue_frame.assert_not_awaited()
    assert not await delivery.accept_speech(report)
    assert delivery._awaiting_final is delivery._pending_result is None


@pytest.mark.asyncio
async def test_foreground_restatement_rolls_back_only_unheard_instruction():
    delivery = make_delivery()
    report = conclusion()
    report.origin_turn = -1
    history = [dict(report.messages[0]), {"role": "user", "content": "之前的问题"}]
    delivery._context.add_messages(history)
    with patch.object(LLMAssistantAggregator, "push_frame", new_callable=AsyncMock) as send:
        await delivery._handle_llm_messages_append(report)
        frame = send.await_args.args[0]
        assert isinstance(frame, LLMContextFrame)
        assert frame.metadata["audio_playback"] is report.metadata["audio_playback"]
        assert len(frame.context.get_messages()) == 3
    retry = await interrupt_with_poem(delivery)
    assert frame.metadata["audio_playback"].cancelled
    assert delivery._context.get_messages() == history
    assert retry.spoken_text == report.spoken_text
    await delivery._handle_llm_messages_append(retry)
    delivery._queue_speech.assert_awaited_once_with(retry)


@pytest.mark.asyncio
async def test_progress_during_interjection_changes_only_when_final_report_is_available():
    delivery = make_delivery()
    manager = InvestigationManager(Mock(), delivery, {})
    manager.registry.register(Investigation(InvestigationRef("one", 1), "github", "test"))
    report = conclusion()
    report.speech = InvestigationSpeech(deque(["首句。"]))
    assert await delivery.accept_speech(report)
    delivery.start_user_input()
    assert "正在执行" in manager.routing_state()
    report.speech.final_text = "首句。完整结论。"
    report.speech.finished = True
    await delivery.update_speech(report)
    state = manager.routing_state()
    assert "调查已完成" in state and "只答插问" in state and "正在执行" not in state
    assert "完整结论" not in state
    assert "调查已完成" not in delivery.playback_hint(2)
    delivery.discard_result(1)
    assert "调查已完成" not in manager.routing_state()


@pytest.mark.asyncio
async def test_routing_distinguishes_execution_from_playback_and_ignores_old_stops():
    delivery = make_delivery()
    manager = InvestigationManager(Mock(), delivery, {})
    task = asyncio.create_task(asyncio.sleep(0))
    manager.registry.register(
        Investigation(InvestigationRef("one", 1), "github", "test", task=task)
    )
    report = conclusion()
    assert await delivery.accept_speech(report)
    assert "正在执行" in manager.routing_state()
    await task
    assert "已结束执行" in manager.routing_state() and "尚未开播" in manager.routing_state()
    stop = TTSStoppedFrame()
    stop.metadata.update(report.metadata)
    retry = await interrupt_with_poem(delivery)
    assert await delivery.accept_speech(retry)
    retry.metadata["audio_playback"].mark_started()
    with patch.object(LLMAssistantAggregator, "process_frame", new_callable=AsyncMock):
        await delivery.process_frame(stop, FrameDirection.DOWNSTREAM)
        assert "已经开播" in manager.routing_state()
        stop.metadata.update(retry.metadata)
        await delivery.process_frame(stop, FrameDirection.DOWNSTREAM)
        assert "播放已结束" in manager.routing_state()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["prepared_stream", "prepared_text", "foreground_llm"])
async def test_report_audio_is_identified_by_context_not_the_next_speaker(mode):
    delivery = make_delivery()
    tts = InvestigationTTS(delivery, api_key="test", speaker="test")
    report = conclusion()
    if mode == "prepared_stream":
        report.speech = InvestigationSpeech(deque(["首句。"]))
    with (
        patch.object(
            VolcengineTTSService, "_handle_aggregated_text", new_callable=AsyncMock
        ) as speak,
        patch.object(VolcengineTTSService, "push_frame", new_callable=AsyncMock),
        patch.object(tts._audio_context_manager, "put_frame", new_callable=AsyncMock),
    ):
        if mode == "foreground_llm":
            report.origin_turn = -1
            delivery._maybe_push_context = AsyncMock()
            await delivery._handle_llm_messages_append(report)
            start = LLMFullResponseStartFrame()
            start.metadata.update(report.metadata)
            await tts.process_frame(start, FrameDirection.DOWNSTREAM)
            context_id = tts._turn_context_id
        else:
            await tts.process_frame(report, FrameDirection.DOWNSTREAM)
            context_id = speak.await_args.args[1]
        token = report.metadata["audio_playback"]
        for context in ["greeting", context_id, "poem"]:
            frame = TTSAudioRawFrame(bytes(640), 16000, 1, context_id=context)
            await tts.push_frame(frame)
            assert frame.metadata.get("audio_playback") is (
                token if context == context_id else None
            )
        stop = TTSStoppedFrame(context_id=context_id)
        await tts.push_frame(stop)
        assert stop.metadata["audio_playback"] is token
        assert delivery.delivered_version is None
        assert context_id not in tts._playbacks


@pytest.mark.asyncio
async def test_empty_turn_must_reach_both_aggregators_before_retry():
    delivery = make_delivery()
    assert await delivery.accept_speech(conclusion())
    turn = delivery.start_user_input()
    delivery._user_speaking = True
    await delivery.finish_user_input(turn, has_reply=False)
    delivery.queue_frame.assert_not_awaited()
    delivery._user_speaking = False
    await delivery._queue_pending_result()
    delivery.queue_frame.assert_awaited_once()


@pytest.mark.asyncio
async def test_empty_tts_does_not_spin_or_count_as_playback():
    delivery = make_delivery()
    report = conclusion()
    assert await delivery.accept_speech(report)
    stop = TTSStoppedFrame()
    stop.metadata.update(report.metadata)
    with patch.object(LLMAssistantAggregator, "process_frame", new_callable=AsyncMock):
        await delivery.process_frame(stop, FrameDirection.DOWNSTREAM)
    assert delivery.delivered_version is None
    assert "尚未开播" in delivery.playback_hint(1)
    assert (await interrupt_with_poem(delivery)).spoken_text == report.spoken_text


@pytest.mark.asyncio
async def test_new_tool_after_provisional_stream_does_not_replay_rejected_draft():
    delivery = make_delivery()
    report = conclusion()
    report.speech = InvestigationSpeech(deque(["待核实。"]))
    assert await delivery.accept_speech(report)
    report.speech.finished = True
    await delivery.update_speech(report)
    assert report.metadata["audio_playback"].cancelled
    assert delivery._pending_result is None
    assert not await delivery.accept_speech(report)
    assert await delivery.accept_speech(conclusion())


@pytest.mark.asyncio
@pytest.mark.parametrize("using_track", [True, False])
async def test_only_non_webrtc_transports_use_successful_write_as_fallback(using_track):
    delivery = InvestigationAggregator(
        LLMContext(), lambda _: True, AsyncMock(), track_confirms_playback=using_track
    )
    report = conclusion()
    assert await delivery.accept_speech(report)
    audio = TTSAudioRawFrame(bytes(640), 16000, 1)
    audio.metadata.update(report.metadata)
    with patch.object(LLMAssistantAggregator, "process_frame", new_callable=AsyncMock):
        await delivery.process_frame(audio, FrameDirection.DOWNSTREAM)
    assert delivery.delivered_version == (None if using_track else 1)


@pytest.mark.parametrize("tracked", [True, False])
def test_benchmark_excludes_interjection_and_preserves_historical_release(tmp_path, tracked):
    pytest.importorskip("aiortc")
    script = Path(__file__).parents[1] / "scripts/volcengine-investigation-benchmark.py"
    benchmark = runpy.run_path(str(script))
    log = tmp_path / "playback.log"
    lines = ["voice_timing event=playout_stop elapsed_ms=0"]
    events = ["ready"]
    if tracked:
        lines.extend(
            [
                "event=result_released attempt=1",
                "event=report_text_to_tts elapsed_ms=0",
                "event=result_deferred attempt=1",
                "voice_timing event=playout_start elapsed_ms=0",
                "voice_timing event=playout_stop elapsed_ms=0",
                "event=result_released attempt=2",
                "event=result_delivered attempt=2",
                "event=result_playout_ended attempt=2",
            ]
        )
        events.extend(["released", "deferred", "released"])
    else:
        lines.extend(
            [
                "event=report_text_to_tts elapsed_ms=0",
                "voice_timing event=playout_start elapsed_ms=0",
                "voice_timing event=playout_stop elapsed_ms=0",
            ]
        )
    events.append("delivered")
    log.write_text("".join(f"2026-12-18 10:00:0{i}.000 {line}\n" for i, line in enumerate(lines)))
    playout = benchmark["playout_summary"](log, 0)
    assert playout["confirmation_to_report_ms"] == (7000 if tracked else 2000)
    assert playout["report_playout_ms"] == 1000
    summary = benchmark["summarize"](
        [
            {"event": event, "task_id": "one", "time_ns": i * 1_000_000}
            for i, event in enumerate(events)
        ],
        "sha",
    )
    assert summary["ready_to_delivery_ms"] == 1
    assert summary["ready_to_first_frame_ms"] == (4 if tracked else None)
    assert summary["release_to_first_frame_ms"] == (3 if tracked else None)
    assert summary["deferred_count"] == int(tracked)
