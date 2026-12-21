#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the single-investigation gate across worker and audio boundaries."""

import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from examples.voice.volcengine_github_research import GITHUB_RESEARCH
from examples.voice.volcengine_investigation_harness import (
    InvestigationConclusion,
    InvestigationSpeech,
)
from examples.voice.volcengine_investigations import InvestigationAggregator, InvestigationManager
from examples.voice.volcengine_web_research import BRAVE_RESEARCH
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection

pytestmark = pytest.mark.asyncio
GITHUB = GITHUB_RESEARCH.name
WEB = BRAVE_RESEARCH.name


class Session:
    """Use real admission and delivery with a controlled worker and output track."""

    def __init__(self, run):
        self.out = InvestigationAggregator(
            LLMContext(), lambda version: self.manager.is_current(version), AsyncMock()
        )
        self.out.queue_frame = AsyncMock()
        self.run = AsyncMock(side_effect=run)
        self.front = SimpleNamespace(
            create_task=lambda coro, name: asyncio.create_task(coro), cancel_task=AsyncMock()
        )
        self.manager = InvestigationManager(
            self.front,
            self.out,
            {
                definition.name: SimpleNamespace(definition=definition, run=self.run)
                for definition in (GITHUB_RESEARCH, BRAVE_RESEARCH)
            },
        )

    async def submit(self, task_type, operation="start"):
        callback = AsyncMock()
        self.out.transcript_turn = self.out.current_turn
        with self.manager.inference_scope():
            await self.manager.tool().handler(
                SimpleNamespace(
                    arguments=dict(operation=operation, task_type=task_type, request="独立调查"),
                    result_callback=callback,
                    tool_call_id="test",
                    pipeline_worker=None,
                )
            )
        return callback.await_args.args[0]["status"]

    async def interrupt(self):
        turn = self.out.start_user_input()
        await self.out.finish_user_input(turn, has_reply=True)

    async def finish_reply(self):
        end = LLMFullResponseEndFrame()
        await self.out.observe_llm_output(None, LLMFullResponseStartFrame())
        await self.out.observe_llm_output(None, end)
        with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
            await self.out.process_frame(end, FrameDirection.DOWNSTREAM)
        await self.out._queue_pending_result()

    async def no_audio(self, report):
        stop = TTSStoppedFrame()
        stop.metadata.update(report.metadata)
        with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
            await self.out.process_frame(stop, FrameDirection.DOWNSTREAM)


@pytest.mark.parametrize("first", [GITHUB, WEB])
@pytest.mark.parametrize("second", [GITHUB, WEB])
@pytest.mark.parametrize(
    "stage,operation,expected",
    [
        ("running", "start", "investigation_in_progress"),
        ("in_transit", "start", "investigation_delivery_pending"),
        ("held", "start", "investigation_delivery_pending"),
        ("before_frame", "start", "investigation_delivery_pending"),
        ("no_audio", "start", "investigation_delivery_pending"),
        ("started", "start", "delegated"),
        ("started_running", "start", "investigation_in_progress"),
        ("held", "replace", "delegated"),
        ("held", "cancel", "cancelled"),
    ],
)
async def test_second_request_at_audio_boundaries(first, second, stage, operation, expected):
    emitted = asyncio.Event()
    finish = asyncio.Event()

    async def run(*args, version, emit, **kwargs):
        if version == 1:
            if stage != "running":
                await emit(InvestigationConclusion(result="原调查", spoken_text="原调查。"))
            emitted.set()
            if stage in ("running", "started_running"):
                await finish.wait()
        else:
            await emit(InvestigationConclusion(result="新调查", spoken_text="新调查。"))

    session = Session(run)
    manager, out = session.manager, session.out
    assert await session.submit(first) == "delegated"
    original = manager._current
    try:
        await asyncio.wait_for(emitted.wait(), timeout=2)
        if stage not in ("running", "started_running"):
            await original.task
        if stage != "running":
            frame = out.queue_frame.await_args.args[0]
        if stage in ("before_frame", "no_audio", "started", "started_running"):
            assert await out.accept_speech(frame)
            if stage.startswith("started"):
                frame.metadata["audio_playback"].mark_started()
            if stage == "no_audio":
                await session.no_audio(frame)
        await session.interrupt()
        if stage == "held":
            await out._handle_llm_messages_append(frame)
        assert await session.submit(second, operation) == expected
        if stage == "in_transit":
            await out._handle_llm_messages_append(frame)
        if expected == "delegated":
            assert manager.is_current(2)
            await manager._current.task
            assert session.run.await_count == 2
            assert not out.has_pending_conclusion(1)
        elif expected == "cancelled":
            assert manager._current is None
            assert not out.has_pending_conclusion(1)
        else:
            assert manager._current is original
            session.run.assert_awaited_once()
            session.front.cancel_task.assert_not_called()
            if expected == "investigation_delivery_pending":
                assert out.has_pending_conclusion(1)
                assert "尚未开播" in manager.routing_state()
                out.queue_frame.reset_mock()
                await session.finish_reply()
                out.queue_frame.assert_awaited_once()
                retained = out.queue_frame.await_args.args[0]
                assert retained.task_id == original.task_id
                assert retained.spoken_text == "原调查。"
                if retained.retry:
                    assert await out.accept_speech(retained)
                else:
                    with patch.object(
                        LLMAssistantAggregator, "_handle_llm_messages_append", AsyncMock()
                    ):
                        await out._handle_llm_messages_append(retained)
                retained.metadata["audio_playback"].mark_started()
                assert out.delivered_version == 1
                await session.interrupt()
                await session.finish_reply()
                out.queue_frame.assert_awaited_once()
                session.run.assert_awaited_once()
                assert await session.submit(second) == "delegated"
                await manager._current.task
                assert session.run.await_count == 2
                assert await session.submit(first) == "investigation_delivery_pending"
    finally:
        finish.set()
        await original.task


async def emit_report(*args, emit, **kwargs):
    await emit(InvestigationConclusion(result="原调查", spoken_text="原调查。"))


async def test_blocked_start_cannot_open_a_clarification_that_holds_the_old_report():
    session = Session(emit_report)
    assert await session.submit(WEB) == "delegated"
    await session.manager._current.task
    frame = session.out.queue_frame.await_args.args[0]
    await session.interrupt()
    await session.out._handle_llm_messages_append(frame)
    target = session.manager.targets[GITHUB]
    with patch.object(target, "validate") as validate:
        assert await session.submit(GITHUB) == "investigation_delivery_pending"
        validate.assert_not_called()
    assert not target.pending
    session.out.queue_frame.reset_mock()
    await session.finish_reply()
    session.out.queue_frame.assert_awaited_once_with(frame)


@pytest.mark.parametrize("operation", ["retry_delivery", "retry_silent", "cancel", "replace"])
async def test_repeated_empty_audio_holds_until_explicit_action(operation):
    session = Session(emit_report)
    out, manager = session.out, session.manager
    assert "retry_delivery" in manager.tool().properties["operation"]["enum"]
    assert await session.submit(WEB, "retry_delivery") == "no_paused_delivery"
    assert await session.submit(WEB) == "delegated"
    await manager._current.task
    for index in range(2):
        out.queue_frame.assert_awaited_once()
        report = out.queue_frame.await_args.args[0]
        out.queue_frame.reset_mock()
        assert await out.accept_speech(report)
        await session.no_audio(report)
        await session.no_audio(report)  # duplicate stop for the same attempt
        await session.interrupt()
        report.metadata["audio_playback"].mark_started()
        assert out.delivered_version is None
        assert await session.submit(GITHUB) == "investigation_delivery_pending"
        out.queue_frame.assert_not_called()
        await session.finish_reply()
        assert out.delivery_paused(1) == (index == 1)

    await session.interrupt()
    await session.finish_reply()
    out.queue_frame.assert_not_called()
    assert "暂停" in manager.routing_state()
    await session.interrupt()
    if operation.startswith("retry"):
        assert await session.submit(GITHUB, "retry_delivery") == "no_paused_delivery"
        with manager.inference_scope():
            assert await session.submit(WEB, "retry_delivery") == "delivery_retry_scheduled"
            # A second tool call from the old snapshot cannot undo this decision.
            callback = AsyncMock()
            await manager.tool().handler(
                SimpleNamespace(arguments={"operation": "cancel"}, result_callback=callback)
            )
            assert callback.await_args.args[0]["status"] == "stale_request"
        assert await session.submit(WEB, "retry_delivery") == "no_paused_delivery"
        out.queue_frame.assert_not_called()
        await session.finish_reply()
        out.queue_frame.assert_awaited_once()
        retry = out.queue_frame.await_args.args[0]
        assert retry.version == 1 and retry.spoken_text == "原调查。"
        assert await out.accept_speech(retry)
        if operation == "retry_silent":
            await session.no_audio(retry)
            await session.interrupt()
            await session.finish_reply()
            assert out.delivery_paused(1)
            out.queue_frame.assert_awaited_once()
            session.run.assert_awaited_once()
            return
        retry.metadata["audio_playback"].mark_started()
        assert out.delivered_version == 1
        session.run.assert_awaited_once()
        await session.interrupt()
        assert await session.submit(GITHUB) == "delegated"
        await manager._current.task
    elif operation == "cancel":
        assert await session.submit(WEB, operation) == "cancelled"
        assert manager._current is None
    else:
        assert await session.submit(GITHUB, operation) == "delegated"
        await manager._current.task
        assert manager.is_current(2)
    assert not out.has_pending_conclusion(1)


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("stage", ["before_report", "queued", "stream", "failure_message"])
async def test_worker_exit_only_frees_slot_without_report(stage, error):
    async def run(*args, version, emit, **kwargs):
        if version != 1:
            return
        if stage == "queued":
            await emit_report(emit=emit)
        elif stage == "stream":
            speech = InvestigationSpeech(deque(["首句。"]))
            await emit(speech)
            stream = session.out.queue_frame.await_args.args[0]
            assert await session.out.accept_speech(stream)
            speech.finished = True
            speech.final_text = "首句。完整结论。"
            await emit(speech)
        elif stage == "failure_message":
            await emit(InvestigationConclusion("这次后台调查未能完成。"))
        raise error()

    session = Session(run)
    assert await session.submit(GITHUB) == "delegated"
    with pytest.raises(error):
        await session.manager._current.task
    await session.interrupt()
    if stage == "before_report":
        assert "异常结束" in session.manager.routing_state()
        assert await session.submit(WEB) == "delegated"
        await session.manager._current.task
    else:
        assert await session.submit(WEB) == "investigation_delivery_pending"
        assert session.manager.is_current(1)
        session.run.assert_awaited_once()


async def test_cancel_before_worker_start_does_not_lock_session():
    session = Session(emit_report)
    assert await session.submit(WEB) == "delegated"
    task = session.manager._current.task
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await session.interrupt()
    assert await session.submit(GITHUB) == "delegated"
    await session.manager._current.task
    session.run.assert_awaited_once()
