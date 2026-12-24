#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the single-investigation gate across worker and audio boundaries."""

import asyncio
import io
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from examples.voice.volcengine_github_research import GITHUB_RESEARCH
from examples.voice.volcengine_investigation_harness import (
    InvestigationConclusion,
    InvestigationSpeech,
)
from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigations import InvestigationAggregator, InvestigationManager
from examples.voice.volcengine_web_research import BRAVE_RESEARCH
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    LLMFullResponseStartFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from scripts.volcengine_replay.checks import parse_line
from tests.volcengine_frames import end_reply, output_frame

pytestmark = pytest.mark.asyncio
GITHUB = GITHUB_RESEARCH.name
WEB = BRAVE_RESEARCH.name


class Session:
    """Use real admission and delivery with a controlled worker and output track."""

    def __init__(
        self,
        run,
        *,
        max_concurrent=1,
        queue_speech=None,
        multi_task_changes=True,
        parallel_starts=False,
        max_queued=0,
        max_pending_reports=4,
    ):
        self.out = InvestigationAggregator(
            LLMContext(), InvestigationRegistry(), queue_speech or AsyncMock()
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
            max_concurrent=max_concurrent,
            multi_task_changes=multi_task_changes,
            parallel_starts=parallel_starts,
            max_queued=max_queued,
            max_pending_reports=max_pending_reports,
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
        await self.out.observe_llm_output(None, LLMFullResponseStartFrame())
        await end_reply(self.out)

    async def stop_audio(self, report):
        stop = TTSStoppedFrame()
        stop.metadata.update(report.metadata)
        await output_frame(self.out, stop)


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
    original = manager.registry.current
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
                await session.stop_audio(frame)
        await session.interrupt()
        if stage == "held":
            await out._handle_llm_messages_append(frame)
        assert not manager.registry.history
        assert await session.submit(second, operation) == expected
        if expected in ("delegated", "cancelled"):
            (snapshot,) = manager.registry.history
            assert snapshot.ref == original.ref and snapshot.reason == operation
            assert snapshot.result == "原调查" and snapshot.execution_done
            assert snapshot.delivered_attempt == (1 if stage == "started" else None)
            assert snapshot.playback_state == ("interrupted" if stage == "started" else "pending")
            assert not manager.registry.is_active(snapshot.ref)
        else:
            assert not manager.registry.history
        if stage == "in_transit":
            await out._handle_llm_messages_append(frame)
        if expected == "delegated":
            assert manager.registry.current.version == 2
            await manager.registry.current.task
            assert session.run.await_count == 2
            assert not original.delivery.has_pending_conclusion
        elif expected == "cancelled":
            assert manager.registry.current is None
            assert not original.delivery.has_pending_conclusion
        else:
            assert manager.registry.current is original
            session.run.assert_awaited_once()
            session.front.cancel_task.assert_not_called()
            if expected == "investigation_delivery_pending":
                assert original.delivery.has_pending_conclusion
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
                assert original.delivery.delivered
                await session.interrupt()
                await session.finish_reply()
                out.queue_frame.assert_awaited_once()
                session.run.assert_awaited_once()
                assert not manager.registry.history
                assert await session.submit(second) == "delegated"
                await manager.registry.current.task
                assert manager.registry.history[0].ref == original.ref
                assert manager.registry.history[0].result == "原调查"
                assert session.run.await_count == 2
                assert await session.submit(first) == "investigation_delivery_pending"
    finally:
        finish.set()
        await original.task


async def emit_report(*args, emit, **kwargs):
    await emit(InvestigationConclusion(result="原调查", spoken_text="原调查。"))


async def test_late_playback_after_repeated_replacements_is_isolated_per_call():
    """An old first frame or stop cannot claim or free another call's output."""
    session, other = Session(emit_report), Session(emit_report)
    registry = session.manager.registry
    assert await other.submit(WEB) == "delegated"
    independent = other.manager.registry.current
    await independent.task
    other_frame = other.out.queue_frame.await_args.args[0]
    assert await other.out.accept_speech(other_frame)
    frames = []
    for version in range(1, 13):
        task_type = GITHUB if version % 2 else WEB
        operation = "start" if version == 1 else "replace"
        assert await session.submit(task_type, operation) == "delegated"
        (active,) = registry.active_tasks()
        assert active.version == version
        await active.task
        frame = session.out.queue_frame.await_args.args[0]
        assert await session.out.accept_speech(frame)
        frames.append(frame)

    assert [item.ref.version for item in registry.history] == list(range(2, 12))
    assert independent.version == frames[0].version == 1
    for stale in frames[:-1]:
        stale.metadata["audio_playback"].mark_started()
        await session.stop_audio(stale)
        assert not await session.out.accept_speech(stale)
    await other.stop_audio(frames[0])
    assert not active.delivery.delivered and not independent.delivery.delivered
    frames[-1].metadata["audio_playback"].mark_started()
    assert active.delivery.delivered_attempt == 12
    await session.manager.close()
    assert not registry.active_tasks() and not registry.history
    assert await session.submit(GITHUB) == "stale_request"
    assert session.run.await_count == 12
    other_frame.metadata["audio_playback"].mark_started()
    assert independent.delivery.delivered_attempt == 1
    await other.stop_audio(other_frame)
    assert independent.delivery.playback_state == "ended"
    await other.manager.close()


async def test_close_waits_for_retired_workers_without_blocking_replacement():
    """Drain previously retired workers even if they finish after the last disconnect."""
    started = asyncio.Queue()
    gate = asyncio.Event()
    stopped = []

    async def run(*args, version, emit, **kwargs):
        started.put_nowait(version)
        try:
            await asyncio.Event().wait()
        finally:
            await gate.wait()
            await emit_report(emit=emit)
            stopped.append(version)

    async def cancel(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    session = Session(run)
    session.front.cancel_task.side_effect = cancel
    manager = session.manager
    try:
        for version, task_type in enumerate((WEB, GITHUB, WEB), 1):
            operation = "start" if version == 1 else "replace"
            assert await asyncio.wait_for(session.submit(task_type, operation), 1) == "delegated"
            assert await asyncio.wait_for(started.get(), 1) == version
        assert manager.invalidate("disconnected") == 3
        assert manager.registry.closed and not manager.registry.history
        closing = asyncio.create_task(manager.close())
        await asyncio.sleep(0)
        assert not closing.done()
    finally:
        gate.set()
        await asyncio.wait_for(manager.close(), 1)
    await closing
    assert sorted(stopped) == [1, 2, 3]
    assert session.front.cancel_task.await_count == 3
    session.out.queue_frame.assert_not_awaited()


async def test_replay_reads_actual_deferred_retry_and_delivery_events():
    """Verify the offline replay parser against the production benchmark emitter."""
    session = Session(emit_report)
    output = io.StringIO()
    sink = logger.add(
        output, format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {name} - {message}"
    )
    try:
        assert await session.submit(GITHUB) == "delegated"
        entry = session.manager.registry.current
        await entry.task
        assert await session.out.accept_speech(session.out.queue_frame.await_args.args[0])
        await session.interrupt()
        await session.finish_reply()
        retry = session.out.queue_frame.await_args.args[0]
        assert await session.out.accept_speech(retry)
        retry.metadata["audio_playback"].mark_started()
        await session.stop_audio(retry)
        await session.manager.close()
    finally:
        logger.remove(sink)
    events = [event for line in output.getvalue().splitlines() if (event := parse_line(line))]
    assert [(event.kind, event.attempt) for event in events] == [
        ("accepted", 0),
        ("released", 1),
        ("deferred", 1),
        ("released", 2),
        ("delivered", 2),
        ("playout_ended", 2),
        ("invalidated", 0),
    ]
    assert all(event.task == entry.task_id for event in events[:-1])
    assert events[0].version == events[-1].version == entry.version
    assert events[-1].value == "disconnected"


@pytest.mark.skipif(not hasattr(asyncio, "eager_task_factory"), reason="Requires Python 3.12")
async def test_eager_worker_observes_registration_before_its_first_callback():
    async def run(*args, is_current, emit, **kwargs):
        assert is_current()
        await emit_report(emit=emit)

    session = Session(run)
    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    try:
        loop.set_task_factory(asyncio.eager_task_factory)
        assert await session.submit(WEB) == "delegated"
        entry = session.manager.registry.current
        await entry.task
    finally:
        loop.set_task_factory(previous)
    assert entry.result == "原调查"
    session.out.queue_frame.assert_awaited_once()


@pytest.mark.parametrize("mismatch", ["id", "version"])
async def test_mismatched_result_cannot_reach_context_tts_or_history(mismatch):
    session = Session(emit_report)
    assert await session.submit(WEB) == "delegated"
    registry = session.manager.registry
    await registry.current.task
    report = session.out.queue_frame.await_args.args[0]
    if mismatch == "id":
        report.task_id = "unrelated"
    else:
        report.version += 1
    await session.out._handle_llm_messages_append(report)
    assert not await session.out.accept_speech(report)
    await session.manager._deliver(report.ref, "错误的结论")
    session.out.queue_frame.assert_awaited_once()
    assert not registry.current.delivery.delivered
    assert await session.submit(WEB, "cancel") == "cancelled"
    assert registry.history[0].result == "原调查"
    assert "原调查" not in session.manager.routing_state()


async def test_failed_replacement_keeps_version_pending_report_and_history():
    session = Session(emit_report)
    assert await session.submit(WEB) == "delegated"
    registry = session.manager.registry
    original = registry.current
    await original.task
    report = session.out.queue_frame.await_args.args[0]
    await session.interrupt()
    await session.out._handle_llm_messages_append(report)
    with patch.object(session.front, "create_task", side_effect=RuntimeError("closed")):
        with pytest.raises(RuntimeError, match="closed"):
            await session.submit(GITHUB, "replace")
    assert registry.current is original and registry.version == 1
    assert original.delivery.has_pending_conclusion and not registry.history
    session.front.cancel_task.assert_not_called()
    assert await session.submit(GITHUB, "replace") == "delegated"
    await registry.current.task
    assert registry.current.version == 2 and registry.history[0].ref == original.ref


@pytest.mark.parametrize("reason", ["cancel", "replace", "disconnected"])
async def test_retired_stream_cannot_publish_a_late_final_result(reason):
    ready, finish = asyncio.Event(), asyncio.Event()

    async def run(*args, version, emit, is_current, **kwargs):
        if version != 1:
            await emit(InvestigationConclusion("新调查"))
            return
        draft = InvestigationSpeech(deque(["未定稿。"]))
        await emit(draft)
        frame = session.out.queue_frame.await_args.args[0]
        assert await session.out.accept_speech(frame)
        ready.set()
        await finish.wait()
        assert not is_current()
        draft.finished = True
        draft.final_text = "旧调查的迟到定稿"
        await emit(draft)
        await emit(InvestigationConclusion("旧调查的迟到结论"))

    session = Session(run)
    registry = session.manager.registry
    assert await session.submit(WEB) == "delegated"
    first = registry.current
    try:
        await asyncio.wait_for(ready.wait(), timeout=2)
        frame = session.out.queue_frame.await_args.args[0]
        if reason == "replace":
            assert await session.submit(GITHUB, "replace") == "delegated"
            await registry.current.task
        else:
            assert session.manager.invalidate(reason) == 1
        finish.set()
        await first.task
        frame.metadata["audio_playback"].mark_started()
        assert not first.delivery.delivered
        assert not registry.is_active(first.ref)
        assert session.out.queue_frame.await_count == (2 if reason == "replace" else 1)
        if reason == "disconnected":
            assert not registry.history and not registry.active_tasks()
            assert await session.submit(WEB) == "stale_request"
        else:
            (snapshot,) = registry.history
            assert snapshot.reason == reason and snapshot.result is None
            assert not snapshot.execution_done
            if reason == "replace":
                assert registry.current.result == "新调查"
            else:
                assert await session.submit(WEB, "cancel") == "no_investigation"
                assert len(registry.history) == 1
    finally:
        finish.set()
        await first.task


async def test_blocked_start_cannot_open_a_clarification_that_holds_the_old_report():
    session = Session(emit_report)
    assert await session.submit(WEB) == "delegated"
    await session.manager.registry.current.task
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
    first = manager.registry.current
    await first.task
    for index in range(2):
        out.queue_frame.assert_awaited_once()
        report = out.queue_frame.await_args.args[0]
        out.queue_frame.reset_mock()
        assert await out.accept_speech(report)
        await session.stop_audio(report)
        await session.stop_audio(report)  # duplicate stop for the same attempt
        assert first.delivery.no_audio_attempts == index + 1
        assert first.delivery.playback_state == "unplayed"
        await output_frame(out, BotStoppedSpeakingFrame())
        out.queue_frame.assert_not_called()
        report.metadata["audio_playback"].mark_started()
        assert not first.delivery.delivered
        await session.interrupt()
        report.metadata["audio_playback"].mark_started()
        assert not first.delivery.delivered
        assert await session.submit(GITHUB) == "investigation_delivery_pending"
        out.queue_frame.assert_not_called()
        await session.finish_reply()
        assert first.delivery.paused == (index == 1)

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
            await session.stop_audio(retry)
            assert first.delivery.no_audio_attempts == 3
            await session.interrupt()
            await session.finish_reply()
            assert first.delivery.paused
            out.queue_frame.assert_awaited_once()
            session.run.assert_awaited_once()
            return
        retry.metadata["audio_playback"].mark_started()
        assert first.delivery.delivered
        session.run.assert_awaited_once()
        await session.interrupt()
        assert await session.submit(GITHUB) == "delegated"
        await manager.registry.current.task
    elif operation == "cancel":
        assert await session.submit(WEB, operation) == "cancelled"
        assert manager.registry.current is None
    else:
        assert await session.submit(GITHUB, operation) == "delegated"
        await manager.registry.current.task
        assert manager.registry.current.version == 2
    assert not first.delivery.has_pending_conclusion
    (snapshot,) = manager.registry.history
    assert snapshot.no_audio_attempts == 2
    assert snapshot.delivered_attempt == (3 if operation == "retry_delivery" else None)
    if current := manager.registry.current:
        assert not current.delivery.paused and current.delivery.no_audio_attempts == 0
        assert not current.delivery.delivered and not current.delivery.retry_requested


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
        await session.manager.registry.current.task
    await session.interrupt()
    if stage == "before_report":
        assert "异常结束" in session.manager.routing_state()
        assert await session.submit(WEB) == "delegated"
        await session.manager.registry.current.task
        (snapshot,) = session.manager.registry.history
        assert snapshot.report_state == "failed" and snapshot.result is None
    else:
        assert await session.submit(WEB) == "investigation_delivery_pending"
        assert session.manager.registry.current.version == 1
        session.run.assert_awaited_once()
        assert not session.manager.registry.history
        assert await session.submit(GITHUB, "cancel") == "cancelled"
        (snapshot,) = session.manager.registry.history
        assert snapshot.report_state == "submitted"
        assert (
            snapshot.result
            == {
                "queued": "原调查",
                "stream": "首句。完整结论。",
                "failure_message": "这次后台调查未能完成。",
            }[stage]
        )


async def test_cancel_before_worker_start_does_not_lock_session():
    session = Session(emit_report)
    assert await session.submit(WEB) == "delegated"
    task = session.manager.registry.current.task
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await session.interrupt()
    assert await session.submit(GITHUB) == "delegated"
    await session.manager.registry.current.task
    session.run.assert_awaited_once()
