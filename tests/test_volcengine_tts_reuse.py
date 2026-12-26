#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise TTS connection reuse through the binary event protocol without network access."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from websockets.protocol import State

from pipecat.frames.frames import CancelFrame, EndFrame, TTSSpeakFrame, TTSStoppedFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.volcengine import tts
from pipecat.workers.runner import WorkerRunner


class Socket:
    """A sequential provider that replies to actual client frames, including session IDs."""

    def __init__(self):
        self.state = State.OPEN
        self.sent = []
        self.incoming = asyncio.Queue()
        self.closes = 0
        self.failure = None
        self.starting = asyncio.Event()

    def reply(self, event, identifier, payload=b""):
        self.incoming.put_nowait(
            b"\x11\x94\x10\x00"
            + event.to_bytes(4, "big")
            + tts._field(identifier.encode())
            + tts._field(payload)
        )

    async def send(self, data):
        event = int.from_bytes(data[4:8], "big")
        sid = data[12 : 12 + int.from_bytes(data[8:12], "big")].decode() if event >= 100 else ""
        self.sent.append((event, sid))
        if event == tts._START_CONNECTION:
            self.reply(tts._CONNECTION_STARTED, "connection")
        elif event == tts._START_SESSION:
            self.starting.set()
            if self.failure != "timeout":
                self.reply(tts._SESSION_STARTED, "stale" if self.failure == "wrong_id" else sid)
        elif event == tts._TASK_REQUEST and self.failure == "send":
            raise OSError("text may already be on the wire")
        elif event == tts._FINISH_SESSION:
            if self.failure != "silent":
                self.reply(tts._AUDIO, sid, bytes(960))
            self.reply(153 if self.failure == "rejected" else tts._SESSION_FINISHED, sid)

    async def recv(self):
        return await self.incoming.get()

    async def close(self):
        self.closes += 1
        self.state = State.CLOSED


@pytest.fixture
def provider(monkeypatch):
    sockets = []

    async def connect(*args, **kwargs):
        sockets.append(Socket())
        return sockets[-1]

    monkeypatch.setattr(tts, "connect_voice", connect)
    return sockets


def make_service(**kwargs):
    async def cancel(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    service = tts.VolcengineTTSService(api_key="offline", speaker="offline", **kwargs)
    service._sample_rate = 24000
    service.create_task = asyncio.create_task
    service.cancel_task = cancel
    service.append_to_audio_context = AsyncMock()
    service.remove_audio_context = AsyncMock()
    service.start_tts_usage_metrics = AsyncMock()
    service.push_error = AsyncMock()
    return service


async def submit(service, context):
    service._turn_context_id = context
    async for _ in service.run_tts("你好。", context):
        pass


async def finish(service, context):
    session = service._sessions[context]
    await service.flush_audio(context)
    await asyncio.wait_for(session.receiver, 1)
    return session.session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_path", ["stop", "cancel", "cleanup"])
async def test_only_connection_is_reused_and_closed_once(provider, exit_path):
    service = make_service()
    await submit(service, "hello")
    await submit(service, "hello")
    first = await finish(service, "hello")
    await submit(service, "answer")
    (socket,) = provider
    socket.reply(tts._AUDIO, first, b"stale")
    socket.reply(tts._SESSION_FINISHED, first)
    second = await finish(service, "answer")
    assert first != second
    assert [args.args[0] for args in service.append_to_audio_context.await_args_list] == [
        "hello",
        "answer",
    ]
    if exit_path == "stop":
        await service.stop(EndFrame())
    elif exit_path == "cancel":
        await service.cancel(CancelFrame())
    await service.cleanup()
    assert socket.sent == [
        (1, ""),
        (100, first),
        (200, first),
        (200, first),
        (102, first),
        (100, second),
        (200, second),
        (102, second),
        (2, ""),
    ]
    assert socket.closes == 1
    assert not service._connection_tasks
    with pytest.raises(asyncio.CancelledError):
        await submit(service, "late")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["closed", "wrong_id", "timeout"])
async def test_stale_connection_falls_back_once_before_text(provider, monkeypatch, failure):
    monkeypatch.setattr(tts, "_REUSE_SESSION_TIMEOUT", 0.02)
    service = make_service()
    await submit(service, "a")
    await finish(service, "a")
    first = provider[0]
    first.failure = failure
    if failure == "closed":
        first.state = State.CLOSED
    trace = service._turn_timing = Mock()
    await submit(service, "b")
    await finish(service, "b")
    trace.assert_any_call("tts_session_started", connection="fallback")
    await service.cleanup()
    assert len(provider) == 2
    assert [sum(event == 200 for event, _ in s.sent) for s in provider] == [1, 1]
    assert all(s.closes == 1 for s in provider)
    service.push_error.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["send", "silent", "rejected", "interrupt"])
async def test_unclean_session_never_replayed_or_reused(provider, failure):
    service = make_service()
    await submit(service, "a")
    await finish(service, "a")
    provider[0].failure = failure
    await submit(service, "b")
    if failure == "interrupt":
        await service.on_audio_context_interrupted("b")
    elif failure != "send":
        await finish(service, "b")
    assert len(provider) == 1 and provider[0].closes == 1
    assert not service._sessions
    assert service.push_error.await_count == int(failure in ("send", "rejected"))
    await submit(service, "c")
    await finish(service, "c")
    await service.cleanup()
    assert len(provider) == 2


@pytest.mark.asyncio
async def test_failed_reconnect_is_terminal(provider, monkeypatch):
    service = make_service()
    await submit(service, "a")
    await finish(service, "a")
    provider[0].failure = "wrong_id"
    second = Socket()
    second.failure = "wrong_id"
    connect = AsyncMock(return_value=second)
    monkeypatch.setattr(tts, "connect_voice", connect)
    await asyncio.wait_for(submit(service, "b"), 1)
    connect.assert_awaited_once()
    service.push_error.assert_awaited_once()
    assert not service._sessions
    assert second.closes == 1
    assert all(event != tts._TASK_REQUEST for event, _ in second.sent)
    await service.cleanup()


@pytest.mark.asyncio
async def test_pipeline_hangup_while_waiting_for_reused_session(provider):
    service = tts.VolcengineTTSService(api_key="offline", speaker="offline")
    worker = PipelineWorker(Pipeline([service]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    stopped = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def greet(worker, frame):
        await worker.queue_frame(TTSSpeakFrame("你好。"))

    @service.event_handler("on_before_push_frame")
    async def completed(processor, frame):
        if isinstance(frame, TTSStoppedFrame):
            stopped.set()

    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(stopped.wait(), 3)
        (socket,) = provider
        socket.starting.clear()
        socket.failure = "timeout"
        await worker.queue_frame(TTSSpeakFrame("第二句。"))
        await asyncio.wait_for(socket.starting.wait(), 2)
    finally:
        await runner.cancel()
        await asyncio.wait_for(running, 2)
    assert len(provider) == 1 and socket.closes == 1
    assert [event for event, _ in socket.sent].count(tts._TASK_REQUEST) == 1


@pytest.mark.asyncio
async def test_cancel_during_reuse_does_not_reconnect(provider):
    service = make_service()
    await submit(service, "a")
    await finish(service, "a")
    socket = provider[0]
    socket.starting.clear()
    socket.failure = "timeout"
    opening = asyncio.create_task(submit(service, "b"))
    await asyncio.wait_for(socket.starting.wait(), 1)
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    await service.cleanup()
    assert len(provider) == 1 and socket.closes == 1
    assert not service._sessions


@pytest.mark.asyncio
async def test_overlapping_contexts_and_distinct_calls_have_exclusive_sockets(provider):
    service, other = make_service(), make_service()
    await submit(service, "a")
    await submit(service, "b")
    await finish(service, "b")
    await finish(service, "a")
    assert [s.closes for s in provider] == [1, 0]
    await submit(other, "a")
    await submit(service, "c")
    assert len(provider) == 3
    assert service._sessions["c"].socket is provider[1]
    assert other._sessions["a"].socket is provider[2]
    await service.cleanup()
    await other.cleanup()
    assert all(s.closes == 1 for s in provider)


@pytest.mark.asyncio
async def test_can_restore_one_connection_per_reply(provider):
    service = make_service(reuse_connection=False)
    for context in ("a", "b"):
        await submit(service, context)
        await finish(service, context)
        assert provider[-1].closes == 1
    await service.cleanup()
    assert len(provider) == 2
