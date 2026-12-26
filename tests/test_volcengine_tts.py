#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Doubao TTS WebSocket lifecycle and synthesis completion."""

import asyncio
from time import monotonic_ns
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.volcengine import _socket, tts
from pipecat.workers.runner import WorkerRunner


@pytest.mark.asyncio
async def test_tts_opens_without_a_pong_deadline():
    service = tts.VolcengineTTSService(api_key="test", speaker="test")
    socket = AsyncMock()

    def avoid_starting_receiver(coroutine):
        coroutine.close()

    with (
        patch.object(tts, "connect_voice", new=AsyncMock(return_value=socket)) as connect,
        patch.object(tts, "uuid4", side_effect=["connection", "session"]),
        patch.object(
            tts,
            "_receive",
            new=AsyncMock(
                side_effect=[
                    (tts._CONNECTION_STARTED, "connection", b""),
                    (tts._SESSION_STARTED, "session", b""),
                ]
            ),
        ),
        patch.object(service, "create_task", side_effect=avoid_starting_receiver),
    ):
        await service._open("report")

    assert connect.await_args.kwargs == {"ping_timeout": None}
    await service.cleanup()


class UnfinishedReceiver(AssertionError):
    """The runner returned while the synthesis receiver was still closing."""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "slow_close",
    [
        pytest.param(False, id="immediate"),
        pytest.param(
            True,
            id="slow-socket",
            marks=pytest.mark.xfail(
                strict=True,
                raises=UnfinishedReceiver,
                reason="The session is removed before the receiver finishes closing its socket.",
            ),
        ),
    ],
)
async def test_greeting_receiver_finishes_before_runner_exits(slow_close):
    """Hang up as the provider finishes the greeting and closes its socket."""
    service = tts.VolcengineTTSService(api_key="offline", speaker="offline")
    worker = PipelineWorker(Pipeline([service]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    closing = asyncio.Event()
    release = asyncio.Event()
    socket = AsyncMock()
    receiver = None

    async def close():
        nonlocal receiver
        receiver = asyncio.current_task()
        closing.set()
        if slow_close:
            # Bound the simulated peer delay even when cleanup awaits the receiver.
            try:
                await asyncio.wait_for(release.wait(), 0.5)
            except TimeoutError:
                pass

    socket.close.side_effect = close

    @worker.event_handler("on_pipeline_started")
    async def greet(worker, frame):
        await worker.queue_frame(TTSSpeakFrame("你好，可以开始说了。"))

    events = [
        (tts._CONNECTION_STARTED, "connection", b""),
        (tts._SESSION_STARTED, "session", b""),
        (tts._AUDIO, "session", bytes(960)),
        (tts._SESSION_FINISHED, "session", b""),
    ]
    with (
        patch.object(tts, "connect_voice", AsyncMock(return_value=socket)),
        patch.object(tts, "uuid4", side_effect=["connection", "session"]),
        patch.object(tts, "_receive", side_effect=events),
    ):
        running = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(closing.wait(), 3)
        finally:
            try:
                await runner.cancel()
                await asyncio.wait_for(running, 4)
                pending = receiver is not None and not receiver.done()
            finally:
                release.set()
                if receiver is not None:
                    await asyncio.wait_for(asyncio.gather(receiver, return_exceptions=True), 1)
    assert receiver is not None and "_receive_audio" in receiver.get_name()
    if pending:
        raise UnfinishedReceiver(receiver.get_name())


@pytest.mark.asyncio
async def test_voice_websocket_passes_through_pong_deadline(monkeypatch):
    monkeypatch.delenv("VOLCENGINE_VOICE_PROXY", raising=False)
    with patch.object(_socket, "connect", new_callable=AsyncMock) as connect:
        await _socket.connect_voice("/asr", {})
        await _socket.connect_voice("/tts", {}, ping_timeout=None)

    assert [call.kwargs["ping_timeout"] for call in connect.await_args_list] == [20, None]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending,detail",
    [
        ((tts._SESSION_FINISHED, "session", b""), "completed=True error=None"),
        (
            ConnectionClosedError(None, Close(1011, "keepalive ping timeout"), None),
            "close_initiator=local sent_code=1011 sent_reason='keepalive ping timeout' received_code=None",
        ),
        (
            ConnectionClosedError(Close(1011, "server error"), Close(1011, "server error"), True),
            "close_initiator=peer sent_code=1011 sent_reason='server error' received_code=1011",
        ),
        (
            ConnectionClosedError(None, None, None),
            "close_initiator=unknown sent_code=None sent_reason=None received_code=None",
        ),
    ],
)
async def test_synthesis_end_logs_audio_and_close_details(ending, detail):
    service = tts.VolcengineTTSService(api_key="test", speaker="test")
    service._sample_rate = 24000
    session = tts._Synthesis(AsyncMock(), "session", first_text_sent_at=monotonic_ns())
    service._sessions["report"] = session
    logs = []
    sink = logger.add(logs.append)
    try:
        with (
            patch.object(
                tts,
                "_receive",
                new=AsyncMock(side_effect=[(tts._AUDIO, "session", bytes(480)), ending]),
            ),
            patch.object(service, "append_to_audio_context", new_callable=AsyncMock) as append,
            patch.object(service, "remove_audio_context", new_callable=AsyncMock) as remove,
            patch.object(service, "push_error", new_callable=AsyncMock) as error,
        ):
            await service._receive_audio("report", session)
    finally:
        logger.remove(sink)

    [entry] = [line for line in logs if "event=synthesis_end" in line]
    assert detail in entry
    assert "audio_ms=10" in entry
    assert "last_audio_age_ms=None" not in entry
    assert "volcengine_tts_first_audio_ms" in append.await_args.args[1].metadata
    assert error.await_count == int(isinstance(ending, Exception))
    remove.assert_awaited_once_with("report")
    session.socket.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending,expected_frames", [("complete", 1), ("interrupt", 0), ("threshold", 3)]
)
async def test_startup_buffer_releases_audio_in_order(ending, expected_frames):
    service = tts.VolcengineTTSService(api_key="test", speaker="test")
    service._sample_rate = 24000
    timing = []

    def record(event, **kwargs):
        timing.append(event)

    session = tts._Synthesis(AsyncMock(), "session", startup_buffer_bytes=24000, timing=record)
    service._sessions["report"] = session
    packets = [b"\x01\x00" * 9600, b"\x02\x00" * 4800, b"\x03\x00" * 4800]
    append = AsyncMock()
    received = 0

    async def receive(_socket):
        nonlocal received
        received += 1
        if received == 1:
            return tts._AUDIO, "session", packets[0]
        if received == 2:
            append.assert_not_awaited()
            assert timing == ["tts_first_pcm_received"]
            if ending == "interrupt":
                service._sessions.pop("report")
                raise asyncio.CancelledError
            if ending == "complete":
                return tts._SESSION_FINISHED, "session", b""
        if received == 3:
            assert append.await_count == 2
        if received <= len(packets):
            return tts._AUDIO, "session", packets[received - 1]
        return tts._SESSION_FINISHED, "session", b""

    with (
        patch.object(tts, "_receive", side_effect=receive),
        patch.object(service, "append_to_audio_context", new=append),
        patch.object(service, "remove_audio_context", new_callable=AsyncMock),
    ):
        if ending == "interrupt":
            with pytest.raises(asyncio.CancelledError):
                await service._receive_audio("report", session)
        else:
            await service._receive_audio("report", session)

    assert [call.args[1].audio for call in append.await_args_list] == packets[:expected_frames]
    assert timing.count("tts_audio_released") == int(expected_frames > 0)
