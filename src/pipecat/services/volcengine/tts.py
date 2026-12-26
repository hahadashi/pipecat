"""Doubao Voice bidirectional TTS using the binary event protocol."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from io import BytesIO
from time import monotonic_ns
from uuid import uuid4

from loguru import logger
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.protocol import State

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.services.volcengine._socket import connect_voice

_START_CONNECTION = 1
_FINISH_CONNECTION = 2
_START_SESSION = 100
_CANCEL_SESSION = 101
_FINISH_SESSION = 102
_TASK_REQUEST = 200
_CONNECTION_STARTED = 50
_SESSION_STARTED = 150
_SESSION_FINISHED = 152
_AUDIO = 352
_REUSE_SESSION_TIMEOUT = 3.0
LOCAL_PLAYOUT_INTERRUPTED = "volcengine_tts_local_playout_interrupted"
STARTUP_BUFFERED_AUDIO = "volcengine_tts_startup_buffered_audio"


def _field(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


async def _send(
    socket: ClientConnection, event: int, session_id: str = "", body: dict | None = None
):
    payload = json.dumps(body or {}, ensure_ascii=False).encode()
    scoped_id = _field(session_id.encode()) if session_id else b""
    await socket.send(b"\x11\x14\x10\x00" + event.to_bytes(4, "big") + scoped_id + _field(payload))


async def _receive(socket: ClientConnection) -> tuple[int, str, bytes]:
    data = await asyncio.wait_for(socket.recv(), timeout=15)
    if not isinstance(data, bytes) or len(data) < 8:
        raise ValueError("Expected a Volcengine binary frame")
    stream = BytesIO(data[(data[0] & 15) * 4 :])

    def read(size: int) -> bytes:
        value = stream.read(size)
        if len(value) != size:
            raise ValueError("Truncated Volcengine binary frame")
        return value

    if data[1] >> 4 == 15:
        code = int.from_bytes(read(4), "big")
        raise ValueError(f"Volcengine TTS error {code}")
    if data[1] & 15 != 4 or data[2] & 15:
        raise ValueError("Unexpected Volcengine event flags or compression")
    event = int.from_bytes(read(4), "big")
    identifier = read(int.from_bytes(read(4), "big")).decode()
    payload = read(int.from_bytes(read(4), "big"))
    if event in (51, 153):
        raise ValueError(f"Volcengine TTS rejected event {event}")
    return event, identifier, payload


@dataclass
class _Synthesis:
    socket: ClientConnection
    session_id: str
    receiver: asyncio.Task | None = None
    finishing: bool = False
    first_text_sent_at: int | None = None
    opened_at: int = field(default_factory=monotonic_ns)
    last_audio_at: int | None = None
    audio_bytes: int = 0
    startup_buffer_bytes: int = 0
    max_packet_gap_ms: float = 0.0
    timing: Callable | None = None


class VolcengineTTSService(TTSService):
    """Stream complete text segments into one synthesis session per reply."""

    def __init__(self, *, api_key: str, speaker: str, reuse_connection: bool = True, **kwargs):
        """Configure synthesis for one call.

        Args:
            api_key: Doubao Voice credential.
            speaker: Compatible Seed TTS 2.0 speaker.
            reuse_connection: Keep one idle connection between completed replies.
            **kwargs: Additional TTS service settings.
        """
        super().__init__(
            sample_rate=24000,
            push_start_frame=True,
            push_stop_frames=True,
            stop_frame_timeout_s=20,
            settings=TTSSettings(model="seed-tts-2.0", voice=speaker, language=None),
            **kwargs,
        )
        self._api_key = api_key
        self._reuse_connection = reuse_connection
        self._idle_socket: ClientConnection | None = None
        self._shutting_down = False
        self._sessions: dict[str, _Synthesis] = {}
        self._connection_tasks: set[asyncio.Task] = set()
        self._turn_timing: Callable | None = None
        self._close_interrupted_sessions_in_background = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Keep nested standalone speech separate from the enclosing LLM turn."""
        if isinstance(frame, TTSSpeakFrame):
            previous = self._turn_timing
            self._turn_timing = frame.metadata.get("voice_latency")
            try:
                await super().process_frame(frame, direction)
            finally:
                self._turn_timing = previous
            return
        if isinstance(frame, LLMFullResponseStartFrame) and not frame.skip_tts:
            self._turn_timing = frame.metadata.get("voice_latency")
        await super().process_frame(frame, direction)

    def _timing_for(self, context_id: str) -> Callable | None:
        return self._turn_timing if context_id == self._turn_context_id else None

    async def _connect(
        self, context_id: str, timing: Callable | None
    ) -> tuple[ClientConnection, int]:
        if timing:
            timing("tts_connect_started", context_id=context_id)
        socket = await connect_voice(
            "/api/v3/tts/bidirection",
            {
                "X-Api-Key": self._api_key,
                "X-Api-Resource-Id": "seed-tts-2.0",
                "X-Api-Connect-Id": str(uuid4()),
            },
            # Long syntheses can continue sending PCM without replying to WebSocket pings.
            # Each receive still has a deadline in _receive().
            ping_timeout=None,
        )
        try:
            opened_at = monotonic_ns()
            if timing:
                timing("tts_connect_ready", time_ns=opened_at)
            await _send(socket, _START_CONNECTION)
            if (await _receive(socket))[0] != _CONNECTION_STARTED:
                raise ValueError("Volcengine TTS connection not acknowledged")
            if timing:
                timing("tts_connection_ack")
            return socket, opened_at
        except BaseException:
            await socket.close()
            raise

    async def _start_session(self, session: _Synthesis) -> None:
        await _send(
            session.socket,
            _START_SESSION,
            session.session_id,
            {
                "event": _START_SESSION,
                "namespace": "BidirectionalTTS",
                "req_params": {
                    "speaker": self._settings.voice,
                    "audio_params": {"format": "pcm", "sample_rate": self.sample_rate},
                },
            },
        )
        if (await _receive(session.socket))[:2] != (_SESSION_STARTED, session.session_id):
            raise ValueError("Volcengine TTS session not acknowledged")

    async def _open(self, context_id: str) -> _Synthesis:
        """Claim an idle socket exclusively. Retry only before sending any text."""
        if self._shutting_down:
            raise asyncio.CancelledError
        timing = self._timing_for(context_id)
        # Take ownership before yielding. Overlapping contexts never share a reader.
        socket, self._idle_socket = self._idle_socket, None
        attempts = ("reused", "fallback") if socket is not None else ("fresh",)
        for source in attempts:
            if socket is None:
                socket, opened_at = await self._connect(context_id, timing)
            else:
                opened_at = monotonic_ns()
            session = _Synthesis(
                socket,
                str(uuid4()),
                opened_at=opened_at,
                timing=timing,
                startup_buffer_bytes=self._startup_buffer_ms(context_id)
                * 2
                * self.sample_rate
                // 1000,
            )
            try:
                if source == "reused":
                    if timing:
                        timing("tts_reuse_started", context_id=context_id)
                    if socket.state is not State.OPEN:
                        raise ConnectionError("Idle TTS socket closed")
                    # A half-open socket must not consume the full PCM receive deadline.
                    async with asyncio.timeout(_REUSE_SESSION_TIMEOUT):
                        await self._start_session(session)
                else:
                    await self._start_session(session)
            except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
                await socket.close()
                if source != "reused" or self._shutting_down:
                    raise
                if timing:
                    timing("tts_reuse_failed", failure=type(exc).__name__)
                logger.info(
                    "volcengine_tts context={} event=reconnect error={}",
                    context_id,
                    type(exc).__name__,
                )
                socket = None
                continue
            except BaseException:
                await socket.close()
                raise
            break
        if self._shutting_down:
            await socket.close()
            raise asyncio.CancelledError
        if timing:
            timing("tts_session_started", connection=source)
        logger.info(
            "volcengine_tts context={} event=session_started connection={}", context_id, source
        )
        self._sessions[context_id] = session
        session.receiver = self.create_task(self._receive_audio(context_id, session))
        self._track_connection_task(session.receiver)
        return session

    def _track_connection_task(self, task: asyncio.Task) -> None:
        # A receiver can still be closing its socket after removing its audio context.
        self._connection_tasks.add(task)
        task.add_done_callback(self._connection_tasks.discard)

    def _startup_buffer_ms(self, context_id: str) -> int:
        """Return how much synthesized speech to collect before playback for this context."""
        return 0

    def _on_synthesis_error(self, context_id: str) -> None:
        """Notify a playback owner before a failed or partial context emits its stop frame."""

    async def _receive_audio(self, context_id: str, session: _Synthesis):
        buffered: list[TTSAudioRawFrame] = []
        buffering = session.startup_buffer_bytes > 0
        first_audio_at = None
        completed = False

        async def release_buffer(reason: str):
            nonlocal buffering
            buffering = False
            if first_audio_at is None:
                return
            logger.info(
                "volcengine_tts context={} event=startup_buffer_release reason={} "
                "audio_ms={} tts_first_packet_ms={} first_packet_wait_ms={}",
                context_id,
                reason,
                round(session.audio_bytes * 1000 / (2 * self.sample_rate)),
                buffered[0].metadata.get("volcengine_tts_first_audio_ms"),
                round((monotonic_ns() - first_audio_at) / 1_000_000),
            )
            buffered[0].metadata[STARTUP_BUFFERED_AUDIO] = True
            if session.timing:
                session.timing("tts_audio_released")
            for audio_frame in buffered:
                if self._sessions.get(context_id) is not session:
                    break
                await self.append_to_audio_context(context_id, audio_frame)
            buffered.clear()

        try:
            while self._sessions.get(context_id) is session:
                event, session_id, payload = await _receive(session.socket)
                if (
                    self._sessions.get(context_id) is not session
                    or session_id != session.session_id
                ):
                    continue
                if event == _SESSION_FINISHED:
                    if buffered:
                        await release_buffer("synthesis_completed")
                    if session.timing and not session.audio_bytes:
                        session.timing("tts_no_audio")
                    self._log_synthesis_end(context_id, session)
                    completed = True
                    break
                if event == _AUDIO and payload:
                    received_at = monotonic_ns()
                    frame = TTSAudioRawFrame(payload, self.sample_rate, 1, context_id=context_id)
                    if session.last_audio_at is None and session.first_text_sent_at is not None:
                        frame.metadata["volcengine_tts_first_audio_ms"] = round(
                            (received_at - session.first_text_sent_at) / 1_000_000
                        )
                    if session.last_audio_at is not None:
                        session.max_packet_gap_ms = max(
                            session.max_packet_gap_ms,
                            (received_at - session.last_audio_at) / 1_000_000,
                        )
                    else:
                        first_audio_at = received_at
                        if session.timing:
                            session.timing("tts_first_pcm_received", time_ns=received_at)
                            frame.metadata["voice_latency"] = session.timing
                            if not buffering:
                                session.timing("tts_audio_released")
                    session.last_audio_at = received_at
                    session.audio_bytes += len(payload)
                    if buffering:
                        buffered.append(frame)
                        if session.audio_bytes >= session.startup_buffer_bytes:
                            await release_buffer("threshold")
                    else:
                        await self.append_to_audio_context(context_id, frame)
        except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
            if self._sessions.get(context_id) is session:
                self._on_synthesis_error(context_id)
                if session.timing:
                    session.timing("tts_error", failure=type(exc).__name__)
                self._log_synthesis_end(context_id, session, exc)
                await self.push_error(
                    error_msg=f"Volcengine TTS receive failed: {type(exc).__name__}"
                )
        finally:
            if self._sessions.get(context_id) is session:
                self._sessions.pop(context_id)
                # Only the owner of a normally drained session may return its socket.
                reusable = (
                    self._reuse_connection
                    and not self._shutting_down
                    and completed
                    and session.finishing
                    and session.audio_bytes > 0
                    and self._idle_socket is None
                    and session.socket.state is State.OPEN
                )
                if reusable:
                    self._idle_socket = session.socket
                try:
                    await self.remove_audio_context(context_id)
                finally:
                    if not reusable:
                        await session.socket.close()

    def _log_synthesis_end(
        self, context_id: str, session: _Synthesis, failure: Exception | None = None
    ):
        """Record delivery and close details while the synthesis connection is still available."""
        sent = received = initiator = None
        if isinstance(failure, ConnectionClosed):
            sent, received = failure.sent, failure.rcvd
            if received is not None and (sent is None or failure.rcvd_then_sent):
                initiator = "peer"
            elif sent is not None:
                initiator = "local"
            else:
                initiator = "unknown"

        last_audio_ms = (
            round((monotonic_ns() - session.last_audio_at) / 1_000_000)
            if session.last_audio_at is not None
            else None
        )
        logger.log(
            "WARNING" if failure else "INFO",
            "volcengine_tts context={} event=synthesis_end completed={} error={} "
            "elapsed_ms={} last_audio_age_ms={} audio_ms={} max_packet_gap_ms={} close_initiator={} "
            "sent_code={} sent_reason={!r} received_code={} received_reason={!r}",
            context_id,
            failure is None,
            type(failure).__name__ if failure else None,
            round((monotonic_ns() - session.opened_at) / 1_000_000),
            last_audio_ms,
            round(session.audio_bytes * 1000 / (2 * self.sample_rate)),
            round(session.max_packet_gap_ms),
            initiator,
            sent.code if sent else None,
            sent.reason if sent else None,
            received.code if received else None,
            received.reason if received else None,
        )

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Submit text to the synthesis session for this reply."""
        timing = self._timing_for(context_id)
        try:
            if timing:
                timing("tts_text_ready", context_id=context_id)
            session = self._sessions.get(context_id) or await self._open(context_id)
            first = session.first_text_sent_at is None
            if first:
                session.first_text_sent_at = monotonic_ns()
                if timing:
                    timing("tts_first_text_sending", time_ns=session.first_text_sent_at)
            await _send(
                session.socket,
                _TASK_REQUEST,
                session.session_id,
                {
                    "event": _TASK_REQUEST,
                    "namespace": "BidirectionalTTS",
                    "req_params": {"text": text},
                },
            )
            if first and timing:
                timing("tts_first_text_sent")
            await self.start_tts_usage_metrics(text)
        except asyncio.CancelledError:
            if timing:
                timing("tts_interrupted")
            raise
        except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
            if timing:
                timing("tts_error", failure=type(exc).__name__)
            self._on_synthesis_error(context_id)
            await self._close_session(context_id)
            await self.push_error(error_msg=f"Volcengine TTS send failed: {type(exc).__name__}")
        yield None

    async def flush_audio(self, context_id: str | None = None):
        """Finish sending text and allow the provider to drain audio."""
        if context_id is None or (session := self._sessions.get(context_id)) is None:
            return
        if session.finishing:
            return
        session.finishing = True
        try:
            await _send(session.socket, _FINISH_SESSION, session.session_id)
        except (OSError, WebSocketException) as exc:
            if session.timing:
                session.timing("tts_error", failure=type(exc).__name__)
            self._on_synthesis_error(context_id)
            await self._close_session(context_id)
            await self.remove_audio_context(context_id)

    async def _close_session(self, context_id: str):
        session = self._sessions.pop(context_id, None)
        if session is not None:
            await self._close_synthesis(session)

    async def _close_synthesis(self, session: _Synthesis):
        try:
            if not session.finishing:
                with suppress(OSError, TimeoutError, WebSocketException):
                    await asyncio.wait_for(
                        _send(session.socket, _CANCEL_SESSION, session.session_id), timeout=0.25
                    )
            if session.receiver and not session.receiver.done():
                await self.cancel_task(session.receiver)
        finally:
            await session.socket.close()

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        self._close_interrupted_sessions_in_background = bool(
            frame.metadata.get(LOCAL_PLAYOUT_INTERRUPTED)
        )
        try:
            await super()._handle_interruption(frame, direction)
        finally:
            self._close_interrupted_sessions_in_background = False

    async def on_audio_context_interrupted(self, context_id: str):
        """Cancel remote synthesis and discard any subsequent audio."""
        if timing := getattr(self._sessions.get(context_id), "timing", None):
            timing("tts_interrupted")
        if self._close_interrupted_sessions_in_background:
            session = self._sessions.pop(context_id, None)
            if session is not None:
                task = self.create_task(self._close_synthesis(session), f"close-{context_id}")
                self._track_connection_task(task)
        else:
            await self._close_session(context_id)

    async def on_audio_context_completed(self, context_id: str):
        """Release an open session when its output context ends."""
        await self._close_session(context_id)

    async def stop(self, frame: EndFrame):
        """Release synthesis sessions when the pipeline stops."""
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Release synthesis sessions when the pipeline is cancelled."""
        await super().cancel(frame)
        await self._disconnect()

    async def _disconnect(self) -> None:
        self._shutting_down = True
        socket, self._idle_socket = self._idle_socket, None
        for context_id in tuple(self._sessions):
            await self._close_session(context_id)
        if socket is not None:
            try:
                if socket.state is State.OPEN:
                    with suppress(OSError, TimeoutError, WebSocketException):
                        await asyncio.wait_for(_send(socket, _FINISH_CONNECTION), timeout=0.25)
            finally:
                await socket.close()
        if self._connection_tasks:
            await asyncio.gather(*self._connection_tasks, return_exceptions=True)

    async def cleanup(self):
        """Close all provider connections."""
        await self._disconnect()
        await super().cleanup()
