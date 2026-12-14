"""Doubao Voice bidirectional TTS using the binary event protocol."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import suppress
from dataclasses import dataclass
from io import BytesIO
from time import monotonic_ns
from uuid import uuid4

from websockets.asyncio.client import ClientConnection
from websockets.exceptions import WebSocketException

from pipecat.frames.frames import CancelFrame, EndFrame, Frame, InterruptionFrame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.services.volcengine._socket import connect_voice

_START_CONNECTION = 1
_START_SESSION = 100
_CANCEL_SESSION = 101
_FINISH_SESSION = 102
_TASK_REQUEST = 200
_CONNECTION_STARTED = 50
_SESSION_STARTED = 150
_SESSION_FINISHED = 152
_AUDIO = 352
LOCAL_PLAYOUT_INTERRUPTED = "volcengine_tts_local_playout_interrupted"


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
    received_audio: bool = False


class VolcengineTTSService(TTSService):
    """Stream complete text segments into one synthesis session per reply."""

    def __init__(self, *, api_key: str, speaker: str, **kwargs):
        """Configure the credential and a compatible Seed TTS 2.0 speaker."""
        super().__init__(
            sample_rate=24000,
            push_start_frame=True,
            push_stop_frames=True,
            stop_frame_timeout_s=20,
            settings=TTSSettings(model="seed-tts-2.0", voice=speaker, language=None),
            **kwargs,
        )
        self._api_key = api_key
        self._sessions: dict[str, _Synthesis] = {}
        self._closing_sessions: set[asyncio.Task] = set()
        self._close_interrupted_sessions_in_background = False

    async def _open(self, context_id: str) -> _Synthesis:
        socket = await connect_voice(
            "/api/v3/tts/bidirection",
            {
                "X-Api-Key": self._api_key,
                "X-Api-Resource-Id": "seed-tts-2.0",
                "X-Api-Connect-Id": str(uuid4()),
            },
        )
        session = _Synthesis(socket, str(uuid4()))
        try:
            await _send(socket, _START_CONNECTION)
            if (await _receive(socket))[0] != _CONNECTION_STARTED:
                raise ValueError("Volcengine TTS connection not acknowledged")
            await _send(
                socket,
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
            if (await _receive(socket))[:2] != (_SESSION_STARTED, session.session_id):
                raise ValueError("Volcengine TTS session not acknowledged")
        except BaseException:
            await socket.close()
            raise
        self._sessions[context_id] = session
        session.receiver = self.create_task(self._receive_audio(context_id, session))
        return session

    async def _receive_audio(self, context_id: str, session: _Synthesis):
        try:
            while self._sessions.get(context_id) is session:
                event, session_id, payload = await _receive(session.socket)
                if (
                    self._sessions.get(context_id) is not session
                    or session_id != session.session_id
                ):
                    continue
                if event == _SESSION_FINISHED:
                    break
                if event == _AUDIO and payload:
                    frame = TTSAudioRawFrame(payload, self.sample_rate, 1, context_id=context_id)
                    if not session.received_audio and session.first_text_sent_at is not None:
                        frame.metadata["volcengine_tts_first_audio_ms"] = round(
                            (monotonic_ns() - session.first_text_sent_at) / 1_000_000
                        )
                    session.received_audio = True
                    await self.append_to_audio_context(context_id, frame)
        except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
            if self._sessions.get(context_id) is session:
                await self.push_error(
                    error_msg=f"Volcengine TTS receive failed: {type(exc).__name__}"
                )
        finally:
            if self._sessions.get(context_id) is session:
                self._sessions.pop(context_id)
                await self.remove_audio_context(context_id)
            await session.socket.close()

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Submit text to the synthesis session for this reply."""
        try:
            session = self._sessions.get(context_id) or await self._open(context_id)
            if session.first_text_sent_at is None:
                session.first_text_sent_at = monotonic_ns()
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
            await self.start_tts_usage_metrics(text)
        except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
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
        except (OSError, WebSocketException):
            await self._close_session(context_id)
            await self.remove_audio_context(context_id)

    async def _close_session(self, context_id: str):
        session = self._sessions.pop(context_id, None)
        if session is not None:
            await self._close_synthesis(session)

    async def _close_synthesis(self, session: _Synthesis):
        if not session.finishing:
            with suppress(OSError, TimeoutError, WebSocketException):
                await asyncio.wait_for(
                    _send(session.socket, _CANCEL_SESSION, session.session_id), timeout=0.25
                )
        if session.receiver and not session.receiver.done():
            await self.cancel_task(session.receiver)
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
        if self._close_interrupted_sessions_in_background:
            session = self._sessions.pop(context_id, None)
            if session is not None:
                task = self.create_task(self._close_synthesis(session), f"close-{context_id}")
                self._closing_sessions.add(task)
                task.add_done_callback(self._closing_sessions.discard)
        else:
            await self._close_session(context_id)

    async def on_audio_context_completed(self, context_id: str):
        """Release an open session when its output context ends."""
        await self._close_session(context_id)

    async def stop(self, frame: EndFrame):
        """Release synthesis sessions when the pipeline stops."""
        await super().stop(frame)
        for context_id in tuple(self._sessions):
            await self._close_session(context_id)

    async def cancel(self, frame: CancelFrame):
        """Release synthesis sessions when the pipeline is cancelled."""
        await super().cancel(frame)
        for context_id in tuple(self._sessions):
            await self._close_session(context_id)

    async def cleanup(self):
        """Close all provider connections."""
        for context_id in tuple(self._sessions):
            await self._close_session(context_id)
        if self._closing_sessions:
            await asyncio.gather(*self._closing_sessions)
        await super().cleanup()
