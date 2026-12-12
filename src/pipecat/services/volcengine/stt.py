"""Doubao Voice realtime ASR using the JSON WebSocket protocol."""

import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from contextlib import suppress
from time import monotonic

from loguru import logger
from websockets.exceptions import WebSocketException

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.services.volcengine._socket import connect_voice
from pipecat.utils.time import time_now_iso8601


class VolcengineSTTService(STTService):
    """Stream microphone audio to Seed ASR and forward interim and stable text."""

    def __init__(self, *, api_key: str, **kwargs):
        """Configure the API credential and the provider sample rate."""
        super().__init__(
            sample_rate=16000,
            settings=STTSettings(model="seed-asr-realtime-2.0", language=None),
            **kwargs,
        )
        self._headers = {"X-Api-Key": api_key}
        self._socket = None
        self._receiver = None
        self._retry_at = 0.0

    async def _open(self):
        socket = await connect_voice("/api/v3/speech-to-text/realtime", self._headers)
        try:
            await socket.send(
                json.dumps(
                    {
                        "type": "session.create",
                        "session": {
                            "type": "transcription",
                            "audio": {
                                "input": {
                                    "format": {"type": "pcm", "rate": self.send_sample_rate},
                                    "transcription": {
                                        "model": self._settings.model,
                                        "delay": "low",
                                    },
                                    "turn_detection": {
                                        "type": "server_vad",
                                        "silence_duration_ms": 800,
                                    },
                                }
                            },
                        },
                    }
                )
            )
            event = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
            if event["type"] != "session.created":
                raise ValueError("Volcengine ASR rejected session creation")
        except BaseException:
            await socket.close()
            raise
        self._socket = socket
        self._receiver = self.create_task(self._receive(socket))

    async def _receive(self, socket):
        try:
            async for message in socket:
                event = json.loads(message)
                kind = event["type"]
                if kind == "session.closed":
                    return
                if kind == "error":
                    code = (event.get("error") or {}).get("code")
                    raise ValueError(f"Volcengine ASR reported an error ({code})")
                if kind == "input_audio_buffer.speech_started":
                    logger.info(
                        "voice_timing asr={} event=cloud_speech_start audio_ms={}",
                        self.name,
                        event.get("audio_start_ms"),
                    )
                    await self.push_frame(ProposedUserStartedSpeakingFrame())
                elif kind == "input_audio_buffer.speech_stopped":
                    logger.info(
                        "voice_timing asr={} event=cloud_speech_stop audio_ms={}",
                        self.name,
                        event.get("audio_end_ms"),
                    )
                elif kind == "conversation.item.input_audio_transcription.partial":
                    if text := event.get("partial_transcript"):
                        await self.push_frame(
                            InterimTranscriptionFrame(text, self._user_id, time_now_iso8601())
                        )
                elif kind == "conversation.item.input_audio_transcription.completed":
                    if text := event.get("transcript"):
                        await self.push_frame(
                            TranscriptionFrame(
                                text, self._user_id, time_now_iso8601(), finalized=True
                            )
                        )
                    await self.push_frame(ProposedUserStoppedSpeakingFrame())
        except (OSError, WebSocketException, ValueError) as exc:
            await self.push_error(error_msg=f"Volcengine ASR receive failed: {type(exc).__name__}")
        finally:
            if self._socket is socket:
                self._socket = None
            await socket.close()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send a chunk of mono PCM to the realtime session."""
        if monotonic() < self._retry_at:
            return
        try:
            if self._socket is None:
                await self._open()
            await self._socket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(audio).decode("ascii"),
                    }
                )
            )
        except (OSError, TimeoutError, WebSocketException, ValueError) as exc:
            self._retry_at = monotonic() + 2
            await self._close()
            await self.push_error(error_msg=f"Volcengine ASR send failed: {type(exc).__name__}")
        yield None

    async def _close(self, *, drain: bool = False):
        socket, receiver = self._socket, self._receiver
        self._socket = self._receiver = None
        if socket:
            if drain:
                with suppress(TimeoutError, WebSocketException):
                    await socket.send('{"type":"session.close"}')
                    if receiver:
                        await asyncio.wait_for(asyncio.shield(receiver), timeout=3)
            await socket.close()
        if receiver and not receiver.done():
            await self.cancel_task(receiver)

    async def stop(self, frame: EndFrame):
        """Drain the last transcript on graceful shutdown."""
        await self._close(drain=True)
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        """Close recognition immediately on cancellation."""
        await self._close()
        await super().cancel(frame)

    async def cleanup(self):
        """Release the recognition socket and receive task."""
        await self._close()
        await super().cleanup()
