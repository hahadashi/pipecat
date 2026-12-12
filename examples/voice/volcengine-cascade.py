#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Run a local SmallWebRTC voice agent using Volcengine cloud services.

From the repository root, install the editable project with the runner and
webrtc extras, fill in the three Volcengine variables from env.example, and run
`python examples/voice/volcengine-cascade.py -t webrtc --host 127.0.0.1`.
Redirect console output to log/pipecat-volc-timing.log to keep local diagnostics.
Open http://127.0.0.1:7860/studio to connect.
"""

import os
from collections.abc import Awaitable, Callable
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMRunFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.volcengine.stt import VolcengineSTTService
from pipecat.services.volcengine.tts import VolcengineTTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_start import ExternalUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

load_dotenv()


class VoiceTimingObserver(BaseObserver):
    """Log turn boundaries and time to first output without transcript contents."""

    def __init__(
        self,
        stt: VolcengineSTTService,
        llm: OpenAILLMService,
        publish_timing: Callable[[dict[str, int | None]], Awaitable[None]],
    ):
        """Track timings for this session and correlate them with ASR logs."""
        super().__init__()
        self._label = stt.name
        self._llm = llm
        self._local_stop = None
        self._speech_end = None
        self._reply_speech_end = None
        self._publish_timing = publish_timing
        self._llm_request = None
        self._first_text = None
        self._first_audio = None
        self._tts_first_audio_ms = None

    def _log(self, event: str, now: int, since: int | None = None):
        elapsed_ms = round((now - since) / 1_000_000) if since is not None else None
        logger.info("voice_timing asr={} event={} elapsed_ms={}", self._label, event, elapsed_ms)

    async def on_push_frame(self, data: FramePushed):
        """Record each event once at its first push through the pipeline."""
        if not data.first_push or (
            data.direction == FrameDirection.UPSTREAM
            and data.frame.broadcast_sibling_id is not None
        ):
            return

        frame, now = data.frame, data.timestamp
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._local_stop = self._speech_end = None
            self._log("local_speech_start", now)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._local_stop = now
            # Subtract the silence VAD needed to confirm the end of speech.
            self._speech_end = now - round(frame.stop_secs * 1_000_000_000)
            self._log("local_speech_stop", now)
        elif isinstance(frame, TranscriptionFrame) and frame.finalized:
            self._log("asr_final", now, self._local_stop)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._log("turn_end", now, self._local_stop)
        elif isinstance(frame, LLMContextFrame) and data.destination is self._llm:
            self._llm_request = now
            self._reply_speech_end, self._speech_end = self._speech_end, None
            self._first_text = self._first_audio = self._tts_first_audio_ms = None
            self._log("llm_input", now, self._local_stop)
        elif isinstance(frame, LLMTextFrame) and frame.text.strip() and self._first_text is None:
            self._first_text = now
            self._log("llm_first_text", now, self._llm_request)
        elif isinstance(frame, TTSAudioRawFrame) and self._first_audio is None:
            self._first_audio = now
            self._tts_first_audio_ms = frame.metadata.get("volcengine_tts_first_audio_ms")
            self._log("tts_first_audio", now, self._first_text)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._log("playout_start", now, self._first_audio)
            speech_end, self._reply_speech_end = self._reply_speech_end, None
            if (
                speech_end is not None
                and self._llm_request is not None
                and self._first_text is not None
                and self._first_audio is not None
                and speech_end <= self._llm_request <= self._first_text <= now
            ):
                await self._publish_timing(
                    {
                        "total_ms": round((now - speech_end) / 1_000_000),
                        "before_llm_ms": round((self._llm_request - speech_end) / 1_000_000),
                        "llm_ms": round((self._first_text - self._llm_request) / 1_000_000),
                        "tts_ms": self._tts_first_audio_ms,
                        "after_text_ms": round((now - self._first_text) / 1_000_000),
                    }
                )
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._log("playout_stop", now)
        elif isinstance(frame, InterruptionFrame):
            self._reply_speech_end = None
            self._log("interruption", now)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    voice_key = os.environ["VOLCENGINE_VOICE_API_KEY"]
    stt = VolcengineSTTService(api_key=voice_key)
    tts = VolcengineTTSService(api_key=voice_key, speaker=os.environ["VOLCENGINE_TTS_SPEAKER"])
    llm = OpenAILLMService(
        api_key=os.environ["ARK_API_KEY"],
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        settings=OpenAILLMService.Settings(
            model="deepseek-v4-1-flash-economy-261017",
            system_instruction="你是语音助手。请用简短自然的中文口语回答，不要使用 Markdown。",
            extra={"extra_body": {"thinking": {"type": "disabled"}}},
        ),
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy(), ExternalUserTurnStartStrategy()],
                stop=[ExternalUserTurnStopStrategy()],
            )
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            stt,
            user_aggregator,  # User responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Transport bot output
            assistant_aggregator,  # Assistant spoken responses
        ]
    )

    async def publish_timing(timing: dict[str, int | None]):
        await worker.rtvi.send_server_message({"type": "voice-turn-timing", **timing})

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        observers=[VoiceTimingObserver(stt, llm, publish_timing)],
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Kick off the conversation.
        context.add_message({"role": "developer", "content": "请用一句简短的中文向用户打招呼。"})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from fastapi.responses import FileResponse

    from pipecat.runner.run import app, main

    @app.get("/studio", include_in_schema=False)
    async def studio():
        return FileResponse(Path(__file__).with_name("volcengine-studio.html"))

    main()
