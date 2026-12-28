#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A single, tool-free invitation to repeat an unrecognized interruption."""

import asyncio
from dataclasses import dataclass

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    LLMContextFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_output import AudioPlayback

if __package__:
    from .volcengine_multi_start import read_chunks
    from .volcengine_output_guard import contains_tool_markup
else:
    from volcengine_multi_start import read_chunks
    from volcengine_output_guard import contains_tool_markup

TIMEOUT_SECS = 2.0
FALLBACK = "刚才没听清，能再说一遍吗？"


@dataclass(frozen=True, slots=True)
class InterruptedReport:
    """Local identity of the exact attempt that was playing when speech began."""

    task_id: str
    version: int
    attempt: int


def recovery_messages(report: bool) -> list[dict[str, str]]:
    """Only trusted events reach this private request. No turn history or tool declarations."""
    rule = (
        "你在和人打电话。用一句自然的中文口语，说自己没听清，请对方把刚才的话再说一遍。"
        "把话让给对方，不猜原因，不加别的问题或承诺。只给出要说的话，尽量在三十个字以内。"
        "用温和的问句请对方重说。"
    )
    event = "系统事件。刚才没有收到可用的用户原话。"
    if report:
        event += "你刚才介绍调查结果时停下了。开头用一句简短的邀请，表示你愿意先听对方说。"
    return [{"role": "system", "content": rule}, {"role": "user", "content": event}]


def _verified_text(chunks) -> str | None:
    """Withhold the whole utterance through the final delta, including late tool calls."""
    parts = []
    finished = False
    response_id = None
    for chunk in chunks:
        if not chunk.choices:
            continue
        if finished or len(chunk.choices) != 1 or not chunk.id:
            return None
        response_id = response_id or chunk.id
        choice = chunk.choices[0]
        if response_id != chunk.id or choice.index != 0:
            return None
        if delta := choice.delta:
            if delta.tool_calls or getattr(delta, "function_call", None):
                return None
            parts.append(delta.content or "")
        if choice.finish_reason:
            if choice.finish_reason != "stop":
                return None
            finished = True
    text = "".join(parts).strip()
    if (
        finished
        and 0 < len(text) <= 48
        and not contains_tool_markup(text)
        and not text.startswith(("{", "[", "```"))
        and "<tool_call" not in text.lower()
        and "<function_call" not in text.lower()
    ):
        return text
    return None


class RecoveryPlayback(AudioPlayback):
    """Bind an isolated inference and its queued audio to the same revocable turn."""

    def __init__(self, turn: int, report: InterruptedReport | None):
        """Create a single-use marker before queueing the request."""
        super().__init__(self._started)
        self.turn = turn
        self.report = report
        self.claimed = False
        self.finished = False
        self.trace = None

    def _started(self, playback: AudioPlayback):
        if self.trace:
            self.trace("playout_start")

    def revoke(self, reason: str) -> None:
        """Revoke any remaining audio, including chunks already queued on the output track."""
        self.cancelled = True
        if self.trace and not self.finished:
            self.trace("recovery_revoked", reason=reason, started=self.started)
            self.trace("playout_interrupted")

    async def reply(self, llm) -> str | None:
        """Read one Ark stream directly, bypassing every foreground tool dispatcher."""
        trace = self.trace
        if trace:
            trace(
                "llm_request_started",
                route="handoff",
                report=bool(self.report),
                interrupted_version=self.report.version if self.report else None,
                interrupted_attempt=self.report.attempt if self.report else None,
            )
        try:
            async with asyncio.timeout(TIMEOUT_SECS):
                stream = await llm._client.with_options(max_retries=0).chat.completions.create(
                    model=llm._settings.model,
                    messages=recovery_messages(self.report is not None),
                    stream=True,
                    stream_options={"include_usage": True},
                    max_tokens=160,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                chunks = await read_chunks(trace.observe(stream) if trace else stream)
                usage = next((chunk.usage for chunk in reversed(chunks) if chunk.usage), None)
                if usage:
                    await llm.start_llm_usage_metrics(llm._token_usage(usage))
                text = _verified_text(chunks)
                outcome = "ok" if text else "invalid"
        except Exception as exc:
            text = None
            outcome = type(exc).__name__
        if self.cancelled:
            return None
        if trace:
            trace("recovery_decision", outcome=outcome, fallback=not text)
        return text or FALLBACK


class RecoveryUserAggregator(LLMUserAggregator):
    """Keep recovery events out of the shared conversation and the normal user route."""

    def __init__(self, *args, handoff: bool = False, **kwargs):
        """Enable the experimental route only when requested by the call."""
        super().__init__(*args, **kwargs)
        self.handoff = handoff
        self.track_confirms_playback = False
        self._recovery_turn = 0
        self._recovery: RecoveryPlayback | None = None
        self._interrupted_report: InterruptedReport | None = None
        self._suppress_recovery = False
        self._requested_reply = False

    def revoke_recovery(self, reason: str):
        """Withdraw the previous turn synchronously before starting another response."""
        if self._recovery:
            self._recovery.revoke(reason)
            self._recovery = None

    async def observe_recovery_output(self, _output, frame):
        """Observe only this turn's audio after the transport has handled it."""
        request = self._recovery
        if not request or frame.metadata.get("audio_playback") is not request:
            return
        if isinstance(frame, TTSAudioRawFrame):
            # A successful write is the fallback for transports without a track callback.
            if not self.track_confirms_playback:
                request.mark_started()
        elif isinstance(frame, TTSStoppedFrame):
            request.finished = True
            if request.trace:
                request.trace("recovery_drained", started=request.started)

    async def broadcast_frame(self, frame_cls, **kwargs):
        if self.handoff and frame_cls is UserStartedSpeakingFrame:
            self.revoke_recovery("speech")
            self._recovery_turn += 1
        await super().broadcast_frame(frame_cls, **kwargs)

    async def process_frame(self, frame, direction):
        if isinstance(frame, (CancelFrame, EndFrame)):
            self.revoke_recovery("closed")
        await super().process_frame(frame, direction)

    async def _handle_transcription(self, frame: TranscriptionFrame):
        if self._recovery and frame.finalized and frame.text.strip():
            # The external stop timeout already closed this turn. Reopen it for
            # the real transcript and the provider's following stop proposal.
            self.revoke_recovery("late_transcript")
            await self._user_turn_controller.process_frame(ProposedUserStartedSpeakingFrame())
        await super()._handle_transcription(frame)

    async def push_context_frame(self, direction=FrameDirection.DOWNSTREAM):
        self.revoke_recovery("new_reply")
        return await super().push_context_frame(direction)

    async def _maybe_recover_empty_user_turn(
        self, interrupted_bot: bool, *, turn_inference: bool = False
    ) -> bool:
        if not self.handoff:
            return await super()._maybe_recover_empty_user_turn(
                interrupted_bot, turn_inference=turn_inference
            )
        config = self._params.empty_user_turn
        if (
            (not interrupted_bot and not self._interrupted_report)
            or not config
            or not config.interrupted_prompt
            or self._suppress_recovery
            or self._user_is_muted
            or self._user_idle_controller.function_calls_in_progress
            or self._consecutive_empty_user_turn_recoveries
            >= min(config.max_consecutive_recoveries, 1)
        ):
            return False
        self._consecutive_empty_user_turn_recoveries += 1
        self._requested_reply = True
        request = self._recovery = RecoveryPlayback(self._recovery_turn, self._interrupted_report)
        logger.info(
            "empty_turn event=handoff turn={} report={}", request.turn, bool(request.report)
        )
        frame = LLMContextFrame(context=LLMContext())
        frame.metadata["empty_turn_recovery"] = request
        await self.push_frame(frame)
        if turn_inference:
            await self._user_turn_controller.process_frame(frame)
        return True
