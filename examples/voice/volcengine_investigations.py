#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""One versioned GitHub investigation at a time for a voice studio session."""

import asyncio
import hashlib
import json
import re
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Any
from uuid import uuid4

from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.tts_service import TTSContext
from pipecat.services.volcengine.tts import VolcengineTTSService
from pipecat.utils.string import match_endofsentence
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.workers.llm.backend_llm_worker import (
    SPOKEN_MARK,
    BackendError,
    BackendIdle,
    BackendLLMWorker,
    BackendOutput,
    BackendToolCall,
    _BackendSession,
)

INVESTIGATION_REPORT_TEXT_TYPE = "investigation-report"


def _benchmark_event(task_id: str, event: str, **fields):
    if task_id:
        logger.info(
            "investigation_benchmark {}",
            json.dumps({"task_id": task_id, "event": event, "time_ns": monotonic_ns(), **fields}),
        )


class InvestigationToolCache:
    """Reuse successful results for equivalent read-only calls within one investigation."""

    def __init__(self, task_id: str):
        self._task_id = task_id
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._results: dict[tuple[str, str], str] = {}
        _benchmark_event(task_id, "tool_dedup_enabled")

    async def call(
        self,
        name: str,
        arguments: Mapping[str, Any],
        fetch: Callable[[], Awaitable[tuple[str, bool]]],
    ) -> str:
        """Return the tool response, storing it only when the fetch reports success."""
        key = (name, json.dumps(dict(arguments), sort_keys=True))
        # Keep the fetch inside the tool's own timeout and cancellation scope.
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key in self._results:
                _benchmark_event(self._task_id, "tool_reused", tool=name)
                return self._results[key]
            _benchmark_event(self._task_id, "mcp_call_started", tool=name)
            result, reusable = await fetch()
            if reusable:
                self._results[key] = result
            return result


def _patch_commit(event: BackendToolCall) -> str | None:
    """Identify a commit response with at least one real patch for benchmark timing."""
    if event.function_name != "get_commit":
        return None
    try:
        payload = json.loads(event.result) if isinstance(event.result, str) else event.result
    except ValueError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        return None
    if any(isinstance(file, dict) and file.get("patch") for file in payload["files"]):
        sha = payload.get("sha") or (event.arguments or {}).get("sha")
        if (
            isinstance(sha, str)
            and 7 <= len(sha) <= 40
            and all(c in "0123456789abcdef" for c in sha)
        ):
            return sha
    return None


def _cited_patch_commits(result: str, patch_commits: set[str]) -> list[str]:
    """Identify full or unambiguous abbreviated SHAs backed by a received patch."""
    cited = set()
    for sha in re.findall(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])", result.lower()):
        matches = [commit for commit in patch_commits if commit.startswith(sha)]
        if len(matches) == 1:
            cited.add(matches[0])
    return sorted(cited)


@dataclass
class InvestigationSpeech:
    """Final sentences waiting to enter one reply's synthesis session."""

    sentences: deque[str] = field(default_factory=deque)
    accepted: bool = False
    finished: bool = False


@dataclass
class InvestigationResultFrame(LLMMessagesAppendFrame):
    """A conclusion that is usable only while its version is current."""

    version: int = 0
    task_id: str = ""
    origin_turn: int | None = None
    spoken_text: str = ""
    speech: InvestigationSpeech | None = None


@dataclass
class InvestigationSpeechUpdate(Frame):
    """Wake synthesis when the final report has more text or has ended."""

    report: InvestigationResultFrame


class _FinalReportText:
    """Recognize the final-answer marker and split Chinese sentences as text arrives."""

    def __init__(self):
        self.pending = ""
        self.marked = False
        self.rejected = False

    def feed(self, text: str) -> list[str]:
        if self.rejected:
            return []
        self.pending += text
        if not self.marked:
            self.pending = self.pending.lstrip()
            if self.pending.startswith(SPOKEN_MARK):
                self.pending = self.pending[len(SPOKEN_MARK) :]
                self.marked = True
            elif not SPOKEN_MARK.startswith(self.pending):
                self.rejected = True
                self.pending = ""
            if not self.marked:
                return []

        sentences = []
        # Restrict early submission to unambiguous Chinese sentence endings.
        # Periods may be part of filenames or decimal numbers in streamed text.
        while end := re.search(r"[。！？][。！？]*[”’」』）]*", self.pending):
            sentences.append(self.pending[: end.end()].strip())
            self.pending = self.pending[end.end() :]
        return sentences


class InvestigationAggregator(LLMAssistantAggregator):
    """Hold conclusions outside the context while the foreground handles a turn."""

    def __init__(
        self,
        context: LLMContext,
        is_current: Callable[[int], bool],
        queue_speech: Callable[[Frame], Awaitable[None]] | None = None,
    ):
        super().__init__(context, _realtime_service_mode=False)
        self._is_current = is_current
        self._queue_speech = queue_speech
        self._pending_result: InvestigationResultFrame | None = None
        self._turn = 0
        self._input_open = False
        self._waiting_for_reply = False
        self._reply_id = 0
        self._reply_turn = 0
        self._reply_has_tools = False

    @property
    def current_turn(self) -> int:
        """Identify the user turn that requested the investigation."""
        return self._turn

    def start_user_input(self) -> int:
        """Close delivery as soon as the user starts, before the transcript arrives."""
        self._turn += 1
        self._input_open = True
        self._waiting_for_reply = True
        return self._turn

    async def finish_user_input(self, turn: int, has_reply: bool):
        """End input while keeping delivery closed through the foreground reply."""
        if turn != self._turn:
            return
        self._input_open = False
        if not has_reply:
            self._waiting_for_reply = False
        await self._queue_pending_result()

    def discard_result(self, version: int):
        """Remove a staged conclusion once its investigation is invalidated."""
        if self._pending_result is not None and self._pending_result.version == version:
            _benchmark_event(self._pending_result.task_id, "dropped")
            self._pending_result = None
            logger.info("investigation version={} event=result_dropped", version)

    async def observe_llm_output(self, _llm: LLMService, frame: Frame):
        """Tag response boundaries before TTS and the output transport buffer them."""
        if isinstance(frame, LLMFullResponseStartFrame):
            self._reply_id = frame.id
            self._reply_turn = self._turn
            self._reply_has_tools = False
            self._waiting_for_reply = True
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._reply_has_tools = True
        elif isinstance(frame, LLMFullResponseEndFrame):
            frame.metadata["investigation_reply"] = (
                self._reply_turn,
                self._reply_id,
                self._reply_has_tools,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Release after the final foreground response has drained through output."""
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            # The output transport forwards this marker in order, behind the reply's audio.
            # An older reply ending after an interruption cannot release the newer turn.
            if frame.metadata.get("investigation_reply") == (self._turn, self._reply_id, False):
                self._waiting_for_reply = False
                await self._queue_pending_result()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._queue_pending_result()

    def _can_deliver(self) -> bool:
        return not (self._input_open or self._waiting_for_reply or self._bot_speaking)

    async def _queue_pending_result(self):
        if self._pending_result is not None and self._can_deliver():
            frame, self._pending_result = self._pending_result, None
            await self.queue_frame(frame)

    async def _handle_llm_messages_append(self, frame: LLMMessagesAppendFrame):
        if isinstance(frame, InvestigationResultFrame):
            if not self._is_current(frame.version):
                _benchmark_event(frame.task_id, "dropped")
                logger.info("investigation version={} event=result_dropped", frame.version)
                return
            if frame.speech is not None and (
                frame.speech.finished or frame.origin_turn != self._turn
            ):
                return
            if not self._can_deliver():
                _benchmark_event(frame.task_id, "held")
                self._pending_result = frame
                logger.info("investigation version={} event=result_held", frame.version)
                return
            if self._queue_speech and frame.spoken_text and frame.origin_turn == self._turn:
                await self._queue_speech(frame)
                return
            self._log_delivery(frame, "foreground_llm")
        await super()._handle_llm_messages_append(frame)

    async def accept_speech(self, frame: InvestigationResultFrame) -> bool:
        """Recheck eligibility at TTS ingress, after the report has left the delivery queue."""
        if not self._is_current(frame.version):
            _benchmark_event(frame.task_id, "dropped")
            return False
        if frame.origin_turn != self._turn or not self._can_deliver():
            await self.queue_frame(frame)
            return False
        if frame.speech is not None:
            if frame.speech.finished or frame.speech.accepted:
                return False
            frame.speech.accepted = True
        self._log_delivery(frame, "prepared_stream" if frame.speech else "prepared_text")
        return True

    def is_speech_current(self, frame: InvestigationResultFrame) -> bool:
        """Check continuation after speech has been accepted for this user turn."""
        return self._is_current(frame.version) and frame.origin_turn == self._turn

    async def update_speech(self, report: InvestigationResultFrame):
        """Send a wakeup to the TTS processor owning the reply."""
        if self._queue_speech:
            await self._queue_speech(InvestigationSpeechUpdate(report))

    def _log_delivery(self, frame: InvestigationResultFrame, mode: str):
        logger.info("investigation version={} event=result_delivered mode={}", frame.version, mode)
        _benchmark_event(frame.task_id, "delivered", mode=mode)


class InvestigationTTS(VolcengineTTSService):
    """Speak a prepared report in segments within one synthesis session."""

    def __init__(
        self, delivery: InvestigationAggregator, *, report_startup_buffer_ms: int = 500, **kwargs
    ):
        super().__init__(**kwargs)
        self._delivery = delivery
        self._report_startup_buffer_ms = report_startup_buffer_ms
        self._report_context_id: str | None = None
        self._stream_report: InvestigationResultFrame | None = None
        self._stream_context_id: str | None = None
        self._stream_sentence_count = 0

    def _startup_buffer_ms(self, context_id: str) -> int:
        return self._report_startup_buffer_ms if context_id == self._report_context_id else 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Revalidate queued results before starting interruptible synthesis."""
        if isinstance(frame, InvestigationResultFrame):
            if not await self._delivery.accept_speech(frame):
                return
            # Protect a result while it is queued, then let interruptions cancel synthesis.
            frame.interruptible = True
            if frame.speech is not None:
                self._stream_report = frame
                self._stream_context_id = str(uuid4())
                self._stream_sentence_count = 0
                self._tts_contexts[self._stream_context_id] = TTSContext(
                    push_assistant_aggregation=True
                )
                await self._append_report_sentences(frame)
                return
            frame = TTSSpeakFrame(frame.spoken_text, text_type=INVESTIGATION_REPORT_TEXT_TYPE)
        elif isinstance(frame, InvestigationSpeechUpdate):
            if frame.report is self._stream_report:
                await self._append_report_sentences(frame.report)
            return
        await super().process_frame(frame, direction)

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        self._stream_report = self._stream_context_id = None
        await super()._handle_interruption(frame, direction)

    async def _append_report_sentences(self, frame: InvestigationResultFrame):
        speech, context_id = frame.speech, self._stream_context_id
        assert speech is not None and context_id is not None
        try:
            self._report_context_id = context_id
            while speech.sentences and self._delivery.is_speech_current(frame):
                if self._stream_sentence_count and context_id not in self._sessions:
                    break
                sentence = speech.sentences.popleft()
                text_type = (
                    TextType.SENTENCE
                    if self._stream_sentence_count
                    else INVESTIGATION_REPORT_TEXT_TYPE
                )
                await super()._handle_aggregated_text(
                    AggregatedTextFrame(sentence, text_type, raw_text=sentence), context_id
                )
                self._stream_sentence_count += 1
                _benchmark_event(
                    frame.task_id, "report_sentence_submitted", index=self._stream_sentence_count
                )
        finally:
            self._report_context_id = None
        if context_id == self._stream_context_id and (
            speech.finished or not self._delivery.is_speech_current(frame)
        ):
            self._stream_report = self._stream_context_id = None
            await self.flush_audio(context_id)

    async def _handle_aggregated_text(
        self, src_frame: AggregatedTextFrame, context_id: str | None = None
    ):
        if src_frame.text_type != INVESTIGATION_REPORT_TEXT_TYPE or context_id is None:
            await super()._handle_aggregated_text(src_frame, context_id)
            return

        remaining = src_frame.text
        text_type = src_frame.text_type
        self._report_context_id = context_id
        try:
            while remaining.strip():
                sentence_end = match_endofsentence(remaining, language="zh") or len(remaining)
                # A spoken sentence can contain several long clauses separated by Chinese semicolons.
                clause_end = remaining.find("；", 0, sentence_end) + 1
                end = clause_end or sentence_end
                segment = remaining[:end]
                remaining = remaining[end:]
                frame = AggregatedTextFrame(segment, text_type, raw_text=segment)
                frame.interruptible = src_frame.interruptible
                await super()._handle_aggregated_text(frame, context_id)
                # Only the first segment starts a new assistant bubble.
                text_type = TextType.SENTENCE
        finally:
            self._report_context_id = None


class InvestigationUserAggregator(LLMUserAggregator):
    """Connect the cascade user-turn boundaries to the investigation delivery gate."""

    def __init__(
        self,
        context: LLMContext,
        params: LLMUserAggregatorParams,
        delivery: InvestigationAggregator,
    ):
        super().__init__(context, params=params, _realtime_service_mode=False)
        self._delivery = delivery
        self._delivery_turn: int | None = None
        self._requested_reply = False

    async def broadcast_frame(self, frame_cls: type[Frame], **kwargs):
        if frame_cls is UserStartedSpeakingFrame:
            self._delivery_turn = self._delivery.start_user_input()
            self._requested_reply = False
        await super().broadcast_frame(frame_cls, **kwargs)

    async def push_context_frame(self, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if self._delivery_turn is not None:
            self._requested_reply = True
        return await super().push_context_frame(direction)

    async def _maybe_emit_user_turn_stopped(self, *args, **kwargs):
        await super()._maybe_emit_user_turn_stopped(*args, **kwargs)
        if self._delivery_turn is not None:
            turn, self._delivery_turn = self._delivery_turn, None
            await self._delivery.finish_user_input(turn, self._requested_reply)

    async def _handle_llm_messages_append(self, frame: LLMMessagesAppendFrame):
        # RTVI text injection also starts a turn; it has no speech-start event.
        if frame.run_llm and any(
            isinstance(message, dict) and message.get("role") == "user"
            for message in frame.messages
        ):
            turn = self._delivery.start_user_input()
            await super()._handle_llm_messages_append(frame)
            await self._delivery.finish_user_input(turn, has_reply=True)
        else:
            await super()._handle_llm_messages_append(frame)


@dataclass
class Investigation:
    """The version and supervised execution of an accepted request."""

    version: int
    task: asyncio.Task | None = None
    task_id: str = ""
    origin_turn: int | None = None


class InvestigationManager:
    """Own the current request and its independent Pipecat backend session."""

    def __init__(
        self,
        frontend: LLMService,
        aggregator: InvestigationAggregator,
        create_backend: Callable[[str], BackendLLMWorker],
        *,
        stream_reports: bool = True,
    ):
        self._frontend = frontend
        self._aggregator = aggregator
        self._create_backend = create_backend
        self._stream_reports = stream_reports
        self._version = 0
        self._current: Investigation | None = None

    def is_current(self, version: int) -> bool:
        """Return whether this version may still deliver a result."""
        return self._current is not None and self._current.version == version

    def tool(self) -> FunctionSchema:
        """Build the frontend's structured investigation tool."""
        return FunctionSchema(
            name="delegate",
            description="开始、改查或取消一项后台 GitHub 调查。",
            properties={
                "operation": {
                    "type": "string",
                    "enum": ["start", "replace", "cancel"],
                    "description": "开始新调查、替换旧调查、或取消旧调查。",
                },
                "request": {
                    "type": "string",
                    "description": "开始或改查时给出完整调查目标和 GitHub owner/repo。取消时省略。",
                },
            },
            required=["operation"],
            handler=self.delegate,
        )

    def invalidate(self, reason: str) -> int | None:
        """Invalidate the prior result before asking its execution to stop."""
        previous, self._current = self._current, None
        if previous is None:
            return None
        logger.info(
            "investigation version={} event=invalidated reason={}", previous.version, reason
        )
        _benchmark_event(previous.task_id, "invalidated", reason=reason)
        self._aggregator.discard_result(previous.version)
        if previous.task is not None and not previous.task.done():
            self._frontend.create_task(
                self._frontend.cancel_task(previous.task), f"stop-investigation-{previous.version}"
            )
        return previous.version

    async def delegate(self, params: FunctionCallParams):
        """Apply the requested operation before acknowledging it to the LLM."""
        operation = params.arguments.get("operation")
        request = str(params.arguments.get("request") or "").strip()
        if operation == "cancel":
            cancelled = self.invalidate("cancel")
            await params.result_callback(
                {"status": "no_investigation"}
                if cancelled is None
                else {"status": "cancelled", "version": cancelled}
            )
            return
        if operation not in ("start", "replace") or not request:
            await params.result_callback({"status": "invalid_operation_or_request"})
            return
        if operation == "start" and self._current and self._current.task:
            if not self._current.task.done():
                await params.result_callback({"status": "investigation_in_progress"})
                return

        self.invalidate(operation)
        self._version += 1
        investigation = self._current = Investigation(
            self._version, task_id=uuid4().hex, origin_turn=self._aggregator.current_turn
        )
        _benchmark_event(investigation.task_id, "accepted", version=investigation.version)
        investigation.task = self._frontend.create_task(
            self._run(params.pipeline_worker, investigation, request),
            f"investigation-{investigation.version}",
        )
        logger.info(
            "investigation version={} event=accepted operation={}", self._version, operation
        )
        await params.result_callback({"status": "delegated", "version": investigation.version})

    async def _run(self, parent: PipelineWorker, investigation: Investigation, request: str):
        version = investigation.version
        task_id = investigation.task_id
        if not self.is_current(version):
            return
        backend = self._create_backend(task_id)
        calls: dict[str, BackendToolCall] = {}
        patch_commits: set[str] = set()
        result = ""
        draft = _FinalReportText()
        report: InvestigationResultFrame | None = None
        allow_stream = self._stream_reports

        async def observe_report_text(_llm: LLMService, frame: Frame):
            nonlocal draft, report, allow_stream
            if not self.is_current(version):
                return
            if isinstance(frame, LLMFullResponseStartFrame):
                # A fresh model run supersedes any unspoken candidate from the previous run.
                draft = _FinalReportText()
                if report is not None and not report.speech.accepted:
                    report.speech.finished = True
                    report = None
                elif report is not None:
                    draft.rejected = True
            elif isinstance(frame, FunctionCallsStartedFrame):
                draft.rejected = True
                if report is not None:
                    report.speech.sentences.clear()
                    report.speech.finished = True
                    if report.speech.accepted:
                        # Let the revised full result follow the normal delivery gate.
                        allow_stream = False
                        await self._aggregator.update_speech(report)
                    report = None
            elif isinstance(frame, LLMTextFrame) and not calls:
                sentences = draft.feed(frame.text)
                if not sentences:
                    return
                if report is None:
                    sentence = sentences[0]
                    if not _cited_patch_commits(sentence, patch_commits):
                        draft.rejected = True
                        return
                    _benchmark_event(task_id, "first_report_sentence_ready", chars=len(sentence))
                    if not allow_stream:
                        draft.rejected = True
                        return
                    report = InvestigationResultFrame(
                        messages=[],
                        version=version,
                        task_id=task_id,
                        origin_turn=investigation.origin_turn,
                        spoken_text=sentence,
                        speech=InvestigationSpeech(deque(sentences)),
                    )
                    report.interruptible = False
                    await self._aggregator.queue_frame(report)
                elif not report.speech.finished:
                    report.speech.sentences.extend(sentences)
                    if report.speech.accepted:
                        await self._aggregator.update_speech(report)

        backend.llm.add_event_handler("on_before_push_frame", observe_report_text)

        async def finish_report(*, complete: bool, failed: bool = False) -> bool:
            if report is None or report.speech.finished:
                return report is not None and report.speech.accepted
            if complete and report.speech.accepted and draft.pending.strip():
                report.speech.sentences.append(draft.pending.strip())
            elif failed and report.speech.accepted:
                report.speech.sentences.append("其余细节这次没能完整汇报。")
            report.speech.finished = True
            if report.speech.accepted:
                await self._aggregator.update_speech(report)
            return report.speech.accepted

        try:
            await parent.add_workers(backend, watch=False)
            async with asyncio.timeout(90), _BackendSession(parent, backend.name) as session:
                await session.send(request)
                async for event in session:
                    if isinstance(event, BackendToolCall):
                        if self.is_current(version):
                            if event.phase == "in_progress":
                                calls[event.tool_call_id] = event
                                arguments = json.dumps(dict(event.arguments or {}), sort_keys=True)
                                fingerprint = hashlib.sha256(arguments.encode()).hexdigest()
                                _benchmark_event(
                                    task_id,
                                    "tool_called",
                                    tool=event.function_name,
                                    key=fingerprint,
                                )
                            elif event.phase == "cancelled" or (
                                event.phase == "result" and event.is_final
                            ):
                                calls.pop(event.tool_call_id, None)
                                if event.phase == "cancelled":
                                    _benchmark_event(
                                        task_id, "tool_cancelled", tool=event.function_name
                                    )
                                elif commit := _patch_commit(event):
                                    patch_commits.add(commit)
                                    _benchmark_event(task_id, "patch_received", commit=commit)
                            await self._frontend.push_frame(event.to_frame())
                    elif (
                        isinstance(event, BackendOutput)
                        and event.prefers_spoken
                        and not event.is_thought
                    ):
                        result = event.text
                        _benchmark_event(task_id, "candidate_output")
                    elif isinstance(event, BackendError):
                        break
                    elif isinstance(event, BackendIdle):
                        _benchmark_event(
                            task_id,
                            "ready",
                            outcome="answer" if result else "empty",
                            cited_patch_commits=_cited_patch_commits(result, patch_commits),
                        )
                        if not await finish_report(complete=bool(result)):
                            await self._deliver(
                                version,
                                result or "这次调查没有得出可汇报的结论。",
                                spoken_text=result,
                            )
                        return
            _benchmark_event(task_id, "ready", outcome="failed")
            if not await finish_report(complete=False, failed=True):
                await self._deliver(version, "这次后台调查未能完成。")
        except Exception as exc:
            _benchmark_event(
                task_id, "ready", outcome="timeout" if isinstance(exc, TimeoutError) else "failed"
            )
            logger.warning(
                "investigation version={} event=failed type={}", version, type(exc).__name__
            )
            if not await finish_report(complete=False, failed=True):
                await self._deliver(version, "这次后台调查未能完成。")
        finally:
            await finish_report(complete=False)
            await backend.cancel(reason="investigation finished")
            for call in calls.values():
                await self._frontend.push_frame(
                    BackendToolCall("cancelled", call.function_name, call.tool_call_id).to_frame()
                )

    async def _deliver(self, version: int, result: str, *, spoken_text: str = ""):
        current = self._current
        if current is None or current.version != version:
            logger.info("investigation version={} event=result_dropped", version)
            return
        frame = InvestigationResultFrame(
            messages=[
                {
                    "role": "developer",
                    "content": f"后台调查已结束。请忠实、简短地用中文汇报这条结论。\n{result}",
                }
            ],
            run_llm=True,
            version=version,
            task_id=current.task_id,
            origin_turn=current.origin_turn,
            spoken_text=spoken_text,
        )
        # Preserve the result while moving it to the TTS gate. Playback itself is interruptible.
        frame.interruptible = False
        await self._aggregator.queue_frame(frame)
