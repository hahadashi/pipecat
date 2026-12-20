#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Execute background investigations through Pipecat's backend worker."""

import asyncio
import hashlib
import json
import re
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field

from pipecat.frames.frames import (
    Frame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.llm_service import LLMService
from pipecat.workers.llm.backend_llm_worker import (
    SPOKEN_MARK,
    BackendError,
    BackendIdle,
    BackendLLMWorker,
    BackendOutput,
    BackendToolCall,
    _BackendSession,
)

if __package__:
    from .volcengine_task_definition import EvidencePolicy, TaskDefinition
else:
    from volcengine_task_definition import EvidencePolicy, TaskDefinition

INVESTIGATION_TIMEOUT_SECS = 90
_REPORT_MARK = re.compile(rf"(?m)^[ \t]*{re.escape(SPOKEN_MARK)}[ \t]*")

# A malformed report can switch back to draft text after a lone "<".
# Require a line break after it so ordinary comparisons survive token splits.
_DRAFT_BOUNDARY = re.compile(r"(?m)(?:^|(?<=[。！？]))[ \t]*<[ \t]*\r?\n")


def log_benchmark_event(task_id: str, event: str, **fields):
    if task_id:
        logger.info(
            "investigation_benchmark {}",
            json.dumps({"task_id": task_id, "event": event, "time_ns": monotonic_ns(), **fields}),
        )


class InvestigationBudgetSettings(BaseModel):
    """Configure the research window within one investigation."""

    mode: Literal["observe", "enforce"] = "observe"
    max_mcp_calls: int = Field(default=6, gt=0)
    summary_reserve_secs: float = Field(default=20, gt=0, lt=INVESTIGATION_TIMEOUT_SECS)


@dataclass(slots=True)
class _ResearchBatch:
    """One group of tool proposals, including calls served locally."""

    size: int
    started_ns: int
    remote_calls: int = 0
    in_flight: int = 0
    peak: int = 0


class InvestigationBudget:
    """Track one task's research allowance and start a tool-free summary when it runs out."""

    def __init__(
        self,
        task_id: str,
        settings: InvestigationBudgetSettings,
        policy: EvidencePolicy | None = None,
    ):
        self.task_id = task_id
        self.settings = settings
        self.policy = policy if policy is not None else EvidencePolicy()
        self.calls_started = 0
        self.started_at = 0.0
        self.research_deadline = 0.0
        self._summary_reason: str | None = None
        self._round = 0
        self._batch_index = 0
        self._batch: _ResearchBatch | None = None

    def start_inference(self) -> None:
        """Count actual model responses, including the final tool-free summary."""
        self._round += 1
        log_benchmark_event(
            self.task_id,
            "research_inference",
            inference_round=self._round,
            remaining_budget=max(0, self.settings.max_mcp_calls - self.calls_started),
        )

    def start_batch(self, size: int) -> None:
        """Count both directions of a broadcast FunctionCallsStartedFrame only once."""
        if self._batch is None and size:
            self._batch_index += 1
            self._batch = _ResearchBatch(size, monotonic_ns())

    @contextmanager
    def remote_call(self) -> Iterator[None]:
        """Measure overlapping provider calls after validation, deduplication and admission."""
        batch = self._batch
        if batch:
            batch.remote_calls += 1
            batch.in_flight += 1
            batch.peak = max(batch.peak, batch.in_flight)
        try:
            yield
        finally:
            if batch:
                batch.in_flight -= 1

    def finish_batch(self, *, completed: bool) -> None:
        """Measure until the grouped results return to the model, or the run exits."""
        batch, self._batch = self._batch, None
        if batch:
            log_benchmark_event(
                self.task_id,
                "research_batch",
                inference_round=self._round,
                search_batch=self._batch_index,
                batch_size=batch.size,
                remote_calls=batch.remote_calls,
                parallelism=batch.peak,
                batch_elapsed_ms=round((monotonic_ns() - batch.started_ns) / 1_000_000, 1),
                remaining_budget=max(0, self.settings.max_mcp_calls - self.calls_started),
                completed=completed,
            )

    def start(self):
        now = asyncio.get_running_loop().time()
        self.started_at = now
        self.research_deadline = (
            now + INVESTIGATION_TIMEOUT_SECS - self.settings.summary_reserve_secs
        )
        log_benchmark_event(
            self.task_id, "research_budget_configured", **self.settings.model_dump()
        )

    def _reason(self, now: float) -> str | None:
        if now >= self.research_deadline:
            return "research_deadline"
        if self.calls_started >= self.settings.max_mcp_calls:
            return "mcp_call_limit"
        return None

    def tool_decision(self, name: str, arguments: Mapping[str, Any], *, cached: bool) -> str | None:
        """Record a proposed lookup and reserve a slot only for a new remote call."""
        now = asyncio.get_running_loop().time()
        reason = None if cached else self._reason(now)
        blocked = reason is not None and self.settings.mode == "enforce"
        decision = "reuse" if cached else "allow"
        if reason:
            decision = "block" if blocked else "would_block"
        log_benchmark_event(
            self.task_id,
            "research_tool_decision",
            tool=name,
            target=self.policy.tool_target(arguments),
            decision=decision,
            reason=reason,
            calls_started=self.calls_started,
            calls_remaining=max(0, self.settings.max_mcp_calls - self.calls_started),
            elapsed_ms=round((now - self.started_at) * 1000),
            research_remaining_ms=round(max(0, self.research_deadline - now) * 1000),
            **self.policy.budget_metadata(),
        )
        if not cached and not blocked:
            self.calls_started += 1
        return reason if blocked else None

    def log_evidence_summary(self):
        """Report attempts and evidence without letting telemetry disrupt worker cleanup."""
        try:
            if summary := self.policy.summary_event(self.calls_started):
                kind, fields = summary
                log_benchmark_event(self.task_id, kind, **fields)
        except Exception as exc:
            logger.warning("investigation summary_failed type={}", type(exc).__name__)

    def prepare_response(self, frame: LLMContextFrame):
        """Reserve the next inference for summarizing the existing context in enforce mode."""
        self.finish_batch(completed=True)
        if not self.research_deadline or self._summary_reason is not None:
            return
        reason = self._reason(asyncio.get_running_loop().time())
        if reason is None:
            return
        self._summary_reason = reason
        log_benchmark_event(
            self.task_id,
            "research_summary_started"
            if self.settings.mode == "enforce"
            else "research_summary_observed",
            reason=reason,
            calls_started=self.calls_started,
            **self.policy.budget_metadata(),
        )
        if self.settings.mode == "enforce":
            frame.context.set_tool_choice("none")
            frame.context.add_message(
                {
                    "role": "developer",
                    "content": "取证预算已用完。请用本轮已取得的证据回答原问题，"
                    "区分已核实和仍缺失的信息。只在整条口语回复开头写一次 >>。",
                }
            )


@dataclass(frozen=True, slots=True)
class ObservedToolResult:
    """Pass private evidence to the policy once, caching only the model-facing text."""

    text: str
    evidence: Any = field(repr=False)


class InvestigationToolCache:
    """Reuse successful results for equivalent read-only calls within one investigation."""

    def __init__(self, task_id: str, budget: InvestigationBudget | None = None):
        self._task_id = task_id
        self._budget = budget
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._results: dict[tuple[str, str], str] = {}
        log_benchmark_event(task_id, "tool_dedup_enabled")

    async def call(
        self,
        name: str,
        arguments: Mapping[str, Any],
        fetch: Callable[[], Awaitable[tuple[str | ObservedToolResult, bool]]],
    ) -> str:
        """Return the tool response, storing it only when the fetch reports success."""
        key = (name, json.dumps(dict(arguments), sort_keys=True))
        # Keep the fetch inside the tool's own timeout and cancellation scope.
        async with self._locks.setdefault(key, asyncio.Lock()):
            cached = key in self._results
            if self._budget and not cached:
                self._budget.policy.expect_tool_result(name, arguments)
            if self._budget and self._budget.tool_decision(name, arguments, cached=cached):
                return "本次查询未执行，调查取证预算已用完。请用此前取得的证据总结。"
            if cached:
                log_benchmark_event(self._task_id, "tool_reused", tool=name)
                return self._results[key]
            log_benchmark_event(self._task_id, "mcp_call_started", tool=name)
            with self._budget.remote_call() if self._budget else nullcontext():
                if self._budget and self._budget.settings.mode == "enforce":
                    timeout = asyncio.timeout_at(self._budget.research_deadline)
                    try:
                        async with timeout:
                            result, reusable = await fetch()
                    except TimeoutError:
                        if not timeout.expired():
                            raise
                        log_benchmark_event(self._task_id, "research_tool_deadline", tool=name)
                        return "查询在取证窗口内未返回。请用此前取得的证据总结并说明缺失项。"
                else:
                    result, reusable = await fetch()
            observation = result
            if isinstance(result, ObservedToolResult):
                observation = result.evidence
                result = result.text
            if self._budget:
                self._budget.policy.observe_tool_fetch(name, arguments, observation)
            if reusable:
                self._results[key] = result
            return result


@dataclass
class InvestigationSpeech:
    """Final sentences waiting to enter one reply's synthesis session."""

    sentences: deque[str] = field(default_factory=deque)
    accepted: bool = False
    finished: bool = False
    # The synthesis queue consumes sentences. Only the reviewed final answer
    # can replace a stream interrupted before its first audible frame.
    final_text: str = ""


@dataclass(frozen=True)
class InvestigationConclusion:
    """Completed result for the frontend's delivery gate."""

    result: str
    spoken_text: str = ""


InvestigationEvent = BackendToolCall | InvestigationSpeech | InvestigationConclusion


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

        if boundary := _DRAFT_BOUNDARY.search(self.pending):
            self.pending = self.pending[: boundary.start()].rstrip()
            self.rejected = True

        sentences = []
        # Restrict early submission to unambiguous Chinese sentence endings.
        # Periods may be part of filenames or decimal numbers in streamed text.
        while end := re.search(r"[。！？][。！？]*[”’」』）]*", self.pending):
            sentence = _REPORT_MARK.sub("", self.pending[: end.end()].strip()).strip()
            if sentence:
                sentences.append(sentence)
            self.pending = self.pending[end.end() :]
        return sentences

    def remaining_text(self) -> str:
        """Strip report markers from the final text fragment without punctuation."""
        return _REPORT_MARK.sub("", self.pending.strip()).strip()


class InvestigationHarness:
    """Own each investigation's worker, tool cache, and reporting events."""

    def __init__(
        self,
        create_backend: Callable[[InvestigationToolCache, TaskDefinition], BackendLLMWorker],
        definition: TaskDefinition,
        *,
        stream_reports: bool = True,
        budget_settings: InvestigationBudgetSettings | None = None,
    ):
        self.definition = definition
        self._create_backend = create_backend
        self._stream_reports = stream_reports
        self._budget_settings = budget_settings or InvestigationBudgetSettings()

    async def run(
        self,
        parent: PipelineWorker,
        request: str,
        *,
        task_id: str,
        version: int,
        is_current: Callable[[], bool],
        emit: Callable[[InvestigationEvent], Awaitable[None]],
    ) -> None:
        """Run a versioned request and emit its tool and reporting events."""
        if not is_current():
            return
        policy = self.definition.create_evidence_policy()
        policy.begin_request(request)
        budget = InvestigationBudget(task_id, self._budget_settings, policy)
        backend = self._create_backend(InvestigationToolCache(task_id, budget), self.definition)
        calls: dict[str, BackendToolCall] = {}
        result = ""
        draft = _FinalReportText()
        report: InvestigationSpeech | None = None
        allow_stream = self._stream_reports

        async def observe_report_text(_llm: LLMService, frame: Frame):
            nonlocal draft, report, allow_stream
            if not is_current():
                return
            if isinstance(frame, LLMFullResponseStartFrame):
                budget.start_inference()
                # A fresh model run supersedes any unspoken candidate from the previous run.
                draft = _FinalReportText()
                if report is not None and not report.accepted:
                    report.finished = True
                    report = None
                elif report is not None:
                    draft.rejected = True
            elif isinstance(frame, FunctionCallsStartedFrame):
                budget.start_batch(len(frame.function_calls))
                draft.rejected = True
                if report is not None:
                    report.sentences.clear()
                    report.finished = True
                    if report.accepted:
                        # Let the revised full result follow the normal delivery gate.
                        allow_stream = False
                        await emit(report)
                    report = None
            elif isinstance(frame, LLMTextFrame) and not calls:
                sentences = draft.feed(frame.text)
                if not sentences:
                    return
                sentences = [policy.review_text(part, final=False) for part in sentences]
                if report is None:
                    sentence = sentences[0]
                    if not policy.can_stream_first_sentence(sentence):
                        draft.rejected = True
                        return
                    log_benchmark_event(task_id, "first_report_sentence_ready", chars=len(sentence))
                    if not allow_stream:
                        draft.rejected = True
                        return
                    report = InvestigationSpeech(deque(sentences))
                    await emit(report)
                elif not report.finished:
                    report.sentences.extend(sentences)
                    if report.accepted:
                        await emit(report)

        async def prepare_research_response(_llm: LLMService, frame: Frame):
            if isinstance(frame, LLMContextFrame) and is_current():
                budget.prepare_response(frame)

        backend.llm.add_event_handler("on_before_process_frame", prepare_research_response)
        backend.llm.add_event_handler("on_before_push_frame", observe_report_text)

        async def finish_report(*, complete: bool, failed: bool = False) -> bool:
            if report is None or report.finished:
                return report is not None and report.accepted
            if complete and report.accepted and (remaining := draft.remaining_text()):
                report.sentences.append(policy.review_text(remaining, final=False))
            elif failed and report.accepted:
                report.sentences.append("其余细节这次没能完整汇报。")
            report.final_text = result if complete else "这次后台调查未能完成。"
            report.finished = True
            if report.accepted:
                await emit(report)
            return report.accepted

        try:
            await parent.add_workers(backend, watch=False)
            budget.start()
            async with (
                asyncio.timeout(INVESTIGATION_TIMEOUT_SECS),
                _BackendSession(parent, backend.name) as session,
            ):
                await session.send(request)
                async for event in session:
                    if isinstance(event, BackendToolCall):
                        if is_current():
                            if event.phase == "in_progress":
                                calls[event.tool_call_id] = event
                                arguments = json.dumps(dict(event.arguments or {}), sort_keys=True)
                                fingerprint = hashlib.sha256(arguments.encode()).hexdigest()
                                log_benchmark_event(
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
                                    log_benchmark_event(
                                        task_id, "tool_cancelled", tool=event.function_name
                                    )
                                elif evidence := policy.observe_tool_result(
                                    event.function_name, event.arguments or {}, event.result
                                ):
                                    kind, fields = evidence
                                    log_benchmark_event(task_id, kind, **fields)
                            await emit(event)
                    elif (
                        isinstance(event, BackendOutput)
                        and event.prefers_spoken
                        and not event.is_thought
                    ):
                        result = event.text
                        log_benchmark_event(task_id, "candidate_output")
                    elif isinstance(event, BackendError):
                        break
                    elif isinstance(event, BackendIdle):
                        if result:
                            result = _DRAFT_BOUNDARY.split(result, maxsplit=1)[0].rstrip()
                            if result:
                                result = policy.review_text(result, final=True)
                        log_benchmark_event(
                            task_id,
                            "ready",
                            outcome="answer" if result else "empty",
                            **policy.report_metadata(result),
                        )
                        if not await finish_report(complete=bool(result)):
                            await emit(
                                InvestigationConclusion(
                                    result or "这次调查没有得出可汇报的结论。",
                                    spoken_text=result,
                                )
                            )
                        return
            log_benchmark_event(task_id, "ready", outcome="failed")
            if not await finish_report(complete=False, failed=True):
                await emit(InvestigationConclusion("这次后台调查未能完成。"))
        except Exception as exc:
            log_benchmark_event(
                task_id, "ready", outcome="timeout" if isinstance(exc, TimeoutError) else "failed"
            )
            logger.warning(
                "investigation version={} event=failed type={}", version, type(exc).__name__
            )
            if not await finish_report(complete=False, failed=True):
                await emit(InvestigationConclusion("这次后台调查未能完成。"))
        finally:
            try:
                await finish_report(complete=False)
            finally:
                try:
                    await backend.cancel(reason="investigation finished")
                finally:
                    budget.finish_batch(completed=False)
                    budget.log_evidence_summary()
                    for call in calls.values():
                        await emit(
                            BackendToolCall("cancelled", call.function_name, call.tool_call_id)
                        )
