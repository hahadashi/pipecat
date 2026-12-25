#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Call-local execution, report delivery and bounded read-only investigation history."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from pipecat.pipeline.worker import PipelineWorker

    from .volcengine_investigations import InvestigationResultFrame

HISTORY_LIMIT = 10
MAX_NO_AUDIO_ATTEMPTS = 2
ReportState = Literal["pending", "submitted", "failed"]
PlaybackState = Literal["pending", "released", "playing", "ended", "interrupted", "unplayed"]
TargetKeys = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class InvestigationRef:
    """Identify one admission across worker, delivery and playback callbacks."""

    task_id: str
    version: int

    @property
    def label(self) -> str:
        """Short call-local label. Only the full reference identifies an admission."""
        return f"T{self.version}"


@dataclass(slots=True)
class DeliveryState:
    """Report state owned by one investigation, independent of the call's audio channel.

    Parameters:
        pending_result: Held report eligible for a later delivery check.
        awaiting_final: Interrupted stream awaiting its own reviewed final text.
        delivered_attempt: Attempt that reached the output track, retained after playback.
        playback_state: Last observed state of this report.
        no_audio_attempts: Number of attempts that ended without a first frame.
        retry_requested: Explicit permission for another try after automatic retries stop.
        ready_sequence: Call-local order of the first eligible report, retained across retries.
    """

    pending_result: "InvestigationResultFrame | None" = field(default=None, repr=False)
    awaiting_final: "InvestigationResultFrame | None" = field(default=None, repr=False)
    delivered_attempt: int | None = None
    playback_state: PlaybackState = "pending"
    no_audio_attempts: int = 0
    retry_requested: bool = False
    ready_sequence: int | None = None

    @property
    def delivered(self) -> bool:
        return self.delivered_attempt is not None

    @property
    def has_pending_conclusion(self) -> bool:
        return self.pending_result is not None and self.pending_result.speech is None

    @property
    def paused(self) -> bool:
        return (
            not self.delivered
            and self.no_audio_attempts >= MAX_NO_AUDIO_ATTEMPTS
            and not self.retry_requested
        )

    @property
    def can_release(self) -> bool:
        """Require a fresh turn after silence and the matching final text after deferral."""
        return (
            not self.delivered
            and not self.paused
            and self.playback_state != "unplayed"
            and self.awaiting_final is None
        )


@dataclass(frozen=True, slots=True)
class QueuedStart:
    """Keep only the originating pipeline while a validated request awaits a slot."""

    parent: "PipelineWorker" = field(repr=False)
    since: float = field(default_factory=monotonic)


@dataclass(slots=True)
class Investigation:
    """The supervised execution and confirmed output of a single investigation."""

    ref: InvestigationRef
    task_type: str
    request: str = field(repr=False)
    origin_turn: int | None = None
    resumed_from: int | None = None
    targets: TargetKeys = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    task: asyncio.Task | None = field(default=None, repr=False)
    report_state: ReportState = "pending"
    result: str | None = field(default=None, repr=False)
    delivery: DeliveryState = field(default_factory=DeliveryState)
    waiting: QueuedStart | None = field(default=None, repr=False)
    started_at: datetime | None = None
    worker_exited_at: datetime | None = None
    completed_at: datetime | None = None
    active_tools: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def task_id(self) -> str:
        return self.ref.task_id

    @property
    def version(self) -> int:
        return self.ref.version

    @property
    def execution_done(self) -> bool:
        """Only the supervised task can confirm that execution and cleanup are complete."""
        return self.task is not None and self.task.done()

    @property
    def failed_without_report(self) -> bool:
        """A worker may be cancelled before its coroutine starts or during cleanup."""
        return self.report_state == "failed" or (
            self.report_state == "pending" and self.task is not None and self.task.cancelled()
        )

    @property
    def executing(self) -> bool:
        """A scheduled worker owns its execution slot through cleanup, even during speech."""
        return self.waiting is None and not self.execution_done

    @property
    def reserves_report(self) -> bool:
        """Reserve one potential report at launch, including while it is in transit to TTS."""
        return (
            self.waiting is None and not self.delivery.delivered and not self.failed_without_report
        )

    @property
    def occupies_slot(self) -> bool:
        """Combined admission rule used only by the original, non-parallel routes."""
        return self.executing or self.reserves_report

    @property
    def can_retire(self) -> bool:
        """Keep the live reference during both pending delivery and active playback."""
        return (
            self.execution_done
            and not self.reserves_report
            and self.delivery.playback_state != "playing"
        )


@dataclass(frozen=True, slots=True)
class InvestigationSnapshot:
    """Facts known at retirement. No handles, mutable targets, frames or playback rights."""

    ref: InvestigationRef
    task_type: str
    request: str = field(repr=False)
    origin_turn: int | None
    resumed_from: int | None
    targets: TargetKeys
    created_at: datetime
    started_at: datetime | None
    worker_exited_at: datetime | None
    completed_at: datetime | None
    retired_at: datetime
    reason: str
    execution_done: bool
    report_state: ReportState
    result: str | None = field(repr=False)
    delivered_attempt: int | None
    playback_state: PlaybackState
    no_audio_attempts: int


class InvestigationRegistry:
    """Own one call's records. Admission policy and worker supervision stay in the manager."""

    def __init__(self):
        self._tasks: dict[str, Investigation] = {}
        self._history: deque[InvestigationSnapshot] = deque(maxlen=HISTORY_LIMIT)
        self._version = 0
        self._closed = False

    @property
    def version(self) -> int:
        """The last committed version, including after cancellation."""
        return self._version

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def current(self) -> Investigation | None:
        """Resolve the single-task policy without silently picking among several tasks."""
        if len(self._tasks) > 1:
            raise RuntimeError("Multiple active investigations require an explicit reference")
        return next(iter(self._tasks.values()), None)

    def active_tasks(self) -> tuple[Investigation, ...]:
        return tuple(self._tasks.values())

    def changeable_refs(self) -> tuple[InvestigationRef, ...]:
        """Keep undelivered investigations, including completed reports waiting for speech."""
        return tuple(
            entry.ref
            for entry in self.active_tasks()
            if not entry.failed_without_report and not entry.delivery.delivered
        )

    @property
    def history(self) -> tuple[InvestigationSnapshot, ...]:
        """Return retired snapshots in retirement order, oldest first."""
        return tuple(self._history)

    def prepare(
        self,
        task_type: str,
        request: str,
        *,
        origin_turn: int | None = None,
        resumed_from: int | None = None,
    ) -> Investigation:
        """Reserve no state until the supervisor successfully schedules the coroutine."""
        if self._closed:
            raise RuntimeError("Investigation session closed")
        return Investigation(
            InvestigationRef(uuid4().hex, self._version + 1),
            task_type,
            request,
            origin_turn,
            resumed_from,
        )

    def prepare_batch(
        self, requests: tuple[tuple[str, str], ...], *, origin_turn: int
    ) -> tuple[Investigation, ...]:
        """Stage consecutive references in model order without consuming versions."""
        if self._closed:
            raise RuntimeError("Investigation session closed")
        if not requests:
            raise ValueError("Empty investigation batch")
        return tuple(
            Investigation(InvestigationRef(uuid4().hex, version), kind, request, origin_turn)
            for version, (kind, request) in enumerate(requests, self._version + 1)
        )

    def register_batch(self, entries: tuple[Investigation, ...]) -> None:
        """Publish the entire batch only after validating every reservation."""
        records = {entry.task_id: entry for entry in entries}
        if (
            self._closed
            or not entries
            or len(records) != len(entries)
            or records.keys() & self._tasks.keys()
            or any(
                entry.version != version or entry.origin_turn != entries[0].origin_turn
                for version, entry in enumerate(entries, self._version + 1)
            )
        ):
            raise ValueError("Invalid or stale investigation batch")
        self._tasks.update(records)
        self._version = entries[-1].version

    def register(
        self,
        entry: Investigation,
        *,
        replacing: InvestigationRef | None = None,
        reason: str = "replace",
    ) -> Investigation | None:
        """Validate before synchronously retiring the previous record and committing the new one."""
        if self._closed or entry.version != self._version + 1 or entry.task_id in self._tasks:
            raise ValueError("Invalid or stale investigation registration")
        previous = None
        if replacing is not None:
            previous = self.invalidate(replacing, reason)
            if previous is None:
                raise ValueError("Investigation to replace is no longer active")
        self._tasks[entry.task_id] = entry
        self._version = entry.version
        return previous

    def get(self, ref: InvestigationRef) -> Investigation | None:
        """Look up live records only. History can never authorize an update."""
        entry = self._tasks.get(ref.task_id)
        return entry if entry and entry.ref == ref else None

    def is_active(self, ref: InvestigationRef) -> bool:
        return self.get(ref) is not None

    def mark_submitted(self, ref: InvestigationRef, result: str) -> None:
        """Keep the final output, including a possible failure explanation."""
        if (entry := self.get(ref)) and not entry.waiting:
            entry.report_state = "submitted"
            entry.result = result

    def mark_failed(self, ref: InvestigationRef) -> bool:
        """Only a failure before submission exempts a task from first-frame confirmation."""
        entry = self.get(ref)
        if not entry or entry.report_state != "pending":
            return False
        entry.report_state = "failed"
        return True

    def invalidate(self, ref: InvestigationRef, reason: str) -> Investigation | None:
        """Revoke callbacks and archive once, before the supervisor requests cancellation."""
        entry = self.get(ref)
        if entry is None:
            return None
        del self._tasks[ref.task_id]
        self._history.append(
            InvestigationSnapshot(
                ref=ref,
                task_type=entry.task_type,
                request=entry.request,
                origin_turn=entry.origin_turn,
                resumed_from=entry.resumed_from,
                targets=entry.targets,
                created_at=entry.created_at,
                started_at=entry.started_at,
                worker_exited_at=entry.worker_exited_at,
                completed_at=entry.completed_at,
                retired_at=datetime.now(UTC),
                reason=reason,
                execution_done=entry.execution_done,
                report_state="failed" if entry.failed_without_report else entry.report_state,
                result=entry.result,
                delivered_attempt=entry.delivery.delivered_attempt,
                playback_state=entry.delivery.playback_state,
                no_audio_attempts=entry.delivery.no_audio_attempts,
            )
        )
        return entry

    def close(self) -> tuple[Investigation, ...]:
        """Detach all workers for teardown and forget this call's history."""
        self._closed = True
        entries = self.active_tasks()
        self._tasks.clear()
        self._history.clear()
        return entries
