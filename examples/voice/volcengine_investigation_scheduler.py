#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Per-call admission and FIFO scheduling for independent investigations."""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

if __package__:
    from .volcengine_investigation_registry import (
        HISTORY_LIMIT,
        Investigation,
        InvestigationRegistry,
        InvestigationSnapshot,
    )
else:
    from volcengine_investigation_registry import (
        HISTORY_LIMIT,
        Investigation,
        InvestigationRegistry,
        InvestigationSnapshot,
    )


def _studio_row(entry: Investigation | InvestigationSnapshot, now: datetime) -> dict:
    """Only expose display metadata. Never send the request, report or tool arguments."""
    archived = isinstance(entry, InvestigationSnapshot)
    end = entry.completed_at or (entry.retired_at if archived else now)
    started = entry.started_at
    row = {
        "label": entry.ref.label,
        "task_type": entry.task_type,
        "elapsed_ms": max(0, round((end - entry.created_at).total_seconds() * 1000)),
        "queue_ms": max(0, round(((started or end) - entry.created_at).total_seconds() * 1000)),
        "execution_ms": (
            max(0, round(((entry.worker_exited_at or end) - started).total_seconds() * 1000))
            if started
            else None
        ),
    }
    if not archived and not entry.can_retire:
        if entry.executing and entry.active_tools:
            row["tools"] = list(entry.active_tools.values())
        return row

    playback = entry.playback_state if archived else entry.delivery.playback_state
    reason = entry.reason if archived else "completed"
    if playback in ("ended", "interrupted"):
        row["outcome"] = playback
    elif reason in ("cancel", "replace"):
        row["outcome"] = reason
    elif entry.report_state == "failed" or reason == "failed" or not archived:
        row["outcome"] = "failed"
    else:
        row["outcome"] = "closed"
    return row


@dataclass(frozen=True, slots=True)
class Capacity:
    """Free places after reserving execution slots for earlier admissions."""

    immediate: int
    waiting: int

    def fits(self, count: int) -> bool:
        """Check the whole batch before assigning any references."""
        return count <= self.immediate + self.waiting


@dataclass(frozen=True, slots=True)
class Workload:
    """Independent counts at one instant. Waiting tasks reserve neither resource."""

    free_workers: int
    stopping: int
    pending: int
    reserved: int
    startable: int

    @property
    def report_limited(self) -> bool:
        """The report budget, rather than worker saturation, limits new launches."""
        return self.startable < self.free_workers


class InvestigationScheduler:
    """Use live registration order as the only FIFO, without a second list of task IDs.

    All decisions and mutations run on the call's event loop without yielding. Removing a
    record also removes its place in the FIFO. A revoked worker may still be cleaning up.
    """

    def __init__(
        self,
        registry: "InvestigationRegistry",
        *,
        concurrent: int,
        max_queued: int,
        max_pending_reports: int | None = None,
    ):
        self.registry = registry
        self.concurrent = concurrent
        self.max_queued = max_queued
        self.max_pending_reports = max_pending_reports
        self._stopping: set[asyncio.Task] = set()

    def detaching(self, entry: "Investigation") -> None:
        """Do not reuse a revoked worker's physical slot until it has actually exited."""
        if (
            self.max_pending_reports is not None
            and not self.registry.closed
            and entry.task
            and not entry.task.done()
        ):
            self._stopping.add(entry.task)
            entry.task.add_done_callback(self._stopping.discard)

    def workload(self) -> Workload:
        """Derive capacity from live records, including reports not yet seen by the aggregator."""
        if self.registry.closed:
            return Workload(0, 0, 0, 0, 0)
        entries = self.registry.active_tasks()
        stopping = sum(not task.done() for task in self._stopping)
        free = self.concurrent - stopping - sum(e.executing for e in entries)
        pending = sum(e.execution_done and e.reserves_report for e in entries)
        reserved = sum(e.reserves_report for e in entries)
        if self.max_pending_reports is None:
            # Preserve the original single / dual admission policy when parallel starts are off.
            startable = free - pending
        else:
            # Pre-reserve before launching. Even simultaneous completions cannot overflow.
            startable = min(free, self.max_pending_reports - reserved)
        return Workload(max(0, free), stopping, pending, reserved, max(0, startable))

    @property
    def waiting(self) -> tuple["Investigation", ...]:
        """Return only unstarted live admissions, in their original version order."""
        return tuple(e for e in self.registry.active_tasks() if e.waiting is not None)

    def capacity(self) -> Capacity:
        """Reserve freed slots for the FIFO even before an exit callback runs."""
        if self.registry.closed:
            return Capacity(0, 0)
        available = self.workload().startable - len(self.waiting)
        return Capacity(max(0, available), self.max_queued + min(0, available))

    def can_replace(self, entry: "Investigation") -> bool:
        """A replacement can reuse its own report reservation but never a live worker."""
        if self.max_pending_reports is None:
            return entry.occupies_slot or bool(self.capacity().immediate)
        load = self.workload()
        return bool(
            not self.waiting and load.free_workers and (entry.reserves_report or load.startable)
        )

    def ready(self) -> tuple["Investigation", ...]:
        """Select the oldest waiting records that can start in this event-loop turn."""
        return self.waiting[: self.workload().startable]

    def studio_status(self) -> dict:
        """Snapshot both resources without counting one investigation as two tasks."""
        entries = self.registry.active_tasks()
        load = self.workload()
        now = datetime.now(UTC)
        tasks = []
        history = [_studio_row(e, now) for e in self.registry.history]
        for entry in entries:
            # Single mode retains the last finished record until the next admission.
            row = _studio_row(entry, now)
            (history if "outcome" in row else tasks).append(row)
        return {
            "type": "voice-investigation-state",
            "version": self.registry.version,
            "limits": {
                "running": self.concurrent,
                "waiting": self.max_queued,
                "reserved": self.max_pending_reports,
                "playing": 1,
            },
            "reserved": load.reserved,
            "tasks": tasks,
            "history": history[-HISTORY_LIMIT:][::-1],
            "running": [e.ref.label for e in entries if e.executing],
            "waiting": [e.ref.label for e in entries if e.waiting],
            "pending": [
                e.ref.label
                for e in entries
                if e.execution_done and e.reserves_report and not e.delivery.paused
            ],
            "paused": [e.ref.label for e in entries if e.delivery.paused],
            "playing": [e.ref.label for e in entries if e.delivery.playback_state == "playing"],
            "stopping": load.stopping,
            "report_limited": load.report_limited and not load.startable,
        }
