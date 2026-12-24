#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Per-call admission and FIFO scheduling for independent investigations."""

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .volcengine_investigation_registry import Investigation, InvestigationRegistry


@dataclass(frozen=True, slots=True)
class Capacity:
    """Free places after reserving execution slots for earlier admissions."""

    immediate: int
    waiting: int

    def fits(self, count: int) -> bool:
        """Check the whole batch before assigning any references."""
        return count <= self.immediate + self.waiting


class InvestigationScheduler:
    """Use live registration order as the only FIFO, without a second list of task IDs.

    All decisions and mutations run on the call's event loop without yielding. Removing a
    record also removes its place in the FIFO. A revoked worker may still be cleaning up.
    """

    def __init__(self, registry: "InvestigationRegistry", *, concurrent: int, max_queued: int):
        self.registry = registry
        self.concurrent = concurrent
        self.max_queued = max_queued
        self._stopping: set[asyncio.Task] = set()

    def detaching(self, entry: "Investigation") -> None:
        """Keep a cancelled worker charged until its actual exit when queueing is enabled."""
        if self.max_queued and not self.registry.closed and entry.task and not entry.task.done():
            self._stopping.add(entry.task)
            entry.task.add_done_callback(self._stopping.discard)

    @property
    def free_slots(self) -> int:
        """Include undelivered reports and detached workers still closing their resources."""
        if self.registry.closed:
            return 0
        occupied = sum(entry.occupies_slot for entry in self.registry.active_tasks())
        stopping = sum(not task.done() for task in self._stopping)
        return max(0, self.concurrent - occupied - stopping)

    @property
    def waiting(self) -> tuple["Investigation", ...]:
        """Return only unstarted live admissions, in their original version order."""
        return tuple(e for e in self.registry.active_tasks() if e.waiting is not None)

    def capacity(self) -> Capacity:
        """Reserve freed slots for the FIFO even before an exit callback runs."""
        if self.registry.closed:
            return Capacity(0, 0)
        available = self.free_slots - len(self.waiting)
        return Capacity(max(0, available), self.max_queued + min(0, available))

    def ready(self) -> tuple["Investigation", ...]:
        """Select the oldest waiting records that can start in this event-loop turn."""
        return self.waiting[: self.free_slots]
