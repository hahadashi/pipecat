#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Measure local foreground snapshot capture and serialization with no network or credentials."""

import asyncio
import sys
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.voice.volcengine_investigation_registry import InvestigationRegistry, QueuedStart
from examples.voice.volcengine_task_snapshot import PlaybackSummary, TaskSnapshot


async def main() -> None:
    """Compare empty, active, mixed and fully queued calls with a fixed local fixture."""
    print("tasks median_us p95_us extra_chars extra_utf8_bytes")
    for size in (0, 1, 5, 12):
        registry = InvestigationRegistry()
        for index in range(size):
            entry = registry.prepare(
                "web_research",
                f"调查第{index + 1}座城市本周末的科技活动，核对票价和开放时间",
                origin_turn=1,
            )
            if index < 4:
                entry.task = asyncio.get_running_loop().create_future()
                if index >= 2:
                    entry.task.set_result(None)
                    entry.report_state = "submitted"
            else:
                entry.waiting = QueuedStart(None)
            registry.register(entry)
        playback = PlaybackSummary()
        times = []
        for iteration in range(5100):
            start = perf_counter_ns()
            rules, prefix = TaskSnapshot.capture(registry, playback).prompt_parts()
            elapsed = perf_counter_ns() - start
            if iteration >= 100:
                times.append(elapsed / 1000)
        extra = rules + prefix
        p95 = quantiles(times, n=100, method="inclusive")[94]
        print(size, f"{median(times):.1f}", f"{p95:.1f}", len(extra), len(extra.encode()))


if __name__ == "__main__":
    asyncio.run(main())
