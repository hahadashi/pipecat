#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Task configuration and per-run evidence hooks for background investigations."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


class EvidencePolicy:
    """Default to waiting for the complete answer and logging no tool arguments."""

    def observe_tool_result(
        self, name: str, arguments: Mapping[str, Any], result: Any
    ) -> tuple[str, dict[str, Any]] | None:
        """Record evidence idempotently and optionally describe a benchmark event.

        A reusable result can arrive before the worker forwards its final tool event.
        Only the forwarded event publishes the benchmark.
        """
        return None

    def can_stream_first_sentence(self, sentence: str) -> bool:
        """Check whether the available evidence supports early submission."""
        return False

    def tool_target(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Select non-sensitive fields for tool decision logs."""
        return {}

    def budget_metadata(self) -> dict[str, Any]:
        """Describe the evidence available when evaluating the budget."""
        return {}

    def report_metadata(self, result: str) -> dict[str, Any]:
        """Describe evidence cited in a completed report."""
        return {}


@dataclass(frozen=True)
class TaskDefinition:
    """Share task instructions and tool names, creating fresh evidence for each run."""

    name: str
    description: str
    request_description: str
    system_prompt: str
    tool_names: tuple[str, ...]
    create_evidence_policy: Callable[[], EvidencePolicy] = EvidencePolicy
