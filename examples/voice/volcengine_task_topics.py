#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Read-only task descriptions and diagnostics for foreground reference proposals."""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from .volcengine_investigation_registry import (
        Investigation,
        InvestigationRef,
        InvestigationRegistry,
        PlaybackState,
        ReportState,
    )
    from .volcengine_investigation_routing import TaskChoice

TOPIC_LIMIT = 64
_LEAD = re.compile(
    r"^(?:请|麻烦)?(?:帮我)?(?:另外)?(?:再)?(?:在?后台)(?:调查|调研|查|分析)(?:一下)?\s*"
)


def _clean(request: str) -> str:
    text = unicodedata.normalize("NFKC", request)
    text = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    return " ".join(text.split())


def _bound(text: str) -> str:
    # The distinguishing detail can be at either end of a long delegation.
    if len(text) > TOPIC_LIMIT:
        text = text[: TOPIC_LIMIT - 21] + "…" + text[-20:]
    return text


def request_excerpt(request: str) -> tuple[str, bool]:
    """Bound the literal admission text without guessing an intent or dropping its lead."""
    text = _clean(request)
    return _bound(text), len(text) > TOPIC_LIMIT


def _excerpt(request: str) -> str:
    text = _clean(request).strip(" ,。.!?")
    return _bound(_LEAD.sub("", text) or text)


@dataclass(frozen=True, slots=True)
class TaskDescription:
    """A detached view of an admission. Its topic is untrusted, never an execution grant."""

    ref: "InvestigationRef"
    task_type: str
    execution_done: bool
    report_state: "ReportState"
    playback_state: "PlaybackState"
    delivered: bool
    paused: bool
    topic: str = field(repr=False)
    targets: tuple[str, ...] = field(repr=False)

    @classmethod
    def capture(cls, entry: "Investigation") -> "TaskDescription":
        """Keep only compact, validated commit references alongside the topic."""
        targets = tuple(
            f"{repo}@{sha[:8]}"
            for repo, sha in entry.targets[:3]
            if re.fullmatch(r"[\w.-]{1,39}/[\w.-]{1,100}", repo, re.ASCII)
            and re.fullmatch(r"[a-fA-F0-9]{7,40}", sha)
        )
        return cls(
            ref=entry.ref,
            task_type=entry.task_type,
            execution_done=entry.execution_done,
            report_state=entry.report_state,
            playback_state=entry.delivery.playback_state,
            delivered=entry.delivery.delivered,
            paused=entry.delivery.paused,
            topic=_excerpt(entry.request),
            targets=targets,
        )


def _terms(text: str) -> set[str]:
    # Adjacent Chinese characters and whole alphanumeric tokens are literal evidence only.
    text = text.casefold()
    return set(re.findall(r"(?=([\u3400-\u9fff]{2}))", text)) | set(
        re.findall(r"[a-z0-9]{2,}", text)
    )


def literal_support(text: str, descriptions: tuple[TaskDescription, ...], label: str) -> str:
    """Compare the proposal with distinctive literal mentions, ignoring shared phrases."""
    words = _terms(unicodedata.normalize("NFKC", text))
    hits = {
        item.ref.label: words & _terms(" ".join((item.topic, *item.targets)))
        for item in descriptions
    }
    unique = {
        key
        for key, found in hits.items()
        if found.difference(*(other for k, other in hits.items() if k != key))
    }
    if not unique:
        return "none"
    if len(unique) > 1:
        return "multiple"
    return "selected" if label in unique else "other"


def observe_proposal(
    text: str,
    operation: str,
    selected: "TaskChoice | None",
    choices: tuple["TaskChoice", ...],
    registry: "InvestigationRegistry",
    *,
    turn: int,
    matched: bool,
) -> None:
    """Observe a dual-mode reference check without logging dialogue or affecting its outcome."""
    try:
        descriptions = tuple(
            TaskDescription.capture(entry)
            for choice in choices
            if (entry := registry.get(choice.ref)) is not None
        )
        label = selected.ref.label if selected else "missing"
        support = (
            literal_support(text, descriptions, label)
            if selected and len(descriptions) == len(choices)
            else "unavailable"
        )
        logger.info(
            "investigation event=task_reference_observed turn={} operation={} selected={} "
            "choices={} literal={} reference_matched={}",
            turn,
            operation,
            label,
            len(choices),
            support,
            matched,
        )
    except Exception:
        logger.warning("investigation event=task_reference_observation_failed")
