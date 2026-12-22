#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Session-local target selection for follow-ups on previously presented results."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    """An ID from a tool and its source. Labels are untrusted tool data."""

    source: str
    key: str
    label: str


@dataclass(frozen=True)
class RequestSnapshot:
    """Selection evidence at the start of a foreground inference."""

    revision: int
    text: str
    candidates: tuple[Candidate, ...]
    selected: Candidate | None


class TargetContext:
    """Keep the presented choices separate from the entire tool response."""

    def __init__(self):
        self.presented: tuple[Candidate, ...] = ()
        self.bound: tuple[Candidate, ...] = ()
        self.mentioned: tuple[Candidate, ...] = ()
        self.selected: Candidate | None = None
        self.user_text = ""
        self._revision = 0
        self.correction_source: RequestSnapshot | None = None
        self.pending = False
        self.dismissed = False
        self.ask_now = False

    def observe_tool(self, name: str, arguments: Mapping[str, Any], result: Any):
        """Collect verified IDs from a source-specific tool result."""

    def observe_reply(self, text: str):
        """Resolve IDs mentioned in a foreground reply to presented choices."""

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        """Resolve ordinals against a presentation or the admitted task's frozen lookup."""
        if self.pending and self.correction_source:
            return self.correction_source.candidates
        return self.presented or self.bound

    def bind(self, choices: tuple[Candidate, ...], selected: Candidate | None):
        """Pin immutable coordinates only after a worker has been scheduled."""
        self.bound = choices
        self.selected = selected

    def present(self, choices: tuple[Candidate, ...]):
        """Replace focus only when a new set of choices is actually presented."""
        self.presented = choices
        if not choices:
            self.bound = self.mentioned = ()
        self.selected = choices[0] if len(choices) == 1 else None
        self.clear_pending()

    def begin_turn(self, text: str):
        """Use the actual user utterance, never the rewritten tool request."""
        self._revision += 1
        self.user_text = text
        self.ask_now = False

    def snapshot(self, *, choices: tuple[Candidate, ...] | None = None) -> RequestSnapshot:
        """Capture immutable choices without copying the conversation."""
        return RequestSnapshot(
            self._revision,
            self.user_text,
            self.candidates if choices is None else choices,
            self.selected,
        )

    @property
    def pending_text(self) -> str:
        """Return the original question while actively clarifying."""
        return self.correction_source.text if self.pending and self.correction_source else ""

    def clear_pending(self):
        """Release the delivery gate without cancelling a background worker."""
        self._revision += 1
        self.correction_source = None
        self.pending = self.ask_now = False

    def clarify(self, reason: str) -> dict:
        """Do not permit another tool attempt in this same turn."""
        if self.correction_source is None:
            self.correction_source = self.snapshot()
        self.pending = self.ask_now = True
        return {"status": "clarification_required", "reason": reason}

    def fallback_question(self) -> str:
        """Ask by position without reading untrusted tool labels aloud."""
        return "你想了解哪一个？可以告诉我序号或关键词。"

    def hint(self) -> str:
        """Only include trusted coordinates in system instructions."""
        return ""

    def resume_request(
        self,
        original: str,
        incoming: str,
        target: Candidate,
        *,
        choices: tuple[Candidate, ...],
        selected: str | None,
        operation: str = "resume",
        quote: str = "",
    ) -> str | None:
        """Opt in only when the original goal and one source-specific target can be verified."""
        return None

    def accepted(self) -> tuple[Candidate, ...]:
        """Commit and return verified targets only after scheduling succeeds."""
        return ()

    def validate(self, arguments: Mapping[str, Any]) -> tuple[str, dict | None]:
        """Return a scoped request or a refusal receipt before task replacement."""
        return arguments["request"], None
