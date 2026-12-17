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


class TargetContext:
    """Keep the presented choices separate from the entire tool response."""

    def __init__(self):
        self.candidates: tuple[Candidate, ...] = ()
        self.selected: Candidate | None = None
        self.user_text = ""
        self.pending_text = ""
        self.pending = False
        self.dismissed = False
        self.ask_now = False

    def observe_tool(self, name: str, arguments: Mapping[str, Any], result: Any):
        """Collect verified IDs from a source-specific tool result."""

    def observe_reply(self, text: str):
        """Resolve IDs mentioned in a foreground reply to presented choices."""

    def present(self, choices: tuple[Candidate, ...]):
        """Replace focus only when a new set of choices is actually presented."""
        self.candidates = choices
        self.selected = choices[0] if len(choices) == 1 else None
        self.clear_pending()

    def begin_turn(self, text: str):
        """Use the actual user utterance, never the rewritten tool request."""
        self.user_text = text
        self.ask_now = False

    def clear_pending(self):
        """Release the delivery gate without cancelling a background worker."""
        self.pending_text = ""
        self.pending = self.ask_now = False

    def clarify(self, reason: str) -> dict:
        """Do not permit another tool attempt in this same turn."""
        if not self.pending:
            self.pending_text = self.user_text
        self.pending = self.ask_now = True
        return {"status": "clarification_required", "reason": reason}

    def fallback_question(self) -> str:
        """Ask by position without reading untrusted tool labels aloud."""
        return "你想了解哪一个？可以告诉我序号或关键词。"

    def hint(self) -> str:
        """Only include trusted coordinates in system instructions."""
        return ""

    def accepted(self):
        """Record the selection only after the manager accepts this request."""

    def validate(self, arguments: Mapping[str, Any]) -> tuple[str, dict | None]:
        """Return a scoped request or a refusal receipt before task replacement."""
        return arguments["request"], None
