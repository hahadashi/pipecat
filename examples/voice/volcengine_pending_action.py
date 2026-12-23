#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""One call's pending investigation change, independent of inference and execution."""

import asyncio
import math
from dataclasses import dataclass, field, replace
from typing import Literal
from uuid import uuid4

if __package__:
    from .volcengine_investigation_registry import InvestigationRef, InvestigationRegistry
    from .volcengine_task_topics import TaskDescription
else:
    from volcengine_investigation_registry import InvestigationRef, InvestigationRegistry
    from volcengine_task_topics import TaskDescription

Operation = Literal["cancel", "replace"]
Reply = Literal["affirm", "select", "correct", "unclear", "reject", "unrelated"]
Outcome = Literal["consumed", "rejected", "expired", "invalidated"]
QuestionPlayback = Literal["pending", "playing", "finished", "interrupted"]


@dataclass(frozen=True, slots=True)
class Replacement:
    """Frozen new investigation arguments. The old task reference belongs to the action."""

    task_type: str
    request: str = field(repr=False)
    target_ids: tuple[str, ...] = field(default=(), repr=False)
    selection_type: str | None = field(default=None, repr=False)
    selection_evidence: str = field(default="", repr=False)

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.task_type, self.request)):
            raise ValueError("A replacement needs a task type and request")
        if not isinstance(self.target_ids, (tuple, list)) or not all(
            isinstance(s, str) and s.strip() for s in self.target_ids
        ):
            raise ValueError("Invalid replacement targets")
        if not isinstance(self.selection_evidence, str) or (
            self.selection_type is not None and not isinstance(self.selection_type, str)
        ):
            raise ValueError("Invalid replacement selection")
        object.__setattr__(self, "target_ids", tuple(self.target_ids))


@dataclass(frozen=True, slots=True)
class PendingTaskAction:
    """Local snapshot for one question. Keep the exact snapshot across asynchronous work."""

    action_id: str
    revision: int
    operation: Operation
    candidates: tuple[TaskDescription, ...]
    selected_ref: InvestigationRef | None
    replacement: Replacement | None
    origin_turn: int
    question_turn: int
    created_at: float
    expires_at: float
    question_playback: QuestionPlayback = "pending"
    confirmation_turn: int | None = None

    @property
    def question_played(self) -> bool:
        """True only for complete playback, even when an early reply is allowed."""
        return self.question_playback == "finished"

    @property
    def state(self) -> Literal["selecting", "confirming", "confirmed"]:
        """Distinguish a choice among topics from a yes/no question about one task."""
        if self.confirmation_turn is not None:
            return "confirmed"
        return "confirming" if self.selected_ref else "selecting"

    @property
    def candidate_refs(self) -> tuple[InvestigationRef, ...]:
        """Original menu, including alternatives for a possible correction."""
        return tuple(item.ref for item in self.candidates)

    @property
    def held_refs(self) -> tuple[InvestigationRef, ...]:
        """Proposed report holds only. This object never touches the playback queue."""
        return (self.selected_ref,) if self.selected_ref else self.candidate_refs


class PendingActionManager:
    """Single-loop state machine. Only consume() may hand a confirmed change to the caller."""

    def __init__(
        self,
        registry: InvestigationRegistry,
        *,
        timeout: float = 12.0,
        loop: asyncio.AbstractEventLoop | None = None,
    ):
        """Create an isolated manager for one call.

        Args:
            registry: Read-only source of live task identities and delivery status.
            timeout: Seconds allowed for prompt playback and, separately, for a response.
            loop: Owner of the monotonic clock and expiration timers.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("The confirmation timeout must be finite and positive")
        self._registry = registry
        self._timeout = timeout
        self._loop = loop if loop is not None else asyncio.get_running_loop()
        self._turn = 0
        self._choices: tuple[InvestigationRef, ...] = ()
        self._pending: PendingTaskAction | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._closed = False
        self.last_outcome: Outcome | None = None

    def _eligible(self, ref: InvestigationRef) -> bool:
        entry = self._registry.get(ref)
        return bool(entry and not entry.failed_without_report and not entry.delivery.delivered)

    @property
    def pending(self) -> PendingTaskAction | None:
        """Recheck deadlines and references even if the event loop has delayed a timer."""
        action = self._pending
        if self._registry.closed:
            self.close()
        elif action:
            if self._loop.time() >= action.expires_at:
                self._clear("expired")
            elif not all(self._eligible(ref) for ref in action.held_refs):
                self._clear("invalidated")
        return self._pending

    def holds(self, ref: InvestigationRef) -> bool:
        """Query the current hold scope without acquiring delivery rights."""
        action = self.pending
        return bool(action and ref in action.held_refs)

    def _owns(self, action: PendingTaskAction) -> bool:
        # Only the exact snapshot captured before inference/playout can advance this question.
        return action is not None and self.pending is action

    def _current_turn(self, turn: int) -> bool:
        # In Python True and 1.0 would also match the first turn by equality alone.
        return type(turn) is int and turn == self._turn

    def _clear(self, outcome: Outcome) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        self._pending = None
        self.last_outcome = outcome

    def _expire(self, action: PendingTaskAction) -> None:
        if self._pending is not action:
            return
        # Event loops may run a timer up to one clock tick early.
        if self._loop.time() < action.expires_at:
            self._timer = self._loop.call_at(action.expires_at, self._expire, action)
        else:
            self._clear("expired")

    def _store(self, action: PendingTaskAction) -> PendingTaskAction:
        if self._timer:
            self._timer.cancel()
        self._pending = action
        self._timer = self._loop.call_at(action.expires_at, self._expire, action)
        self.last_outcome = None
        return action

    def begin_turn(self, turn: int) -> PendingTaskAction | None:
        """Capture the question's playout at speech onset, before stopping audio or awaiting ASR."""
        if self._closed or type(turn) is not int or turn <= self._turn:
            return None
        self._turn = turn
        action = self.pending
        if action and (
            action.question_playback not in ("playing", "finished")
            or action.confirmation_turn is not None
            or turn != action.question_turn + 1
        ):
            self._clear("invalidated")
            action = None
        elif action and action.question_playback == "playing":
            action = self._open_response_window(action, "interrupted")
        self._choices = (
            ()
            if action
            else tuple(
                entry.ref for entry in self._registry.active_tasks() if self._eligible(entry.ref)
            )
        )
        return action

    def prepare(
        self,
        turn: int,
        operation: Operation,
        *,
        selected_ref: InvestigationRef | None = None,
        replacement: Replacement | None = None,
    ) -> PendingTaskAction | None:
        """Ask about an exact admission or offer the choices captured at speech onset."""
        if (
            self._closed
            or not self._current_turn(turn)
            or not self._choices
            or self.pending
            or operation not in ("cancel", "replace")
            or (operation == "replace" and not isinstance(replacement, Replacement))
            or (operation == "cancel" and replacement is not None)
            or (selected_ref is not None and selected_ref not in self._choices)
        ):
            return None
        candidates = []
        for ref in self._choices:
            entry = self._registry.get(ref)
            if not entry or not self._eligible(ref):
                return None
            candidates.append(TaskDescription.capture(entry))
        self._choices = ()
        now = self._loop.time()
        return self._store(
            PendingTaskAction(
                action_id=uuid4().hex,
                revision=1,
                operation=operation,
                candidates=tuple(candidates),
                selected_ref=selected_ref,
                replacement=replacement,
                origin_turn=turn,
                question_turn=turn,
                created_at=now,
                expires_at=now + self._timeout,
            )
        )

    def question_started(self, action: PendingTaskAction) -> PendingTaskAction | None:
        """Record the first output frame. Pass the returned snapshot to the end callback."""
        if (
            not self._owns(action)
            or action.question_playback != "pending"
            or self._turn != action.question_turn
        ):
            return None
        return self._store(replace(action, question_playback="playing"))

    def _open_response_window(
        self, action: PendingTaskAction, playback: Literal["finished", "interrupted"]
    ) -> PendingTaskAction:
        # A fresh snapshot prevents a delayed playback callback from changing the response window.
        return self._store(
            replace(
                action, question_playback=playback, expires_at=self._loop.time() + self._timeout
            )
        )

    def question_finished(
        self, action: PendingTaskAction, *, played: bool
    ) -> PendingTaskAction | None:
        """Accept confirmed complete playback, including outputs without a first-frame callback."""
        if (
            not self._owns(action)
            or action.question_playback not in ("pending", "playing")
            or self._turn != action.question_turn
        ):
            return None
        if played is not True:
            self._clear("invalidated")
            return None
        return self._open_response_window(action, "finished")

    def respond(
        self,
        action: PendingTaskAction,
        turn: int,
        reply: Reply,
        *,
        transcript: str,
        ref: InvestigationRef | None = None,
    ) -> PendingTaskAction | None:
        """Accept a classified reply with a final transcript. Corrections always require a new ask."""
        if (
            not self._owns(action)
            or not self._current_turn(turn)
            or turn <= action.question_turn
            or action.question_playback not in ("finished", "interrupted")
            or action.confirmation_turn is not None
            or not isinstance(transcript, str)
            or not transcript.strip()
        ):
            return None
        if reply in ("reject", "unrelated"):
            self._clear("rejected")
            return None
        if reply in ("select", "correct"):
            if ref is None or ref not in action.candidate_refs or not self._eligible(ref):
                self._clear("invalidated")
                return None
            if reply == "select" and action.selected_ref in (None, ref):
                return self._store(replace(action, selected_ref=ref, confirmation_turn=turn))
            selected = ref
        elif reply == "affirm" and ref is None and action.selected_ref:
            return self._store(replace(action, confirmation_turn=turn))
        elif reply in ("unclear", "affirm") and ref is None:
            # A bare yes cannot resolve a choice between several candidates.
            selected = action.selected_ref
        else:
            self._clear("invalidated")
            return None
        return self._store(
            replace(
                action,
                selected_ref=selected,
                revision=action.revision + 1,
                question_turn=turn,
                question_playback="pending",
                expires_at=self._loop.time() + self._timeout,
            )
        )

    def consume(self, action: PendingTaskAction, turn: int) -> PendingTaskAction | None:
        """Claim once, synchronously. Business validation and actual execution belong to the caller."""
        if (
            not self._owns(action)
            or not self._current_turn(turn)
            or action.confirmation_turn != turn
        ):
            return None
        self._clear("consumed")
        return action

    def invalidate(self, action: PendingTaskAction) -> None:
        """Withdraw only the given snapshot, e.g. when unrelated playback takes the floor."""
        if self._owns(action):
            self._clear("invalidated")

    def close(self) -> None:
        """Discard local state on disconnect without shutting down the caller's registry."""
        self._closed = True
        self._choices = ()
        if self._pending:
            self._clear("invalidated")
