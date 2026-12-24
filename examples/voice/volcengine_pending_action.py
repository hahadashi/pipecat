#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""One call's pending investigation change, independent of inference and execution."""

import asyncio
import math
from collections.abc import Callable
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
Phase = Literal["playback", "waiting", "speaking", "asr", "deciding", "silent"]
EndReason = Literal[
    "playback_timeout",
    "no_response",
    "speech_timeout",
    "asr_timeout",
    "inference_timeout",
    "target_retired",
    "target_failed",
    "target_delivered",
    "turn_changed",
    "playback_failed",
    "invalid_reply",
    "unresolved_choice",
    "unconfirmed",
    "correction_limit",
    "withdrawn",
    "disconnected",
    "reject",
    "unrelated",
    "consumed",
]


@dataclass(frozen=True, slots=True)
class ActionEnd:
    """One terminal notification, without task contents, transcripts or execution rights."""

    action_id: str
    revision: int
    turn: int
    operation: Operation
    selected_ref: InvestigationRef | None
    outcome: Outcome
    reason: EndReason


_TIMEOUT_REASONS: dict[Phase, EndReason] = {
    "playback": "playback_timeout",
    "waiting": "no_response",
    "silent": "no_response",
    "speaking": "speech_timeout",
    "asr": "asr_timeout",
    "deciding": "inference_timeout",
}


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
    phase: Phase = "playback"
    response_deadline: float | None = None
    corrections: int = 0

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
        speech_timeout: float = 30.0,
        asr_timeout: float = 3.0,
        inference_timeout: float = 8.0,
        bounded: bool = False,
        on_end: Callable[[ActionEnd], None] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ):
        """Create an isolated manager for one call.

        Args:
            registry: Read-only source of live task identities and delivery status.
            timeout: Seconds allowed for playback and, separately, for speech onset.
            speech_timeout: Watchdog for a missing speech stop or final transcript.
            asr_timeout: Seconds to wait for the final transcript after speech stops.
            inference_timeout: Seconds from valid final transcript to decision and claim.
            bounded: End on an unresolved question or a second correction. Off for the
                original benchmark, which permits repeated clarification.
            on_end: Synchronous notification sink. Queue work here, do not start playback.
            loop: Owner of the monotonic clock and expiration timers.
        """
        limits = (timeout, speech_timeout, asr_timeout, inference_timeout)
        if not all(math.isfinite(limit) and limit > 0 for limit in limits):
            raise ValueError("The confirmation timeout must be finite and positive")
        self._registry = registry
        self._timeout = timeout
        self._speech_timeout = speech_timeout
        self._asr_timeout = asr_timeout
        self._inference_timeout = inference_timeout
        self._bounded = bounded
        self._on_end = on_end
        self._loop = loop if loop is not None else asyncio.get_running_loop()
        self._turn = 0
        self._choices: tuple[InvestigationRef, ...] = ()
        self._pending: PendingTaskAction | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._closed = False
        self.last_end: ActionEnd | None = None

    @property
    def last_outcome(self) -> Outcome | None:
        """Outcome of the most recently ended action until the next proposal."""
        return self.last_end.outcome if self.last_end else None

    def can_announce_timeout(self, event: ActionEnd) -> bool:
        """Drop a queued no-response notice if speech, a new proposal or disconnect won."""
        return (
            event is not None
            and not self._closed
            and not self._registry.closed
            and event is self.last_end
            and event.reason == "no_response"
            and event.turn == self._turn
            and (event.selected_ref is None or self._eligible(event.selected_ref))
        )

    def _invalid_target(self, ref: InvestigationRef) -> EndReason | None:
        entry = self._registry.get(ref)
        if not entry:
            return "target_retired"
        if entry.failed_without_report:
            return "target_failed"
        if entry.delivery.delivered:
            return "target_delivered"
        return None

    def _eligible(self, ref: InvestigationRef) -> bool:
        return self._invalid_target(ref) is None

    @property
    def pending(self) -> PendingTaskAction | None:
        """Recheck deadlines and references even if the event loop has delayed a timer."""
        action = self._pending
        if self._registry.closed:
            self.close()
        elif action:
            for ref in action.held_refs:
                if reason := self._invalid_target(ref):
                    self._clear("invalidated", reason)
                    break
            else:
                if self._loop.time() >= action.expires_at:
                    self._clear("expired", _TIMEOUT_REASONS[action.phase])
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

    def _clear(self, outcome: Outcome, reason: EndReason) -> None:
        action = self._pending
        if action is None:
            return
        if self._timer:
            self._timer.cancel()
            self._timer = None
        self._pending = None
        self.last_end = ActionEnd(
            action.action_id,
            action.revision,
            self._turn,
            action.operation,
            action.selected_ref,
            outcome,
            reason,
        )
        if self._on_end:
            self._on_end(self.last_end)

    def _expire(self, action: PendingTaskAction) -> None:
        if self._pending is not action:
            return
        # Reading pending applies the same target and deadline checks as every other event.
        if self.pending is action:
            # Event loops may run a timer up to one clock tick early.
            self._timer = self._loop.call_at(action.expires_at, self._expire, action)

    def _store(self, action: PendingTaskAction) -> PendingTaskAction:
        if self._timer:
            self._timer.cancel()
        self._pending = action
        self._timer = self._loop.call_at(action.expires_at, self._expire, action)
        self.last_end = None
        return action

    def begin_turn(self, turn: int) -> PendingTaskAction | None:
        """Capture the question's playout at speech onset, before stopping audio or awaiting ASR."""
        if self._closed or type(turn) is not int or turn <= self._turn:
            return None
        action = self.pending
        self._turn = turn
        if action and (
            action.question_playback not in ("playing", "finished")
            or action.confirmation_turn is not None
            or turn != action.question_turn + 1
        ):
            self._clear("invalidated", "turn_changed")
            action = None
        elif action:
            now = self._loop.time()
            interrupted = action.question_playback == "playing"
            action = self._store(
                replace(
                    action,
                    question_playback="interrupted" if interrupted else "finished",
                    phase="speaking",
                    response_deadline=now + self._timeout if interrupted else action.expires_at,
                    expires_at=now + self._speech_timeout,
                )
            )
        self._choices = (
            ()
            if action
            else tuple(
                entry.ref for entry in self._registry.active_tasks() if self._eligible(entry.ref)
            )
        )
        return action

    @property
    def proposal_refs(self) -> tuple[InvestigationRef, ...]:
        """Admissions captured at onset. Never shrink the menu on a stale model response."""
        return self._choices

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
            self._clear("invalidated", "playback_failed")
            return None
        return self._store(
            replace(
                action,
                question_playback="finished",
                phase="waiting",
                expires_at=self._loop.time() + self._timeout,
            )
        )

    def speech_stopped(self, action: PendingTaskAction, turn: int) -> PendingTaskAction | None:
        """Wait for ASR once. A final received before speech stop already owns a newer snapshot."""
        if not self._owns(action) or not self._current_turn(turn) or action.phase != "speaking":
            return None
        return self._store(
            replace(
                action,
                phase="asr",
                expires_at=self._loop.time() + self._asr_timeout,
            )
        )

    def transcript_ready(
        self, action: PendingTaskAction, turn: int, *, transcript: str
    ) -> PendingTaskAction | None:
        """Open a bounded decision window for a final, or restore the original silence deadline."""
        if (
            not self._owns(action)
            or not self._current_turn(turn)
            or action.phase not in ("speaking", "asr")
        ):
            return None
        if not isinstance(transcript, str) or not transcript.strip():
            deadline = action.response_deadline
            if deadline is None or self._loop.time() >= deadline:
                self._clear("expired", "no_response")
            else:
                self._store(replace(action, phase="silent", expires_at=deadline))
            return None
        return self._store(
            replace(
                action,
                phase="deciding",
                expires_at=self._loop.time() + self._inference_timeout,
            )
        )

    def respond(
        self,
        action: PendingTaskAction,
        turn: int,
        reply: Reply,
        *,
        transcript: str,
        ref: InvestigationRef | None = None,
    ) -> PendingTaskAction | None:
        """Bind choices to a fresh question. Only affirm can confirm an already bound target."""
        if (
            not self._owns(action)
            or not self._current_turn(turn)
            or turn <= action.question_turn
            or action.phase not in ("speaking", "asr", "deciding")
            or action.confirmation_turn is not None
        ):
            return None
        # Synchronous classifiers may submit the transcript and decision in one event.
        if action.phase != "deciding":
            ready = self.transcript_ready(action, turn, transcript=transcript)
            if not ready:
                return None
            action = ready
        elif not isinstance(transcript, str) or not transcript.strip():
            return None
        if reply in ("reject", "unrelated"):
            self._clear("rejected", reply)
            return None
        if self._bounded:
            # An unbound proposal is already the one clarification. A bound proposal
            # never goes back to selection. Only a correction can ask a second yes/no.
            if reply == "unclear" or (reply == "affirm" and not action.selected_ref):
                reason = "unconfirmed" if action.selected_ref else "unresolved_choice"
                self._clear("rejected", reason)
                return None
            if (reply == "select" and action.selected_ref) or (
                reply == "correct" and (not action.selected_ref or ref == action.selected_ref)
            ):
                self._clear("invalidated", "invalid_reply")
                return None
            if reply == "correct" and action.corrections:
                self._clear("rejected", "correction_limit")
                return None
        if reply in ("select", "correct"):
            if ref is None or ref not in action.candidate_refs or not self._eligible(ref):
                self._clear("invalidated", "invalid_reply")
                return None
            # Even a repeated selection identifies a task, without authorizing the operation.
            selected = ref
        elif reply == "affirm" and ref is None and action.selected_ref:
            return self._store(replace(action, confirmation_turn=turn))
        elif reply in ("unclear", "affirm") and ref is None:
            # A bare yes cannot resolve a choice between several candidates.
            selected = action.selected_ref
        else:
            self._clear("invalidated", "invalid_reply")
            return None
        return self._store(
            replace(
                action,
                selected_ref=selected,
                corrections=action.corrections + (reply == "correct"),
                revision=action.revision + 1,
                question_turn=turn,
                question_playback="pending",
                phase="playback",
                response_deadline=None,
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
        self._clear("consumed", "consumed")
        return action

    def invalidate(self, action: PendingTaskAction) -> None:
        """Withdraw only the given snapshot, e.g. when unrelated playback takes the floor."""
        if self._owns(action):
            self._clear("invalidated", "withdrawn")

    def close(self) -> None:
        """Discard local state on disconnect without shutting down the caller's registry."""
        self._closed = True
        self._choices = ()
        if self._pending:
            self._clear("invalidated", "disconnected")
