#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Join pre-delegation evidence and optionally submit a verified recovery for admission."""

import asyncio
import math
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

from loguru import logger

if __package__:
    from .volcengine_target_context import Candidate
else:
    from volcengine_target_context import Candidate


@dataclass
class Intent:
    """Per-request coordination state. Coordinates come from the original turn only."""

    id: str
    turn: int
    text: str = field(repr=False)
    presented: tuple[Candidate, ...] = field(repr=False)
    selected: str | None = field(repr=False)
    revision: int = 1
    lookup: tuple[Candidate, ...] = field(default=(), repr=False)
    lookup_id: str | None = field(default=None, repr=False)
    lookup_returned: bool = False
    proposed: str | None = None
    resume_blocked: bool = False
    resumed_version: int | None = None
    target: Candidate | None = field(default=None, repr=False)
    additions: tuple[str, ...] = field(default=(), repr=False)

    def record(self, key, choices):
        # Two independent lists have no common ordinal order.
        if self.lookup_id is None:
            self.lookup_id = key
            self.lookup = choices
        elif self.lookup_id != key:
            self.lookup = ()


@dataclass(frozen=True)
class Plan:
    action: str
    reason: str
    target: Candidate | None = field(default=None, repr=False)
    suppress_delivery: bool = False
    stop_tool: bool = False
    conflict: bool = False


@dataclass(frozen=True)
class Acceptance:
    task_type: str
    request: str = field(repr=False)
    ids: tuple[str, ...] = field(repr=False)
    version: int


@dataclass
class DecisionWindow:
    intent: Intent
    turn: int
    incoming: str = field(repr=False)
    queries: set[str] = field(repr=False)
    started: float
    deadline: float
    decision: str | None = None
    quote: str = field(default="", repr=False)
    frontend: str = "pending"
    running: set[str] = field(default_factory=set, repr=False)
    accepted: Acceptance | None = field(default=None, repr=False)
    lookup_cancelled: bool = False
    wait_reason: str = ""
    timer: asyncio.TimerHandle | None = None


class DelegationCoordinator:
    """Coordinate a single interruption. Only verified omissions can reach the admission callback."""

    def __init__(
        self, session, task_type, lookup_tool, parse_choices, resolve, timeout=10, *, mode="observe"
    ):
        self.mode = mode
        self.on_resume: Callable[[DecisionWindow, Candidate], str] | None = None
        self.session = session
        self.task_type = task_type
        self.lookup_tool = lookup_tool
        self.parse_choices = parse_choices
        self.resolve = resolve
        self.timeout = timeout
        self.window: DecisionWindow | None = None
        self.counts = Counter()
        self.last_plan: Plan | None = None

    @classmethod
    def from_env(cls, *args):
        mode = os.getenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", "observe").strip().lower()
        if mode not in ("observe", "resume", "revise"):
            if mode != "off":
                logger.warning("delegation_coordinator event=unsupported_mode fallback=off")
            return None
        try:
            timeout = float(os.getenv("VOLCENGINE_COORDINATION_TIMEOUT_SECS", "10"))
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError
        except ValueError:
            logger.warning("delegation_coordinator event=invalid_timeout fallback_secs=10")
            timeout = 10
        return cls(*args, timeout=timeout, mode=mode)

    def open(self, previous, turn, text, remaining):
        self.invalidate("new_turn")
        now = monotonic()
        duration = min(self.timeout, remaining)
        if duration <= 0:
            return
        queries = {k for k in previous.active if previous.calls[k] == self.lookup_tool}
        w = self.window = DecisionWindow(previous.intent, turn, text, queries, now, now + duration)
        w.timer = asyncio.get_running_loop().call_later(duration, self._expire, w)
        self.last_plan = None
        self.counts["opened"] += 1
        self._evaluate()

    def _expire(self, w):
        if self.window is w:
            self.invalidate("timeout")

    def invalidate(self, reason):
        if self.window:
            self._finish(Plan("NO_ACTION", reason))

    def arbitration(self, origin, turn, status, decision, quote=""):
        w = self.window
        if not w or (origin, turn) != (w.intent.turn, w.turn) or w.decision:
            return
        if status != "decision":
            self.invalidate("arbitration_" + status)
            return
        if decision not in ("CONTINUE", "AUGMENT", "REPLACE", "CANCEL", "CLARIFY", "NO_ACTION"):
            self.invalidate("invalid_decision")
            return
        w.decision = decision
        w.quote = quote
        self._evaluate()

    def inference(self, turn):
        w = self.window
        if w and turn == w.turn and not w.accepted and w.frontend != "cancelled":
            w.frontend = "inferring"

    def tool(self, turn, key):
        w = self.window
        if w and turn == w.turn and not w.accepted and w.frontend != "cancelled":
            w.running.add(key)
            w.frontend = "tools"

    def asynchronous(self, key):
        """Independent background work need not delay a later foreground answer."""
        w = self.window
        if w:
            w.running.discard(key)

    def result(
        self, key, outcome, *, intent=None, name=None, arguments=None, receipt=None, followup=True
    ):
        w = self.window
        old_query = w and key in w.queries
        if old_query:
            intent = w.intent
            name = self.lookup_tool
        if intent and name == self.lookup_tool:
            if outcome == "tool_returned":
                intent.lookup_returned = True
                intent.record(key, self.parse_choices(arguments, receipt))
            else:
                intent.record(key, ())
        if not w or not (old_query or key in w.running):
            return
        w.running.discard(key)
        if old_query:
            w.queries.remove(key)
            w.lookup_cancelled |= outcome == "tool_cancelled"
        if followup and not w.accepted and w.frontend not in ("clarified", "cancelled"):
            # A callback may enqueue another inference before the current one finishes.
            w.frontend = "followup"
        self._evaluate()

    def reply(self, turn, *, spoken, has_tools, clarified=False):
        w = self.window
        if not w or turn != w.turn or w.accepted:
            return
        if clarified:
            w.frontend = "clarified"
        elif spoken and not has_tools and w.frontend == "inferring" and not w.running:
            w.frontend = "answered"
        self._evaluate()

    def accepted(self, turn, task_type, request, ids, version):
        w = self.window
        if w and turn == w.turn and not w.accepted:
            w.accepted = Acceptance(
                task_type, request, tuple(ids) if isinstance(ids, (tuple, list)) else (), version
            )
            w.frontend = "accepted"
            self._evaluate()

    def cancelled(self, turn):
        w = self.window
        if w and turn == w.turn:
            w.frontend = "cancelled"
            self._evaluate()

    def _plan(self, w):
        decision = w.decision
        original = w.intent
        if not decision:
            return Plan("WAIT", "arbitration")
        if w.frontend not in ("answered", "accepted", "clarified", "cancelled"):
            return Plan("WAIT", "frontend")
        if decision == "NO_ACTION":
            return Plan("NO_ACTION", "ordinary_query")
        if decision == "CANCEL":
            if w.lookup_cancelled and not (original.lookup_returned or w.accepted or w.queries):
                return Plan("KEEP", "tool_cancelled")
            return Plan(
                "CANCEL",
                "stop_query" if w.queries else "suppress_old_result",
                suppress_delivery=True,
                stop_tool=bool(w.queries),
                conflict=bool(w.accepted),
            )
        if w.frontend == "cancelled" or w.lookup_cancelled or original.proposed == "CANCEL":
            return Plan("NO_ACTION", "already_cancelled")
        if w.frontend == "clarified":
            return Plan("KEEP", "already_clarified")
        if decision == "CLARIFY":
            return Plan("CLARIFY", "ambiguous", conflict=bool(w.accepted))
        if w.queries:
            return Plan("WAIT", "lookup")
        choices = original.lookup if original.lookup_id else original.presented
        if decision == "REPLACE":
            text, selected = w.incoming, None
            target = self.resolve(text, choices)
        else:
            text, selected = original.text, original.selected
            target = original.target or self.resolve(text, choices, selected=selected)
        # A tool list can differ from the list the user heard, including its order.
        if (
            target
            and original.lookup_id
            and original.presented
            and (decision == "REPLACE" or not original.target)
        ):
            if self.resolve(text, original.presented, selected=selected) != target:
                return Plan("CLARIFY", "conflicting_lists", conflict=bool(w.accepted))
            if self.mode == "revise" and decision == "REPLACE" and not w.accepted:
                # Agreement on the new position alone cannot prove which request is being edited.
                prior = self.resolve(original.text, original.presented, selected=original.selected)
                if not prior or prior != self.resolve(
                    original.text, choices, selected=original.selected
                ):
                    return Plan("CLARIFY", "conflicting_original")
        if target is None:
            return Plan("CLARIFY", "unverified_target", conflict=bool(w.accepted))
        if w.accepted:
            actual = self.resolve(w.accepted.request, choices, target_ids=w.accepted.ids)
            if w.accepted.task_type != self.task_type or not actual:
                return Plan("CLARIFY", "unverified_acceptance", conflict=True)
            if actual != target:
                if decision == "REPLACE":
                    return Plan("REPLACE", "wrong_target", target, conflict=True)
                return Plan("CLARIFY", "conflicting_target", conflict=True)
            if decision == "AUGMENT" and w.incoming.strip("。！？ ") not in w.accepted.request:
                return Plan("UPDATE", "verify_supplement", target)
            return Plan("KEEP", "already_accepted", target)
        if decision == "AUGMENT" and w.incoming not in original.additions:
            return Plan("UPDATE", "supplement", target)
        if original.resumed_version is not None:
            return Plan("KEEP", "already_resumed", target)
        if original.target == target:
            return Plan("KEEP", "already_planned", target)
        if decision == "REPLACE":
            return Plan("REPLACE", "changed_target", target)
        return Plan("RESUME", "missing_delegation", target)

    def _evaluate(self):
        w = self.window
        if not w:
            return
        if monotonic() >= w.deadline:
            self.invalidate("timeout")
            return
        plan = self._plan(w)
        if plan.action == "WAIT":
            if plan.reason != w.wait_reason:
                w.wait_reason = plan.reason
                self._log(w, plan)
            return
        self._finish(plan)

    def recovery_operation(self, w: DecisionWindow) -> str | None:
        """Allow recovery only after a settled foreground answer without an admission."""
        if w.frontend != "answered" or w.accepted:
            return None
        if self.mode in ("resume", "revise") and w.decision == "CONTINUE":
            return "resume"
        if self.mode == "revise":
            if w.decision == "AUGMENT":
                return "update"
            if w.decision == "REPLACE":
                return "replace"
        return None

    def _finish(self, plan):
        w, self.window = self.window, None
        w.timer.cancel()
        intent = w.intent
        operation = self.recovery_operation(w)
        execute = operation and plan.action == operation.upper() and not plan.conflict
        if execute:
            # Recheck the original revision before recording the simulated change.
            self._resume(w, plan.target, operation)
        elif self.mode in ("resume", "revise"):
            intent.resume_blocked = True
        if plan.action in ("UPDATE", "REPLACE") or (
            plan.reason == "already_accepted" and w.decision in ("REPLACE", "AUGMENT")
        ):
            intent.revision += 1
            if w.decision == "AUGMENT":
                intent.additions += (w.incoming,)
        if (not execute and plan.action in ("UPDATE", "REPLACE", "CANCEL")) or (
            plan.action == "RESUME" and self.mode == "observe"
        ):
            intent.proposed = plan.action
            intent.target = plan.target
        self.last_plan = plan
        self._log(w, plan)

    def _resume(self, w: DecisionWindow, target: Candidate, operation: str):
        intent = w.intent
        if intent.resume_blocked or intent.revision != 1 or intent.resumed_version is not None:
            outcome = "stale_intent"
        elif not self.on_resume:
            outcome = "unavailable"
        else:
            try:
                outcome = self.on_resume(w, target)
            except Exception as exc:
                logger.warning(
                    "delegation_coordinator event={}_error type={}", operation, type(exc).__name__
                )
                outcome = "failed"
        if outcome != "accepted":
            intent.resume_blocked = True
        self.counts[operation + "_" + outcome] += 1
        logger.info(
            "delegation_coordinator session={} mode={} event={} intent_id={} "
            "origin_turn={} turn={} outcome={} version={} elapsed_ms={}",
            self.session,
            self.mode,
            operation,
            intent.id,
            intent.turn,
            w.turn,
            outcome,
            intent.resumed_version or "-",
            round((monotonic() - w.started) * 1000),
        )

    def _log(self, w, plan):
        self.counts[plan.action] += 1
        if plan.conflict:
            self.counts["conflicts"] += 1
        if plan.suppress_delivery:
            self.counts["suppress_delivery"] += 1
        if plan.action == "KEEP" and plan.reason in ("already_planned", "already_accepted"):
            self.counts["duplicate_avoided"] += 1
        logger.info(
            "delegation_coordinator session={} mode={} intent_id={} revision={} origin_turn={} turn={} "
            "arbitration={} frontend={} version={} action={} reason={} target_verified={} "
            "stop_tool={} suppress_delivery={} conflict={} elapsed_ms={}",
            self.session,
            self.mode,
            w.intent.id,
            w.intent.revision,
            w.intent.turn,
            w.turn,
            w.decision or "-",
            w.frontend,
            w.accepted.version if w.accepted else "-",
            plan.action,
            plan.reason,
            bool(plan.target),
            plan.stop_tool,
            plan.suppress_delivery,
            plan.conflict,
            round((monotonic() - w.started) * 1000),
        )

    def close(self):
        self.invalidate("disconnected")
        self.last_plan = None
        self.on_resume = None
        logger.info(
            "delegation_coordinator session={} event=summary counts={}",
            self.session,
            dict(self.counts),
        )
