#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Session-local observations of foreground work before delegation."""

import asyncio
import math
import os
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from uuid import uuid4

from loguru import logger

if __package__:
    from .volcengine_delegation_coordinator import DecisionWindow, DelegationCoordinator, Intent
else:
    from volcengine_delegation_coordinator import DecisionWindow, DelegationCoordinator, Intent


@dataclass
class Request:
    """Only the submitted turn and its tool references, never tool payloads."""

    turn: int
    text: str = field(repr=False)
    started: float
    candidates: tuple[str, ...] = ()
    selected: str | None = None
    calls: dict[str, str] = field(default_factory=dict, repr=False)
    active: set[str] = field(default_factory=set, repr=False)
    stage: str = "submitted"
    timer: asyncio.TimerHandle | None = None
    intent: Intent | None = None


class RequestTracker:
    """Observe one foreground turn and at most one pending candidate per call."""

    def __init__(self, tools, ttl=30.0, *, clock=time.monotonic):
        self.tools = frozenset(tools)
        self._definition = None
        self._allow_implicit = True
        self.ttl = ttl
        self.clock = clock
        self.session = uuid4().hex[:12]
        self.counts = Counter()
        self.current: Request | None = None
        self.pending: Request | None = None
        self.turn = 0
        self._submitted = False
        self._closed = False
        self.observer = None
        self.coordinator: DelegationCoordinator | None = None

    @classmethod
    def from_env(cls, tools):
        """Unknown modes, including enforce, cannot enable execution."""
        mode = os.getenv("VOLCENGINE_PENDING_INTENT_MODE", "observe").strip().lower()
        if mode != "observe":
            if mode != "off":
                logger.warning("request_tracker event=unsupported_mode fallback=off")
            return None
        try:
            ttl = float(os.getenv("VOLCENGINE_PENDING_INTENT_TTL_SECS", "30"))
            if not math.isfinite(ttl) or ttl <= 0:
                raise ValueError
        except ValueError:
            logger.warning("request_tracker event=invalid_ttl fallback_secs=30")
            ttl = 30.0
        return cls(tools, ttl)

    @classmethod
    def for_harnesses(cls, harnesses):
        """Only one task type currently supplies a pre-admission recovery policy."""
        tracked = [
            definition
            for harness in harnesses.values()
            if (definition := getattr(harness, "definition", None))
            and definition.create_coordinator
        ]
        if len(tracked) > 1:
            logger.warning("request_tracker event=multiple_coordination_policies fallback=off")
            return None
        if not tracked:
            return None
        definition = tracked[0]
        tracker = cls.from_env(definition.tool_names)
        if tracker:
            tracker._definition = definition
            tracker._allow_implicit = len(harnesses) == 1
        return tracker

    def attach_observer(self, observer, on_resume):
        """Only authorize recovery for the source that supplied this tracker."""
        self.observer = observer
        if observer and self._definition:
            self.coordinator = self._definition.create_coordinator(
                self.session, self._definition.name
            )
            if self.coordinator:
                observer.on_result = self.coordinator.arbitration
                if self.coordinator.mode in ("resume", "revise"):
                    self.coordinator.on_resume = on_resume

    def _event(self, event, req, tool="-", call=0):
        self.counts[event] += 1
        logger.info(
            "request_tracker session={} event={} turn={} origin_turn={} stage={} tool={} call={} elapsed_ms={}",
            self.session,
            event,
            self.turn,
            req.turn,
            req.stage,
            tool,
            call,
            round((self.clock() - req.started) * 1000),
        )

    def _drop(self, req, reason):
        if req is None:
            return
        self._event(reason, req)
        if req.timer:
            req.timer.cancel()
            req.timer = None
        if req is self.current:
            self.current = None
        if req is self.pending:
            self.pending = None
            # An accepted or superseding foreground call is evidence for the
            # independent window. Its arbitration can still reveal a conflict.
            if (
                reason != "resumed"
                and self.observer
                and not (self.coordinator and self.coordinator.window)
            ):
                self.observer.invalidate()

    def _expire(self):
        for req in (self.pending, self.current):
            if req and self.clock() - req.started >= self.ttl and req.timer is not None:
                self._drop(req, "expired")

    def open_turn(self, turn):
        """Freeze eligibility at speech start. Late calls cannot promote old turns."""
        if self._closed or turn <= self.turn:
            return
        self._expire()
        if self.coordinator:
            self.coordinator.invalidate("new_turn")
        if self.observer:
            self.observer.invalidate()
        self.turn = turn
        self._submitted = False
        if self.current and self.current is not self.pending:
            self._drop(
                self.current, "before_tool" if self.current.stage == "inference" else "interrupted"
            )
        self.current = None
        if self.pending:
            self._event("pending_at_open", self.pending)

    def submit(self, turn, text, *, candidates=(), selected=None, presented=()):
        """Only a nonempty user submission counts as a possible arbitration."""
        if self._closed or turn != self.turn or self._submitted or not text.strip():
            return
        self._expire()
        self._submitted = True
        if self.pending:
            self._event("would_arbitrate", self.pending)
            if self.observer:
                if self.coordinator:
                    self.coordinator.open(
                        self.pending, turn, text, self.ttl - (self.clock() - self.pending.started)
                    )
                self.observer.observe(self.pending, turn, text)
        req = self.current = Request(turn, text, self.clock(), candidates, selected)
        if self.coordinator:
            req.intent = Intent(f"{self.session}-{turn}", turn, text, presented, selected)
        req.timer = asyncio.get_running_loop().call_later(self.ttl, self._drop, req, "expired")
        self._event("submitted", req)

    def inference(self, turn):
        if self.coordinator:
            self.coordinator.inference(turn)
        req = self.current
        if req and req.turn == turn:
            if req.stage == "submitted":
                req.stage = "inference"
            self._event("inference", req)
            # A receipt generated while tools are active cannot complete their work,
            # even when their results arrive before the receipt drains.
            if not req.active:
                return turn
        return None

    def _promote(self, req, stage):
        if req is not self.pending:
            self._drop(self.pending, "superseded")
            self.pending = req
            req.stage = stage
            self._event("candidate", req)
        else:
            req.stage = stage

    def clarify(self):
        """Observe only an explicit target-context request for clarification."""
        if self.current and self.current.stage != "clarification":
            self._promote(self.current, "clarification")

    def is_cancel_tool(self, name: str) -> bool:
        """Match only native cancellation tools for registered investigation sources."""
        return name.startswith("cancel_") and name.removeprefix("cancel_") in self.tools

    def tools_started(self, turn, calls):
        req = self.current
        if not req or req.turn != turn:
            return
        for call in calls:
            key, name = call.tool_call_id, call.function_name
            if not key or key in req.calls:
                continue
            if self.coordinator:
                self.coordinator.tool(turn, key)
            delegate = (
                name == "delegate"
                and isinstance(call.arguments, Mapping)
                and call.arguments.get("operation") in ("start", "replace")
                and (
                    self._definition is None
                    or call.arguments.get("task_type") == self._definition.name
                    or (self._allow_implicit and call.arguments.get("task_type") is None)
                )
            )
            if self.is_cancel_tool(name):
                if self.pending and self.pending.intent:
                    self.pending.intent.resume_blocked = True
                self._event("cancel_requested", req, name, len(req.calls) + 1)
            elif delegate or name in self.tools:
                self._promote(req, "delegating" if delegate else "querying")
            else:
                name = "other"
                if req is not self.pending:
                    req.stage = "other_tool"
            req.calls[key] = name
            req.active.add(key)
            self._event("tool_started", req, name, len(req.calls))

    def result(self, key, outcome, *, receipt=None, arguments=None, followup=True):
        """Correlate by call ID, even when a different turn owns the foreground."""
        owner = next((r for r in (self.pending, self.current) if r and key in r.active), None)
        if owner:
            self._record_result(owner, key, outcome, receipt)
        if self.coordinator:
            self.coordinator.result(
                key,
                outcome,
                intent=owner.intent if owner else None,
                name=owner.calls[key] if owner else None,
                arguments=arguments,
                receipt=receipt,
                followup=followup,
            )

    def _record_result(self, req, key, outcome, receipt):
        req.active.remove(key)
        name = req.calls[key]
        call = tuple(req.calls).index(key) + 1
        self._event(outcome, req, name, call)
        if self.is_cancel_tool(name):
            if outcome != "tool_returned" or not isinstance(receipt, Mapping):
                status = "cancel_error"
            elif receipt.get("cancelled"):
                status = "cancel_succeeded"
            elif receipt.get("running"):
                status = "cancel_ambiguous"
            elif receipt.get("reason") == f"no {name.removeprefix('cancel_')} call is running":
                status = "cancel_not_running"
            else:
                status = "cancel_unconfirmed"
            self._event(status, req, name, call)
        elif name != "other" and req.stage != "clarification":
            if outcome == "tool_returned":
                req.stage = "returned"
            elif req.stage != "returned" and not any(
                req.calls[k] in self.tools or req.calls[k] == "delegate" for k in req.active
            ):
                self._drop(req, "failed")

    def can_resume(self, window: DecisionWindow) -> bool:
        """Only the live, settled original candidate can authorize an admission."""
        req = self.pending
        return bool(
            not self._closed
            and self.turn == window.turn
            and req
            and req.intent is window.intent
            and not req.active
            and req.stage != "clarification"
            and self.clock() - req.started < self.ttl
        )

    def answered(self, turn):
        req = self.current
        if req and req.turn == turn and not req.active and req.stage != "clarification":
            self._drop(req, "answered")

    def reset(self, reason):
        """Acceptance, explicit cancellation and disconnect retire all references."""
        if self._closed:
            return
        if reason == "disconnected":
            self._closed = True
            if self.coordinator:
                self.coordinator.close()
                if self.observer:
                    self.observer.invalidate()
        elif self.coordinator and reason in ("cancel", "dismissed"):
            self.coordinator.cancelled(self.turn)
        if self.pending is not self.current:
            self._drop(self.pending, "retired" if reason == "accepted" else reason)
        self._drop(self.current, "answered" if reason == "resumed" else reason)
        if self._closed:
            logger.info(
                "request_tracker session={} event=summary counts={}",
                self.session,
                dict(self.counts),
            )
