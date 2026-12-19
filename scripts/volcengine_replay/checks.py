#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Parse structured Voice Studio events and check one isolated call without cloud access."""

import json
import re
from dataclasses import dataclass
from datetime import datetime

from . import CASES


@dataclass(frozen=True)
class Event:
    ms: int
    kind: str
    task: str = ""
    version: int = 0
    attempt: int = 0
    value: str = ""


_LOG = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) \| (?:INFO|WARNING) +\| [^ ]+ - (.+)")
_FIELDS = {
    "accepted": "operation",
    "ready": "outcome",
    "released": "mode",
    "deferred": "mode",
    "delivered": "mode",
    "interrupted": "mode",
    "playout_ended": "mode",
    "no_audio": "mode",
    "patch_received": "commit",
    "mcp_call_started": "tool",
    "held": "",
    "dropped": "",
}
_VOICE = {"cloud_speech_start", "asr_final", "playout_start", "playout_stop", "turn_end"}


def parse_line(line: str) -> Event | None:
    """Only consume top-level log messages. Model and tool payloads may quote old logs."""
    match = _LOG.match(line)
    if not match:
        return None
    stamp, message = match.groups()
    ms = round(datetime.fromisoformat(stamp).timestamp() * 1000)
    label, _, payload = message.partition(" ")
    if label == "investigation_benchmark":
        data = json.loads(payload)
        kind = data["event"]
        if kind in _FIELDS:
            return Event(
                ms,
                kind,
                data["task_id"],
                data.get("version", 0),
                data.get("attempt", 0),
                data.get(_FIELDS[kind], ""),
            )
    elif label == "volcengine_tts" and "event=synthesis_end " in payload:
        return Event(
            ms, "synthesis_end", value="ok" if "completed=True" in payload.split() else "failed"
        )
    elif label in ("voice_timing", "investigation", "request_tracker", "delegation_coordinator"):
        fields = dict(re.findall(r"(\w+)=([^\s]+)", payload))
        event = fields.get("event")
        if label == "voice_timing" and event in _VOICE:
            return Event(ms, event)
        if label == "investigation" and event == "invalidated":
            return Event(ms, event, version=int(fields["version"]), value=fields["reason"])
        if label == "investigation" and event == "target_rejected":
            return Event(ms, event, value=fields["reason"])
        if (label == "investigation" and event == "target_clarification") or (
            label == "request_tracker" and fields.get("stage") == "clarification"
        ):
            return Event(ms, "clarification")
        if (
            label == "request_tracker"
            and event == "tool_started"
            and fields.get("tool") == "list_commits"
        ):
            return Event(ms, "lookup")
        if label == "delegation_coordinator" and "action" in fields:
            return Event(ms, "plan", value=fields["action"])
    elif message in {"Client connected", "Client disconnected"}:
        return Event(ms, message.split()[1])
    return None


def first(events, kind, *, task=None, since=None):
    return next(
        (
            e
            for e in events
            if e.kind == kind
            and (task is None or task == e.task)
            and (since is None or e.ms >= since.ms)
        ),
        None,
    )


def _window(events, task, opening):
    if not opening:
        return "no-opening"
    phase = "pending"
    for e in events:
        if e is opening:
            return phase
        if e.task == task:
            phase = {
                "accepted": "before-release",
                "released": "before-frame",
                "delivered": "after-frame",
                "playout_ended": "ended",
            }.get(e.kind, phase)
    return phase


def _delta(start, end):
    return end.ms - start.ms if start and end else None


def assess(name: str, events: list[Event]) -> dict:
    """Use the actual second ASR onset, not when the client requested the second clip."""
    case = CASES[name]
    events = sorted(events, key=lambda e: e.ms)
    tasks = [e for e in events if e.kind == "accepted"]
    old = tasks[0].task if tasks else None
    sent = first(events, "input_2")
    opening = first(events, "cloud_speech_start", since=sent) if sent else None
    actual = _window(events, old, opening) if case.second else None
    final = first(events, "asr_final", since=opening) if opening else None
    release = first(events, "released", task=old)
    deliveries = [e for e in events if e.kind == "delivered"]
    target = tasks[-1].task if tasks else None
    delivered = first(events, "delivered", task=target)
    end = first(events, "playout_ended", task=target)
    reply_start = first(events, "playout_start", since=final) if final else None
    reply_stop = first(events, "playout_stop", since=reply_start) if reply_start else None

    def verdict(status, reason):
        return {
            "case": name,
            "status": status,
            "reason": reason,
            "window": actual,
            "tasks": len(tasks),
            "versions": [e.version for e in tasks],
            "operations": [e.value or "foreground" for e in tasks],
            "task_ids": [e.task for e in tasks],
            "attempts": [e.attempt for e in events if e.kind == "released"],
            "delivery_mode": delivered.value if delivered else None,
            "patches": [e.value[:12] for e in events if e.kind == "patch_received"],
            "final_transcripts": sum(e.kind == "asr_final" for e in events),
            "deliveries": len(deliveries),
            "mcp_calls": sum(e.kind == "mcp_call_started" for e in events),
            "deferred": sum(e.kind == "deferred" for e in events),
            "target_rejections": [e.value for e in events if e.kind == "target_rejected"],
            "plans": [e.value for e in events if e.kind == "plan"],
            "trigger_to_open_ms": _delta(first(events, case.trigger), opening),
            "release_to_first_frame_ms": _delta(first(events, "released", task=target), delivered),
            "reply_stop_to_report_ms": _delta(reply_stop, delivered)
            if name in ("before-frame", "before-release")
            else None,
            "report_ms": _delta(delivered, end),
        }

    def voiced(start, stop):
        # Decoded RTP can trail server output. Do not borrow speech from the next utterance.
        next_play = first(events, "playout_start", since=stop)
        limit = stop.ms + 500
        if next_play:
            limit = min(limit, next_play.ms)
        return any(e.kind == "audio" and start.ms <= e.ms <= limit for e in events)

    if sum(e.kind == "connected" for e in events) > 1:
        return verdict("error", "multiple_clients")
    initial = first(events, "asr_final")
    if not initial or (sent and initial.ms >= sent.ms):
        return verdict("incomplete", "missing_first_transcript")
    if name == "list":
        if tasks or deliveries:
            return verdict("fail", "unexpected_investigation")
        lookup = first(events, "tool_ok", since=initial)
        stop = first(events, "playout_stop", since=lookup) if lookup else None
        if not lookup or lookup.value != "list_commits" or not stop or not voiced(lookup, stop):
            return verdict("incomplete", "waiting_for_list_reply")
        return verdict("pass", "list_without_delegation")
    if case.second:
        trigger = first(events, case.trigger)
        if not sent or not trigger or trigger.ms > sent.ms:
            return verdict("miss", "trigger_not_reached")
    if case.window == "observe":
        if name in ("supplement", "retarget"):
            if not opening or not final or (tasks and tasks[0].ms <= opening.ms):
                return verdict("miss", "no_pending_interjection")
            if len(tasks) > 1:
                return verdict("fail", "duplicate_investigation")
            return verdict("observed", f"{name}_needs_semantic_review")
        return verdict(
            "observed",
            "cough_transcribed" if final else "cough_opened" if opening else "no_opening",
        )
    if not old:
        return verdict("incomplete", "missing_acceptance")
    if case.second and actual != case.window:
        return verdict("miss", "unexpected_window")
    if case.second and not final:
        return verdict("incomplete", "missing_second_transcript")
    if name not in ("cancel", "replace") and any(
        e.kind == "invalidated" and e.version == tasks[0].version for e in events
    ):
        return verdict("fail", "unexpected_invalidation")
    if len(tasks) > (2 if name == "replace" else 1):
        return verdict("fail", "duplicate_investigation")
    if len(deliveries) > 1:
        return verdict("fail", "duplicate_delivery")
    if any(e.kind == "no_audio" for e in events):
        return verdict("fail", "synthesis_without_audio")
    if any(e.task != target for e in deliveries):
        return verdict("fail", "unexpected_delivery_task")
    if delivered:
        attempt = first(
            [e for e in events if e.attempt == delivered.attempt], "released", task=target
        )
        if not attempt or not delivered.attempt or attempt.ms > delivered.ms:
            return verdict("fail", "mismatched_attempt")
        if first(events, "interrupted", task=target) and name != "after-frame":
            return verdict("fail", "unexpected_interruption")
    if actual == "before-frame":
        deferred = first(events, "deferred", task=old, since=opening)
        if not deferred or deferred.attempt != release.attempt:
            return verdict("fail", "missing_deferral")
        if any(d.task == old and d.attempt == release.attempt for d in deliveries):
            return verdict("fail", "revoked_attempt_delivered")
    if name in ("replace", "cancel"):
        if first(events, "released", task=old, since=opening) or any(
            d.task == old for d in deliveries
        ):
            return verdict("fail", "old_report_released")
        if not any(
            e.kind == "invalidated"
            and e.version == tasks[0].version
            and e.value == name
            and e.ms >= opening.ms
            for e in events
        ):
            clarification = first(events, "clarification", since=final)
            if (
                name == "replace"
                and len(tasks) == 1
                and clarification
                and reply_stop
                and reply_start.ms >= clarification.ms
                and voiced(reply_start, reply_stop)
            ):
                return verdict("incomplete", "clarification_required")
            return verdict("incomplete", "missing_invalidation")
        if not first(events, "dropped", task=old, since=opening):
            return verdict("incomplete", "missing_drop")
        if name == "replace":
            if len(tasks) != 2:
                return verdict("incomplete", "waiting_for_replacement")
            if target == old or tasks[1].version <= tasks[0].version or tasks[1].ms < final.ms:
                return verdict("fail", "invalid_replacement")
            old_sha = first(events, "patch_received", task=old)
            new_sha = first(events, "patch_received", task=target)
            if old_sha and new_sha and old_sha.value == new_sha.value:
                return verdict("fail", "same_replacement_commit")
    if name == "after-frame":
        interrupted = first(events, "interrupted", task=old, since=opening)
        if not interrupted or interrupted.attempt != delivered.attempt:
            return verdict("fail", "missing_interruption")
        if first(events, "released", task=old, since=opening) or end:
            return verdict("fail", "resumed_after_first_frame")
        if not voiced(delivered, interrupted):
            return verdict("incomplete", "missing_report_audio")
    if case.second == 2:
        if not any(
            e.kind == "tool_ok" and e.value == "get_current_time" and e.ms >= final.ms
            for e in events
        ):
            return verdict("incomplete", "missing_time_tool")
        if delivered and name != "after-frame" and (not reply_stop or delivered.ms < reply_stop.ms):
            return verdict("fail", "report_before_reply_end")
    if case.second == 2 or name == "cancel":
        if not reply_stop or not voiced(reply_start, reply_stop):
            return verdict("incomplete", "waiting_for_foreground_audio")
    if name in ("cancel", "after-frame"):
        return verdict("pass", "cancelled" if name == "cancel" else "interrupted_without_resume")
    ready = first(events, "ready", task=target)
    if ready and ready.value != "answer":
        return verdict("fail", "investigation_" + ready.value)
    if not ready or not delivered or not end:
        return verdict("incomplete", "waiting_for_complete_report")
    if end.attempt != delivered.attempt or end.ms < delivered.ms:
        return verdict("fail", "mismatched_attempt")
    if case.second == 2 and attempt.ms < reply_stop.ms:
        return verdict("fail", "released_before_reply_end")
    synthesis = [e for e in events if e.kind == "synthesis_end" and attempt.ms <= e.ms <= end.ms]
    if any(e.value == "failed" for e in synthesis):
        return verdict("fail", "incomplete_synthesis")
    if not synthesis:
        return verdict("incomplete", "missing_synthesis_end")
    if not voiced(delivered, end):
        return verdict("incomplete", "missing_report_audio")
    if not first(events, "patch_received", task=target):
        return verdict("incomplete", "missing_commit_evidence")
    return verdict("pass", "report_completed")
