#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise investigation identity and retirement without initializing a voice pipeline."""

import asyncio
import gc
import weakref
from dataclasses import FrozenInstanceError, replace

import pytest

from examples.voice.volcengine_investigation_registry import (
    InvestigationRef,
    InvestigationRegistry,
)


def test_prepare_and_duplicate_registration_do_not_consume_versions():
    registry = InvestigationRegistry()
    first = registry.prepare("github", "one")
    stale = registry.prepare("github", "two")
    assert registry.version == 0 and registry.current is None
    assert first.version == stale.version == 1
    assert first.ref != stale.ref
    registry.register(first)
    for entry in (first, stale, replace(first, ref=InvestigationRef(first.task_id, 2))):
        with pytest.raises(ValueError):
            registry.register(entry, replacing=first.ref)
    assert registry.current is first and registry.version == 1
    assert not registry.history


@pytest.mark.parametrize("mismatch", ["task_id", "version"])
def test_both_identity_fields_must_match(mismatch):
    registry = InvestigationRegistry()
    entry = registry.prepare("github", "one")
    registry.register(entry)
    other = replace(entry.ref, **{mismatch: "another" if mismatch == "task_id" else 2})
    assert not registry.is_active(other)
    registry.mark_submitted(other, "wrong")
    assert not registry.mark_failed(other)
    assert registry.invalidate(other, "cancel") is None
    with pytest.raises(ValueError):
        registry.register(registry.prepare("web", "two"), replacing=other)
    assert registry.get(entry.ref) is entry
    assert entry.report_state == "pending" and entry.result is None
    assert not registry.history


def test_multiple_records_are_independent_even_for_the_same_type():
    registry = InvestigationRegistry()
    first = registry.prepare("github", "one")
    registry.register(first)
    second = registry.prepare("github", "two")
    registry.register(second)
    assert registry.active_tasks() == (first, second)
    assert first.delivery is not second.delivery
    with pytest.raises(RuntimeError):
        _ = registry.current
    registry.mark_submitted(first.ref, "final")
    assert registry.invalidate(first.ref, "cancel") is first
    assert registry.current is second and not registry.is_active(first.ref)
    assert registry.invalidate(first.ref, "cancel") is None
    assert not registry.mark_failed(first.ref)
    registry.mark_submitted(first.ref, "late")
    assert registry.current.result is None
    assert len(registry.history) == 1 and registry.history[0].result == "final"


def test_delivery_archive_keeps_values_without_retaining_frames():
    class Draft:
        pass

    registry = InvestigationRegistry()
    entry = registry.prepare("web", "report")
    registry.register(entry)
    state = entry.delivery
    state.awaiting_final = Draft()
    draft = weakref.ref(state.awaiting_final)
    state.no_audio_attempts = 1
    registry.invalidate(entry.ref, "cancel")
    state.awaiting_final = None
    state.no_audio_attempts = 2
    state.playback_state = "playing"
    state.delivered_attempt = 3
    gc.collect()
    assert draft() is None
    (snapshot,) = registry.history
    assert snapshot.no_audio_attempts == 1
    assert snapshot.playback_state == "pending" and snapshot.delivered_attempt is None
    assert not hasattr(snapshot, "delivery")


def test_history_is_a_snapshot_and_cannot_grant_delivery():
    registry = InvestigationRegistry()
    entry = registry.prepare("github", "original request", origin_turn=4, resumed_from=2)
    entry.targets = (("owner/repo", "123abc"),)
    registry.register(entry)
    registry.mark_submitted(entry.ref, "reviewed")
    assert not registry.mark_failed(entry.ref)
    new = registry.prepare("web", "second request")
    assert registry.register(new, replacing=entry.ref, reason="start") is entry
    entry.result = "changed"
    entry.targets = ()
    (snapshot,) = registry.history
    assert snapshot.ref == entry.ref and snapshot.reason == "start"
    assert snapshot.request == "original request" and snapshot.task_type == "github"
    assert snapshot.origin_turn == 4 and snapshot.resumed_from == 2
    assert snapshot.targets == (("owner/repo", "123abc"),)
    assert snapshot.report_state == "submitted" and snapshot.result == "reviewed"
    assert snapshot.created_at.tzinfo and snapshot.retired_at.tzinfo
    assert not hasattr(snapshot, "task") and not registry.is_active(snapshot.ref)
    assert "original request" not in repr(snapshot) and "reviewed" not in repr(snapshot)
    with pytest.raises(FrozenInstanceError):
        snapshot.result = "changed"


def test_only_the_ten_most_recent_retirements_survive():
    registry = InvestigationRegistry()
    for n in range(1, 13):
        entry = registry.prepare("web", str(n))
        previous = registry.current
        registry.register(entry, replacing=previous.ref if previous else None)
        assert registry.active_tasks() == (entry,)
    assert [item.ref.version for item in registry.history] == list(range(2, 12))
    assert registry.current.version == 12


def test_disconnect_clears_only_this_call_and_ignores_late_updates():
    registry = InvestigationRegistry()
    other = InvestigationRegistry()
    for session in (registry, other):
        session.register(session.prepare("web", "one"))
        session.invalidate(session.current.ref, "cancel")
        session.register(session.prepare("github", "two"))
    entry = registry.current
    assert not other.is_active(entry.ref)
    pending = registry.prepare("web", "three")
    assert registry.close() == (entry,)
    assert not registry.close()
    registry.mark_submitted(entry.ref, "late")
    assert not registry.active_tasks() and not registry.history
    with pytest.raises(ValueError):
        registry.register(pending)
    with pytest.raises(RuntimeError):
        registry.prepare("web", "after disconnect")
    assert other.current.version == 2 and len(other.history) == 1


@pytest.mark.asyncio
async def test_history_does_not_hold_completed_worker_or_its_result():
    class WorkerResult:
        pass

    registry = InvestigationRegistry()
    entry = registry.prepare("web", "test")
    registry.register(entry)
    entry.task = asyncio.create_task(asyncio.sleep(0, result=WorkerResult()))
    result = weakref.ref(await entry.task)
    registry.invalidate(entry.ref, "cancel")
    del entry
    await asyncio.sleep(0)
    gc.collect()
    assert registry.history[0].execution_done
    assert result() is None
