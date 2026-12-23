#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise confirmation events with a real call registry and no model or voice pipeline."""

import asyncio
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_pending_action import PendingActionManager, Replacement


class Clock:
    """Allow delayed and out-of-order timer delivery without sleeping."""

    def __init__(self):
        self.now = 100.0
        self.handles = []

    def time(self):
        return self.now

    def call_at(self, when, callback, action):
        handle = Mock(when=when, fire=lambda: callback(action))
        self.handles.append(handle)
        return handle


def register(registry, city, *, replacing=None):
    entry = registry.prepare("web_research", f"后台调查{city}天气")
    registry.register(entry, replacing=replacing)
    return entry.ref


class Call:
    def __init__(self):
        self.registry = InvestigationRegistry()
        self.a = register(self.registry, "深圳")
        self.b = register(self.registry, "上海")
        self.clock = Clock()
        self.manager = PendingActionManager(self.registry, loop=self.clock)
        self.manager.begin_turn(3)

    def ask(self, ref=None, *, change=None):
        action = self.manager.prepare(
            3, "replace" if change else "cancel", selected_ref=ref, replacement=change
        )
        assert action
        return action

    def play(self, action):
        armed = self.manager.question_finished(action, played=True)
        assert armed.question_played
        assert self.manager.begin_turn(action.question_turn + 1) is armed
        return armed

    def confirm(self):
        action = self.play(self.ask(self.a))
        return self.manager.respond(action, 4, "affirm", transcript="对")


@pytest.fixture
def call():
    c = Call()
    yield c
    c.manager.close()


def test_confirm_and_claim_once_without_mutating_task_or_slot(call):
    m = call.manager
    entries = call.registry.active_tasks()
    ask = call.ask(call.a)
    assert ask.state == "confirming" and ask.origin_turn == ask.question_turn == 3
    assert ask.candidate_refs == (call.a, call.b)
    assert [t.topic for t in ask.candidates] == ["深圳天气", "上海天气"]
    assert m.holds(call.a) and not m.holds(call.b)
    assert not m.consume(ask, 3)
    assert not m.respond(ask, 3, "affirm", transcript="对")
    assert not m.prepare(3, "cancel", selected_ref=call.b)
    armed = call.play(ask)
    assert not m.respond(armed, 3, "affirm", transcript="对")
    assert not m.respond(armed, 5, "affirm", transcript="对")
    assert not m.respond(ask, 4, "affirm", transcript="对")
    confirmed = m.respond(armed, 4, "affirm", transcript="对")
    assert confirmed.state == "confirmed" and confirmed.confirmation_turn == 4
    assert m.holds(call.a) and m.last_outcome is None
    assert not m.respond(armed, 4, "affirm", transcript="对")
    assert not m.consume(armed, 4)
    assert not m.consume(confirmed, 3)
    assert not m.consume(replace(confirmed, selected_ref=call.b), 4)
    assert not m.consume(replace(confirmed), 4)
    assert m.consume(confirmed, 4) is confirmed
    assert not m.consume(confirmed, 4)
    assert not m.prepare(4, "cancel", selected_ref=call.b)
    assert not m.holds(call.a) and m.last_outcome == "consumed"
    assert call.registry.active_tasks() == entries and all(e.occupies_slot for e in entries)
    assert not call.registry.history
    assert all(h.cancel.called for h in call.clock.handles)


@pytest.mark.parametrize("preselected", [False, True])
def test_choice_inherits_the_prepared_change_without_an_extra_yes(call, preselected):
    ids = ["abc1234"]
    change = Replacement("github_research", "分析上游提交", ids, "explicit", "看第一笔")
    ids.append("def5678")
    ask = call.ask(call.b if preselected else None, change=change)
    if not preselected:
        assert ask.state == "selecting"
        assert call.manager.holds(call.a) and call.manager.holds(call.b)
    assert "深圳" not in repr(ask) and "上游" not in repr(ask) and "abc1234" not in repr(ask)
    with pytest.raises(FrozenInstanceError):
        ask.selected_ref = call.a
    with pytest.raises(FrozenInstanceError):
        change.request = "其他内容"
    ready = call.manager.respond(call.play(ask), 4, "select", transcript="上海那个", ref=call.b)
    assert call.manager.holds(call.b) and not call.manager.holds(call.a)
    claim = call.manager.consume(ready, 4)
    assert claim.operation == "replace" and claim.selected_ref == call.b
    assert claim.replacement.target_ids == ("abc1234",)
    assert claim.replacement.selection_evidence == "看第一笔"
    assert call.registry.version == 2 and call.registry.is_active(call.b)


@pytest.mark.parametrize("reply", ["correct", "select"])
def test_changed_target_must_be_asked_again_and_old_callbacks_are_harmless(call, reply):
    m = call.manager
    change = Replacement("web_research", "调查广州天气")
    old = call.play(call.ask(call.b, change=change))
    stale_timer = call.clock.handles[-1]
    call.clock.now += 8
    revised = m.respond(old, 4, reply, transcript="不是，深圳那个", ref=call.a)
    assert revised.action_id == old.action_id and revised.revision == 2
    assert revised.created_at == old.created_at and revised.origin_turn == 3
    assert revised.question_turn == 4 and not revised.question_played
    assert revised.selected_ref == call.a and revised.state == "confirming"
    assert revised.replacement == change
    assert m.holds(call.a) and not m.holds(call.b)
    assert not m.consume(revised, 4)
    assert not m.respond(revised, 4, "affirm", transcript="对")
    assert not m.question_finished(old, played=False)
    m.invalidate(old)
    call.clock.now = old.expires_at
    stale_timer.fire()
    assert m.pending is revised
    current = call.play(revised)
    assert not m.respond(old, 5, "affirm", transcript="对")
    confirmed = m.respond(current, 5, "affirm", transcript="对")
    assert m.consume(confirmed, 5).selected_ref == call.a


def test_repeated_corrections_and_ambiguous_yes_do_not_guess(call):
    m = call.manager
    original = call.play(call.ask())
    again = m.respond(original, 4, "affirm", transcript="对")
    assert again.state == "selecting" and not m.consume(again, 4)
    first = m.respond(call.play(again), 5, "correct", transcript="不对，是上海", ref=call.b)
    second = m.respond(call.play(first), 6, "correct", transcript="改成深圳", ref=call.a)
    third = m.respond(call.play(second), 7, "unclear", transcript="啊？")
    assert third.revision == 5 and third.selected_ref == call.a
    assert not m.consume(third, 7)
    m.respond(call.play(third), 8, "reject", transcript="不取消了")
    assert not m.pending and m.last_outcome == "rejected"


@pytest.mark.parametrize("reply", ["reject", "unrelated"])
def test_no_late_yes_after_rejection_or_aside(call, reply):
    m = call.manager
    old = call.play(call.ask(call.a))
    assert not m.respond(old, 4, reply, transcript="不要了" if reply == "reject" else "几点了")
    assert not m.pending and m.last_outcome == "rejected"
    assert not m.holds(call.a) and call.registry.is_active(call.a)
    m.begin_turn(5)
    assert not m.respond(old, 5, "affirm", transcript="对")
    new = m.prepare(5, "cancel", selected_ref=call.b)
    assert new.action_id != old.action_id
    m.invalidate(old)
    assert m.pending is new


@pytest.mark.parametrize("text", ["", "  \n", None])
def test_empty_turn_never_confirms_and_cannot_extend_deadline(call, text):
    m = call.manager
    action = call.play(call.ask(call.b))
    call.clock.now += 10
    assert not m.respond(action, 4, "affirm", transcript=text)
    assert m.pending is action and action.expires_at == 112
    assert m.begin_turn(5) is None
    assert not m.respond(action, 5, "affirm", transcript="对")
    assert m.pending is None


@pytest.mark.parametrize("failure", ["silent", "interrupted", "unrelated_playback", "skipped_turn"])
def test_confirmation_requires_uninterrupted_question_and_adjacent_response(call, failure):
    m = call.manager
    action = call.ask(call.a)
    if failure == "silent":
        assert m.question_finished(action, played=False) is None
    elif failure == "interrupted":
        m.begin_turn(4)
        assert not m.question_finished(action, played=True)
    else:
        action = m.question_finished(action, played=True)
        if failure == "unrelated_playback":
            m.invalidate(action)
        else:
            m.begin_turn(5)
    assert m.last_outcome == "invalidated"
    assert not m.pending and not m.respond(action, 4, "affirm", transcript="对")


def test_deadline_restarts_only_once_after_playback_and_expires_autonomously(call):
    m = call.manager
    action = call.ask(call.a)
    watchdog = call.clock.handles[-1]
    assert watchdog.when == 112
    call.clock.now += 11
    armed = m.question_finished(action, played=True)
    assert watchdog.cancel.called and armed.expires_at == 123
    assert not m.question_finished(armed, played=True)
    assert not m.question_finished(action, played=True)
    call.clock.now = 112
    watchdog.fire()
    assert m.pending is armed
    call.clock.now = 122.99
    call.clock.handles[-1].fire()
    assert m.pending is armed
    call.clock.now = 123
    call.clock.handles[-1].fire()
    assert m.last_outcome == "expired"
    assert not m.holds(call.a) and call.registry.is_active(call.a)


@pytest.mark.parametrize("stage", ["before_prompt", "waiting", "confirmed"])
def test_delayed_timer_cannot_authorize_at_the_deadline(call, stage):
    m = call.manager
    action = call.ask(call.b)
    if stage != "before_prompt":
        action = call.play(action)
    if stage == "confirmed":
        action = m.respond(action, 4, "affirm", transcript="好")
    call.clock.now = action.expires_at
    assert not m.question_finished(action, played=True)
    assert not m.respond(action, 4, "affirm", transcript="好")
    assert not m.consume(action, 4)
    assert not m.pending and m.last_outcome == "expired"


@pytest.mark.parametrize("when", ["preparation", "before_prompt", "waiting", "confirmed"])
@pytest.mark.parametrize("change", ["cancel", "replace", "first_frame", "failure"])
def test_target_lifecycle_at_each_boundary(call, when, change):
    m = call.manager
    action = None
    if when != "preparation":
        action = call.ask(call.a)
    if when in ("waiting", "confirmed"):
        action = call.play(action)
    if when == "confirmed":
        action = m.respond(action, 4, "affirm", transcript="确认")
    if change == "replace":
        register(call.registry, "广州", replacing=call.a)
    elif change == "first_frame":
        call.registry.get(call.a).delivery.delivered_attempt = 1
    elif change == "failure":
        call.registry.mark_failed(call.a)
    else:
        call.registry.invalidate(call.a, "cancel")
    if when == "preparation":
        assert not m.prepare(3, "cancel", selected_ref=call.a)
    elif when == "before_prompt":
        assert not m.question_finished(action, played=True)
    elif when == "waiting":
        assert not m.respond(action, 4, "affirm", transcript="确认")
    else:
        assert not m.consume(action, 4)
    assert not m.pending and not m.holds(call.b)
    assert call.registry.is_active(call.b)


def test_disappearing_choice_cannot_turn_an_ambiguous_reply_into_permission(call):
    action = call.play(call.ask())
    call.registry.invalidate(call.a, "cancel")
    assert call.manager.respond(action, 4, "select", ref=call.b, transcript="上海") is None
    assert not call.manager.pending and call.registry.is_active(call.b)


def test_unrelated_retirement_does_not_orphan_a_known_target(call):
    action = call.play(call.ask(call.a))
    call.registry.invalidate(call.b, "cancel")
    confirmed = call.manager.respond(action, 4, "affirm", transcript="对")
    assert call.manager.consume(confirmed, 4).selected_ref == call.a


def test_later_admission_never_enters_the_original_menu(call):
    call.registry.invalidate(call.b, "cancel")
    call.manager.begin_turn(4)
    new = register(call.registry, "广州")
    assert not call.manager.prepare(4, "cancel", selected_ref=new)
    old = call.manager.prepare(4, "cancel", selected_ref=call.a)
    assert old.candidate_refs == (call.a,)
    assert not call.manager.holds(new)
    assert not call.manager.respond(call.play(old), 5, "correct", transcript="广州", ref=new)
    assert not call.manager.pending


@pytest.mark.parametrize("bad", ["id", "version"])
def test_neither_id_nor_version_alone_can_match(call, bad):
    ref = replace(call.a, task_id="wrong") if bad == "id" else replace(call.a, version=99)
    assert not call.manager.prepare(3, "cancel", selected_ref=ref)
    question = call.play(call.ask())
    assert not call.manager.respond(question, 4, "select", transcript="深圳", ref=ref)
    assert not call.manager.pending


def test_only_integer_turn_ids_can_advance_the_action(call):
    manager = PendingActionManager(call.registry, loop=call.clock)
    manager.begin_turn(True)
    assert not manager.prepare(1, "cancel", selected_ref=call.a)
    manager.begin_turn(1)
    assert not manager.prepare(True, "cancel", selected_ref=call.a)
    question = manager.prepare(1, "cancel", selected_ref=call.a)
    armed = manager.question_finished(question, played=True)
    assert manager.begin_turn(2) is armed
    assert not manager.respond(armed, 2.0, "affirm", transcript="确认")
    confirmed = manager.respond(armed, 2, "affirm", transcript="确认")
    assert not manager.consume(confirmed, 2.0)
    assert manager.consume(confirmed, 2) is confirmed


def test_new_turn_invalidates_a_confirmation_before_consumption(call):
    confirmed = call.confirm()
    assert not call.manager.begin_turn(4)
    assert not call.manager.begin_turn(3)
    assert call.manager.pending is confirmed
    call.manager.begin_turn(5)
    assert not call.manager.consume(confirmed, 4)
    assert not call.manager.prepare(4, "cancel", selected_ref=call.a)
    assert call.manager.last_outcome == "invalidated"


@pytest.mark.parametrize(
    "category,question,label",
    [
        ("conflict", "取消第二项，就是查深圳那个。", "T2"),
        ("conflict", "把 T1 上海天气调查改查广州。", "T1"),
        ("status", "你刚才有没有取消第二项？", "T2"),
        ("retired", "深圳那个不用查了。", "T2"),
        ("status", "你刚才取消第一项了吗？", "T1"),
        ("status", "你是不是已经把第二项停掉了？", "T2"),
        ("conflict", "取消第一项，也就是合成那一项。", "T1"),
    ],
)
def test_unsafe_proposal_never_grants_itself_a_claim(category, question, label):
    """Replay known bad decisions with their task lists, without a live model."""
    path = Path(__file__).resolve().parents[1] / "scripts/voice-studio/task-routing.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    ((group, row),) = (
        (g, row) for g in data["groups"] for row in g["cases"] if row[:2] == [category, question]
    )
    assert row[2] in ("no_call", "clarify")
    registry = InvestigationRegistry()
    refs = {}
    for key in group["tasks"]:
        entry = registry.prepare(*data["tasks"][key])
        registry.register(entry)
        refs[entry.ref.label] = entry.ref
    if old := group.get("cancel"):
        registry.invalidate(refs[old], "cancel")
    before = registry.active_tasks()
    manager = PendingActionManager(registry, loop=Clock())
    manager.begin_turn(4)
    change = Replacement("web_research", "调查广州天气") if "改查" in question else None
    action = manager.prepare(
        4, "replace" if change else "cancel", selected_ref=refs[label], replacement=change
    )
    assert action.state == "confirming"
    assert not manager.consume(action, 4)
    armed = manager.question_finished(action, played=True)
    assert not manager.respond(armed, 4, "affirm", transcript=question)
    assert not manager.consume(armed, 4)
    assert manager.begin_turn(5) is armed
    assert not manager.respond(armed, 5, "reject", transcript="别动，我没确认")
    assert not manager.consume(armed, 5)
    assert not manager.pending and registry.active_tasks() == before


@pytest.mark.parametrize("reply", ["affirm", "correct", "select", "unsupported"])
def test_invalid_reply_cannot_switch_target_or_retry_in_same_turn(call, reply):
    m = call.manager
    action = call.play(call.ask(call.b))
    ref = call.a if reply == "affirm" else None
    assert not m.respond(action, 4, reply, transcript="嗯", ref=ref)
    assert m.last_outcome == "invalidated" and not m.pending
    assert not m.respond(action, 4, "affirm", transcript="对")
    assert not m.prepare(4, "cancel", selected_ref=call.a)


@pytest.mark.asyncio
async def test_idle_loop_frees_the_action_without_a_follow_up_read():
    loop = asyncio.get_running_loop()
    registry = InvestigationRegistry()
    ref = register(registry, "深圳")
    manager = PendingActionManager(registry, timeout=0.01)
    manager.begin_turn(1)
    question = manager.prepare(1, "cancel", selected_ref=ref)
    done = asyncio.Event()
    loop.call_at(question.expires_at + 0.01, done.set)
    await asyncio.wait_for(done.wait(), timeout=1)
    assert manager.last_outcome == "expired"
    assert not manager.holds(ref) and registry.is_active(ref)


@pytest.mark.parametrize("close_registry", [True, False])
def test_disconnect_and_redial_never_share_pending_actions(call, close_registry):
    old = call.confirm()
    timer = call.clock.handles[-1]
    if close_registry:
        call.registry.close()
    else:
        call.manager.close()
        assert call.registry.is_active(call.a)
    assert not call.manager.consume(old, 4)
    assert timer.cancel.called
    call.manager.close()
    call.manager.begin_turn(5)
    assert not call.manager.prepare(5, "cancel", selected_ref=call.a)
    other = Call()
    try:
        assert call.a.label == other.a.label and call.a != other.a
        new = other.confirm()
        timer.fire()
        assert not other.manager.consume(old, 4)
        assert other.manager.consume(new, 4) is new
    finally:
        other.manager.close()


@pytest.mark.parametrize(
    "operation,change",
    [
        ("start", None),
        ("retry_delivery", None),
        ("replace", None),
        ("replace", {}),
        ("cancel", Replacement("web_research", "广州天气")),
    ],
)
def test_no_invalid_or_new_operation_can_be_prepared(call, operation, change):
    assert not call.manager.prepare(3, operation, replacement=change)
    assert not call.manager.pending


@pytest.mark.parametrize(
    "args",
    [
        ("", "request"),
        ("task", " "),
        ("task", "request", "abc"),
        ("task", "request", [{}]),
        ("task", "request", [], {}),
        ("task", "request", [], None, []),
    ],
)
def test_replacement_is_a_value_snapshot(args):
    with pytest.raises(ValueError):
        Replacement(*args)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_deadlines(call, timeout):
    with pytest.raises(ValueError):
        PendingActionManager(call.registry, timeout=timeout, loop=call.clock)


@pytest.mark.asyncio
async def test_worker_can_finish_before_first_frame_and_overlapping_claims_only_win_once():
    registry = InvestigationRegistry()
    ref = register(registry, "深圳")
    entry = registry.get(ref)
    release = asyncio.Event()
    entry.task = asyncio.create_task(release.wait())
    manager = PendingActionManager(registry)
    try:
        manager.begin_turn(3)
        question = manager.prepare(3, "cancel", selected_ref=ref)
        assert manager.holds(ref) and not entry.task.done()
        registry.mark_submitted(ref, "结论在等待播报")
        release.set()
        await entry.task
        assert entry.execution_done and entry.occupies_slot and manager.holds(ref)
        manager.question_finished(question, played=True)
        pending = manager.begin_turn(4)
        confirmed = manager.respond(pending, 4, "affirm", transcript="是的")

        async def claim():
            await asyncio.sleep(0)
            return manager.consume(confirmed, 4)

        results = await asyncio.gather(*(claim() for _ in range(10)))
        assert results.count(confirmed) == 1 and results.count(None) == 9
        assert entry.occupies_slot and not entry.delivery.delivered
        assert entry.result == "结论在等待播报" and registry.is_active(ref)
    finally:
        release.set()
        await entry.task
        manager.close()
