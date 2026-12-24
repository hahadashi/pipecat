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
    def __init__(self, **limits):
        self.registry = InvestigationRegistry()
        self.a = register(self.registry, "深圳")
        self.b = register(self.registry, "上海")
        self.clock = Clock()
        self.events = []
        self.manager = PendingActionManager(
            self.registry, loop=self.clock, on_end=self.events.append, **limits
        )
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
        opened = self.manager.begin_turn(action.question_turn + 1)
        assert opened.phase == "speaking" and opened.action_id == armed.action_id
        assert opened.response_deadline == armed.expires_at and opened is not armed
        return opened

    def interrupt(self, action):
        playing = self.manager.question_started(action)
        assert playing.question_playback == "playing"
        answer = self.manager.begin_turn(action.question_turn + 1)
        assert answer.question_playback == "interrupted" and not answer.question_played
        return answer

    def confirm(self):
        action = self.play(self.ask(self.a))
        return self.manager.respond(action, 4, "affirm", transcript="对")

    def at_stage(self, stage):
        """Stop one concrete cancellation at a boundary for timeout or retirement tests."""
        action = self.ask(self.a)
        if stage == "playing":
            action = self.manager.question_started(action)
        elif stage in ("interrupted", "early_confirmed"):
            action = self.interrupt(action)
        elif stage in ("waiting", "confirmed"):
            action = self.play(action)
        else:
            assert stage == "before_prompt"
        if stage in ("confirmed", "early_confirmed"):
            action = self.manager.respond(action, 4, "affirm", transcript="确认")
        assert action is not None and self.manager.pending is action
        return action


@pytest.fixture
def call():
    c = Call()
    yield c
    c.manager.close()


@pytest.fixture
def bounded():
    c = Call(bounded=True)
    yield c
    c.manager.close()


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize(
    "selected,reply,reason",
    [
        (False, "unclear", "unresolved_choice"),
        (False, "affirm", "unresolved_choice"),
        (True, "unclear", "unconfirmed"),
        (True, "reject", "reject"),
        (False, "unrelated", "unrelated"),
    ],
)
def test_bounded_exit_releases_every_hold_without_reasking(
    bounded, interrupt, selected, reply, reason
):
    c, m = bounded, bounded.manager
    entries = c.registry.active_tasks()
    question = c.ask(c.a if selected else None)
    assert m.holds(c.a) and m.holds(c.b) != selected
    opened = (c.interrupt if interrupt else c.play)(question)
    assert not m.respond(opened, 4, reply, transcript="答复")
    assert not m.pending and not m.holds(c.a) and not m.holds(c.b)
    assert m.last_end.reason == reason and not m.can_announce_timeout(m.last_end)
    assert not m.respond(opened, 4, "affirm", transcript="对")
    assert not m.consume(opened, 4)
    assert not m.prepare(4, "cancel", selected_ref=c.b)
    for handle in c.clock.handles:
        handle.fire()
    assert len(c.events) == 1 and c.registry.active_tasks() == entries and not c.registry.history


@pytest.mark.parametrize("initially_bound", [False, True])
@pytest.mark.parametrize("last", ["affirm", "correct", "unclear"])
def test_bounded_correction_always_needs_new_audio_and_cannot_loop(bounded, initially_bound, last):
    c, m = bounded, bounded.manager
    change = Replacement("web_research", "调查杭州")
    q = c.ask(c.a if initially_bound else None, change=change)
    if not initially_bound:
        q = m.respond(c.interrupt(q), 4, "select", transcript="深圳", ref=c.a)
    assert q.selected_ref == c.a and q.corrections == 0
    turn = q.question_turn + 1
    token = c.play(q)
    revised = m.respond(token, turn, "correct", transcript="上海", ref=c.b)
    assert revised.corrections == 1 and revised.revision == q.revision + 1
    assert revised.action_id == q.action_id and revised.replacement is change
    assert revised.question_playback == "pending" and not m.consume(revised, turn)
    assert not m.holds(c.a) and m.holds(c.b)
    assert not m.respond(token, turn, "affirm", transcript="对")
    assert not m.question_finished(q, played=True)
    assert not m.respond(revised, turn, "affirm", transcript="对")
    final = c.interrupt(revised)
    answer = m.respond(
        final, turn + 1, last, transcript="答复", ref=c.a if last == "correct" else None
    )
    if last == "affirm":
        assert answer.selected_ref == c.b and answer.replacement is change
        assert m.consume(answer, turn + 1) is answer and not m.consume(answer, turn + 1)
    else:
        assert answer is None
        assert m.last_end.reason == ("correction_limit" if last == "correct" else "unconfirmed")
    assert not m.pending and len(c.events) == 1 and not m.holds(c.b)
    m.begin_turn(turn + 2)
    fresh = m.prepare(turn + 2, "cancel")
    assert fresh.action_id != q.action_id and fresh.corrections == 0
    assert fresh.state == "selecting"


@pytest.mark.parametrize(
    "selected,reply", [(True, "select"), (False, "correct"), (True, "correct")]
)
def test_bounded_invalid_phase_or_repeated_target_ends_question(bounded, selected, reply):
    c, m = bounded, bounded.manager
    token = c.play(c.ask(c.a if selected else None))
    assert not m.respond(token, 4, reply, transcript="深圳", ref=c.a)
    assert m.pending is None and m.last_end.reason == "invalid_reply"


@pytest.mark.parametrize("event", ["expire", "delivered", "superseded", "disconnected"])
def test_bounded_answer_loses_to_terminal_events(bounded, event):
    c, m = bounded, bounded.manager
    q = m.respond(c.play(c.ask()), 4, "select", transcript="深圳", ref=c.a)
    token = c.interrupt(q)
    if event == "expire":
        c.clock.now = token.expires_at
    elif event == "delivered":
        c.registry.get(c.a).delivery.delivered_attempt = 1
    elif event == "superseded":
        register(c.registry, "深圳", replacing=c.a)
    else:
        m.close()
    assert not m.respond(token, 5, "affirm", transcript="是")
    assert m.pending is None and not m.holds(c.a) and not m.holds(c.b)
    assert len(c.events) == 1 and m.last_outcome in ("expired", "invalidated")


@pytest.fixture(params=["finished", "interrupted"])
def open_reply(request, call):
    """Run the same reply checks after normal playback and after an early interruption."""
    return call.play if request.param == "finished" else call.interrupt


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
def test_choice_preserves_the_change_but_requires_a_fresh_yes(call, preselected, open_reply):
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
    m = call.manager
    answer = open_reply(ask)
    bound = m.respond(answer, 4, "select", transcript="上海那个", ref=call.b)
    assert bound.state == "confirming" and bound.confirmation_turn is None
    assert bound.action_id == ask.action_id and bound.revision == ask.revision + 1
    assert bound.question_turn == 4 and bound.question_playback == "pending"
    assert bound.phase == "playback" and bound.response_deadline is None
    assert bound.selected_ref == call.b and bound.replacement is change
    assert m.holds(call.b) and not m.holds(call.a)
    assert not m.consume(bound, 4) and not m.respond(bound, 4, "affirm", transcript="对")
    current = open_reply(bound)
    assert not m.respond(answer, 5, "affirm", transcript="对")
    ready = m.respond(current, 5, "affirm", transcript="对")
    claim = m.consume(ready, 5)
    assert claim.confirmation_turn == 5 and not m.consume(ready, 5)
    assert claim.operation == "replace" and claim.selected_ref == call.b
    assert claim.replacement.target_ids == ("abc1234",)
    assert claim.replacement.selection_evidence == "看第一笔"
    assert call.registry.version == 2 and call.registry.is_active(call.b)


@pytest.mark.parametrize("reply", ["correct", "select"])
def test_changed_target_must_be_asked_again_and_old_callbacks_are_harmless(call, open_reply, reply):
    m = call.manager
    change = Replacement("web_research", "调查广州天气")
    old = open_reply(call.ask(call.b, change=change))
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
    call.clock.now = old.response_deadline
    stale_timer.fire()
    assert m.pending is revised
    current = open_reply(revised)
    assert not m.respond(old, 5, "affirm", transcript="对")
    confirmed = m.respond(current, 5, "affirm", transcript="对")
    assert m.consume(confirmed, 5).selected_ref == call.a


def test_repeated_corrections_and_ambiguous_yes_do_not_guess(call, open_reply):
    m = call.manager
    original = open_reply(call.ask())
    again = m.respond(original, 4, "affirm", transcript="对")
    assert again.state == "selecting" and not m.consume(again, 4)
    first = m.respond(open_reply(again), 5, "correct", transcript="不对，是上海", ref=call.b)
    second = m.respond(open_reply(first), 6, "correct", transcript="改成深圳", ref=call.a)
    third = m.respond(open_reply(second), 7, "unclear", transcript="啊？")
    assert third.revision == 5 and third.selected_ref == call.a
    assert not m.consume(third, 7)
    m.respond(open_reply(third), 8, "reject", transcript="不取消了")
    assert not m.pending and m.last_outcome == "rejected"


@pytest.mark.parametrize("reply", ["reject", "unrelated"])
def test_no_late_yes_after_rejection_or_aside(call, open_reply, reply):
    m = call.manager
    old = open_reply(call.ask(call.a))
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
def test_empty_turn_never_confirms_and_cannot_extend_deadline(call, open_reply, text):
    m = call.manager
    action = open_reply(call.ask(call.b))
    call.clock.now += 10
    assert not m.respond(action, 4, "affirm", transcript=text)
    assert m.pending.phase == "silent" and m.pending.expires_at == 112
    assert not m.respond(action, 4, "affirm", transcript="对")
    assert m.begin_turn(5) is None
    assert not m.respond(action, 5, "affirm", transcript="对")
    assert m.pending is None


@pytest.mark.parametrize(
    "failure", ["silent", "before_start", "unrelated_playback", "skipped_turn"]
)
def test_confirmation_requires_audio_and_adjacent_response(call, failure):
    m = call.manager
    action = call.ask(call.a)
    if failure == "silent":
        assert m.question_finished(action, played=False) is None
    elif failure == "before_start":
        m.begin_turn(4)
        assert not m.question_started(action)
        assert not m.question_finished(action, played=True)
    else:
        action = m.question_finished(action, played=True)
        if failure == "unrelated_playback":
            m.invalidate(action)
        else:
            m.begin_turn(5)
    assert m.last_outcome == "invalidated"
    assert not m.pending and not m.respond(action, 4, "affirm", transcript="对")


@pytest.mark.parametrize("change", [None, Replacement("web_research", "改查广州天气")])
def test_speech_after_first_frame_can_confirm_only_the_original_action_once(call, change):
    m = call.manager
    original = call.ask(call.a, change=change)
    playing = m.question_started(original)
    assert playing.question_playback == "playing" and not playing.question_played
    assert not m.respond(playing, 3, "affirm", transcript="对")
    assert not m.consume(playing, 3)
    interrupted = m.begin_turn(4)
    assert interrupted.question_playback == "interrupted"
    assert interrupted.action_id == original.action_id and interrupted.revision == 1
    assert interrupted.question_turn == 3 and interrupted.state == "confirming"
    assert m.holds(call.a) and not m.holds(call.b)
    assert not m.consume(interrupted, 4)
    assert not m.respond(playing, 4, "affirm", transcript="对")
    assert not m.prepare(4, "cancel", selected_ref=call.b)
    confirmed = m.respond(interrupted, 4, "affirm", transcript="对对对")
    assert confirmed.selected_ref == call.a and confirmed.replacement is change
    assert confirmed.operation == ("replace" if change else "cancel")
    assert not m.respond(interrupted, 4, "affirm", transcript="对")
    assert m.consume(confirmed, 4) is confirmed and not m.consume(confirmed, 4)
    assert call.registry.is_active(call.a) and call.registry.is_active(call.b)


def test_speech_before_first_frame_cannot_be_retroactively_authorized(call):
    m = call.manager
    old = call.ask(call.a)
    assert m.begin_turn(4) is None
    new = m.prepare(4, "cancel", selected_ref=call.b)
    assert not m.question_started(old)
    assert not m.question_finished(old, played=True)
    assert not m.respond(old, 4, "affirm", transcript="对")
    assert not m.consume(new, 4)
    assert m.pending is new and new.question_playback == "pending"


@pytest.mark.parametrize("event", ["failure", "skipped_turn", "expired", "unrelated_playback"])
def test_first_frame_alone_never_authorizes_an_action(call, event):
    m = call.manager
    playing = m.question_started(call.ask(call.a))
    if event == "failure":
        assert not m.question_finished(playing, played=False)
    elif event == "skipped_turn":
        assert not m.begin_turn(5)
    elif event == "expired":
        call.clock.now = playing.expires_at
    else:
        m.invalidate(playing)
    assert not m.begin_turn(4)
    assert not m.pending and not m.holds(call.a)
    assert not m.respond(playing, 4, "affirm", transcript="对")
    assert m.last_outcome == ("expired" if event == "expired" else "invalidated")


@pytest.mark.parametrize("interrupted", [True, False])
def test_only_first_valid_end_or_barge_in_opens_the_response_window(call, interrupted):
    m = call.manager
    original = call.ask(call.a)
    initial_timer = call.clock.handles[-1]
    call.clock.now += 7
    playing = m.question_started(original)
    playback_timer = call.clock.handles[-1]
    assert playing.expires_at == original.expires_at
    assert not m.question_started(original) and not m.question_started(playing)
    call.clock.now += 4
    if interrupted:
        answer = m.begin_turn(4)
        assert answer.question_playback == "interrupted"
    else:
        finished = m.question_finished(playing, played=True)
        assert finished.question_playback == "finished" and finished.question_played
        call.clock.now += 2
        answer = m.begin_turn(4)
        assert answer is not finished and answer.question_played
    assert answer.response_deadline == 123
    assert not m.begin_turn(4)
    assert m.pending is answer
    for stale in (original, playing, answer):
        assert not m.question_started(stale)
        assert not m.question_finished(stale, played=True)
        assert not m.question_finished(stale, played=False)
    call.clock.now = 122
    initial_timer.fire()
    playback_timer.fire()
    assert m.pending is answer
    call.clock.now = 123
    assert m.pending is answer and answer.phase == "speaking"
    call.clock.now = answer.expires_at
    assert not m.respond(answer, 4, "affirm", transcript="对")
    assert not m.pending and m.last_outcome == "expired"


@pytest.mark.parametrize("reply", ["select", "correct"])
def test_revised_target_requires_fresh_audio_even_after_an_interruption(call, reply):
    m = call.manager
    old = call.interrupt(call.ask(call.b if reply == "correct" else None))
    new = m.respond(old, 4, reply, transcript="不是，是深圳那个", ref=call.a)
    assert new.revision == 2 and new.selected_ref == call.a
    assert new.question_playback == "pending" and not m.consume(new, 4)
    assert not m.question_started(old)
    assert not m.question_finished(old, played=True)
    assert not m.begin_turn(5)
    assert not m.respond(new, 5, "affirm", transcript="对")
    assert m.last_outcome == "invalidated"


def test_interrupted_unresolved_choice_still_needs_an_explicit_selection(call):
    m = call.manager
    answer = call.interrupt(call.ask())
    assert m.holds(call.a) and m.holds(call.b)
    again = m.respond(answer, 4, "affirm", transcript="对")
    assert again.state == "selecting" and again.question_playback == "pending"
    assert not m.consume(again, 4)
    choice = call.interrupt(again)
    bound = m.respond(choice, 5, "select", transcript="深圳那个", ref=call.a)
    assert bound.state == "confirming" and not m.consume(bound, 5)
    confirmed = m.respond(call.interrupt(bound), 6, "affirm", transcript="对")
    assert m.consume(confirmed, 6).selected_ref == call.a


def test_selection_then_correction_only_authorizes_final_target(call, open_reply):
    m = call.manager
    first = m.respond(open_reply(call.ask()), 4, "select", transcript="深圳", ref=call.a)
    assert not m.consume(first, 4)
    second = m.respond(open_reply(first), 5, "correct", transcript="不，上海", ref=call.b)
    assert second.revision == 3 and second.confirmation_turn is None
    assert not m.holds(call.a) and m.holds(call.b) and not m.consume(second, 5)
    current = open_reply(second)
    assert not m.respond(first, 6, "affirm", transcript="是")
    confirmed = m.respond(current, 6, "affirm", transcript="是")
    assert m.consume(confirmed, 6).selected_ref == call.b


@pytest.mark.parametrize("reason", ["no_response", "target_retired", "target_delivered"])
def test_selected_task_cannot_be_authorized_after_expiry_or_retirement(call, reason):
    m = call.manager
    bound = m.respond(call.play(call.ask()), 4, "select", transcript="深圳", ref=call.a)
    waiting = m.question_finished(bound, played=True)
    if reason == "no_response":
        call.clock.now = waiting.expires_at
    elif reason == "target_retired":
        register(call.registry, "深圳", replacing=call.a)
    else:
        call.registry.get(call.a).delivery.delivered_attempt = 1
    assert not m.begin_turn(5)
    assert not m.respond(waiting, 5, "affirm", transcript="对")
    assert not m.consume(waiting, 5) and not m.pending
    assert m.last_end.reason == reason and m.last_end.revision == 2
    assert not m.holds(call.a) and call.registry.is_active(call.b)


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


QUESTION_STAGES = [
    "before_prompt",
    "playing",
    "waiting",
    "interrupted",
    "confirmed",
    "early_confirmed",
]


@pytest.mark.parametrize("stage", QUESTION_STAGES)
def test_delayed_timer_cannot_authorize_at_the_deadline(call, stage):
    m = call.manager
    action = call.at_stage(stage)
    call.clock.now = action.expires_at
    assert not m.question_finished(action, played=True)
    assert not m.respond(action, 4, "affirm", transcript="好")
    assert not m.consume(action, 4)
    assert not m.pending and m.last_outcome == "expired"


@pytest.mark.parametrize("when", ["preparation", *QUESTION_STAGES])
@pytest.mark.parametrize("change", ["cancel", "replace", "first_frame", "failure"])
def test_target_lifecycle_at_each_boundary(call, when, change):
    m = call.manager
    action = None if when == "preparation" else call.at_stage(when)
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
    elif when == "playing":
        assert not m.begin_turn(4)
    elif when in ("waiting", "interrupted"):
        assert not m.respond(action, 4, "affirm", transcript="确认")
    else:
        assert not m.consume(action, 4)
    assert not m.pending and not m.holds(call.b)
    assert call.registry.is_active(call.b)


def test_disappearing_choice_cannot_turn_an_ambiguous_reply_into_permission(call, open_reply):
    action = open_reply(call.ask())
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
    opened = manager.begin_turn(2)
    assert opened is not armed
    assert not manager.respond(opened, 2.0, "affirm", transcript="确认")
    confirmed = manager.respond(opened, 2, "affirm", transcript="确认")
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
    opened = manager.begin_turn(5)
    assert opened is not armed
    assert not manager.respond(opened, 5, "reject", transcript="别动，我没确认")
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
async def test_no_response_notifies_once_after_releasing_holds_without_reading_pending():
    registry = InvestigationRegistry()
    ref = register(registry, "上海")
    notices = asyncio.Queue()
    manager = PendingActionManager(registry, timeout=0.01, on_end=notices.put_nowait)
    try:
        manager.begin_turn(1)
        question = manager.prepare(1, "cancel", selected_ref=ref)
        manager.question_finished(question, played=True)
        event = await asyncio.wait_for(notices.get(), timeout=1)
        assert event.reason == "no_response" and manager.can_announce_timeout(event)
        assert not manager.holds(ref) and not manager.pending
        assert manager.begin_turn(2) is None and not manager.can_announce_timeout(event)
        assert not manager.respond(question, 2, "affirm", transcript="对")
        assert notices.empty()
    finally:
        manager.close()
        registry.close()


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
def test_disconnect_and_redial_never_share_pending_actions(call, open_reply, close_registry):
    old = call.manager.respond(open_reply(call.ask(call.a)), 4, "affirm", transcript="对")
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
@pytest.mark.parametrize("key", ["timeout", "asr_timeout", "speech_timeout", "inference_timeout"])
def test_invalid_deadlines(call, timeout, key):
    with pytest.raises(ValueError):
        PendingActionManager(call.registry, loop=call.clock, **{key: timeout})


@pytest.mark.parametrize("timer_first", [False, True])
@pytest.mark.parametrize("at", [112, 112.001])
def test_timeout_wins_at_deadline_and_late_callbacks_cannot_reopen(call, timer_first, at):
    m = call.manager
    question = m.question_finished(call.ask(call.a), played=True)
    timer = call.clock.handles[-1]
    call.clock.now = at
    if timer_first:
        timer.fire()
        assert m.can_announce_timeout(call.events[0])
    assert m.begin_turn(4) is None
    timer.fire()
    timer.fire()
    assert not m.respond(question, 4, "affirm", transcript="对")
    assert not m.consume(question, 4) and not m.holds(call.a)
    (event,) = call.events
    assert event is m.last_end and event.reason == "no_response"
    assert event.outcome == "expired" and event.turn == 3 and event.selected_ref == call.a
    assert not m.can_announce_timeout(event)
    assert m.proposal_refs == (call.a, call.b)
    assert call.registry.is_active(call.a)


@pytest.mark.parametrize("elapsed", [1, 11.8])
@pytest.mark.parametrize("final_first", [False, True])
def test_speech_before_deadline_protects_late_final_and_inference(call, elapsed, final_first):
    m = call.manager
    waiting = m.question_finished(call.ask(call.a), played=True)
    timer = call.clock.handles[-1]
    call.clock.now += elapsed
    opened = m.begin_turn(4)
    assert opened.response_deadline == waiting.expires_at
    assert not m.respond(waiting, 4, "affirm", transcript="对")
    call.clock.now = 111.95
    current = opened if final_first else m.speech_stopped(opened, 4)
    assert not m.speech_stopped(opened, 3)
    call.clock.now = 112
    timer.fire()
    assert m.pending is current and m.holds(call.a)
    call.clock.now = 112.6
    ready = m.transcript_ready(current, 4, transcript="对，取消吧")
    assert ready.phase == "deciding"
    assert not m.speech_stopped(opened, 4)
    assert not m.transcript_ready(current, 4, transcript="是")
    assert not m.transcript_ready(ready, 4, transcript="是")
    call.clock.now += 5
    for stale in tuple(call.clock.handles[:-1]):
        stale.fire()
    assert m.pending is ready and not call.events
    confirmed = m.respond(ready, 4, "affirm", transcript="对，取消吧")
    assert m.consume(confirmed, 4).selected_ref == call.a
    assert m.last_end.reason == "consumed" and not m.can_announce_timeout(m.last_end)
    assert len(call.events) == 1


@pytest.mark.parametrize("at", [102, 112, 112.5])
def test_definitive_empty_final_never_restarts_silence_timeout(call, at):
    m = call.manager
    waiting = m.question_finished(call.ask(call.a), played=True)
    call.clock.now = at - 1
    stopped = m.speech_stopped(m.begin_turn(4), 4)
    call.clock.now = at
    assert m.transcript_ready(stopped, 4, transcript="   ") is None
    assert not m.respond(stopped, 4, "affirm", transcript="对")
    if at < waiting.expires_at:
        assert m.pending.phase == "silent" and m.pending.expires_at == waiting.expires_at
        assert not m.respond(m.pending, 4, "affirm", transcript="对")
        call.clock.now = waiting.expires_at
        call.clock.handles[-1].fire()
    (event,) = call.events
    assert event.reason == "no_response" and m.can_announce_timeout(event)
    assert not m.pending and not m.holds(call.a)
    assert not m.can_announce_timeout(replace(event))
    m.close()
    assert not m.can_announce_timeout(event)


@pytest.mark.parametrize(
    "phase,reason,seconds",
    [
        ("playback", "playback_timeout", 12),
        ("speaking", "speech_timeout", 18),
        ("asr", "asr_timeout", 4),
        ("deciding", "inference_timeout", 6),
    ],
)
@pytest.mark.parametrize("late_timer", [False, True])
def test_each_watchdog_fails_closed_without_saying_no_response(phase, reason, seconds, late_timer):
    call = Call(speech_timeout=18, asr_timeout=4, inference_timeout=6)
    m = call.manager
    current = call.ask(call.b)
    if phase != "playback":
        current = call.interrupt(current)
    if phase in ("asr", "deciding"):
        current = m.speech_stopped(current, 4)
    if phase == "deciding":
        current = m.transcript_ready(current, 4, transcript="对")
    assert current.phase == phase and current.expires_at == 100 + seconds
    call.clock.now = current.expires_at
    timer = call.clock.handles[-1]
    if not late_timer:
        timer.fire()
    assert not m.transcript_ready(current, 4, transcript="是的")
    assert not m.respond(current, 4, "affirm", transcript="对")
    timer.fire()
    (event,) = call.events
    assert event.reason == reason and event.outcome == "expired"
    assert not m.can_announce_timeout(event)
    assert not m.pending and not m.holds(call.b)
    assert not m.prepare(4, "cancel", selected_ref=call.a)
    m.close()


@pytest.mark.parametrize("outcome", ["reject", "unrelated"])
def test_answer_retires_timeout_and_next_proposal_has_independent_timer(call, outcome):
    m = call.manager
    opened = call.play(call.ask(call.b))
    old_handles = tuple(call.clock.handles)
    assert not m.respond(opened, 4, outcome, transcript="不用了")
    assert m.last_end.reason == outcome
    m.begin_turn(5)
    fresh = m.prepare(5, "cancel", selected_ref=call.a)
    assert fresh.action_id != opened.action_id
    for timer in old_handles:
        timer.fire()
    assert len(call.events) == 1 and m.pending is fresh


@pytest.mark.parametrize("phase", ["speaking", "asr", "deciding"])
def test_new_turn_supersedes_old_asr_or_inference_result(call, phase):
    m = call.manager
    token = call.play(call.ask(call.a))
    if phase != "speaking":
        token = m.speech_stopped(token, 4)
    if phase == "deciding":
        token = m.transcript_ready(token, 4, transcript="对")
    old_timer = call.clock.handles[-1]
    assert m.begin_turn(5) is None
    assert m.last_end.reason == "turn_changed"
    fresh = m.prepare(5, "cancel", selected_ref=call.b)
    assert fresh.action_id != token.action_id
    old_timer.fire()
    assert not m.speech_stopped(token, 4)
    assert not m.transcript_ready(token, 4, transcript="好的")
    assert not m.respond(token, 4, "affirm", transcript="对")
    assert not m.consume(token, 4)
    assert m.pending is fresh and m.holds(call.b) and not m.holds(call.a)


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("cancel", "target_retired"),
        ("replace", "target_retired"),
        ("fail", "target_failed"),
        ("deliver", "target_delivered"),
        ("hangup", "disconnected"),
    ],
)
def test_expiry_rechecks_target_and_disconnect_before_notifying(call, mutation, reason):
    m = call.manager
    waiting = m.question_finished(call.ask(call.a), played=True)
    if mutation == "cancel":
        call.registry.invalidate(call.a, "cancel")
    elif mutation == "replace":
        register(call.registry, "杭州", replacing=call.a)
    elif mutation == "fail":
        call.registry.mark_failed(call.a)
    elif mutation == "deliver":
        call.registry.get(call.a).delivery.delivered_attempt = 1
    else:
        call.registry.close()
    call.clock.now = waiting.expires_at
    call.clock.handles[-1].fire()
    (event,) = call.events
    assert event.reason == reason and event.outcome == "invalidated"
    assert not m.can_announce_timeout(event)
    assert not m.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [True, False])
async def test_worker_can_finish_before_first_frame_and_overlapping_claims_only_win_once(
    interrupted,
):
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
        playing = manager.question_started(question)
        if not interrupted:
            manager.question_finished(playing, played=True)
        pending = manager.begin_turn(4)
        assert pending.question_playback == ("interrupted" if interrupted else "finished")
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
