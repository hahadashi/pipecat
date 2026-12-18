#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deterministic replay of foreground, lookup and arbitration races."""

import asyncio
import json
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from loguru import logger

from examples.voice.volcengine_delegation_coordinator import DelegationCoordinator
from examples.voice.volcengine_github_research import coordination_choices, coordination_target
from examples.voice.volcengine_request_tracker import RequestTracker

pytestmark = pytest.mark.asyncio
A, B = "a" * 40, "b" * 40
REPO = {"owner": "org", "repo": "project"}
ROWS = [{"sha": A}, {"sha": B}]
ARGS = ("session", "github_research", "list_commits", coordination_choices, coordination_target)


def tool(key, name="list_commits"):
    return SimpleNamespace(function_name=name, tool_call_id=key, arguments={})


def setup(old="分析最近第二笔提交", *, ready=True, timeout=10):
    t = RequestTracker(["list_commits"])
    t.coordinator = DelegationCoordinator(*ARGS, timeout=timeout)
    t.observer = Mock()
    t.open_turn(1)
    t.submit(1, old)
    t.tools_started(1, [tool("list")])
    if ready:
        result(t)
    return t


def result(t, *, followup=True, rows=ROWS):
    t.result("list", "tool_returned", receipt=json.dumps(rows), arguments=REPO, followup=followup)


def submit(t, text="上海几点", turn=2):
    t.open_turn(turn)
    t.submit(turn, text)
    t.inference(turn)


def answer(c, turn=2):
    c.reply(turn, spoken=True, has_tools=False)


@pytest.mark.parametrize("order", list(permutations(("reply", "lookup", "decision"))))
async def test_join_once_in_any_order(order):
    t = setup(ready=False)
    submit(t)
    c = t.coordinator
    assert c.window.wait_reason == "arbitration"
    for step in order:
        if step == "reply":
            answer(c)
        elif step == "lookup":
            result(t, followup=False)
        else:
            c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.last_plan.action == "RESUME"
    assert c.last_plan.target.key == B
    assert c.last_plan.target.source == "org/project"
    assert c.window is None
    c.arbitration(1, 2, "decision", "REPLACE")
    answer(c)
    assert c.counts["RESUME"] == 1


@pytest.mark.parametrize(
    "decision,text,action",
    [
        ("CONTINUE", "几点", "RESUME"),
        ("REPLACE", "还是分析第一笔", "REPLACE"),
        ("AUGMENT", "着重性能风险", "UPDATE"),
        ("CANCEL", "不用查了", "CANCEL"),
        ("CLARIFY", "那一笔", "CLARIFY"),
        ("NO_ACTION", "几点", "NO_ACTION"),
        ("UNKNOWN", "几点", "NO_ACTION"),
        ("REPLACE", "换第五笔", "CLARIFY"),
        ("REPLACE", "换成 other/project 第一笔", "CLARIFY"),
        ("REPLACE", "换成第一笔 " + B, "CLARIFY"),
    ],
)
async def test_matrix(decision, text, action):
    t = setup()
    submit(t, text)
    c = t.coordinator
    c.arbitration(1, 2, "decision", decision)
    answer(c)
    assert c.last_plan.action == action
    assert c.last_plan.suppress_delivery == (decision == "CANCEL")
    assert t.pending.intent.revision == (2 if action in ("UPDATE", "REPLACE") else 1)
    assert t.pending.turn == 1


@pytest.mark.parametrize(
    "decision,sha,expected,conflict",
    [
        ("CONTINUE", B, "KEEP", False),
        ("CONTINUE", A, "CLARIFY", True),
        ("REPLACE", A, "KEEP", False),
        ("REPLACE", B, "REPLACE", True),
        ("CANCEL", B, "CANCEL", True),
        ("CLARIFY", A, "CLARIFY", True),
        ("AUGMENT", B, "UPDATE", False),
    ],
)
@pytest.mark.parametrize("accepted_first", [True, False])
async def test_acceptance_and_arbitration(decision, sha, expected, conflict, accepted_first):
    t = setup()
    submit(t, "改查第一笔" if decision == "REPLACE" else "用户输入")
    c = t.coordinator

    def accept():
        c.accepted(2, "github_research", "org/project " + sha, [sha], 1)
        t.reset("accepted")

    if accepted_first:
        accept()
        assert c.window and not t.pending
    c.arbitration(1, 2, "decision", decision)
    if not accepted_first:
        accept()
    assert c.last_plan.action == expected
    assert c.last_plan.conflict == conflict
    assert t.current is t.pending is None


async def test_followup_and_parallel_sync_tools_require_a_fresh_reply():
    t = setup(ready=False)
    submit(t)
    c = t.coordinator
    t.tools_started(2, [tool("time", "time"), tool("weather", "weather")])
    c.arbitration(1, 2, "decision", "CONTINUE")
    c.reply(2, spoken=True, has_tools=True)
    t.result("time", "tool_returned")
    t.inference(2)
    answer(c)
    assert c.window
    t.result("weather", "tool_returned")
    t.inference(2)
    answer(c)
    assert c.window.wait_reason == "lookup"
    result(t)
    answer(c)
    assert c.window.wait_reason == "frontend"
    t.inference(2)
    answer(c)
    assert c.last_plan.action == "RESUME"


async def test_unrelated_async_job_does_not_block_followup():
    t = setup()
    submit(t)
    c = t.coordinator
    t.tools_started(2, [tool("job", "background")])
    c.asynchronous("job")
    c.arbitration(1, 2, "decision", "CONTINUE")
    t.inference(2)
    answer(c)
    assert c.last_plan.action == "RESUME"


async def test_same_intent_across_turns_is_not_resumed_twice():
    t = setup()
    c = t.coordinator
    intent = t.pending.intent
    for turn, decision, text, action, revision in [
        (2, "CONTINUE", "时间", "RESUME", 1),
        (3, "CONTINUE", "天气", "KEEP", 1),
        (4, "AUGMENT", "重点看性能", "UPDATE", 2),
        (5, "REPLACE", "改查第一笔", "REPLACE", 3),
        (6, "CANCEL", "算了", "CANCEL", 3),
        (7, "CONTINUE", "时间", "NO_ACTION", 3),
    ]:
        submit(t, text, turn)
        c.arbitration(1, turn, "decision", decision)
        answer(c, turn)
        assert c.last_plan.action == action
        assert t.pending.intent is intent and intent.revision == revision
    assert c.counts["RESUME"] == 1


async def test_new_speech_without_transcript_discards_window_only():
    t = setup()
    submit(t)
    c = t.coordinator
    previous = c.window
    t.open_turn(3)
    t.submit(3, " ")
    assert c.window is None and t.pending.turn == 1
    submit(t, turn=4)
    c._expire(previous)
    c.arbitration(1, 2, "decision", "CANCEL")
    c.arbitration(3, 4, "decision", "CANCEL")
    answer(c, 2)
    assert c.window.decision is None
    c.arbitration(1, 4, "decision", "CONTINUE")
    answer(c, 4)
    assert c.last_plan.action == "RESUME"


@pytest.mark.parametrize("status", ["invalid", "timeout", "cancelled", "error", "stale"])
async def test_arbitration_failure_cannot_resume(status):
    t = setup()
    submit(t)
    c = t.coordinator
    c.arbitration(1, 2, status, "CONTINUE")
    answer(c)
    assert c.last_plan.action == "NO_ACTION"
    assert c.last_plan.reason == "arbitration_" + status


async def test_deadline_without_more_frames():
    t = setup(timeout=0.005)
    submit(t)
    c = t.coordinator
    await asyncio.sleep(0.03)
    assert c.last_plan.reason == "timeout"
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.window is None and not c.counts["RESUME"]


async def test_disconnect_disposes_timer_and_private_data():
    t = setup()
    submit(t)
    c = t.coordinator
    timer = c.window.timer
    t.reset("disconnected")
    assert timer.cancelled()
    assert c.window is c.last_plan is None
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.counts["NO_ACTION"] == 1


async def test_declared_clarification_and_unknown_selection():
    t = setup("分析那一笔")
    submit(t)
    c = t.coordinator
    c.arbitration(1, 2, "decision", "CONTINUE")
    answer(c)
    assert c.last_plan.action == "CLARIFY"
    submit(t, turn=3)
    c.reply(3, spoken=True, has_tools=False, clarified=True)
    c.arbitration(1, 3, "decision", "CLARIFY")
    assert c.last_plan.action == "KEEP"


@pytest.mark.parametrize(
    "rows", [[], [{}, {"sha": A}, {"sha": B}], [{"sha": A}, {"sha": A}], {"error": True}, "broken"]
)
async def test_incomplete_lookup_does_not_shift_positions(rows):
    t = setup(ready=False)
    result(t, rows=rows)
    submit(t)
    c = t.coordinator
    c.arbitration(1, 2, "decision", "CONTINUE")
    answer(c)
    assert c.last_plan.action == "CLARIFY"


async def test_accepted_matching_update_is_not_repeated():
    t = setup()
    submit(t, "重点看性能。")
    c = t.coordinator
    c.arbitration(1, 2, "decision", "AUGMENT")
    c.accepted(2, "github_research", "重点看性能 " + B, [B], 1)
    assert c.last_plan.action == "KEEP"


async def test_logs_exclude_call_ids_text_and_targets():
    lines = []
    sink = logger.add(lines.append)
    try:
        t = setup("原话秘密 第二笔")
        submit(t, "输入秘密")
        c = t.coordinator
        c.accepted(2, "github_research", "委派秘密 " + B, [B], 1)
        c.arbitration(1, 2, "decision", "CONTINUE")
    finally:
        logger.remove(sink)
    logs = "".join(lines)
    assert "action=KEEP" in logs and "intent_id=" in logs
    assert "秘密" not in logs and B not in logs and "org/project" not in logs


async def test_env_defaults_to_observe_and_requires_explicit_resume(monkeypatch):
    monkeypatch.delenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", raising=False)
    assert DelegationCoordinator.from_env(*ARGS).mode == "observe"
    monkeypatch.setenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", "resume")
    assert DelegationCoordinator.from_env(*ARGS).mode == "resume"
    for mode in ("enforce", "unknown", "off"):
        monkeypatch.setenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", mode)
        assert DelegationCoordinator.from_env(*ARGS) is None
    monkeypatch.setenv("VOLCENGINE_DELEGATION_COORDINATOR_MODE", "observe")
    for value in ("nan", "-2", "invalid"):
        monkeypatch.setenv("VOLCENGINE_COORDINATION_TIMEOUT_SECS", value)
        assert DelegationCoordinator.from_env(*ARGS).timeout == 10


@pytest.mark.parametrize(
    "detail,expected",
    [
        ("安装步骤（macOS/Windows）", "KEEP"),
        ("还需要看 other/repo", "CLARIFY"),
        ("以及第二笔", "CLARIFY"),
    ],
)
async def test_acceptance_distinguishes_repository_and_platform_pair(detail, expected):
    t = setup()
    submit(t, "等一下还是分析第一笔吧")
    c = t.coordinator
    c.arbitration(1, 2, "decision", "REPLACE")
    c.accepted(2, "github_research", f"分析 org/project 提交 {A}，{detail}", [A], 1)
    assert c.last_plan.action == expected


@pytest.mark.parametrize(
    "stage,stop,suppress",
    [
        ("running", True, True),
        ("returned", False, True),
        ("cancelled", False, False),
    ],
)
async def test_execution_and_delivery_are_independent(stage, stop, suppress):
    t = setup(ready=False)
    submit(t, "不用了")
    c = t.coordinator
    if stage == "returned":
        result(t, followup=False)
    elif stage == "cancelled":
        t.result("list", "tool_cancelled", followup=False)
    c.arbitration(1, 2, "decision", "CANCEL")
    answer(c)
    assert c.last_plan.stop_tool == stop
    assert c.last_plan.suppress_delivery == suppress


async def test_old_lookup_after_candidate_retired_is_still_verified():
    t = setup(ready=False)
    submit(t, "改查第一笔")
    c = t.coordinator
    c.accepted(2, "github_research", "org/project " + A, [A], 1)
    t.reset("accepted")
    c.arbitration(1, 2, "decision", "REPLACE")
    assert c.window.wait_reason == "lookup"
    result(t)
    assert c.last_plan.action == "KEEP"


async def test_two_lookup_orders_are_not_interchangeable():
    t = setup(ready=False)
    t.tools_started(1, [tool("also")])
    result(t)
    submit(t)
    c = t.coordinator
    t.result("also", "tool_returned", receipt=ROWS[::-1], arguments=REPO, followup=False)
    answer(c)
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.last_plan.action == "CLARIFY"


@pytest.mark.parametrize("returned_first", [True, False])
async def test_one_cancelled_query_cannot_hide_another_returned_result(returned_first):
    t = setup(ready=False)
    t.tools_started(1, [tool("also")])
    if returned_first:
        result(t, followup=False)
    submit(t, "不用查了")
    c = t.coordinator
    t.result("also", "tool_cancelled", followup=False)
    if not returned_first:
        result(t, followup=False)
    c.arbitration(1, 2, "decision", "CANCEL")
    answer(c)
    assert c.last_plan.action == "CANCEL"
    assert c.last_plan.suppress_delivery and not c.last_plan.stop_tool


@pytest.mark.parametrize(
    "source,order,expected",
    [
        (REPO, ROWS[::-1], "CLARIFY"),
        ({"owner": "other", "repo": "project"}, ROWS, "CLARIFY"),
        (REPO, ROWS, "RESUME"),
    ],
)
async def test_lookup_does_not_silently_rebind_presented_position(source, order, expected):
    t = RequestTracker(["list_commits"])
    c = t.coordinator = DelegationCoordinator(*ARGS)
    t.observer = Mock()
    t.open_turn(1)
    t.submit(1, "分析刚才第二笔", presented=coordination_choices(source, order))
    t.tools_started(1, [tool("list")])
    result(t)
    submit(t)
    c.arbitration(1, 2, "decision", "CONTINUE")
    answer(c)
    assert c.last_plan.action == expected


@pytest.mark.parametrize("arguments", [{"page": 2}, {"author": "a"}, {"path": "docs"}, {"sha": A}])
async def test_filtered_lookup_does_not_authorize_recent_ordinal(arguments):
    t = setup(ready=False)
    t.result("list", "tool_returned", receipt=ROWS, arguments=REPO | arguments)
    submit(t)
    c = t.coordinator
    answer(c)
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.last_plan.action == "CLARIFY"


async def test_original_expiry_limits_window_even_after_acceptance():
    t = setup()
    t.clock = Mock(return_value=t.pending.started + t.ttl - 0.01)
    submit(t)
    c = t.coordinator
    assert 0 < c.window.deadline - c.window.started <= 0.011
    c.accepted(2, "github_research", "org/project " + B, [B], 1)
    t.reset("accepted")
    await asyncio.sleep(0.03)
    c.arbitration(1, 2, "decision", "CONTINUE")
    assert c.last_plan.reason == "timeout" and c.counts["KEEP"] == 0


async def test_failed_lookup_before_open_does_not_let_sibling_choose_order():
    t = setup(ready=False)
    t.tools_started(1, [tool("also")])
    t.result("also", "tool_error")
    result(t)
    submit(t)
    c = t.coordinator
    c.arbitration(1, 2, "decision", "CONTINUE")
    answer(c)
    assert c.last_plan.action == "CLARIFY"
