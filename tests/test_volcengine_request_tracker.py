#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline pre-delegation observations. No model, credentials or microphone."""

import asyncio

import pytest
from loguru import logger

from examples.voice.volcengine_request_tracker import RequestTracker
from pipecat.frames.frames import FunctionCallFromLLM

pytestmark = pytest.mark.asyncio


def tool(name="list_commits", key="one", **args):
    return FunctionCallFromLLM(name, key, args, None)


def begin():
    tracker = RequestTracker(["list_commits"])
    tracker.open_turn(1)
    tracker.submit(1, "分析第二笔")
    tracker.inference(1)
    return tracker


@pytest.mark.parametrize("when", ["before", "during", "after"])
async def test_aside_while_query_in_flight(when):
    t = begin()
    t.tools_started(1, [tool()])
    t.tools_started(1, [tool()])
    if when == "before":
        t.result("one", "tool_returned")
    t.open_turn(2)
    if when == "during":
        t.result("one", "tool_returned")
    t.submit(2, "现在几点")
    t.submit(2, "现在几点")
    t.tools_started(2, [tool("get_current_time", "clock")])
    if when == "after":
        t.result("one", "tool_returned")
    t.result("one", "tool_returned")
    t.result("clock", "tool_returned")
    t.answered(2)
    assert t.counts["would_arbitrate"] == 1
    assert t.counts["tool_started"] == t.counts["tool_returned"] == 2
    assert t.pending.turn == 1 and t.pending.stage == "returned"
    assert t.current is None


@pytest.mark.parametrize("name", [None, "get_current_time", "brave_web_search", "delegate"])
async def test_no_candidate_before_tool_or_for_unrelated_tools(name):
    t = begin()
    if name:
        t.tools_started(1, [tool(name, operation="cancel")])
    t.open_turn(2)
    t.tools_started(1, [tool()])
    t.submit(2, "你好")
    assert t.pending is None and not t.counts["would_arbitrate"]
    assert t.counts["before_tool"] == int(name is None)


async def test_empty_turn_and_late_submission_do_not_trigger():
    t = begin()
    t.tools_started(1, [tool()])
    t.open_turn(2)
    t.submit(2, "  ")
    t.open_turn(3)
    t.submit(2, "迟到")
    assert not t.counts["would_arbitrate"]
    t.submit(3, "继续")
    assert t.counts["would_arbitrate"] == 1


@pytest.mark.parametrize("reason", ["cancel", "disconnected", "accepted", "dismissed"])
async def test_terminal_and_late_result(reason):
    t = begin()
    t.tools_started(1, [tool("delegate", operation="replace")])
    assert t.pending.stage == "delegating"
    timer = t.pending.timer
    t.reset(reason)
    t.result("one", "tool_returned")
    t.open_turn(2)
    t.submit(2, "你好")
    assert timer.cancelled() and t.pending is None and not t.counts["would_arbitrate"]
    assert (t.current is None) == (reason == "disconnected")


async def test_clarification_survives_reply_but_new_candidate_supersedes():
    t = begin()
    t.clarify()
    t.answered(1)
    t.open_turn(2)
    t.submit(2, "换一个仓库")
    assert t.counts["would_arbitrate"] == 1
    t.tools_started(2, [tool()])
    assert t.pending.turn == 2 and t.counts["superseded"] == 1


async def test_parallel_failure_and_normal_answer():
    t = begin()
    t.tools_started(1, [tool(), tool(key="two")])
    t.result("one", "tool_error")
    t.answered(1)
    assert t.pending.active == {"two"}
    t.result("two", "tool_returned")
    t.answered(1)
    assert t.pending is None and t.counts["answered"] == 1


async def test_expiry_during_interruption_and_idle_cleanup():
    now = [1.0]
    t = RequestTracker(["list_commits"], clock=lambda: now[0])
    t.open_turn(1)
    t.submit(1, "查询")
    t.tools_started(1, [tool()])
    t.open_turn(2)
    now[0] += 30
    t.submit(2, "时间")
    assert t.counts["expired"] == 1 and not t.counts["would_arbitrate"]
    short = RequestTracker([], ttl=0.001)
    short.open_turn(1)
    short.submit(1, "测试")
    await asyncio.sleep(0.02)
    assert short.current is None


async def test_session_isolation_and_no_private_fields_logged():
    lines = []
    sink = logger.add(lines.append)
    try:
        a, b = begin(), begin()
        a.tools_started(1, [tool(key="private_id", request="private_args")])
        b.result("private_id", "tool_returned")
        assert b.pending is None and a.pending.active
        a.reset("disconnected")
    finally:
        logger.remove(sink)
    assert a.session != b.session and "event=summary" in "".join(lines)
    assert all("private_" not in line and "分析第二笔" not in line for line in lines)


async def test_configuration(monkeypatch):
    for mode in ("off", "enforce", "unknown"):
        monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", mode)
        assert RequestTracker.from_env([]) is None
    monkeypatch.delenv("VOLCENGINE_PENDING_INTENT_MODE")
    for bad in ("-1", "nan", "oops", "inf"):
        monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_TTL_SECS", bad)
        assert RequestTracker.from_env([]).ttl == 30
