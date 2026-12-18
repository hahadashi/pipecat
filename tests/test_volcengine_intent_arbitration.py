#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Isolated arbitration with controllable model responses and real tracker events."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from examples.voice.volcengine_intent_arbitration import (
    ArbitrationInput,
    ArbitrationObserver,
    ArbitrationSettings,
    classify,
)
from examples.voice.volcengine_request_tracker import RequestTracker

pytestmark = pytest.mark.asyncio


def response(old="INVESTIGATE", action="CONTINUE", quote="", **extra):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=json.dumps(dict(old=old, decision=action, quote=quote, **extra))
                ),
            )
        ],
        usage=SimpleNamespace(total_tokens=42),
    )


@pytest.mark.parametrize(
    "old,relation,quote,expected",
    [
        ("INVESTIGATE", "CONTINUE", "", "CONTINUE"),
        ("INVESTIGATE", "AUGMENT", "性能", "AUGMENT"),
        ("INVESTIGATE", "REPLACE", "第一笔", "REPLACE"),
        ("INVESTIGATE", "REPLACE", "第五笔", "CLARIFY"),
        ("INVESTIGATE", "REPLACE", "静夜思是谁写的", "CLARIFY"),
        ("INVESTIGATE", "REPLACE", "改查 abc1234", "CLARIFY"),
        ("AMBIGUOUS", "CONTINUE", "", "CLARIFY"),
        ("LOOKUP", "CONTINUE", "", "NO_ACTION"),
        ("LOOKUP", "AUGMENT", "性能", "NO_ACTION"),
        ("LOOKUP", "CANCEL", "别查了", "CANCEL"),
    ],
)
async def test_relation_and_evidence(old, relation, quote, expected):
    client = AsyncMock()
    client.chat.completions.create.return_value = response(old, relation, quote)
    data = ArbitrationInput(
        "分析第二笔", quote or "几点", "returned", ("list_commits",), ("a", "b")
    )
    action, tokens, evidence = await classify(client, "model", 256, data)
    assert (action, tokens) == (expected, 42)
    assert evidence == (quote if old == "INVESTIGATE" and action in ("AUGMENT", "REPLACE") else "")
    kwargs = client.chat.completions.create.await_args.kwargs
    assert "tools" not in kwargs and len(kwargs["messages"]) == 2
    assert json.loads(kwargs["messages"][1]["content"])["candidates"] == ["a", "b"]


class Owner:
    def create_task(self, coro, name):
        return asyncio.create_task(coro, name=name)

    async def cancel_task(self, task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def setup_tracker():
    tracker = RequestTracker(["list_commits"])
    tracker.observer = ArbitrationObserver(
        Owner(), AsyncMock(), "model", ArbitrationSettings(), tracker.session
    )
    tracker.open_turn(1)
    tracker.submit(1, "原始秘密", candidates=("a", "b"), selected="b")
    tracker.tools_started(
        1, [SimpleNamespace(function_name="list_commits", tool_call_id="secret-id")]
    )
    tracker.open_turn(2)
    tracker.submit(2, " ")
    assert not tracker.observer.counts
    return tracker


@pytest.mark.parametrize(
    "bad,status",
    [
        (response(action="EXECUTE"), "invalid"),
        (response(action="REPLACE", quote="虚构"), "invalid"),
        (response(action="CONTINUE", secret="x"), "invalid"),
        (TimeoutError(), "timeout"),
        (RuntimeError("private-token"), "error"),
    ],
)
async def test_invalid_or_failed_inference_is_read_only(bad, status):
    t = setup_tracker()
    o = t.observer
    create = o.client.chat.completions.create
    if isinstance(bad, Exception):
        create.side_effect = bad
    else:
        create.return_value = bad
    lines = []
    sink = logger.add(lines.append)
    try:
        t.submit(2, "新秘密")
        t.submit(2, "新秘密")
        await o.task
        await o.close()
    finally:
        logger.remove(sink)
    assert o.counts == {"started": 1, status: 1}
    assert t.pending.turn == 1 and t.current.turn == 2
    assert not any(s in "".join(lines) for s in ("秘密", "private-token", "secret-id"))
    create.assert_awaited_once()
    o.client.close.assert_awaited_once()


@pytest.mark.parametrize(
    "change", ["accepted", "cancel", "disconnected", "new_turn", "expired", "superseded"]
)
async def test_generation_fence_even_when_cancellation_is_ignored(change):
    t = setup_tracker()
    o = t.observer
    started = asyncio.Event()

    async def slow(**kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return response()

    o.client.chat.completions.create.side_effect = slow
    t.submit(2, "现在几点")
    task = o.task
    await asyncio.wait_for(started.wait(), 1)
    if change == "new_turn":
        t.open_turn(3)
    elif change == "expired":
        now = t.pending.started + 31
        t.clock = lambda: now
        t._expire()
    elif change == "superseded":
        t.clarify()
    else:
        t.reset(change)
    await asyncio.wait_for(task, 1)
    assert o.counts["stale"] == 1 and not o.counts["decision"]
    await o.close()


async def test_timeout_does_not_hold_foreground_or_tool_return():
    t = setup_tracker()
    o = t.observer
    o.settings.timeout = 0.02

    async def slow(**kwargs):
        await asyncio.Event().wait()

    o.client.chat.completions.create.side_effect = slow
    t.submit(2, "几点")
    assert t.inference(2) == 2
    t.result("secret-id", "tool_returned")
    assert t.pending.stage == "returned"
    await asyncio.wait_for(o.task, 1)
    assert o.counts["timeout"] == 1
    await o.close()


async def test_config_fails_closed(monkeypatch):
    prefix = "VOLCENGINE_INTENT_ARBITRATION_"
    for mode in ("off", "enforce", "unknown"):
        monkeypatch.setenv(prefix + "MODE", mode)
        assert ArbitrationObserver.from_env(None, "session", "key", "url", "model") is None
    monkeypatch.setenv(prefix + "MODE", "observe")
    monkeypatch.setenv(prefix + "TIMEOUT_SECS", "nan")
    assert ArbitrationObserver.from_env(None, "session", "key", "url", "model") is None


async def test_snapshot_and_success_have_no_side_effects():
    t = setup_tracker()
    o = t.observer
    create = o.client.chat.completions.create
    create.return_value = response(action="CANCEL", quote="别查了")
    t.submit(2, "别查了")
    t.result("secret-id", "tool_returned", receipt={"body": "private-result"})
    await o.task
    payload = json.loads(create.await_args.kwargs["messages"][1]["content"])
    assert payload == dict(
        previous="原始秘密",
        incoming="别查了",
        stage="querying",
        candidates=["a", "b"],
        selected="b",
        tools=["list_commits"],
    )
    assert o.counts == {"started": 1, "decision": 1}
    assert t.pending.turn == 1 and t.pending.stage == "returned"
    await o.close()


async def test_close_cancels_running_observation():
    t = setup_tracker()
    o = t.observer
    started = asyncio.Event()

    async def wait(**kwargs):
        started.set()
        await asyncio.Event().wait()

    o.client.chat.completions.create.side_effect = wait
    t.submit(2, "现在几点")
    await asyncio.wait_for(started.wait(), 1)
    await o.close()
    assert o.task.cancelled() and o.counts["cancelled"] == 1
    o.client.close.assert_awaited_once()
