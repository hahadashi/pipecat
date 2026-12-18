#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise revision admission across the real observer, coordinator and manager."""

import asyncio
from itertools import permutations
from unittest.mock import AsyncMock

import pytest

from examples.voice.volcengine_intent_arbitration import ArbitrationObserver, ArbitrationSettings
from tests.test_volcengine_intent_arbitration import response
from tests.test_volcengine_resume import (
    ASIDE,
    QUESTION,
    SOURCE,
    answer,
    interrupt,
    lookup,
    setup,
)
from tests.test_volcengine_targets import ROWS, A, B

pytestmark = pytest.mark.asyncio
SUPPLEMENT = "顺便看看这次修改有没有性能风险"


@pytest.mark.parametrize("order", list(permutations(("decision", "lookup", "answer"))))
async def test_update_waits_for_all_signals_and_only_starts_once(monkeypatch, order):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=SUPPLEMENT)
    w = c.window
    for step in order:
        call.worker.run.assert_not_called()
        if step == "decision":
            c.arbitration(1, 2, "decision", "AUGMENT", "性能风险")
        elif step == "lookup":
            await lookup(call)
        else:
            await answer(call)
    task = call.manager._current
    assert task.version == w.intent.resumed_version == 1
    assert c.counts["update_accepted"] == 1 and w.intent.revision == 2
    assert task.origin_turn == 2 and task.resumed_from == 1
    assert call.out.tracker.pending is None
    await task.task
    request = call.worker.run.await_args.args[1]
    assert f"org/project，目标提交 {B}" in request and A not in request
    assert QUESTION in request and request.count(SUPPLEMENT) == 1
    c.arbitration(1, 2, "decision", "AUGMENT", SUPPLEMENT)
    assert await call.delegate(operation="replace") == "investigation_in_progress"
    call.worker.run.assert_awaited_once()


async def test_revise_passes_only_the_grounded_supplement_from_one_observer_request(monkeypatch):
    call, c = setup(monkeypatch, "revise")
    observer = call.out.tracker.observer = ArbitrationObserver(
        call.frontend, AsyncMock(), "model", ArbitrationSettings(), c.session
    )
    observer.on_result = c.arbitration
    create = observer.client.chat.completions.create
    create.return_value = response("INVESTIGATE", "AUGMENT", "性能风险")
    try:
        await interrupt(call, incoming=ASIDE + SUPPLEMENT + "。")
        await lookup(call)
        await answer(call)
        await asyncio.wait_for(observer.task, 1)
        await call.manager._current.task
        create.assert_awaited_once()
        call.worker.run.assert_awaited_once()
        request = call.worker.run.await_args.args[1]
        assert SUPPLEMENT in request and "上海" not in request
    finally:
        await observer.close()


@pytest.mark.parametrize("accepted_first", [True, False])
@pytest.mark.parametrize("included", [True, False])
async def test_existing_delegation_wins_even_if_supplement_missing(
    monkeypatch, accepted_first, included
):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=SUPPLEMENT)
    await lookup(call)
    if not accepted_first:
        c.arbitration(1, 2, "decision", "AUGMENT", SUPPLEMENT)
    request = "分析 org/project " + B + (SUPPLEMENT if included else "")
    assert await call.delegate(request=request, target_ids=[B]) == "delegated"
    if accepted_first:
        c.arbitration(1, 2, "decision", "AUGMENT", SUPPLEMENT)
    assert c.last_plan.action == ("KEEP" if included else "UPDATE")
    c.on_resume.assert_not_called()
    assert call.manager._current.resumed_from is None
    call.worker.run.assert_awaited_once()


@pytest.mark.parametrize(
    "incoming,quote",
    [
        (SUPPLEMENT, ""),
        (SUPPLEMENT, "虚构"),
        (ASIDE, "几点"),
        ("顺便看看现在几点", "几点"),
        ("别看了，看看性能", "性能"),
        ("改查第一笔，看看性能", "看看性能"),
        ("不用查了，重点看看性能", "重点看看性能"),
        ("调查 other/repo 的性能风险", "性能风险"),
        ("对比这两笔的性能", "性能"),
        ("查 6a8875a 的性能", "性能"),
        ("换仓库看性能", "性能"),
        ("改为最新提交", "最新提交"),
    ],
)
async def test_unsafe_or_unverified_supplement_cannot_launch(monkeypatch, incoming, quote):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=incoming)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "AUGMENT", quote)
    assert call.manager._current is None
    await call.say(ASIDE)
    await answer(call)
    c.arbitration(1, 3, "decision", "CONTINUE")
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("mode", ["resume", "observe"])
async def test_legacy_modes_only_observe_supplements(monkeypatch, mode):
    call, c = setup(monkeypatch, mode)
    await interrupt(call, incoming=SUPPLEMENT)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "AUGMENT", SUPPLEMENT)
    assert c.last_plan.action == "UPDATE"
    c.on_resume.assert_not_called()
    call.worker.run.assert_not_called()


async def test_revise_retains_resume_for_unrelated_aside(monkeypatch):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "CONTINUE")
    await call.manager._current.task
    assert c.counts["resume_accepted"] == 1
    assert ASIDE not in call.worker.run.await_args.args[1]


@pytest.mark.parametrize(
    "event",
    [
        "speech",
        "cancel",
        "disconnect",
        "timeout",
        "expired",
        "changed",
        "reordered",
        "clarify",
        "error",
        "superseded",
    ],
)
async def test_revision_requires_a_live_unambiguous_request(monkeypatch, event):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=SUPPLEMENT)
    await lookup(call)
    await answer(call)
    w = c.window
    target = call.manager.targets["github_research"]
    if event == "speech":
        call.out.start_user_input()
    elif event == "cancel":
        call.manager.invalidate("cancel")
    elif event == "disconnect":
        call.manager.invalidate("disconnected")
    elif event in ("timeout", "error"):
        c.arbitration(1, 2, event, "-")
    elif event == "expired":
        w.deadline = 0
    elif event == "changed":
        w.intent.revision += 1
    elif event == "reordered":
        target.observe_tool("list_commits", SOURCE, ROWS[1::-1])
        target.observe_reply("第一笔 78588c0，第二笔 6a8875a。")
    elif event == "clarify":
        target.clarify("ambiguous_target")
    else:
        call.out.tracker.clarify()
    c.arbitration(1, 2, "decision", "AUGMENT", SUPPLEMENT)
    assert w.intent.resumed_version is None
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("running", [True, False])
async def test_revision_never_displaces_running_or_undelivered_result(monkeypatch, running):
    call, c = setup(monkeypatch, "revise")
    done = asyncio.Event()

    async def hold(*args, **kwargs):
        await done.wait()

    if running:
        call.worker.run.side_effect = hold
    await call.say("先调查另外一个问题")
    await call.delegate()
    prior = call.manager._current
    try:
        await interrupt(call, incoming=SUPPLEMENT)
        await lookup(call)
        await answer(call)
        c.arbitration(2, 3, "decision", "AUGMENT", SUPPLEMENT)
        assert c.counts["update_occupied"] == 1
        assert call.manager._current is prior
        call.worker.run.assert_awaited_once()
    finally:
        done.set()
        await prior.task


@pytest.mark.parametrize("decision", ["REPLACE", "CANCEL", "CLARIFY", "NO_ACTION"])
async def test_revise_does_not_recover_other_plans(monkeypatch, decision):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming="改查第一笔")
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", decision, "改查第一笔")
    c.on_resume.assert_not_called()
    call.worker.run.assert_not_called()
