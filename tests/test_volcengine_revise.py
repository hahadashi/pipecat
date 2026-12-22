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

from examples.voice.volcengine_github_research import coordination_choices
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

RETARGET = "等一下还是分析第一笔吧。"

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
    task = call.manager.registry.current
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
        await call.manager.registry.current.task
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
    assert call.manager.registry.current.resumed_from is None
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
    assert call.manager.registry.current is None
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
    await call.manager.registry.current.task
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
@pytest.mark.parametrize("decision,incoming", [("AUGMENT", SUPPLEMENT), ("REPLACE", RETARGET)])
async def test_revision_requires_a_live_unambiguous_request(monkeypatch, event, decision, incoming):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=incoming)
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
    c.arbitration(1, 2, "decision", decision, incoming)
    assert w.intent.resumed_version is None
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("running", [True, False])
@pytest.mark.parametrize(
    "decision,incoming,operation",
    [("AUGMENT", SUPPLEMENT, "update"), ("REPLACE", RETARGET, "replace")],
)
async def test_revision_never_displaces_running_or_undelivered_result(
    monkeypatch, running, decision, incoming, operation
):
    call, c = setup(monkeypatch, "revise")
    done = asyncio.Event()

    async def hold(*args, **kwargs):
        await done.wait()

    if running:
        call.worker.run.side_effect = hold
    await call.say("先调查另外一个问题")
    await call.delegate()
    prior = call.manager.registry.current
    try:
        await interrupt(call, incoming=incoming)
        await lookup(call)
        await answer(call)
        c.arbitration(2, 3, "decision", decision, incoming)
        assert c.counts[operation + "_occupied"] == 1
        assert call.manager.registry.current is prior
        call.worker.run.assert_awaited_once()
    finally:
        done.set()
        await prior.task


@pytest.mark.parametrize("decision", ["CANCEL", "CLARIFY", "NO_ACTION"])
async def test_revise_does_not_recover_other_plans(monkeypatch, decision):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming="改查第一笔")
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", decision, "改查第一笔")
    c.on_resume.assert_not_called()
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("order", list(permutations(("decision", "lookup", "answer"))))
async def test_retarget_starts_only_the_new_investigation_and_preserves_original_goal(
    monkeypatch, order
):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, original=QUESTION + "重点核实性能风险。", incoming=RETARGET)
    w = c.window
    for step in order:
        call.worker.run.assert_not_called()
        if step == "decision":
            c.arbitration(1, 2, "decision", "REPLACE", "第一笔")
        elif step == "lookup":
            await lookup(call)
        else:
            await answer(call)
    task = call.manager.registry.current
    assert task.version == w.intent.resumed_version == 1
    assert c.counts["replace_accepted"] == 1 and w.intent.revision == 2
    await task.task
    request = call.worker.run.await_args.args[1]
    assert f"org/project，目标提交 {A}" in request and B not in request
    assert "第二笔" not in request and "最近" not in request
    assert "深入分析" in request and "重点核实性能风险" in request
    target = call.manager.targets["github_research"]
    assert target.selected.key == A and [v.key for v in target.bound] == [r["sha"] for r in ROWS]
    assert (
        await call.delegate(request="调查 " + B, operation="replace") == "investigation_in_progress"
    )
    call.worker.run.assert_awaited_once()
    await call.say("还是改查第二笔")
    assert await call.delegate(request="调查 " + B, target_ids=[B]) == "delegated"
    assert call.manager.registry.current.version == 2


@pytest.mark.parametrize(
    "incoming,quote",
    [
        ("改查第一笔", "改查第一笔"),
        ("换成 6a8875a", "6a8875a"),
        ("请帮我把调查目标换成第一笔。", "换成第一笔"),
        ("等一下，还是帮我看看第一笔吧。", "第一笔"),
        ("那改查 ORG/PROJECT 的第一笔", "第一笔"),
        ("改为第 1 笔提交", "第 1 笔"),
        ("请改查 org/project 的第一笔提交。", "第一笔"),
    ],
)
async def test_retarget_by_ordinal_or_sha_removes_old_commit_id(monkeypatch, incoming, quote):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, original=f"调查 org/project 提交 {B[:8]} 的改动", incoming=incoming)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "REPLACE", quote)
    await call.manager.registry.current.task
    request = call.worker.run.await_args.args[1]
    assert B[:8] not in request and A in request and "调查 org/project 该提交 的改动" in request


@pytest.mark.parametrize(
    "original,incoming,quote",
    [
        (QUESTION, RETARGET, ""),
        (QUESTION, RETARGET, "改查第一笔"),
        (QUESTION, RETARGET, "等一下"),
        (QUESTION, "改查第二笔", "第二笔"),
        (QUESTION, "第一笔怎么样", "第一笔"),
        (QUESTION, "不要改查第一笔", "第一笔"),
        (QUESTION, "改查第一笔，算了，不用了", "第一笔"),
        (QUESTION, "改查第一笔还是第二笔", "第一笔"),
        (QUESTION, "改查第一笔，查 78588c0", "第一笔"),
        (QUESTION, "改查第一笔并对比旧提交", "第一笔"),
        (QUESTION, "改查第三十笔", "第三十笔"),
        (QUESTION, "改查上游第一笔", "第一笔"),
        (QUESTION, "改查 other/project 第一笔", "第一笔"),
        (QUESTION, "改查 feedfac", "feedfac"),
        ("列出最近两笔提交", RETARGET, "第一笔"),
        ("深入分析那一笔", RETARGET, "第一笔"),
        ("分析第二笔和第三笔提交", RETARGET, "第一笔"),
        ("分析 other/project 第二笔提交", RETARGET, "第一笔"),
    ],
)
async def test_retarget_must_prove_both_targets_and_an_explicit_change(
    monkeypatch, original, incoming, quote
):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, original=original, incoming=incoming)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "REPLACE", quote)
    assert call.manager.registry.current is None
    await call.say(ASIDE)
    await answer(call)
    c.arbitration(1, 3, "decision", "CONTINUE")
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("accepted_first", [True, False])
@pytest.mark.parametrize("actual", [A, B])
async def test_retarget_never_overrides_an_explicit_admission(monkeypatch, accepted_first, actual):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=RETARGET)
    await lookup(call)
    if not accepted_first:
        c.arbitration(1, 2, "decision", "REPLACE", "第一笔")
    assert (
        await call.delegate(request="分析 org/project " + actual, target_ids=[actual])
        == "delegated"
    )
    if accepted_first:
        c.arbitration(1, 2, "decision", "REPLACE", "第一笔")
    assert c.last_plan.action == ("KEEP" if actual == A else "REPLACE")
    assert c.last_plan.conflict == (actual == B)
    c.on_resume.assert_not_called()
    call.worker.run.assert_awaited_once()


@pytest.mark.parametrize("mode", ["resume", "observe"])
async def test_original_modes_still_only_observe_replacement(monkeypatch, mode):
    call, c = setup(monkeypatch, mode)
    await interrupt(call, incoming=RETARGET)
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "REPLACE", "第一笔")
    assert c.last_plan.action == "REPLACE"
    c.on_resume.assert_not_called()
    call.worker.run.assert_not_called()


async def test_retarget_checks_previous_position_even_when_new_position_agrees(monkeypatch):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=RETARGET)
    c.window.intent.presented = coordination_choices(SOURCE, [ROWS[0], ROWS[2], ROWS[1]])
    await lookup(call)
    await answer(call)
    c.arbitration(1, 2, "decision", "REPLACE", "第一笔")
    assert c.last_plan.reason == "conflicting_original"
    c.on_resume.assert_not_called()
    call.worker.run.assert_not_called()


@pytest.mark.parametrize("old", ["INVESTIGATE", "LOOKUP", "AMBIGUOUS"])
async def test_retarget_needs_investigation_evidence_from_the_actual_observer(monkeypatch, old):
    call, c = setup(monkeypatch, "revise")
    observer = call.out.tracker.observer = ArbitrationObserver(
        call.frontend, AsyncMock(), "model", ArbitrationSettings(), c.session
    )
    observer.on_result = c.arbitration
    create = observer.client.chat.completions.create
    create.return_value = response(old, "REPLACE", "还是分析第一笔")
    try:
        await interrupt(call, incoming=RETARGET)
        await lookup(call)
        await answer(call)
        await asyncio.wait_for(observer.task, 1)
        create.assert_awaited_once()
        if old == "INVESTIGATE":
            await call.manager.registry.current.task
            call.worker.run.assert_awaited_once()
            assert A in call.worker.run.await_args.args[1]
        else:
            call.worker.run.assert_not_called()
    finally:
        await observer.close()


async def test_retarget_from_short_sha_with_two_matches_is_not_authorized(monkeypatch):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming="改查 " + A[:7])
    await lookup(call, [*ROWS, {"sha": A[:7] + "0" * 33}])
    await answer(call)
    c.arbitration(1, 2, "decision", "REPLACE", A[:7])
    assert c.last_plan.action == "CLARIFY"
    c.on_resume.assert_not_called()


async def test_retarget_after_scheduling_failure_does_not_retry_stale_goal(monkeypatch):
    call, c = setup(monkeypatch, "revise")
    await interrupt(call, incoming=RETARGET)
    await lookup(call)
    await answer(call)

    def failed(*args):
        raise RuntimeError()

    call.frontend.create_task = failed
    c.arbitration(1, 2, "decision", "REPLACE", "第一笔")
    assert c.counts["replace_failed"] == 1
    await call.say(ASIDE)
    await answer(call)
    c.arbitration(1, 3, "decision", "CONTINUE")
    assert call.manager.registry.current is None and call.manager.registry.version == 0
    c.on_resume.assert_called_once()
    call.worker.run.assert_not_called()
