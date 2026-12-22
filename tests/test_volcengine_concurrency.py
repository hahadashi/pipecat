#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Two independent investigations on one call, without cloud or audio services."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from examples.voice.volcengine_github_research import GITHUB_RESEARCH
from examples.voice.volcengine_investigation_harness import (
    InvestigationConclusion,
    InvestigationHarness,
)
from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigations import InvestigationAggregator, InvestigationManager
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import FunctionCallParams
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.llm import BackendLLMWorker
from pipecat.workers.runner import WorkerRunner
from tests.test_backend_llm_worker import _ScriptedLLM
from tests.test_volcengine_admission import GITHUB, WEB, Session, emit_report
from tests.test_volcengine_resume import answer, dual_task_call, interrupt, lookup
from tests.test_volcengine_targets import LIST, ROWS, A, B

pytestmark = pytest.mark.asyncio
FULL = "investigation_limit_reached"


async def operate(
    manager, operation, ref=None, *, task_type=GITHUB, request="分析提交", parent=None
):
    """Exercise the manager's internal, resolved operation, independent of the model schema."""
    callback = AsyncMock()
    await manager.delegate(
        SimpleNamespace(
            arguments=dict(operation=operation, task_type=task_type, request=request),
            result_callback=callback,
            tool_call_id="test",
            pipeline_worker=parent,
        ),
        target_ref=ref,
    )
    callback.assert_awaited_once()
    return callback.await_args.args[0]


@pytest.mark.parametrize("value", [0, -1, 3, True, 2.0, "2", None])
async def test_only_supported_capacities_are_accepted(value):
    with pytest.raises(ValueError, match="max_concurrent"):
        Session(emit_report, max_concurrent=value)


@pytest.mark.parametrize("first", [GITHUB, WEB])
@pytest.mark.parametrize("second", [GITHUB, WEB])
@pytest.mark.parametrize("order", [(1, 2), (2, 1), None], ids=["older", "newer", "together"])
async def test_two_workers_overlap_and_independently_hold_both_conclusions(first, second, order):
    entered = asyncio.Queue()
    gates = {v: asyncio.Event() for v in (1, 2)}

    async def run(*args, version, is_current, emit, **kwargs):
        entered.put_nowait(version)
        await gates[version].wait()
        assert is_current()
        await emit(InvestigationConclusion(f"结果{version}", spoken_text=f"汇报{version}。"))

    call = Session(run, max_concurrent=2)
    manager, out = call.manager, call.out
    registry = manager.registry
    try:
        for v, kind in enumerate((first, second), 1):
            await call.interrupt()
            assert await call.submit(kind) == "delegated"
            assert await asyncio.wait_for(entered.get(), 1) == v
        a, b = registry.active_tasks()
        assert a.ref != b.ref and a.task_id != b.task_id
        assert (a.origin_turn, b.origin_turn) == (1, 2)
        assert (a.task_type, b.task_type) == (first, second)
        assert not a.execution_done and not b.execution_done
        assert "版本 1" in manager.routing_state() and "版本 2" in manager.routing_state()
        assert "独立调查" not in manager.routing_state()
        assert await call.submit(WEB) == FULL
        if order is None:
            for gate in gates.values():
                gate.set()
        else:
            gates[order[0]].set()
            await (a if order[0] == 1 else b).task
            assert await call.submit(first) == FULL
            gates[order[1]].set()
        await asyncio.gather(a.task, b.task)
        assert out.queue_frame.await_count == 2
        for args in out.queue_frame.await_args_list:
            await out._handle_llm_messages_append(args.args[0])
        for entry in (a, b):
            assert entry.execution_done and entry.occupies_slot
            assert entry.result == f"结果{entry.version}"
            report = entry.delivery.pending_result
            assert report.ref == entry.ref and report.spoken_text == f"汇报{entry.version}。"
        with patch.object(manager.targets[GITHUB], "validate") as validate:
            assert await call.submit(GITHUB) == FULL
            validate.assert_not_called()
        assert registry.version == 2 and not registry.history
        assert call.run.await_count == 2
        call.front.cancel_task.assert_not_called()
    finally:
        for gate in gates.values():
            gate.set()
        await manager.close()
    assert not registry.history and not registry.active_tasks()


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("worker_first", [False, True])
async def test_capacity_and_retirement_use_different_playback_boundaries(worker_first, interrupted):
    emitted, finish = asyncio.Event(), asyncio.Event()

    async def run(*args, version, emit, **kwargs):
        await emit_report(emit=emit)
        if version == 1:
            emitted.set()
            await finish.wait()

    call = Session(run, max_concurrent=2)
    manager, out = call.manager, call.out
    registry = manager.registry
    try:
        assert await call.submit(GITHUB) == "delegated"
        await asyncio.wait_for(emitted.wait(), 1)
        report = out.queue_frame.await_args.args[0]
        assert await call.submit(WEB) == "delegated"
        a, b = registry.active_tasks()
        await b.task
        if worker_first:
            finish.set()
            await a.task
        assert await out.accept_speech(report)
        assert await call.submit(WEB) == FULL
        report.metadata["audio_playback"].mark_started()
        assert a.delivery.delivered and registry.is_active(a.ref)
        if worker_first:
            assert not a.occupies_slot
            assert await call.submit(WEB) == "delegated"
            assert len(registry.active_tasks()) == 3
            assert await call.submit(GITHUB) == FULL
            assert (await operate(manager, "replace", a.ref))["status"] == FULL
        else:
            assert a.occupies_slot and await call.submit(WEB) == FULL
        if interrupted:
            await call.interrupt()
        else:
            await call.stop_audio(report)
        if not worker_first:
            assert registry.is_active(a.ref)
            assert await call.submit(GITHUB) == FULL
            finish.set()
            await a.task
            assert await call.submit(WEB) == "delegated"
        await call.stop_audio(report)
        assert not registry.is_active(a.ref)
        (snapshot,) = registry.history
        assert snapshot.ref == a.ref and snapshot.reason == "completed"
        assert snapshot.playback_state == ("interrupted" if interrupted else "ended")
        assert snapshot.execution_done and snapshot.delivered_attempt == 1
        assert [entry.version for entry in registry.active_tasks()] == [2, 3]
        assert registry.get(b.ref) is b and b.occupies_slot
        await registry.active_tasks()[-1].task
        call.front.cancel_task.assert_not_called()
    finally:
        finish.set()
        await manager.close()


@pytest.mark.parametrize("operation", ["replace", "cancel"])
@pytest.mark.parametrize("index", [0, 1])
async def test_only_the_named_investigation_is_revoked(operation, index):
    started = asyncio.Queue()
    closing = asyncio.Event()
    finish = asyncio.Event()

    async def run(*args, version, is_current, emit, **kwargs):
        started.put_nowait(version)
        try:
            await finish.wait()
        except asyncio.CancelledError:
            assert not is_current()
            await emit(InvestigationConclusion("被撤销的迟到结果"))
            closing.set()
            raise
        assert is_current()
        await emit(InvestigationConclusion(f"结果{version}"))

    async def cancel(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    call = Session(run, max_concurrent=2)
    call.front.cancel_task.side_effect = cancel
    manager, registry = call.manager, call.manager.registry
    try:
        for v in (1, 2):
            assert await call.submit(GITHUB) == "delegated"
            assert await asyncio.wait_for(started.get(), 1) == v
        entries = registry.active_tasks()
        target, other = entries[index], entries[1 - index]
        assert await call.submit(GITHUB, operation) == "investigation_target_required"
        assert manager.invalidate("cancel") is None
        for wrong in (
            replace(target.ref, version=other.version),
            replace(target.ref, task_id=other.task_id),
        ):
            assert (await operate(manager, operation, wrong))["status"] == "stale_request"
        assert registry.version == 2 and not registry.history
        call.front.cancel_task.assert_not_called()
        if operation == "replace":
            with patch.object(call.front, "create_task", side_effect=RuntimeError("closed")):
                with pytest.raises(RuntimeError, match="closed"):
                    await operate(manager, operation, target.ref)
            assert registry.version == 2 and not registry.history
            assert registry.is_active(target.ref) and registry.is_active(other.ref)
            assert await operate(manager, operation, target.ref, task_type=WEB) == {
                "status": "delegated",
                "version": 3,
                "investigation_ref": "T3",
                "task_type": WEB,
                "replaced_ref": target.ref.label,
            }
        else:
            assert await operate(manager, operation, target.ref) == {
                "status": "cancelled",
                "version": target.version,
                "investigation_ref": target.ref.label,
                "task_type": target.task_type,
            }
            assert await call.submit(WEB) == "delegated"
        await asyncio.wait_for(closing.wait(), 1)
        assert await asyncio.wait_for(started.get(), 1) == 3
        assert (await operate(manager, "cancel", target.ref))["status"] == "stale_request"
        call.front.cancel_task.assert_awaited_once_with(target.task)
        assert registry.is_active(other.ref) and not other.execution_done
        (snapshot,) = registry.history
        assert snapshot.ref == target.ref and snapshot.reason == operation
        assert snapshot.result is None
        finish.set()
        await asyncio.gather(*(entry.task for entry in registry.active_tasks()))
        assert [entry.result for entry in registry.active_tasks()] == [
            f"结果{other.version}",
            "结果3",
        ]
        assert call.out.queue_frame.await_count == 2
    finally:
        finish.set()
        await manager.close()


@pytest.mark.parametrize("submitted", [False, True])
async def test_worker_failure_only_releases_a_slot_if_no_report_is_owed(submitted):
    async def run(*args, version, emit, **kwargs):
        if version == 1:
            if submitted:
                await emit(InvestigationConclusion("失败说明"))
            raise RuntimeError("worker failed")
        await emit_report(emit=emit)

    call = Session(run, max_concurrent=2)
    registry = call.manager.registry
    assert await call.submit(WEB) == "delegated"
    assert await call.submit(WEB) == "delegated"
    a, b = registry.active_tasks()
    with pytest.raises(RuntimeError, match="worker failed"):
        await a.task
    await b.task
    if submitted:
        assert not registry.history and a.occupies_slot
        assert await call.submit(GITHUB) == FULL
    else:
        assert registry.history[0].ref == a.ref and registry.history[0].reason == "failed"
        assert await call.submit(GITHUB) == "delegated"
        await registry.active_tasks()[-1].task
    assert registry.is_active(b.ref) and b.occupies_slot
    await call.manager.close()


async def test_new_capacity_does_not_authorize_a_late_automatic_recovery(monkeypatch):
    call = dual_task_call(monkeypatch, max_concurrent=2)
    call.out.queue_frame = AsyncMock()
    call.web.run.side_effect = emit_report
    await call.say("先调研网上的语音打断方案")
    assert (
        await call.delegate(request="调研语音打断", operation="start", task_type=WEB) == "delegated"
    )
    (prior,) = call.manager.registry.active_tasks()
    await prior.task
    await interrupt(call)
    await lookup(call)
    await answer(call)
    tracker = call.out.tracker
    tracker.observer.on_result(2, 3, "decision", "CONTINUE")
    assert tracker.coordinator.counts["resume_occupied"] == 1
    assert call.manager.registry.active_tasks() == (prior,)
    call.worker.run.assert_not_awaited()
    await call.manager.close()


async def test_an_old_inference_cannot_spend_the_second_slot():
    call = Session(emit_report, max_concurrent=2)
    manager = call.manager
    call.out.transcript_turn = call.out.current_turn
    with manager.inference_scope():
        assert await call.submit(GITHUB) == "delegated"
        receipt = AsyncMock()
        await manager.tool().handler(
            SimpleNamespace(
                arguments=dict(operation="start", task_type=WEB, request="过期的第二次调用"),
                result_callback=receipt,
            )
        )
        assert receipt.await_args.args[0]["status"] == "stale_request"
    assert manager.registry.version == 1
    assert await call.submit(WEB) == "delegated"
    await asyncio.gather(*(entry.task for entry in manager.registry.active_tasks()))
    await manager.close()


async def test_repeated_replacements_never_evict_the_other_pending_result():
    call = Session(emit_report, max_concurrent=2)
    manager, out = call.manager, call.out
    await call.interrupt()
    assert await call.submit(GITHUB) == "delegated"
    (a,) = manager.registry.active_tasks()
    await a.task
    report = out.queue_frame.await_args.args[0]
    await out._handle_llm_messages_append(report)
    assert await call.submit(WEB) == "delegated"
    for version in range(2, 14):
        first, second = manager.registry.active_tasks()
        assert first is a and first.delivery.pending_result is report
        assert second.version == version
        await second.task
        previous = out.queue_frame.await_args.args[0]
        await out._handle_llm_messages_append(previous)
        assert (await operate(manager, "replace", second.ref, task_type=WEB))[
            "status"
        ] == "delegated"
        assert not await out.accept_speech(previous)
        assert second.delivery.pending_result is None
    await manager.registry.active_tasks()[-1].task
    assert [item.ref.version for item in manager.registry.history] == list(range(4, 14))
    assert a.delivery.pending_result is report
    assert (await operate(manager, "start", a.ref))["status"] == "invalid_operation_or_request"
    await manager.close()


async def test_same_business_cancellation_keeps_the_other_verified_selection():
    call = Session(emit_report, max_concurrent=2)
    manager, registry = call.manager, call.manager.registry
    target = manager.targets[GITHUB]
    target.observe_tool("list_commits", {"owner": "org", "repo": "project"}, ROWS)
    target.observe_reply(LIST)
    for text, sha in (("深入分析第一笔", A), ("深入分析第二笔", B)):
        target.begin_turn(text)
        receipt = await operate(manager, "start", request=f"分析 org/project 提交 {sha}")
        assert receipt["status"] == "delegated"
    a, b = registry.active_tasks()
    await asyncio.gather(a.task, b.task)
    assert a.targets == (("org/project", A),) and b.targets == (("org/project", B),)
    assert (await operate(manager, "cancel", a.ref))["status"] == "cancelled"
    assert registry.history[0].targets == a.targets
    assert target.selected is not None and target.selected.key == B
    assert registry.get(b.ref).targets == (("org/project", B),)
    assert (await operate(manager, "cancel", b.ref))["status"] == "cancelled"
    assert target.selected is None
    await manager.close()


async def test_retry_targets_only_the_unheard_report_and_never_restarts_its_worker():
    call = Session(emit_report, max_concurrent=2)
    manager, out = call.manager, call.out
    for kind in (GITHUB, WEB):
        assert await call.submit(kind) == "delegated"
        await manager.registry.active_tasks()[-1].task
    a, b = manager.registry.active_tasks()
    report, other = (item.args[0] for item in out.queue_frame.await_args_list)
    for _ in range(2):
        assert await out.accept_speech(report)
        out.queue_frame.reset_mock()
        await call.stop_audio(report)
        await call.interrupt()
        await call.finish_reply()
        if not a.delivery.paused:
            report = out.queue_frame.await_args.args[0]
    assert a.delivery.paused and b.delivery.no_audio_attempts == 0
    out.queue_frame.assert_not_called()
    assert await call.submit(GITHUB) == FULL
    assert await call.submit(GITHUB, "retry_delivery") == "investigation_target_required"
    assert (await operate(manager, "retry_delivery", b.ref, task_type=WEB))[
        "status"
    ] == "no_paused_delivery"
    assert await out.accept_speech(other) is False  # previous turn, needs foreground rephrasing
    await call.interrupt()
    assert (await operate(manager, "retry_delivery", a.ref))["status"] == "delivery_retry_scheduled"
    await call.finish_reply()
    retry = out.queue_frame.await_args.args[0]
    assert retry.ref == a.ref and retry.retry and await out.accept_speech(retry)
    report.metadata["audio_playback"].mark_started()
    await call.stop_audio(report)
    assert not a.delivery.delivered
    retry.metadata["audio_playback"].mark_started()
    await call.stop_audio(retry)
    assert manager.registry.active_tasks() == (b,)
    assert call.run.await_count == 2 and b.occupies_slot
    await manager.close()


async def test_disconnect_revokes_both_workers_before_cleanup_and_drains_them_once():
    entered = asyncio.Queue()
    cleaned = set()

    async def run(*args, version, is_current, emit, **kwargs):
        entered.put_nowait(version)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            assert not is_current() and not registry.active_tasks()
            await emit(InvestigationConclusion("退出后的迟到结果"))
            cleaned.add(version)
            raise

    async def cancel(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    call = Session(run, max_concurrent=2)
    call.front.cancel_task.side_effect = cancel
    manager, registry = call.manager, call.manager.registry
    for v, kind in enumerate((GITHUB, WEB), 1):
        assert await call.submit(kind) == "delegated"
        assert await asyncio.wait_for(entered.get(), 1) == v
    entries = registry.active_tasks()
    manager.invalidate("disconnected")
    await manager.close()
    await manager.close()
    assert cleaned == {1, 2} and call.front.cancel_task.await_count == 2
    assert all(entry.execution_done for entry in entries)
    assert registry.closed and not registry.history
    assert (await operate(manager, "start"))["status"] == "stale_request"
    call.out.queue_frame.assert_not_called()


async def test_a_worker_exiting_without_a_report_cannot_leak_capacity():
    async def run(*args, version, emit, **kwargs):
        if version != 1:
            await emit_report(emit=emit)

    call = Session(run, max_concurrent=2)
    registry = call.manager.registry
    for kind in (GITHUB, WEB, GITHUB):
        assert await call.submit(kind) == "delegated"
        await registry.active_tasks()[-1].task
    assert registry.history[0].reason == "failed"
    assert [e.version for e in registry.active_tasks()] == [2, 3]
    await call.manager.close()


@pytest.mark.parametrize("cancel_first", [False, True])
async def test_native_workers_isolate_same_tool_calls_under_one_parent(cancel_first):
    """Two real Pipecat workers use identical tool arguments and complete in reverse order."""
    parent = BaseWorker("requester")
    ready = asyncio.Event()

    @parent.event_handler("on_activated")
    async def activated(worker, args):
        ready.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(parent)
    entered = asyncio.Queue()
    gates = [asyncio.Event(), asyncio.Event()]
    fetched = []
    workers = []
    caches = []

    async def get_commit(params: FunctionCallParams, sha: str):
        """Get one commit.

        Args:
            sha: Commit identifier.
        """
        cache = params.pipeline_worker.app_resources
        idx = caches.index(cache)

        async def fetch():
            fetched.append(idx)
            entered.put_nowait(idx)
            await gates[idx].wait()
            return json.dumps({"sha": sha, "files": [{"patch": f"patch-{idx}"}]}), True

        await cache.call("get_commit", {"sha": sha}, fetch)
        result = await cache.call("get_commit", {"sha": sha}, fetch)
        await params.result_callback(result)

    def create_backend(cache, definition):
        idx = len(workers)
        llm = _ScriptedLLM(
            [
                [("call", "get_commit", f"tool-{idx}", {"sha": "a" * 40})],
                [("text", f">> 结果{idx}。")],
            ]
        )
        worker = BackendLLMWorker(
            llm=llm, context=LLMContext(tools=[get_commit]), app_resources=cache
        )
        caches.append(cache)
        workers.append(worker)
        return worker

    harness = InvestigationHarness(create_backend, GITHUB_RESEARCH, stream_reports=False)
    out = InvestigationAggregator(LLMContext(), InvestigationRegistry(), AsyncMock())
    out.queue_frame = AsyncMock()
    front = SimpleNamespace(
        create_task=parent.create_task, cancel_task=parent.cancel_task, push_frame=AsyncMock()
    )
    manager = InvestigationManager(front, out, {GITHUB: harness}, max_concurrent=2)

    async def drive():
        try:
            await ready.wait()
            for idx in (0, 1):
                reply = await operate(manager, "start", parent=parent, request=f"调查目标-{idx}")
                assert reply["status"] == "delegated"
                assert await asyncio.wait_for(entered.get(), 3) == idx
            a, b = manager.registry.active_tasks()
            assert not a.execution_done and not b.execution_done
            if cancel_first:
                assert (await operate(manager, "cancel", a.ref))["status"] == "cancelled"
                await asyncio.wait_for(asyncio.gather(a.task, return_exceptions=True), 3)
                assert not b.execution_done and manager.registry.is_active(b.ref)
            gates[1].set()
            await b.task
            assert b.result == "结果1。"
            if not cancel_first:
                assert not a.execution_done
                gates[0].set()
                await a.task
                assert a.result == "结果0。"
            expected = [b.ref] if cancel_first else [b.ref, a.ref]
            assert [call.args[0].ref for call in out.queue_frame.await_args_list] == expected
            assert fetched == [0, 1]
            for idx, worker in enumerate(workers):
                messages = str(worker.llm.contexts_seen)
                assert f"调查目标-{idx}" in messages and f"调查目标-{1 - idx}" not in messages
                if idx or not cancel_first:
                    assert f"patch-{idx}" in messages and f"patch-{1 - idx}" not in messages
        finally:
            for gate in gates:
                gate.set()
            await manager.close()
            await runner.cancel()

    await asyncio.wait_for(asyncio.gather(runner.run(), drive()), 12)
