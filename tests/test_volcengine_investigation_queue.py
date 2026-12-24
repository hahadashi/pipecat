#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise per-call waiting and slot release without a model, MCP or a speech provider."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from examples.voice.volcengine_investigation_harness import InvestigationConclusion
from examples.voice.volcengine_investigation_registry import InvestigationRegistry, QueuedStart
from examples.voice.volcengine_investigation_routing import investigation_queue_capacity
from examples.voice.volcengine_investigation_scheduler import Capacity, InvestigationScheduler
from examples.voice.volcengine_target_context import Candidate
from tests.test_volcengine_admission import GITHUB, WEB
from tests.test_volcengine_multi_start import CODE, OTHER, SEARCH, batch, invoke, send
from tests.test_volcengine_multi_task_routing import Conversation

KEY = "VOLCENGINE_INVESTIGATION_MAX_QUEUED"


@pytest.mark.parametrize("value", ["", "0", " 0 "])
def test_queue_is_opt_in(value):
    for enabled in (True, False):
        assert not investigation_queue_capacity({}, parallel_starts=enabled)
        assert not investigation_queue_capacity({KEY: value}, parallel_starts=enabled)
    assert investigation_queue_capacity({KEY: " 3 "}, parallel_starts=True) == 3


@pytest.mark.parametrize("value", ["-1", "two", "1.5", "off", "+1"])
def test_invalid_queue_configuration(value):
    with pytest.raises(ValueError, match=KEY):
        investigation_queue_capacity({KEY: value}, parallel_starts=True)
    with pytest.raises(ValueError, match=KEY):
        investigation_queue_capacity({KEY: "1"}, parallel_starts=False)


def test_fifo_is_the_live_registry_even_before_callbacks_run():
    registry = InvestigationRegistry()
    scheduler = InvestigationScheduler(registry, concurrent=2, max_queued=3)
    assert scheduler.capacity() == Capacity(2, 3)
    entries = registry.prepare_batch(tuple((WEB, str(i)) for i in range(5)), origin_turn=1)
    a, b, c, d, e = entries
    for waiting in (c, d, e):
        waiting.waiting = QueuedStart(None)
    registry.register_batch(entries)
    assert scheduler.capacity() == Capacity(0, 0)
    assert scheduler.ready() == ()
    registry.invalidate(a.ref, "cancel")
    assert scheduler.ready() == (c,)
    assert scheduler.capacity() == Capacity(0, 1)
    registry.invalidate(d.ref, "cancel")
    registry.invalidate(b.ref, "cancel")
    assert scheduler.ready() == (c, e)
    assert scheduler.capacity() == Capacity(0, 3)
    registry.close()
    assert not scheduler.ready() and not scheduler.capacity().fits(1)


@pytest_asyncio.fixture
async def call(request):
    bot = Conversation(
        parallel_starts=True,
        max_queued=3,
        multi_task_changes=False,
        max_pending_reports=getattr(request, "param", 4),
    )
    try:
        await bot.say("请分别调查，独立汇报。")
        yield bot
    finally:
        await bot.manager.close()


def cities(count):
    return batch(*(dict(SEARCH, request=f"第{i}座城市的展览") for i in range(count)))


def receipts(call):
    return [
        event.args[0]["result"]
        for event in call.manager.publish_receipt.await_args_list
        if event.args[0]["type"] == "voice-task-receipt"
    ]


def started(call):
    return [item.kwargs["version"] for item in call.run.await_args_list]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2, 3, 5, 6])
async def test_reverse_native_callbacks_commit_in_model_order_or_reject_all(call, count):
    calls = cities(count)
    with call.manager.inference_scope(), call.manager.start_batch_scope(calls):
        result = [await invoke(call, item) for item in reversed(calls)][::-1]
        assert (await invoke(call, calls[-1]))["status"] == "stale_request"
    await asyncio.sleep(0)
    entries = call.registry.active_tasks()
    if count > 5:
        assert (
            result
            == [dict(status="investigation_limit_reached", available=2, queue_available=3)] * count
        )
        assert not entries and not started(call) and not call.registry.version
        return
    assert [r["investigation_ref"] for r in result] == [f"T{i + 1}" for i in range(count)]
    assert [r["execution_state"] for r in result] == [
        "running" if i < 2 else "queued" for i in range(count)
    ]
    assert [e.request for e in entries] == [item.arguments["request"] for item in calls]
    assert started(call) == list(range(1, min(count, 2) + 1))
    assert all(not e.task and not e.started_at and not e.occupies_slot for e in entries[2:])
    assert call.registry.changeable_refs() == tuple(e.ref for e in entries)


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_first", [True, False])
@pytest.mark.parametrize("interrupt", [True, False])
@pytest.mark.parametrize("call", [2, 4], indirect=True)
async def test_promotion_depends_on_free_worker_and_report_budget(call, worker_first, interrupt):
    emitted, finish = asyncio.Event(), asyncio.Event()
    call.manager.publish_receipt = AsyncMock()

    async def run(*args, version, emit, **kwargs):
        if version == 1:
            await emit(InvestigationConclusion("原报告", spoken_text="结论。"))
            emitted.set()
            await finish.wait()
        else:
            await asyncio.Event().wait()

    call.run.side_effect = run
    await send(call, cities(4))
    await asyncio.wait_for(emitted.wait(), 1)
    await call.finish_reply()
    a, b, c, d = call.registry.active_tasks()
    frame = call.out.queue_frame.await_args.args[0]
    if worker_first:
        finish.set()
        await a.task
    assert await call.out.accept_speech(frame)
    assert bool(c.task) == (worker_first and call.manager._scheduler.max_pending_reports > 2)
    assert not d.task
    audio = frame.metadata["audio_playback"]
    audio.mark_started()
    if not worker_first:
        assert a.executing and not a.reserves_report and not c.task
        finish.set()
        await a.task
    await asyncio.sleep(0)
    assert a.delivery.playback_state == "playing" and not a.executing
    assert started(call) == [1, 2, 3] and c.started_at and not c.waiting
    assert call.registry.get(a.ref) is a and not d.task
    assert receipts(call)[0]["investigation_ref"] == "T3"
    if interrupt:
        await call.interrupt()
    await call.stop_audio(frame)
    audio.mark_started()
    await call.stop_audio(frame)
    await asyncio.sleep(0)
    assert started(call) == [1, 2, 3] and not d.task
    assert call.registry.active_tasks() == (b, c, d)
    assert call.registry.history[0].ref == a.ref
    assert len(receipts(call)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("call", [2], indirect=True)
async def test_no_audio_or_interruption_before_first_frame_keeps_reservation(call, interrupt):
    async def run(*args, version, emit, **kwargs):
        if version == 2:
            await emit(InvestigationConclusion("调查结果", spoken_text="结论。"))
        else:
            await asyncio.Event().wait()

    call.run.side_effect = run
    await send(call, cities(3))
    a, b, c = call.registry.active_tasks()
    await b.task
    await call.finish_reply()
    frame = call.out.queue_frame.await_args.args[0]
    assert await call.out.accept_speech(frame)
    audio = frame.metadata["audio_playback"]
    if interrupt:
        await call.interrupt()
    await call.stop_audio(frame)
    audio.mark_started()
    await asyncio.sleep(0)
    assert not b.executing and b.reserves_report and not b.delivery.delivered
    assert c.waiting and not c.task and started(call) == [1, 2]
    call.manager.invalidate("cancel", ref=b.ref)
    await asyncio.sleep(0)
    assert started(call) == [1, 2, 3] and call.registry.active_tasks() == (a, c)


@pytest.mark.asyncio
async def test_queued_github_keeps_original_version_turn_and_verified_target(call):
    await send(call, batch(SEARCH, OTHER))
    a, b = call.registry.active_tasks()
    target = call.manager.targets[GITHUB]
    first, second = (Candidate("example/test", digit * 40, digit) for digit in "ab")
    target.present((first, second))
    await call.say("深入分析第二笔。")
    result = await send(call, batch(dict(CODE, target_ids=[second.key])))
    assert result[0]["execution_state"] == "queued"
    c = call.registry.active_tasks()[2]
    origin = c.origin_turn
    request, ref = c.request, c.ref
    assert c.targets == ((second.source, second.key),)
    await call.say("现在几点？")
    target.present((second, first))
    with patch.object(target, "validate", side_effect=AssertionError("revalidated")):
        call.manager.invalidate("cancel", ref=a.ref)
        await asyncio.gather(a.task, return_exceptions=True)
        await asyncio.sleep(0)
    assert c.origin_turn == origin and origin != call.out.current_turn
    assert c.ref == ref and c.targets == ((second.source, second.key),)
    assert call.registry.version == 3 and call.registry.active_tasks() == (b, c)
    assert call.run.await_args.args[1] == request
    assert call.run.await_args.kwargs["task_id"] == ref.task_id
    assert started(call) == [1, 2, 3]


@pytest.mark.asyncio
async def test_cancel_during_cleanup_does_not_overbook_or_let_a_new_turn_overtake(call):
    closing, release = asyncio.Event(), asyncio.Event()

    async def run(*args, version, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            if version == 1:
                closing.set()
                await release.wait()

    call.run.side_effect = run
    await send(call, cities(3))
    await asyncio.sleep(0)
    a, b, c = call.registry.active_tasks()
    try:
        assert (await call.ask("取消第三项调查", "cancel", investigation_ref="T3"))[
            "status"
        ] == "multi_task_change_disabled"
        call.manager.invalidate("cancel", ref=a.ref)
        await asyncio.wait_for(closing.wait(), 1)
        assert (await call.start(WEB))["execution_state"] == "queued"
        assert started(call) == [1, 2] and not c.task
    finally:
        release.set()
    await asyncio.gather(a.task, return_exceptions=True)
    await asyncio.sleep(0)
    assert started(call) == [1, 2, 3]
    assert call.registry.active_tasks()[-1].waiting


@pytest.mark.asyncio
async def test_both_workers_exit_and_multiple_queued_starts_keep_fifo(call):
    release = asyncio.Event()

    async def run(*args, version, **kwargs):
        if version <= 2:
            await release.wait()  # no submitted report, both slots can be reused
        else:
            await asyncio.Event().wait()

    call.run.side_effect = run
    await send(call, cities(5))
    a, b, c, d, e = call.registry.active_tasks()
    release.set()
    await asyncio.gather(a.task, b.task)
    await asyncio.sleep(0)
    assert started(call) == [1, 2, 3, 4]
    assert call.registry.active_tasks() == (c, d, e)
    assert not e.task and all(x.occupies_slot for x in (c, d))
    assert [r.reason for r in call.registry.history] == ["failed", "failed"]


@pytest.mark.asyncio
async def test_cancel_queued_target_does_not_start_it_or_reuse_its_number():
    bot = Conversation(parallel_starts=True, max_queued=2)
    try:
        await bot.say("请分别调查。")
        await send(bot, cities(4))
        a, b, c, d = bot.registry.active_tasks()
        result = await bot.ask("取消第三项调查", "cancel", investigation_ref="T3")
        assert result["status"] == "cancelled"
        assert not bot.registry.is_active(c.ref) and not bot.registry.history[-1].started_at
        bot.front.cancel_task.assert_not_called()
        assert (await bot.start(WEB))["investigation_ref"] == "T5"
        bot.manager.invalidate("cancel", ref=b.ref)
        await asyncio.gather(b.task, return_exceptions=True)
        await asyncio.sleep(0)
        assert started(bot) == [1, 2, 4]
        assert bot.registry.active_tasks()[:2] == (a, d)
    finally:
        await bot.manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["register", "schedule"])
async def test_admission_rollback_leaves_no_waiter_or_busy_worker(call, failure):
    original = call.front.create_task

    def create(work, name):
        if failure == "schedule" and name == "investigation-2":
            raise RuntimeError
        return original(work, name)

    call.front.create_task = create
    with patch.object(call.registry, "register_batch", side_effect=RuntimeError):
        results = await send(call, cities(5))
    await asyncio.sleep(0)
    assert {result["status"] for result in results} == {"start_failed"}
    assert not call.registry.version and not call.registry.active_tasks() and not started(call)
    call.front.create_task = original
    await call.say("重试。")
    assert [r["investigation_ref"] for r in await send(call, cities(3))] == ["T1", "T2", "T3"]


@pytest.mark.asyncio
async def test_promoted_worker_setup_failure_advances_fifo_without_losing_siblings(call):
    await send(call, cities(4))
    a, b, c, d = call.registry.active_tasks()
    original = call.front.create_task
    call.manager.publish_receipt = AsyncMock()

    def create(work, name):
        if name == "investigation-3":
            raise RuntimeError("scheduler unavailable")
        return original(work, name)

    call.front.create_task = create
    call.manager.invalidate("cancel", ref=a.ref)
    await asyncio.gather(a.task, return_exceptions=True)
    await asyncio.sleep(0)
    assert call.registry.active_tasks() == (b, d) and not c.task
    assert call.registry.history[-1].reason == "failed"
    assert started(call) == [1, 2, 4]
    assert [r["status"] for r in receipts(call)] == ["start_failed", "started"]


@pytest.mark.asyncio
async def test_disconnect_while_exit_callback_is_pending_never_wakes_waiters(call):
    await send(call, cities(5))
    await asyncio.sleep(0)
    a, b, *waiting = call.registry.active_tasks()
    a.task.cancel()
    await call.manager.close()
    await call.manager.close()
    assert a.task.done() and b.task.done()
    assert call.registry.closed and not call.registry.active_tasks() and not call.registry.history
    assert started(call) == [1, 2] and all(
        not entry.task and not entry.waiting for entry in waiting
    )


@pytest.mark.asyncio
async def test_five_admissions_drain_in_fifo_with_one_output_channel(call):
    """Even a fast promoted worker must wait for the previous voice to stop."""
    release = {i: asyncio.Event() for i in range(1, 6)}
    live = set()
    reports = asyncio.Queue()
    call.out.queue_frame.side_effect = reports.put

    async def run(*args, version, emit, **kwargs):
        live.add(version)
        assert len(live) <= 2
        await release[version].wait()
        await emit(InvestigationConclusion(f"调查{version}", spoken_text=f"结论{version}。"))
        live.remove(version)

    call.run.side_effect = run
    await send(call, cities(5))
    await call.finish_reply()
    entries = {e.version: e for e in call.registry.active_tasks()}
    order = [2, 3, 1, 5, 4]
    prior = None
    for version in order:
        release[version].set()
        await entries[version].task
        frame = await asyncio.wait_for(reports.get(), 1)
        assert frame.ref == entries[version].ref
        if prior:
            assert not await call.out.accept_speech(frame)
            assert reports.empty()
            await call.stop_audio(prior)
            assert await asyncio.wait_for(reports.get(), 1) is frame
        assert await call.out.accept_speech(frame)
        frame.metadata["audio_playback"].mark_started()
        await asyncio.sleep(0)
        assert sum(e.executing for e in call.registry.active_tasks()) <= 2
        assert sum(e.reserves_report for e in call.registry.active_tasks()) <= 4
        prior = frame
    await call.stop_audio(prior)
    assert started(call) == [1, 2, 3, 4, 5]
    assert not live and not call.registry.active_tasks() and reports.empty()
    assert [item.ref.version for item in call.registry.history] == order
    assert all(item.delivered_attempt and item.started_at for item in call.registry.history)


@pytest.mark.asyncio
async def test_waiting_does_not_authorize_early_report_or_block_current_deliveries(call):
    from examples.voice.volcengine_investigations import InvestigationResultFrame

    await send(call, cities(3))
    await call.finish_reply()
    entry = call.registry.active_tasks()[-1]
    frame = InvestigationResultFrame(
        messages=[],
        version=entry.version,
        task_id=entry.task_id,
        origin_turn=entry.origin_turn,
        spoken_text="不应出现。",
    )
    call.registry.mark_submitted(entry.ref, "提前返回")
    assert not await call.out.accept_speech(frame)
    assert not entry.result and not entry.delivery.pending_result and entry.waiting
    target = call.manager.targets[GITHUB]
    first, second = (Candidate("example/test", digit * 40, digit) for digit in "ab")
    target.present((first, second))
    await call.say("分析第二笔。")
    invalid = await send(call, batch(dict(CODE, target_ids=[first.key])))
    assert invalid[0]["status"] == "investigation_target_required"
    assert not target.pending and call.registry.version == 3


@pytest.mark.asyncio
async def test_full_replacement_never_jumps_the_queue_or_invalidates_original():
    bot = Conversation(parallel_starts=True, max_queued=2)
    try:
        await bot.say("请分别调查。")
        await send(bot, cities(3))
        before = bot.registry.active_tasks()
        for n in (1, 3):
            response = await bot.ask(
                f"将T{n}改查上海",
                "replace",
                investigation_ref=f"T{n}",
                task_type=WEB,
                request="调查上海",
            )
            assert response["status"] == "investigation_limit_reached"
            assert bot.registry.active_tasks() == before and bot.registry.version == 3
        assert not bot.registry.history and started(bot) == [1, 2]
    finally:
        await bot.manager.close()
