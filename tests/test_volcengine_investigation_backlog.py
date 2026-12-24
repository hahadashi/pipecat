#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Cross the worker, FIFO, foreground and audio boundaries with controlled events."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from examples.voice.volcengine_investigation_harness import InvestigationConclusion
from examples.voice.volcengine_investigation_routing import investigation_report_capacity
from tests.test_volcengine_admission import WEB
from tests.test_volcengine_investigation_queue import cities, started
from tests.test_volcengine_multi_start import CODE, SEARCH, batch, send
from tests.test_volcengine_multi_task_routing import Conversation

KEY = "VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS"


def test_default_and_configured_reservations():
    assert investigation_report_capacity({}) == investigation_report_capacity({KEY: " "}) == 4
    assert investigation_report_capacity({KEY: " 1 "}) == 1
    assert investigation_report_capacity({KEY: "12"}) == 12


@pytest.mark.parametrize("value", ["0", "-1", "one", "1.5", "+1", "２"])
def test_invalid_report_limit(value):
    with pytest.raises(ValueError, match=KEY):
        investigation_report_capacity({KEY: value})


async def conclude(*args, version, emit, **kwargs):
    await emit(InvestigationConclusion(f"调查{version}", spoken_text=f"结论{version}。"))


@pytest_asyncio.fixture
async def bot(request):
    call = Conversation(parallel_starts=True, **getattr(request, "param", {"max_queued": 3}))
    call.run.side_effect = conclude
    call.manager.publish_receipt = AsyncMock()
    try:
        await call.say("请分开调查并逐项汇报。")
        yield call
    finally:
        await call.manager.close()


def statuses(bot):
    return [
        event.args[0]
        for event in bot.manager.publish_receipt.await_args_list
        if event.args[0]["type"] == "voice-investigation-state"
    ]


async def drain_workers(bot):
    """Wait for each promotion and exit callback, without releasing any audio."""
    async with asyncio.timeout(2):
        while running := [e.task for e in bot.registry.active_tasks() if e.executing]:
            await asyncio.gather(*running)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_four_unheard_reports_throttle_the_fifth_then_one_first_frame_wakes_one(bot):
    await send(bot, cities(5))
    await drain_workers(bot)
    first, *_, fifth = bot.registry.active_tasks()
    assert started(bot) == [1, 2, 3, 4] and fifth.waiting
    assert not bot.registry.history
    assert statuses(bot)[-1] == {
        "type": "voice-investigation-state",
        "running": [],
        "waiting": ["T5"],
        "pending": ["T1", "T2", "T3", "T4"],
        "playing": [],
        "paused": [],
        "stopping": 0,
        "report_limited": True,
    }
    state = bot.manager.routing_state()
    assert "执行空位 2" in state and "可用名额 0" in state
    assert "已完成待汇报 4 项" in state and "4/4" in state and "尚未启动" in state
    assert "正在执行。" not in state and "第0座城市" not in state
    await bot.finish_reply()
    frame = bot.out.queue_frame.await_args_list[0].args[0]
    assert frame.ref == first.ref and await bot.out.accept_speech(frame)
    assert not fifth.task
    playback = frame.metadata["audio_playback"]
    playback.mark_started()
    await drain_workers(bot)
    assert started(bot) == [1, 2, 3, 4, 5]
    assert statuses(bot)[-1]["pending"] == ["T2", "T3", "T4", "T5"]
    assert statuses(bot)[-1]["playing"] == ["T1"]
    assert bot.registry.get(first.ref) is first
    assert not await bot.out.accept_speech(bot.out.queue_frame.await_args_list[1].args[0])
    await bot.stop_audio(frame)
    await bot.stop_audio(frame)
    playback.mark_started()
    assert len(bot.registry.history) == 1 and bot.registry.history[0].ref == first.ref
    assert not bot.manager._scheduler.capacity().immediate


@pytest.mark.asyncio
@pytest.mark.parametrize("bot", [{"max_queued": 0}, {"max_queued": 1}], indirect=True)
async def test_full_budget_rejects_whole_batch_with_accurate_feedback(bot):
    for n in range(2):
        if n:
            await bot.say("保留原来的，另外再独立查两项。")
        assert all(r["status"] == "delegated" for r in await send(bot, batch(CODE, SEARCH)))
        await drain_workers(bot)
    assert started(bot) == [1, 2, 3, 4]
    await bot.say("再查两项。")
    calls = cities(2)
    results = await send(bot, calls)
    assert all(
        r["status"] == "investigation_limit_reached"
        and r["reason"] == "report_backlog"
        and r["available"] == 0
        for r in results
    )
    assert bot.registry.version == 4 and not bot.registry.history
    messages = [
        dict(role="tool", tool_call_id=item.tool_call_id, content=json.dumps(result))
        for item, result in zip(calls, results, strict=True)
    ]
    with bot.manager.inference_scope():
        text = bot.manager.take_batch_reply(SimpleNamespace(get_messages=lambda: messages))
    assert "待汇报" in text and "已启动" not in text
    if bot.manager.max_queued:
        assert "再受理 1 项" in text
        assert (await bot.start(WEB))["execution_state"] == "queued"
        assert not bot.registry.active_tasks()[-1].task
    else:
        assert "没有受理" in text
        assert (await bot.start(WEB))["reason"] == "report_backlog"


@pytest.mark.asyncio
@pytest.mark.parametrize("bot", [{"max_pending_reports": 1, "max_queued": 2}], indirect=True)
async def test_paused_audio_holds_budget_until_valid_retry_and_cancel_releases_next(bot):
    await send(bot, cities(3))
    a, b, c = bot.registry.active_tasks()
    await drain_workers(bot)
    await bot.finish_reply()
    for _ in range(2):
        frame = bot.out.queue_frame.await_args.args[0]
        assert await bot.out.accept_speech(frame)
        await bot.stop_audio(frame)
        await bot.interrupt()
        await bot.finish_reply()
    await asyncio.sleep(0)
    assert a.delivery.paused and statuses(bot)[-1]["paused"] == ["T1"]
    assert started(bot) == [1] and not a.executing and b.waiting
    assert "暂停自动重试" in bot.manager.routing_state()
    assert "重播还是放弃" not in bot.manager.routing_state()
    result = await bot.ask("重播第一项调查。", "retry_delivery", investigation_ref="T1")
    assert result["status"] == "delivery_retry_scheduled"
    await bot.finish_reply()
    retry = bot.out.queue_frame.await_args.args[0]
    assert retry.retry and await bot.out.accept_speech(retry)
    frame.metadata["audio_playback"].mark_started()
    assert not b.task
    retry.metadata["audio_playback"].mark_started()
    await drain_workers(bot)
    assert started(bot) == [1, 2] and c.waiting
    assert (await bot.ask("取消第二项调查。", "cancel", investigation_ref="T2"))[
        "status"
    ] == "cancelled"
    await drain_workers(bot)
    assert started(bot) == [1, 2, 3] and bot.registry.get(c.ref) is c
    assert not bot.registry.is_active(b.ref) and statuses(bot)[-1]["pending"] == ["T3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bot", [{"max_pending_reports": 1}], indirect=True)
async def test_replace_can_reuse_own_reservation_but_stale_events_cannot_free_it(bot):
    await send(bot, cities(1))
    await drain_workers(bot)
    old = bot.out.queue_frame.await_args.args[0]
    result = await bot.ask(
        "将T1改查上海", "replace", investigation_ref="T1", task_type=WEB, request="调查上海"
    )
    assert result["investigation_ref"] == "T2"
    await drain_workers(bot)
    assert not await bot.out.accept_speech(old)
    assert (await bot.start(WEB))["reason"] == "report_backlog"
    assert started(bot) == [1, 2] and statuses(bot)[-1]["pending"] == ["T2"]


@pytest.mark.asyncio
async def test_stalled_display_coalesces_without_delaying_replenishment(bot):
    entered, resume = asyncio.Event(), asyncio.Event()
    snapshots = []

    async def display(payload):
        if payload["type"] == "voice-investigation-state":
            snapshots.append(payload)
            entered.set()
            await resume.wait()

    bot.manager.publish_receipt = display
    try:
        await send(bot, cities(5))
        await asyncio.wait_for(entered.wait(), 1)
        await drain_workers(bot)
        assert len(snapshots) == 1 and started(bot) == [1, 2, 3, 4]
        bot.manager.invalidate("cancel", ref=bot.registry.active_tasks()[1].ref)
        await drain_workers(bot)
        assert started(bot) == [1, 2, 3, 4, 5]
    finally:
        resume.set()
    await asyncio.sleep(0)
    assert len(snapshots) == 2 and snapshots[-1]["pending"] == ["T1", "T3", "T4", "T5"]
    assert "城市" not in str(snapshots)
