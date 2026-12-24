#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Same-completion admission boundaries with real native delegate handlers and no provider."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from openai.types.chat import ChatCompletionChunk

from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigation_routing import multi_start_enabled
from examples.voice.volcengine_multi_start import route_starts
from examples.voice.volcengine_target_context import Candidate
from tests.test_volcengine_admission import GITHUB, WEB
from tests.test_volcengine_multi_task_routing import Conversation

KEY = "VOLCENGINE_MULTI_START_MODE"
CODE = dict(operation="start", task_type=GITHUB, request="分析 example/test 的最新提交")
SEARCH = dict(operation="start", task_type=WEB, request="调研语音合成")
OTHER = dict(operation="start", task_type=WEB, request="调研语音识别")


@pytest.mark.parametrize("mode", ["", "off", "parallel"])
def test_opt_in(mode):
    assert multi_start_enabled({KEY: mode}, capacity=2, confirmation="off") == (mode == "parallel")
    assert not multi_start_enabled({}, capacity=2, confirmation="off")


@pytest.mark.parametrize(
    "mode,capacity,confirmation",
    [("on", 2, "off"), ("parallel", 1, "off"), ("parallel", 2, "single")],
)
def test_conflicting_modes(mode, capacity, confirmation):
    with pytest.raises(ValueError, match=KEY):
        multi_start_enabled({KEY: mode}, capacity=capacity, confirmation=confirmation)


def test_pair_reservations_publish_together_or_not_at_all():
    reg = InvestigationRegistry()
    first, second = reg.prepare_pair(((WEB, "a"), (WEB, "b")), origin_turn=1)
    assert not reg.active_tasks() and reg.version == 0
    with pytest.raises(ValueError):
        reg.register_pair(second, first)
    assert not reg.active_tasks() and reg.version == 0
    reg.register_pair(first, second)
    with pytest.raises(ValueError):
        reg.register_pair(first, second)
    assert reg.active_tasks() == (first, second)
    assert reg.version == 2


@pytest_asyncio.fixture
async def session():
    bot = Conversation(parallel_starts=True, multi_task_changes=False)
    try:
        await bot.say("请独立分析两个目标，分别汇报。")
        yield bot
    finally:
        await bot.manager.close()


def pair(a=CODE, b=SEARCH):
    return [
        NS(function_name="delegate", tool_call_id=key, arguments=args)
        for key, args in (("a", a), ("b", b))
    ]


async def invoke(bot, call):
    result = AsyncMock()
    await bot.schema.handler(
        NS(
            arguments=call.arguments,
            tool_call_id=call.tool_call_id,
            pipeline_worker=None,
            result_callback=result,
        )
    )
    result.assert_awaited_once()
    return result.await_args.args[0]


async def send(bot, calls):
    with bot.manager.inference_scope(), bot.manager.start_pair_scope(calls):
        return await asyncio.gather(*(invoke(bot, c) for c in calls))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "a,b", [(CODE, SEARCH), (SEARCH, OTHER), (CODE, dict(CODE, request="分析 example/second 提交"))]
)
async def test_reverse_callback_order_replay_and_versions(session, a, b):
    calls = pair(a, b)
    with session.manager.inference_scope(), session.manager.start_pair_scope(calls):
        rev = await invoke(session, calls[1])
        assert rev["investigation_ref"] == "T2"
        assert (await invoke(session, calls[0]))["investigation_ref"] == "T1"
        assert (await invoke(session, calls[1]))["status"] == "stale_request"
    assert session.manager.action_completed
    assert [e.request for e in session.registry.active_tasks()] == [a["request"], b["request"]]
    assert [e.version for e in session.registry.active_tasks()] == [1, 2]
    assert len({e.origin_turn for e in session.registry.active_tasks()}) == 1
    assert len({e.task_id for e in session.registry.active_tasks()}) == 2
    assert [r["status"] for r in await send(session, calls)] == ["stale_request"] * 2
    await asyncio.sleep(0)
    assert session.run.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other,reason",
    [
        (dict(SEARCH, request="  调研语音合成  "), "duplicate_request"),
        (dict(CODE, task_type="missing"), "invalid_operation_or_request"),
        (dict(CODE, operation="cancel"), "invalid_operation_or_request"),
        (dict(CODE, investigation_ref="T1"), "invalid_operation_or_request"),
        (dict(CODE, request=" "), "invalid_operation_or_request"),
        (dict(CODE, target_ids="bad"), "invalid_operation_or_request"),
        (dict(CODE, target_ids=["abcd123"]), "investigation_target_required"),
        (dict(CODE, selection_type="reference"), "investigation_target_required"),
        (dict(CODE, response_format=""), "invalid_operation_or_request"),
    ],
)
async def test_invalid_sibling_no_partial_commit(session, other, reason):
    result = await send(session, pair(SEARCH, other))
    assert [r["status"] for r in result] == [reason] * 2
    assert not session.registry.active_tasks() and session.registry.version == 0
    session.run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["open", "new", "close", "candidates"])
async def test_pair_rechecks_origin_at_first_callback(session, action):
    calls = pair()
    with session.manager.inference_scope(), session.manager.start_pair_scope(calls):
        if action == "new":
            await session.say("不用了。")
        elif action == "open":
            session.out.start_user_input()
        elif action == "close":
            await session.manager.close()
        else:
            session.manager.targets[GITHUB].present(
                (Candidate("example/test", "a" * 40, "改变候选"),)
            )
        assert [(await invoke(session, c))["status"] for c in calls] == ["stale_request"] * 2
    assert session.registry.version == 0


@pytest.mark.asyncio
async def test_interruption_after_acceptance_does_not_create_or_replay(session):
    calls = pair()
    with session.manager.inference_scope(), session.manager.start_pair_scope(calls):
        assert (await invoke(session, calls[0]))["investigation_ref"] == "T1"
        await session.say("现在几点？")
        assert (await invoke(session, calls[1]))["investigation_ref"] == "T2"
    with session.manager.inference_scope():
        assert session.manager.take_pair_reply(session.out._context) is None
    assert len(session.registry.active_tasks()) == 2


@pytest.mark.asyncio
async def test_rejected_selection_does_not_rebind_live_candidates(session):
    target = session.manager.targets[GITHUB]
    a = Candidate("example/test", "a" * 40, "one")
    b = Candidate("example/test", "b" * 40, "two")
    target.present((a, b))
    await session.say("深入分析第二笔，另做一个网页调查。")
    before = target.snapshot()
    result = await send(session, pair(SEARCH, dict(CODE, target_ids=[a.key])))
    assert result[0]["status"] == "investigation_target_required"
    assert target.snapshot() == before and not target.ask_now
    assert not session.registry.active_tasks()
    await session.say("深入分析第二笔，另做一个网页调查。")
    result = await send(session, pair(SEARCH, dict(CODE, target_ids=[b.key])))
    assert result[0]["status"] == "delegated"
    assert session.registry.active_tasks()[1].targets == ((b.source, b.key),)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["schedule", "register"])
async def test_failed_setup_leaves_no_worker_or_spent_number(session, failure):
    tasks = []
    create = session.front.create_task

    def stage(work, name):
        if failure == "schedule" and tasks:
            raise RuntimeError("scheduler unavailable")
        tasks.append(create(work, name))
        return tasks[-1]

    register = session.registry.register_pair

    def publish(*args):
        if failure == "register":
            raise ValueError("registration failed")
        register(*args)

    with (
        patch.object(session.front, "create_task", stage),
        patch.object(session.registry, "register_pair", publish),
    ):
        assert [r["status"] for r in await send(session, pair())] == ["start_failed"] * 2
    await asyncio.gather(*tasks, return_exceptions=True)
    assert all(t.cancelled() for t in tasks)
    assert not session.registry.active_tasks() and not session.registry.history
    assert session.registry.version == 0
    session.run.assert_not_called()
    await session.say("重新查两项。")
    assert [r["version"] for r in await send(session, pair())] == [1, 2]


def delta(*calls, text=None, finish=None, identifier="resp"):
    return ChatCompletionChunk(
        id=identifier,
        created=1,
        model="test",
        object="chat.completion.chunk",
        choices=[
            dict(index=0, finish_reason=finish, delta=dict(tool_calls=list(calls), content=text))
        ],
    )


def tool(index, args, name="delegate", identifier=None):
    return dict(
        index=index, id=identifier or f"id-{index}", function=dict(name=name, arguments=args)
    )


async def stream(chunks):
    for chunk in chunks:
        yield chunk


@pytest.mark.asyncio
@pytest.mark.parametrize("interleaved", [False, True])
async def test_normalize_raw_provider_chunks(session, interleaved):
    a, b = json.dumps(CODE), json.dumps(SEARCH)
    chunks = [delta(text="已经开始了。")]
    if interleaved:
        chunks.extend(
            [
                delta(tool(1, b[:7])),
                delta(tool(0, a[:7])),
                delta(tool(1, b[7:], None)),
                delta(tool(0, a[7:], None)),
            ]
        )
    else:
        chunks.append(delta(tool(0, a), tool(1, b)))
    chunks.append(delta(finish="tool_calls"))
    with session.manager.inference_scope():
        out = [part async for part in route_starts(stream(chunks), session.manager)]
    assert len(out) == 2 and not any(c.choices[0].delta.content for c in out)
    assert [c.choices[0].delta.tool_calls[0].function.arguments for c in out] == [a, b]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        "duplicate_id",
        "damaged",
        "same_key",
        "mixed",
        "excess",
        "truncated",
        "eof",
        "protocol",
        "response",
        "gap",
    ],
)
async def test_never_salvage_a_valid_prefix(session, bad):
    second = tool(1, json.dumps(SEARCH))
    if bad == "duplicate_id":
        second["id"] = "id-0"
    if bad == "damaged":
        second["function"]["arguments"] = "{"
    if bad == "same_key":
        second["function"]["arguments"] = '{"operation":"cancel","operation":"start"}'
    if bad == "mixed":
        second["function"]["name"] = "get_current_time"
    if bad == "gap":
        second["index"] = 2
    chunks = [
        delta(text="<｜DSML｜" if bad == "protocol" else "都已经受理"),
        delta(tool(0, json.dumps(CODE))),
        delta(second, identifier="other" if bad == "response" else "resp"),
    ]
    if bad == "excess":
        chunks.append(delta(tool(2, json.dumps(OTHER))))
    if bad != "eof":
        chunks.append(delta(finish="length" if bad == "truncated" else "tool_calls"))
    with session.manager.inference_scope():
        out = [part async for part in route_starts(stream(chunks), session.manager)]
    assert len(out) == 1
    assert "没能确认" in out[0].choices[0].delta.content
    assert not out[0].choices[0].delta.tool_calls
    assert session.registry.version == 0
    assert session.manager.action_completed


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [1, 2])
async def test_both_workers_run_and_delivery_waits_for_channel(session, first):
    from examples.voice.volcengine_investigation_harness import InvestigationConclusion
    from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
    from tests.volcengine_frames import output_frame

    entered = asyncio.Queue()
    release = {v: asyncio.Event() for v in (1, 2)}

    async def run(*args, version, emit, **kwargs):
        assert len(session.registry.active_tasks()) == 2
        entered.put_nowait(version)
        await release[version].wait()
        await emit(InvestigationConclusion(f"结论{version}", spoken_text=f"汇报{version}。"))

    session.run.side_effect = run
    await send(session, pair())
    assert {await asyncio.wait_for(entered.get(), 1) for _ in range(2)} == {1, 2}
    await session.finish_reply()
    await output_frame(session.out, BotStartedSpeakingFrame())
    entries = session.registry.active_tasks()
    for version in (first, 3 - first):
        release[version].set()
        await entries[version - 1].task
    reports = [a.args[0] for a in session.out.queue_frame.await_args_list]
    assert [r.ref.version for r in reports] == [first, 3 - first]
    session.out.queue_frame.reset_mock()
    for report in reports:
        await output_frame(session.out, report)
    assert not session.out.queue_frame.await_count
    await output_frame(session.out, BotStoppedSpeakingFrame())
    for n, report in enumerate(reports, 1):
        assert session.out.queue_frame.await_count == n
        assert session.out.queue_frame.await_args.args[0].ref == report.ref
        await output_frame(session.out, report)
        assert await session.out.accept_speech(report)
        report.metadata["audio_playback"].mark_started()
        await session.stop_audio(report)
    assert [entry.ref.version for entry in session.registry.history] == [first, 3 - first]
    assert not session.registry.active_tasks()
