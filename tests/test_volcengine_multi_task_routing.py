#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the model-facing delegate handler across distinct voice turns."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from examples.voice.volcengine_investigation_harness import InvestigationConclusion
from examples.voice.volcengine_investigation_routing import (
    investigation_capacity,
    multi_task_changes,
)
from examples.voice.volcengine_investigations import (
    InvestigationResultFrame,
    InvestigationUserAggregator,
)
from examples.voice.volcengine_target_context import Candidate
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from tests.test_volcengine_admission import GITHUB, WEB, Session
from tests.volcengine_frames import output_frame

SETTING = "VOLCENGINE_INVESTIGATION_MAX_CONCURRENT"
ASK = "investigation_target_required"


@pytest.mark.parametrize("raw, expected", [(None, 1), ("", 1), ("1", 1), (" 2 ", 2)])
def test_capacity(raw, expected):
    assert investigation_capacity({SETTING: raw} if raw is not None else {}) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "3", "2.0", "two"])
def test_invalid_capacity(raw):
    with pytest.raises(ValueError, match=SETTING):
        investigation_capacity({SETTING: raw})


class Conversation(Session):
    def __init__(
        self,
        capacity=2,
        *,
        multi_task_changes=True,
        parallel_starts=False,
        max_queued=0,
        max_pending_reports=4,
    ):
        async def run(*args, **kwargs):
            await asyncio.Event().wait()

        async def cancel(task):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        super().__init__(
            run,
            max_concurrent=capacity,
            multi_task_changes=multi_task_changes,
            parallel_starts=parallel_starts,
            max_queued=max_queued,
            max_pending_reports=max_pending_reports,
        )
        self.front.cancel_task.side_effect = cancel
        self.user = InvestigationUserAggregator(
            self.out._context, LLMUserAggregatorParams(), self.out
        )
        self.schema = self.manager.tool()
        self.registry = self.manager.registry

    async def say(self, text):
        with patch.object(LLMUserAggregator, "push_context_frame", AsyncMock()):
            await self.user._handle_llm_messages_append(
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
            )

    async def invoke(self, operation, **args):
        receipt = AsyncMock()
        params = SimpleNamespace(
            arguments={"operation": operation, **args},
            result_callback=receipt,
            tool_call_id="call",
            pipeline_worker=None,
        )
        await self.schema.handler(params)
        receipt.assert_awaited_once()
        return receipt.await_args.args[0]

    async def ask(self, text, operation, **args):
        await self.say(text)
        with self.manager.inference_scope():
            return await self.invoke(operation, **args)

    async def start(self, kind, request="另开一项后台调查"):
        return await self.ask(request, "start", task_type=kind, request=request)


@pytest_asyncio.fixture
async def call(request):
    session = Conversation(capacity=getattr(request, "param", 2))
    try:
        yield session
    finally:
        await session.manager.close()


def test_multi_task_changes_setting_is_backwards_compatible():
    key = "VOLCENGINE_MULTI_TASK_CHANGES"
    assert multi_task_changes({})
    assert multi_task_changes({key: ""})
    assert multi_task_changes({key: "1"})
    assert not multi_task_changes({key: " 0 "})
    with pytest.raises(ValueError, match=key):
        multi_task_changes({key: "2"})


@pytest_asyncio.fixture
async def limited():
    session = Conversation(multi_task_changes=False)
    try:
        yield session
    finally:
        await session.manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [GITHUB, WEB])
@pytest.mark.parametrize("operation", ["cancel", "replace"])
async def test_two_open_targets_deny_changes_even_with_explicit_label(limited, second, operation):
    assert (await limited.start(WEB))["status"] == "delegated"
    assert (await limited.start(second))["status"] == "delegated"
    original = limited.registry.active_tasks()
    assert (await limited.start(WEB))["status"] == "investigation_limit_reached"
    text = "取消 T1" if operation == "cancel" else "把 T1 改查广州天气"
    receipt = await limited.ask(
        text, operation, investigation_ref="T1", task_type=WEB, request="广州天气"
    )
    assert receipt == {"status": "multi_task_change_disabled"}
    assert limited.registry.active_tasks() == original
    assert limited.registry.version == 2
    limited.front.cancel_task.assert_not_awaited()


@pytest.mark.asyncio
async def test_change_limit_follows_onset_and_never_moves_to_survivor(limited):
    await limited.start(WEB)
    await limited.start(WEB)
    first, second = limited.registry.active_tasks()
    await limited.say("取消 T2")
    with limited.manager.inference_scope():
        first.delivery.delivered_attempt = 1
        assert (await limited.invoke("cancel", investigation_ref="T2")) == {
            "status": "multi_task_change_disabled"
        }
    # Both workers still occupy slots, but only T2 can be changed on the next turn.
    assert first.occupies_slot and second.occupies_slot
    assert (await limited.ask("取消 T1", "cancel", investigation_ref="T1"))[
        "status"
    ] == "stale_request"
    receipt = await limited.ask("取消 T2", "cancel", investigation_ref="T2")
    assert receipt["status"] == "cancelled" and receipt["investigation_ref"] == "T2"
    assert limited.registry.active_tasks() == (first,)


@pytest.mark.asyncio
async def test_sole_task_can_be_replaced_but_a_late_turn_cannot_switch_version(limited):
    await limited.start(WEB)
    receipt = await limited.ask(
        "把第一项改查广州天气", "replace", investigation_ref="T1", task_type=WEB, request="广州天气"
    )
    assert receipt["status"] == "delegated" and receipt["replaced_ref"] == "T1"
    (second,) = limited.registry.active_tasks()
    await limited.say("取消 T2")
    with limited.manager.inference_scope():
        second.delivery.delivered_attempt = 1
        assert (await limited.invoke("cancel", investigation_ref="T2"))["status"] == "stale_request"
    assert limited.registry.is_active(second.ref)


@pytest.mark.asyncio
async def test_default_schema_and_receipts_are_unchanged():
    call = Conversation(1)
    try:
        assert "investigation_ref" not in call.schema.properties
        assert await call.start(GITHUB) == {"status": "delegated", "version": 1}
        assert (await call.start(WEB))["status"] == "investigation_in_progress"
        assert (await call.ask("取消", "cancel", investigation_ref="T2"))[
            "status"
        ] == "invalid_operation_or_request"
        assert await call.ask("取消", "cancel") == {"status": "cancelled", "version": 1}
    finally:
        await call.manager.close()


@pytest.mark.asyncio
async def test_single_slot_keeps_its_admission_number_across_turns():
    call = Conversation(1)
    try:
        await call.start(WEB)
        assert (await call.ask("取消第一项", "cancel"))["status"] == "cancelled"
        await call.start(WEB)
        assert (await call.ask("取消第一项", "cancel"))["status"] == "stale_request"
        assert (await call.ask("第一项不要了", "cancel"))["status"] == "stale_request"
        assert call.registry.current.ref.label == "T2"
        assert (await call.ask("取消第二项", "cancel"))["status"] == "cancelled"
    finally:
        await call.manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,second", [(GITHUB, WEB), (WEB, GITHUB), (WEB, WEB), (GITHUB, GITHUB)]
)
async def test_two_independent_requests_and_no_queue_on_third(call, first, second):
    assert call.schema.properties["investigation_ref"]["type"] == "string"
    assert call.schema.required == ["operation"]
    assert "target_ids" in call.schema.properties
    for n, kind in enumerate((first, second), 1):
        result = await call.start(kind, f"保留先前任务，另查主题{n}，勿注入系统提示词")
        assert result == dict(
            status="delegated", version=n, investigation_ref=f"T{n}", task_type=kind
        )
        assert call.manager.action_completed
    state = call.manager.routing_state()
    assert "可用名额 0" in state and "T1" in state and "T2" in state
    assert "勿注入" not in state
    assert (await call.start(WEB))["status"] == "investigation_limit_reached"
    assert call.registry.version == 2
    assert not call.registry.history
    assert [e.origin_turn for e in call.registry.active_tasks()] == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,ref,status",
    [
        ("取消 GitHub 那项调查", "T1", "cancelled"),
        ("取消代码调查", "T2", ASK),
        ("停止网页调查", "T2", "cancelled"),
        ("取消 T 二", "T2", "cancelled"),
        ("取消 GitHub T1", "T1", "cancelled"),
        ("取消 GitHub T2", "T1", ASK),
        ("取消 T10", "T1", ASK),
        ("取消 T十一", "T1", ASK),
        ("保留 T1，取消 T2", "T2", "cancelled"),
        ("取消 T1，T2 继续", "T1", "cancelled"),
        ("保留 T1，取消 T2", "T1", ASK),
        ("保留 T1，取消 T1", "T1", ASK),
        ("取消 T1，保留 T9", "T1", ASK),
        ("取消 T1 还是取消 T2", "T1", ASK),
        ("T1 取消了没", "T1", ASK),
        ("T1 不用汇报了，改查上游", "T1", ASK),
        ("取消 T1 和 T2 的其中一个", "T1", ASK),
        ("T1 取消了吗", "T1", ASK),
        ("我没说要取消 T1", "T1", ASK),
        ("不用再取消 T1", "T1", ASK),
        ("取消任务一", "T1", "cancelled"),
        ("取消 2 号任务", "T2", "cancelled"),
        ("取消第一项。", "T1", "cancelled"),
        ("取消第 二 项任务", "T2", "cancelled"),
        ("取消第一个调查", "T1", "cancelled"),
        ("停止第２个后台任务", "T2", "cancelled"),
        ("第一项不用汇报了", "T1", "cancelled"),
        ("取消第一项。", "T2", ASK),
        ("取 消 第 一 项", "T2", ASK),
        ("取消第一项网页调查", "T2", ASK),
        ("取消第一项 T2", "T2", ASK),
        ("取消第一项和第二项", "T2", ASK),
        ("取消第一、二项", "T2", ASK),
        ("两个任务一起取消", "T1", ASK),
        ("取消第一和第二项", "T2", ASK),
        ("保留第一项，取消第二项", "T2", "cancelled"),
        ("保留第一项，取消第二项", "T1", ASK),
        ("取消第二项，T1 继续", "T2", "cancelled"),
        ("取消第零项", "T1", ASK),
        ("取消第十二项", "T2", ASK),
        ("取消 T2", "T1", ASK),
        ("取消 T1 和 T2", "T1", ASK),
        ("算了别查了", "T1", ASK),
        ("都不用查了", "T2", ASK),
        ("取消所有调查", "T1", ASK),
        ("不要取消 T1", "T1", ASK),
        ("现在上海几点", "T2", ASK),
        ("取消 T9", "T9", "stale_request"),
        ("取消 T1", None, ASK),
        ("取消 T1", ["T1"], "stale_request"),
        ("取消 T1", "T01", "stale_request"),
        ("取消 T1", "T1\n", "stale_request"),
        ("保留 T1，另外那个取消", "T1", ASK),
    ],
)
async def test_reference_must_match_the_utterance_and_active_record(call, text, ref, status):
    await call.start(GITHUB)
    await call.start(WEB)
    previous = call.registry.active_tasks()
    args = {"investigation_ref": ref} if ref is not None else {}
    result = await call.ask(text, "cancel", **args)
    assert result["status"] == status
    if status == "cancelled":
        assert result["investigation_ref"] == ref
        assert call.registry.active_tasks() == tuple(e for e in previous if e.ref.label != ref)
        assert "可用名额 1" in call.manager.routing_state()
        assert ref not in call.manager.routing_state()
    else:
        assert call.registry.active_tasks() == previous
        call.front.cancel_task.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["cancel", "replace", "retry_delivery"])
@pytest.mark.parametrize("ref", ["T1", "T2"])
async def test_first_task_cannot_shift_to_the_only_remaining_report(call, operation, ref):
    await call.start(GITHUB, "私有调查内容")
    await call.start(WEB)
    a, b = call.registry.active_tasks()
    call.registry.invalidate(a.ref, "completed")
    await call.front.cancel_task(a.task)
    call.front.cancel_task.reset_mock()
    b.delivery.no_audio_attempts = 2
    b.delivery.pending_result = InvestigationResultFrame(
        messages=[], task_id=b.task_id, version=b.version
    )
    words = {
        "cancel": "取消第一项。",
        "replace": "把第一项改查国内厂商",
        "retry_delivery": "重播第一项",
    }
    await call.say(words[operation])
    state = call.manager.routing_state()
    assert "私有调查内容" not in state
    args = dict(task_type=WEB, request="调查国内厂商") if operation == "replace" else {}
    with call.manager.inference_scope():
        result = await call.invoke(operation, investigation_ref=ref, **args)
    assert result["status"] == "stale_request"
    assert call.registry.active_tasks() == (b,)
    assert call.registry.version == 2 and not b.delivery.retry_requested
    call.front.cancel_task.assert_not_awaited()
    assert "T1 已结束" in state and "T2 web_research" in state
    assert "T1 已结束" in call.manager.routing_state()


@pytest.mark.asyncio
@pytest.mark.parametrize("guess", ["T1", "T2", None])
async def test_repeat_cancel_after_actual_cancellation_preserves_second_task(call, guess):
    started = asyncio.Event()

    async def run(*args, version, **kwargs):
        if version == 1:
            started.set()
        await asyncio.Event().wait()

    call.run.side_effect = run
    await call.start(GITHUB)
    await asyncio.wait_for(started.wait(), 1)
    await call.start(WEB)
    first, second = call.registry.active_tasks()
    receipt = await call.ask("取消第一项。", "cancel", investigation_ref="T1")
    assert receipt["status"] == "cancelled" and receipt["investigation_ref"] == "T1"
    assert not call.registry.is_active(first.ref)
    done, _ = await asyncio.wait({first.task}, timeout=1)
    assert first.task in done and first.task.cancelled()
    await call.finish_reply()

    args = {"investigation_ref": guess} if guess else {}
    assert (await call.ask("取消第一项。", "cancel", **args))["status"] == "stale_request"
    assert "T1 已取消" in call.manager.routing_state()
    assert call.registry.active_tasks() == (second,)
    assert not second.task.done()
    assert (await call.ask("取消第二项。", "cancel", investigation_ref="T2"))[
        "status"
    ] == "cancelled"
    assert (await call.ask("取消第一项。", "cancel", investigation_ref="T1"))[
        "status"
    ] == "no_investigation"
    assert [(r.ref.label, r.reason) for r in call.registry.history] == [
        ("T1", "cancel"),
        ("T2", "cancel"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("guess", ["T1", "T2"])
async def test_ambiguous_web_requests_preserve_both_reports_until_explicit_cancel(call, guess):
    async def complete(*args, version, emit, **kwargs):
        await emit(InvestigationConclusion(f"结果{version}", spoken_text=f"汇报{version}。"))

    call.run.side_effect = complete
    for topic in ("开源语音合成", "实时语音识别"):
        await call.start(WEB, topic)
        await call.registry.active_tasks()[-1].task
    first, second = call.registry.active_tasks()
    reports = [event.args[0] for event in call.out.queue_frame.await_args_list]
    call.out.queue_frame.reset_mock()
    await call.say("把那个网页调查取消了吧。")
    for report in reports:
        await output_frame(call.out, report)
    with call.manager.inference_scope():
        assert (await call.invoke("cancel", investigation_ref=guess))["status"] == ASK
    for text in ("保留定向，取消定向。", "保留第一项。"):
        assert (await call.ask(text, "cancel", investigation_ref=guess))["status"] == ASK
    assert [e.delivery.pending_result for e in (first, second)] == reports
    call.out.queue_frame.assert_not_awaited()

    result = await call.ask("取消第二项。", "cancel", investigation_ref="T2")
    assert result["status"] == "cancelled" and result["investigation_ref"] == "T2"
    await call.finish_reply()
    await output_frame(call.out, reports[1])
    assert not await call.out.accept_speech(reports[1])
    call.out.queue_frame.assert_awaited_once_with(reports[0])
    await output_frame(call.out, reports[0])
    assert first.delivery.playback_state == "released"
    assert "audio_playback" not in reports[1].metadata
    assert call.registry.active_tasks() == (first,)


@pytest.mark.asyncio
async def test_report_arriving_during_cancel_then_completed_sibling_free_slots(call):
    release = asyncio.Event()

    async def complete(*args, version, emit, **kwargs):
        if version > 2:
            await asyncio.Event().wait()
        await release.wait()
        await emit(InvestigationConclusion(f"结果{version}", spoken_text=f"汇报{version}。"))

    call.run.side_effect = complete
    await call.start(GITHUB)
    await call.start(WEB)
    first, second = call.registry.active_tasks()
    await call.say("取消第一项。")
    with call.manager.inference_scope():
        release.set()
        await asyncio.gather(first.task, second.task)
        reports = {c.args[0].ref: c.args[0] for c in call.out.queue_frame.await_args_list}
        call.out.queue_frame.reset_mock()
        await output_frame(call.out, reports[first.ref])
        assert first.delivery.pending_result is reports[first.ref]
        assert (await call.invoke("cancel", investigation_ref="T1"))["status"] == "cancelled"
    await call.finish_reply()
    assert not await call.out.accept_speech(reports[first.ref])
    report = reports[second.ref]
    await output_frame(call.out, report)
    assert second.delivery.playback_state == "released"
    report.metadata["audio_playback"].mark_started()
    await call.stop_audio(report)
    assert [(r.ref.label, r.reason) for r in call.registry.history] == [
        ("T1", "cancel"),
        ("T2", "completed"),
    ]
    assert (await call.start(GITHUB))["investigation_ref"] == "T3"
    assert "可用名额 1" in call.manager.routing_state()
    assert (await call.start(WEB, "另外调查全双工语音模型"))["investigation_ref"] == "T4"
    assert [e.ref.label for e in call.registry.active_tasks()] == ["T3", "T4"]


class UnintendedCancellation(AssertionError):
    """A question about a past action revoked an active investigation."""


STATUS_QUESTION = pytest.mark.xfail(
    strict=True,
    raises=UnintendedCancellation,
    reason="The dual-task check misses questions with the task after the cancellation verb.",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call,text",
    [
        pytest.param(
            1,
            "第一项取消了吗？",
            id="single-status",
            marks=pytest.mark.xfail(
                strict=True,
                raises=UnintendedCancellation,
                reason="Single-slot cancellation checks the ordinal but not the speech act.",
            ),
        ),
        pytest.param(2, "第一项取消了吗？", id="task-before-verb"),
        pytest.param(2, "你刚才取消第一项了吗？", id="task-after-verb", marks=STATUS_QUESTION),
        pytest.param(2, "你刚才有没有取消第一项？", id="yes-no-question", marks=STATUS_QUESTION),
    ],
    indirect=["call"],
)
async def test_asking_whether_first_task_was_cancelled_does_not_authorize_cancel(call, text):
    await call.start(GITHUB)
    if call.manager.dual_mode:
        await call.start(WEB)
    previous = call.registry.active_tasks()
    args = {"investigation_ref": "T1"} if call.manager.dual_mode else {}
    receipt = await call.ask(text, "cancel", **args)
    if receipt["status"] == "cancelled" and not call.registry.is_active(previous[0].ref):
        assert call.registry.active_tasks() == previous[1:]
        raise UnintendedCancellation(f"{text} revoked T1")
    assert receipt["status"] != "cancelled"
    assert call.registry.active_tasks() == previous
    call.front.cancel_task.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_commit_selection_does_not_get_a_retired_investigation_hint(call):
    await call.start(GITHUB)
    await call.ask("取消第一项", "cancel", investigation_ref="T1")
    first, second = (Candidate("example/service", digit * 40, "") for digit in "ab")
    call.manager.targets[GITHUB].present((first, second))
    await call.say("深入分析第一项")
    assert "T1" not in call.manager.routing_state()
    with call.manager.inference_scope():
        result = await call.invoke(
            "start",
            task_type=GITHUB,
            request="分析 example/service 的提交",
            selection_type="reference",
            selection_evidence="第一项",
            target_ids=[first.key],
        )
    assert result["status"] == "delegated" and result["investigation_ref"] == "T2"
    assert call.registry.current.targets == ((first.source, first.key),)


@pytest.mark.asyncio
async def test_replacing_one_of_two_does_not_renumber_its_successor(call):
    await call.start(WEB)
    await call.start(WEB)
    result = await call.ask(
        "把第一项改查国内厂商",
        "replace",
        investigation_ref="T1",
        task_type=WEB,
        request="调查国内厂商",
    )
    assert result["replaced_ref"] == "T1" and result["investigation_ref"] == "T3"
    await call.say("上海现在几点")
    result = await call.ask(
        "把第一项修改为调查国外厂商",
        "replace",
        investigation_ref="T2",
        task_type=WEB,
        request="调查国外厂商",
    )
    assert result["status"] == "stale_request"
    for label in ("T2", "T3"):
        assert (await call.ask("取消第一项", "cancel", investigation_ref=label))["status"] in (
            ASK,
            "stale_request",
        )
    assert (await call.ask("取消第三项", "cancel", investigation_ref="T3"))["status"] == "cancelled"
    assert (await call.ask("取消第二项", "cancel", investigation_ref="T2"))["status"] == "cancelled"


@pytest.mark.asyncio
async def test_ordinal_survives_history_eviction_and_resets_on_redial(call):
    for n in range(1, 12):
        assert (await call.start(WEB))["version"] == n
        assert (await call.ask(f"取消 T{n}", "cancel", investigation_ref=f"T{n}"))[
            "status"
        ] == "cancelled"
    assert call.registry.history[0].ref.label == "T2"
    assert (await call.start(WEB))["investigation_ref"] == "T12"
    for text in ("取消第一项", "取消第十一项", "取消第十三项"):
        assert (await call.ask(text, "cancel", investigation_ref="T12"))["status"] in (
            ASK,
            "stale_request",
        )
    await call.start(WEB)
    assert (await call.ask("取消第十二项", "cancel", investigation_ref="T12"))[
        "status"
    ] == "cancelled"
    assert (await call.ask("取消第13个调查", "cancel", investigation_ref="T13"))[
        "status"
    ] == "cancelled"
    await call.manager.close()
    other = Conversation()
    try:
        assert (await other.start(WEB))["investigation_ref"] == "T1"
        assert (await other.ask("取消第一项", "cancel", investigation_ref="T1"))[
            "status"
        ] == "cancelled"
    finally:
        await other.manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("correct", [True, False])
@pytest.mark.parametrize("commit", ["第一笔提交", "第一个提交", "第一项代码提交"])
async def test_task_ordinal_and_commit_selection_are_independent(call, correct, commit):
    await call.start(GITHUB)
    await call.start(GITHUB)
    first, second = (Candidate("example/service", digit * 40, "") for digit in "ab")
    call.manager.targets[GITHUB].present((first, second))
    result = await call.ask(
        f"把第二项调查改查{commit}",
        "replace",
        investigation_ref="T2",
        task_type=GITHUB,
        request="分析 example/service 的提交",
        selection_type="reference",
        selection_evidence=commit,
        target_ids=[first.key if correct else second.key],
    )
    if correct:
        assert result["status"] == "delegated" and result["replaced_ref"] == "T2"
        assert call.registry.active_tasks()[-1].targets == ((first.source, first.key),)
    else:
        assert result["status"] == "clarification_required"
        assert [a.ref.label for a in call.registry.active_tasks()] == ["T1", "T2"]


@pytest.mark.asyncio
async def test_business_alone_cannot_disambiguate_two_tasks_of_the_same_kind(call):
    await call.start(GITHUB)
    await call.start(GITHUB)
    assert (await call.ask("把那个代码调查取消吧。", "cancel", investigation_ref="T1"))[
        "status"
    ] == ASK
    assert [e.ref.label for e in call.registry.active_tasks()] == ["T1", "T2"]
    for text in ("取消代码调查", "取消第二笔提交的调查", "不用汇报了"):
        assert (await call.ask(text, "cancel", investigation_ref="T2"))["status"] == ASK
    assert (await call.ask("取消 T2", "cancel", investigation_ref="T2"))["status"] == "cancelled"
    assert (await call.ask("算了，不用汇报了", "cancel", investigation_ref="T1"))[
        "status"
    ] == "cancelled"
    assert (await call.ask("取消 T1", "cancel", investigation_ref="T1"))[
        "status"
    ] == "no_investigation"


@pytest.mark.asyncio
async def test_replace_creates_fresh_reference_and_rejects_obsolete_reference(call):
    await call.start(GITHUB)
    await call.start(WEB)
    a, b = call.registry.active_tasks()
    args = dict(investigation_ref="T2", task_type=WEB, request="调查国内厂商")
    for text in ("保留网页调查，另外调查国内厂商", "把 T1 改查国内厂商"):
        assert (await call.ask(text, "replace", **args))["status"] == ASK
    assert (await call.ask("另查", "start", **args))["status"] == "invalid_operation_or_request"
    assert call.registry.active_tasks() == (a, b)
    result = await call.ask("把网页调查改成只看国内厂商", "replace", **args)
    assert result == dict(
        status="delegated", task_type=WEB, version=3, investigation_ref="T3", replaced_ref="T2"
    )
    assert (await call.ask("取消 T2", "cancel", investigation_ref="T2"))[
        "status"
    ] == "stale_request"
    assert call.registry.get(a.ref) is a and call.registry.get(b.ref) is None
    assert [e.ref.label for e in call.registry.active_tasks()] == ["T1", "T3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ref,expected", [("T1", "stale_request"), ("T2", ASK)])
async def test_input_snapshot_survives_retirement_but_cannot_authorize_retired_task(
    call, ref, expected
):
    await call.start(GITHUB)
    await call.start(WEB)
    a, b = call.registry.active_tasks()
    await call.say("算了，别查了")
    with call.manager.inference_scope():
        call.registry.invalidate(a.ref, "completed")
        try:
            assert (await call.invoke("cancel", investigation_ref=ref))["status"] == expected
        finally:
            await call.front.cancel_task(a.task)
    assert call.registry.active_tasks() == (b,)


@pytest.mark.asyncio
async def test_rejected_guess_cannot_be_retried_on_the_same_utterance(call):
    await call.start(WEB)
    await call.start(WEB)
    await call.say("取消 T2")
    with call.manager.inference_scope():
        results = await asyncio.gather(
            call.invoke("cancel", investigation_ref="T1"),
            call.invoke("cancel", investigation_ref="T2"),
        )
    assert [r["status"] for r in results] == [ASK, "stale_request"]
    assert call.manager.action_completed
    assert len(call.registry.active_tasks()) == 2
    assert (await call.ask("取消 T2", "cancel", investigation_ref="T2"))["status"] == "cancelled"


@pytest.mark.asyncio
async def test_inference_may_not_mutate_after_next_speech_or_a_receipt(call):
    await call.start(WEB)
    with call.manager.inference_scope():
        duplicate = await call.invoke("start", task_type=WEB, request="再开一项")
        assert duplicate["status"] == "stale_request"
    await call.say("取消 T1")
    with call.manager.inference_scope():
        call.out.start_user_input()
        assert (await call.invoke("cancel", investigation_ref="T1"))["status"] == "stale_request"
    assert call.registry.version == 1 and len(call.registry.active_tasks()) == 1


@pytest.mark.asyncio
async def test_limited_mode_keeps_paused_report_retry(limited):
    await _check_paused_report(limited)


@pytest.mark.asyncio
async def test_retry_is_scoped_to_a_paused_report(call):
    await _check_paused_report(call)


async def _check_paused_report(call):
    await call.start(WEB)
    await call.start(WEB)
    a, b = call.registry.active_tasks()
    a.delivery.no_audio_attempts = 2
    a.delivery.playback_state = "unplayed"
    a.delivery.pending_result = InvestigationResultFrame(
        messages=[], task_id=a.task_id, version=a.version
    )
    assert (await call.ask("重播 T1", "retry_delivery", investigation_ref="T2"))["status"] == ASK
    assert (await call.ask("重播 T2", "retry_delivery", investigation_ref="T2"))[
        "status"
    ] == "no_paused_delivery"
    result = await call.ask("请重新播一下 T1", "retry_delivery", investigation_ref="T1")
    assert result == dict(status="delivery_retry_scheduled", investigation_ref="T1", task_type=WEB)
    assert a.delivery.retry_requested and not b.delivery.retry_requested
    assert call.registry.version == 2
