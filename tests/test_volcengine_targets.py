#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Regression cases for Voice Studio follow-up selection."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from examples.voice.volcengine_delegation_coordinator import DelegationCoordinator
from examples.voice.volcengine_github_research import (
    GITHUB_RESEARCH,
    coordination_choices,
    coordination_target,
)
from examples.voice.volcengine_intent_arbitration import ArbitrationObserver, ArbitrationSettings
from examples.voice.volcengine_investigations import (
    InvestigationAggregator,
    InvestigationManager,
    InvestigationUserAggregator,
)
from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection

A = "6a8875a4870c973e24347d473ca52548df917d01"
B = "78588c0ebb110eb5aec59cf784f92efd5b120154"
LIST = "第一笔 6a8875a，环境变量整理。第二笔 78588c0，Brave MCP 优化。"
ROWS = [
    {"sha": sha, "commit": {"message": title}}
    for sha, title in [(A, "环境变量整理"), (B, "Brave MCP 优化"), ("d" * 40, "其他提交")]
]


class Call:
    def __init__(self):
        context = LLMContext()
        self.out = InvestigationAggregator(
            context, lambda version: self.manager.is_current(version)
        )
        self.user = InvestigationUserAggregator(context, LLMUserAggregatorParams(), self.out)
        self.worker = SimpleNamespace(definition=GITHUB_RESEARCH, run=AsyncMock())
        self.frontend = SimpleNamespace(
            create_task=lambda coro, name: asyncio.create_task(coro), cancel_task=AsyncMock()
        )
        self.manager = InvestigationManager(
            self.frontend, self.out, {"github_research": self.worker}
        )

    async def say(self, text):
        with patch.object(LLMUserAggregator, "push_context_frame", AsyncMock()):
            await self.user._handle_llm_messages_append(
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
            )

    async def introduce(self, text=LIST):
        await self.say("列出最近两笔提交")
        with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
            await self.out.process_frame(
                FunctionCallResultFrame(
                    "list_commits",
                    "list",
                    {"owner": "hahadashi", "repo": "pipecat"},
                    json.dumps(ROWS),
                ),
                FrameDirection.DOWNSTREAM,
            )
        with patch.object(
            LLMAssistantAggregator, "_add_aggregation_to_context", AsyncMock(return_value=text)
        ):
            await self.out._add_aggregation_to_context()

    async def delegate(
        self, request="深入分析 hahadashi/pipecat 提交 " + A, operation="replace", **arguments
    ):
        receipt = AsyncMock()
        await self.manager.delegate(
            SimpleNamespace(
                arguments=dict(request=request, operation=operation, **arguments),
                result_callback=receipt,
                tool_call_id="test",
                pipeline_worker=None,
            )
        )
        await asyncio.sleep(0)
        return receipt.await_args.args[0]["status"]


@pytest.mark.asyncio
async def test_replay_unqualified_reference_never_accepts_guessed_sha():
    call = Call()
    await call.introduce()
    await call.say("帮我深入分析一下那一笔。")
    assert await call.delegate() == "clarification_required"
    call.worker.run.assert_not_called()
    assert call.manager._current is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "utterance,sha",
    [
        ("第一笔", A),
        ("第一条", A),
        ("前者", A),
        ("后者", B),
        ("第二笔", B),
        ("MCP 那一笔", B),
        ("环境变量那笔", A),
        ("78588c0", B),
    ],
)
async def test_clarify_then_confirm(utterance, sha):
    call = Call()
    await call.introduce()
    await call.say("帮我深入分析一下那一笔。")
    assert await call.delegate(selection_type="new_query") == "clarification_required"
    await call.say(utterance)
    assert (
        await call.delegate(request="继续调查", target_ids=[sha[:7]], selection_evidence=utterance)
        == "delegated"
    )
    assert sha in call.worker.run.await_args.args[1]
    assert not call.manager.targets["github_research"].pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "utterance,request_text,extra",
    [
        ("分析那笔", "调查" + A, {"selection_type": "new_query"}),
        ("分析第二笔", "调查" + A, {"target_ids": [B]}),
        ("分析第二笔", "调查" + B, {"target_ids": [A]}),
        ("分析第二笔", "调查" + B, {"selection_evidence": "第一笔"}),
        ("分析第二笔", "调查 other/demo " + B, {}),
        ("分析第三笔", "调查" + "d" * 40, {}),
        ("对比这两笔", "调查" + A, {}),
        ("分析那一笔", "调查" + B, {"selection_evidence": "那一笔"}),
        ("分析第二笔", "调查" + B, {"target_ids": ["d" * 40]}),
        ("分析第二笔", "调查" + B, {"target_ids": ["xyz"]}),
    ],
)
async def test_invalid_reference_preserves_current_task(utterance, request_text, extra):
    call = Call()
    assert await call.delegate() == "delegated"
    original = call.manager._current
    await call.introduce()
    await call.say(utterance)
    assert await call.delegate(request=request_text, **extra) == "clarification_required"
    assert call.manager._current is original
    call.worker.run.assert_awaited_once()
    call.frontend.cancel_task.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detail",
    [
        "安装步骤（macOS/Windows）",
        "Windows/macOS 的启动脚本",
        "兼容 MACOS/linux",
        "安装说明涉及 macOS/Windows.",
        "macOS 和 Windows 安装步骤",
    ],
)
async def test_platform_description_preserves_visible_commits_and_delegates_once(detail):
    call = Call()
    await call.introduce()
    target = call.manager.targets["github_research"]
    choices = target.candidates
    await call.say(f"分析第二笔的{detail}")
    assert target.candidates == choices
    assert coordination_target(target.user_text, choices).key == B

    request = f"分析 {choices[0].source} 提交 {B}，说明{detail}"
    assert coordination_target(request, choices).key == B
    assert await call.delegate(request, target_ids=[B]) == "delegated"
    call.worker.run.assert_awaited_once()
    scoped = call.worker.run.await_args.args[1]
    assert scoped.startswith(f"限定仓库 {choices[0].source}，目标提交 {B}。")
    assert detail in scoped


@pytest.mark.asyncio
async def test_platform_pair_only_in_generated_delegation_does_not_require_clarification():
    call = Call()
    await call.introduce()
    await call.say("分析第一笔")
    target = call.manager.targets["github_research"]
    request = f"分析 {target.candidates[0].source} 的第一笔 {A} 的 macOS/Windows 安装步骤"
    assert await call.delegate(request, target_ids=[A]) == "delegated"
    assert not target.pending
    call.worker.run.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other",
    [
        "other/project",
        "macOS/project",
        "other/Windows",
        "仓库 macOS/Windows",
        "Windows/Linux 仓库",
        "仓库：`macOS/Windows`",
        "repo: macos/windows",
    ],
)
async def test_platform_description_does_not_mask_another_repository(other):
    call = Call()
    await call.introduce()
    target = call.manager.targets["github_research"]
    await call.say("分析第二笔")
    request = (
        f"分析 {target.candidates[0].source} 的 {B}，说明 macOS/Windows 安装步骤，再看 {other}"
    )
    assert coordination_target(request, target.candidates) is None
    assert await call.delegate(request, target_ids=[B]) == "clarification_required"
    call.worker.run.assert_not_called()
    await call.say(f"再看 {other}，关注 macOS/Windows 兼容性")
    target.observe_reply(LIST)
    assert not target.candidates


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", [{}, {"target_ids": [A]}, {"selection_type": "reference"}])
async def test_platform_followup_keeps_clarification_and_relative_file_path(selection):
    call = Call()
    await call.introduce()
    await call.say("分析那一笔的 macOS/Windows 安装步骤")
    assert await call.delegate(**selection) == "clarification_required"
    call.worker.run.assert_not_called()
    await call.say("第二笔")
    assert (
        await call.delegate(request="核对 docs/setup.md 中的 macOS/Windows 安装步骤") == "delegated"
    )
    assert B in call.worker.run.await_args.args[1]
    call.worker.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_platform_description_cannot_hide_a_wrong_commit():
    call = Call()
    await call.introduce()
    await call.say("分析第二笔的 macOS/Windows 安装步骤")
    assert (
        await call.delegate(request=f"分析 {A} 的安装步骤", target_ids=[A])
        == "clarification_required"
    )
    call.worker.run.assert_not_called()


@pytest.mark.asyncio
async def test_single_visible_target_remains_after_clock_question():
    call = Call()
    await call.introduce("刚刚的改动是 78588c0。")
    await call.say("现在几点了")
    await call.say("深入分析一下刚才那笔")
    assert await call.delegate(request="看看具体代码", selection_type="reference") == "delegated"
    assert B in call.worker.run.await_args.args[1]


@pytest.mark.asyncio
async def test_order_comes_from_presented_commits_not_tool_order():
    call = Call()
    await call.introduce("第一笔 78588c0，第二笔 6a8875a。")
    await call.say("分析第一笔")
    assert await call.delegate(request="调查" + B) == "delegated"
    await call.say("对比这两笔")
    assert (
        await call.delegate(
            request=f"比较 {B} 和 {A}", target_ids=[A, B], selection_type="multiple"
        )
        == "delegated"
    )


@pytest.mark.asyncio
async def test_preserve_result_until_disambiguation_or_dismissal():
    from examples.voice.volcengine_investigations import InvestigationResultFrame

    call = Call()
    assert await call.delegate() == "delegated"
    await call.introduce()
    await call.say("帮我分析那一笔")
    call.out._waiting_for_reply = False
    frame = InvestigationResultFrame(version=1, messages=[], origin_turn=0)
    await call.out._handle_llm_messages_append(frame)
    assert call.out._pending_result is frame
    await call.say("上海几点了")
    call.out._waiting_for_reply = False
    await call.out._queue_pending_result()
    assert call.out._pending_result is frame
    await call.say("算了")
    call.out._waiting_for_reply = False
    with patch.object(call.out, "queue_frame", AsyncMock()) as queue:
        await call.out._queue_pending_result()
        queue.assert_awaited_once_with(frame)
    assert call.manager.is_current(1)


@pytest.mark.asyncio
async def test_new_query_is_not_bound_to_old_candidates():
    call = Call()
    await call.introduce()
    await call.say("请分析最近一次语音打断的代码改动")
    assert (
        await call.delegate(request="调查语音打断改动", selection_type="new_query") == "delegated"
    )
    assert A not in call.worker.run.await_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text", ["打开那笔的细节看看。", "分析那一笔", "改查那一笔", "帮我深入分析一下那一笔。"]
)
async def test_bare_pointer_closes_tool_access_before_inference(text):
    call = Call()
    await call.introduce()
    await call.say(text)
    target = call.manager.targets["github_research"]
    assert target.pending and target.ask_now
    assert "只用一句话" in call.manager.routing_state()
    await call.say("现在几点？")
    assert target.pending and not target.ask_now
    await call.say("第二笔")
    assert target.pending and not target.ask_now
    assert await call.delegate(request="深入分析第二笔", selection_evidence="第二笔") == "delegated"
    assert B in call.worker.run.await_args.args[1]
    assert not target.pending


@pytest.mark.asyncio
async def test_interrupted_worker_survives_guess_until_valid_replacement():
    call = Call()
    wait = asyncio.Event()

    async def block(*a, **kw):
        await wait.wait()

    call.worker.run.side_effect = block
    await call.delegate()
    first = call.manager._current
    try:
        await call.introduce()
        await call.say("帮我分析那一笔")
        assert await call.delegate() == "clarification_required"
        assert call.manager.is_current(1)
        assert not first.task.done()
        call.frontend.cancel_task.assert_not_called()
        await call.say("第二笔")
        call.worker.run.side_effect = None
        assert await call.delegate(request="调查" + B) == "delegated"
        call.frontend.cancel_task.assert_awaited_once_with(first.task)
        assert call.manager.is_current(2)
    finally:
        wait.set()
        await first.task


@pytest.mark.asyncio
async def test_pending_selection_is_session_local_and_cancel_clears_delivery_hold():
    first = Call()
    await first.introduce()
    await first.say("分析那一笔")
    other = Call()
    assert not other.manager.targets["github_research"].candidates
    assert await other.delegate() == "delegated"
    await first.say("取消后台任务")
    assert await first.delegate(operation="cancel") == "no_investigation"
    assert not first.manager.targets["github_research"].pending


@pytest.mark.asyncio
async def test_title_only_presentation_uses_only_verified_matches():
    call = Call()
    await call.introduce("第一笔是环境变量整理，第二笔是 Brave MCP 优化。")
    await call.say("深入分析那一笔")
    assert await call.delegate() == "clarification_required"
    assert len(call.manager.targets["github_research"].candidates) == 2


@pytest.mark.asyncio
async def test_reused_history_rebuilds_choices_without_another_list_call():
    call = Call()
    await call.introduce("MCP 那笔是 78588c0。")
    await call.say("然后深入分析最近一次 MCP 优化")
    assert await call.delegate(request="调查" + B) == "delegated"
    await call.say("演出最近两笔提交。")
    with patch.object(
        LLMAssistantAggregator, "_add_aggregation_to_context", AsyncMock(return_value=LIST)
    ):
        await call.out._add_aggregation_to_context()
    await call.say("帮我深入分析一下那一笔。")
    assert await call.delegate() == "clarification_required"
    assert call.manager.is_current(1)


@pytest.mark.asyncio
async def test_switch_repository_forgets_verified_ids():
    call = Call()
    await call.introduce()
    await call.say("切换仓库到 other/demo")
    target = call.manager.targets["github_research"]
    target.observe_reply(LIST)
    assert not target.candidates


@pytest.mark.asyncio
async def test_clarification_followed_by_replacement_discards_held_result():
    from examples.voice.volcengine_investigations import InvestigationResultFrame

    call = Call()
    assert await call.delegate() == "delegated"
    await call.introduce()
    await call.say("深入分析那一笔")
    frame = InvestigationResultFrame(version=1, messages=[], origin_turn=0)
    await call.out._handle_llm_messages_append(frame)
    assert call.out._pending_result is frame
    await call.say("第二笔")
    assert await call.delegate(request="核对" + B) == "delegated"
    assert call.out._pending_result is None
    assert call.manager.is_current(2)


@pytest.mark.asyncio
async def test_distinctive_followup_after_weather_question():
    call = Call()
    await call.introduce()
    await call.say("最近深圳天气如何")
    await call.say("帮我深入分析 MCP 那一笔")
    assert await call.delegate(request="分析" + A) == "clarification_required"
    await call.say("MCP 那一笔")
    assert (
        await call.delegate(request="分析" + B, selection_type="semantic", selection_evidence="MCP")
        == "delegated"
    )


@pytest.mark.asyncio
async def test_candidate_scope_is_not_a_second_execution_target():
    call = Call()
    await call.introduce()
    await call.say("帮我深入分析一下设计 MCP 的那一笔。")
    request = f"分析设计 MCP 的提交（候选范围是最近两笔：{A} 和 {B}）。请自行定位，说明风险。"
    assert await call.delegate(request=request, selection_type="semantic") == "delegated"
    scoped = call.worker.run.await_args.args[1]
    assert A not in scoped and B in scoped and "说明风险" in scoped


@pytest.mark.asyncio
async def test_word_correction_restores_specific_topic_after_rejection():
    call = Call()
    await call.introduce()
    await call.say("帮我深入分析一下设计 MCP 的那一笔。")
    assert await call.delegate(request="分析" + A) == "clarification_required"
    await call.say("我说的是涉及。")
    assert await call.delegate(request="分析" + B, selection_evidence="涉及") == "delegated"
    assert B in call.worker.run.await_args.args[1]


@pytest.mark.asyncio
async def test_correction_survives_an_aside_and_is_not_an_arbitrary_target_override():
    call = Call()
    await call.introduce()
    await call.say("帮我分析一下设计 MCP 的那一笔。")
    assert await call.delegate(request="分析" + A) == "clarification_required"
    await call.say("上海几点了？")
    await call.say("我说的不是设计，是涉及。")
    assert await call.delegate(request="分析" + B, selection_evidence="涉及") == "delegated"
    assert not call.manager.targets["github_research"].pending_text


@pytest.mark.asyncio
async def test_scope_never_overrides_wrong_structured_or_prose_target():
    for request, ids in [(f"调查{A}", [B]), ("调查这笔", [A])]:
        call = Call()
        await call.introduce()
        await call.say("分析第二笔")
        assert (
            await call.delegate(request=request + f"（候选范围：{A} 和 {B}）", target_ids=ids)
            == "clarification_required"
        )
        call.worker.run.assert_not_called()


@pytest.mark.asyncio
async def test_interruption_before_validation_preserves_only_correction_context():
    call = Call()
    await call.introduce()
    await call.say("帮我深入分析一下设计 MCP 的那一笔。")
    await call.say("做活动")
    target = call.manager.targets["github_research"]
    assert not target.pending
    await call.say("我说的是涉及。")
    assert "本轮目标为" + B in call.manager.routing_state()
    assert await call.delegate(request="分析" + B, selection_evidence="涉及") == "delegated"
    assert B in call.worker.run.await_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["做活动", "改查第一笔", "取消", "刷新", "开口", "断开"])
async def test_late_delegation_cannot_change_newer_request(change):
    call = Call()
    await call.introduce()
    await call.say("深入分析设计 MCP 的那一笔")
    receipt = AsyncMock()
    params = SimpleNamespace(
        arguments=dict(operation="replace", request="分析" + B, selection_evidence="MCP"),
        result_callback=receipt,
        tool_call_id="old",
        pipeline_worker=None,
    )
    handler = call.manager.tool().handler
    target = call.manager.targets["github_research"]
    with call.manager.inference_scope():
        if change == "断开":
            call.manager.invalidate("disconnected")
        elif change == "开口":
            call.out.start_user_input()
        elif change == "刷新":
            target.present(tuple(reversed(target.candidates)))
        elif change == "取消":
            await call.say("算了")
        else:
            await call.say(change)
        await handler(params)
    assert receipt.await_args.args[0]["status"] == "stale_request"
    assert receipt.await_args.kwargs["properties"].run_llm is False
    assert not target.pending
    call.worker.run.assert_not_called()
    if change in ("做活动", "开口"):
        await call.say("我说的是涉及")
        assert "本轮目标为" + B in call.manager.routing_state()
    else:
        await call.say("我说的是涉及")
        assert "本轮目标为" + B not in call.manager.routing_state()


@pytest.mark.asyncio
async def test_delayed_cancel_and_missing_origin_cannot_cancel_new_worker():
    call = Call()
    receipt = AsyncMock()
    params = SimpleNamespace(arguments={"operation": "cancel"}, result_callback=receipt)
    handler = call.manager.tool().handler
    with call.manager.inference_scope():
        assert await call.delegate() == "delegated"
        await handler(params)
    await handler(params)
    assert [item.args[0]["status"] for item in receipt.await_args_list] == ["stale_request"] * 2
    assert call.manager.is_current(1)


@pytest.mark.asyncio
async def test_inference_starting_after_speech_start_cannot_reuse_previous_transcript():
    call = Call()
    await call.introduce()
    await call.say("分析第二笔")
    call.out.start_user_input()
    params = SimpleNamespace(
        arguments=dict(operation="start", request="分析" + B, selection_evidence="第二笔"),
        result_callback=AsyncMock(),
        tool_call_id="late",
        pipeline_worker=None,
    )
    with call.manager.inference_scope():
        await call.manager.tool().handler(params)
    assert params.result_callback.await_args.args[0]["status"] == "stale_request"
    call.worker.run.assert_not_called()
    await call.say("分析第二笔")
    with call.manager.inference_scope():
        await call.manager.tool().handler(params)
    assert params.result_callback.await_args.args[0]["status"] == "delegated"
    await asyncio.sleep(0)
    call.worker.run.assert_awaited_once()


async def start_list(call):
    await call.say("帮我深入分析第二笔提交")
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    with call.manager.inference_scope():
        await call.out.observe_llm_output(
            None, FunctionCallsStartedFrame([FunctionCallFromLLM("list_commits", "list", {}, None)])
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["observe", "off"])
async def test_observation_preserves_aside_without_starting_worker(monkeypatch, mode):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", mode)
    call = Call()
    await start_list(call)
    tracker = call.out.tracker
    turn = call.out.start_user_input()
    await call.out.finish_user_input(turn, has_reply=False)
    await call.say("现在几点")
    with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
        for final in (False, True):
            frame = FunctionCallResultFrame(
                "list_commits",
                "list",
                {},
                "[]",
                properties=FunctionCallResultProperties(is_final=final),
            )
            await call.out.process_frame(frame, FrameDirection.DOWNSTREAM)
            if mode == "observe":
                assert tracker.pending.turn == 1
                assert tracker.counts["would_arbitrate"] == 1
                assert tracker.counts["tool_returned"] == int(final)
            else:
                assert tracker is None
    call.worker.run.assert_not_called()
    assert call.manager._current is None
    call.manager.invalidate("disconnected")
    if tracker:
        assert tracker.pending is tracker.current is None


@pytest.mark.asyncio
async def test_receipt_drain_after_result_is_not_an_answer(monkeypatch):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    call = Call()
    await start_list(call)
    with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
        for receipt in (True, False):
            await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
            with call.manager.inference_scope():
                await call.out.observe_llm_output(
                    None, LLMTextFrame("查询中" if receipt else "查到了")
                )
            end = LLMFullResponseEndFrame()
            await call.out.observe_llm_output(None, end)
            if receipt:
                await call.out.process_frame(
                    FunctionCallResultFrame("list_commits", "list", {}, "[]"),
                    FrameDirection.DOWNSTREAM,
                )
            await call.out.process_frame(end, FrameDirection.DOWNSTREAM)
            assert (call.out.tracker.pending is not None) == receipt


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [True, False])
async def test_tool_cancel_retires_pending(monkeypatch, timeout):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    call = Call()
    await start_list(call)
    with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
        await call.out.process_frame(
            FunctionCallCancelFrame("list_commits", "list", run_llm=timeout),
            FrameDirection.DOWNSTREAM,
        )
    assert call.out.tracker.pending is None
    assert call.out.tracker.counts["tool_timeout" if timeout else "tool_cancelled"] == 1


@pytest.mark.asyncio
async def test_accepted_worker_no_longer_tracked(monkeypatch):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    call = Call()
    await start_list(call)
    assert await call.delegate() == "delegated"
    await call.say("现在几点")
    assert call.out.tracker.counts["accepted"] == 1
    assert call.out.tracker.counts["would_arbitrate"] == 0
    call.worker.run.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("receipt", "status"),
    [
        ({"cancelled": "list", "function_name": "list_commits"}, "cancel_succeeded"),
        ({"cancelled": None, "reason": "no list_commits call is running"}, "cancel_not_running"),
        ({"cancelled": None, "running": [{"tool_call_id": "list"}]}, "cancel_ambiguous"),
        ({"cancelled": None, "reason": "unknown target"}, "cancel_unconfirmed"),
        (None, "cancel_error"),
    ],
)
async def test_native_cancel_receipt_is_separate_from_query(monkeypatch, receipt, status):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    call = Call()
    await start_list(call)
    await call.say("算了，不用查了")
    tracker = call.out.tracker
    name = "cancel_list_commits"
    with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
        if status == "cancel_not_running":
            await call.out.process_frame(
                FunctionCallResultFrame("list_commits", "list", {}, "[]"), FrameDirection.DOWNSTREAM
            )
        await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
        with call.manager.inference_scope():
            for _ in range(2):
                await call.out.observe_llm_output(
                    None, FunctionCallInProgressFrame(name, "cancel", {})
                )
        assert not call.out._reply_has_tools
        assert tracker.pending.turn == 1
        if status == "cancel_succeeded":
            await call.out.process_frame(
                FunctionCallCancelFrame("list_commits", "list"), FrameDirection.DOWNSTREAM
            )
        for _ in range(2):
            await call.out.process_frame(
                FunctionCallResultFrame(
                    name, "cancel", {}, receipt, error="failed" if receipt is None else None
                ),
                FrameDirection.DOWNSTREAM,
            )
        assert tracker.counts["cancel_requested"] == tracker.counts[status] == 1
        assert tracker.counts["candidate"] == tracker.counts["would_arbitrate"] == 1
        assert not tracker.current.active
        assert (tracker.pending is None) == (status == "cancel_succeeded")
        call.worker.run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision,spoken,expected",
    [
        ("CONTINUE", "现在几点", "RESUME"),
        ("REPLACE", "改查第一笔", "KEEP"),
        ("CANCEL", "算了不用查了", "CANCEL"),
    ],
)
async def test_late_arbitration_compares_real_acceptance_without_executing(
    monkeypatch, decision, spoken, expected
):
    monkeypatch.setenv("VOLCENGINE_PENDING_INTENT_MODE", "observe")
    call = Call()
    tracker = call.out.tracker
    coordinator = tracker.coordinator = DelegationCoordinator(
        tracker.session,
        "github_research",
        "list_commits",
        coordination_choices,
        coordination_target,
    )
    observer = tracker.observer = ArbitrationObserver(
        call.frontend, AsyncMock(), "model", ArbitrationSettings(), tracker.session
    )
    observer.on_result = coordinator.arbitration
    gate = asyncio.Event()

    async def delayed(**kwargs):
        await gate.wait()
        raw = json.dumps(
            {
                "old": "INVESTIGATE",
                "decision": decision,
                "quote": "" if decision == "CONTINUE" else spoken,
            }
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))],
            usage=None,
        )

    observer.client.chat.completions.create.side_effect = delayed
    await start_list(call)
    await call.say(spoken)
    task = observer.task
    with patch.object(LLMAssistantAggregator, "process_frame", AsyncMock()):
        await call.out.process_frame(
            FunctionCallResultFrame(
                "list_commits", "list", {"owner": "org", "repo": "project"}, json.dumps(ROWS)
            ),
            FrameDirection.DOWNSTREAM,
        )
    await call.out.observe_llm_output(None, LLMFullResponseStartFrame())
    with call.manager.inference_scope():
        if decision == "CONTINUE":
            await call.out.observe_llm_output(None, LLMTextFrame("现在是两点。"))
        else:
            args = {"operation": "start", "request": "分析 org/project " + A, "target_ids": [A]}
            await call.out.observe_llm_output(
                None,
                FunctionCallsStartedFrame([FunctionCallFromLLM("delegate", "test", args, None)]),
            )
            assert await call.delegate(**args) == "delegated"
            assert tracker.pending is None
    assert coordinator.window and observer.task is task
    gate.set()
    await asyncio.wait_for(task, 1)
    assert coordinator.last_plan.action == expected
    if decision == "CONTINUE":
        assert coordinator.last_plan.target.key == B
        call.worker.run.assert_not_called()
    else:
        assert coordinator.last_plan.conflict == (decision == "CANCEL")
        assert call.manager._current.version == 1
        call.worker.run.assert_awaited_once()
    call.manager.invalidate("disconnected")
    await observer.close()
