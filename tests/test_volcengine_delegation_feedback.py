#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Compare spoken task confirmations with native tool receipts on the voice pipeline."""

import asyncio
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from examples.voice.volcengine_github_research import GITHUB_RESEARCH
from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigations import (
    InvestigationAggregator,
    InvestigationManager,
    InvestigationTTS,
    InvestigationUserAggregator,
)
from examples.voice.volcengine_web_research import BRAVE_RESEARCH
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    EndFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMMessagesAppendFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.workers.runner import WorkerRunner
from tests.test_volcengine_routing import app as app

pytestmark = pytest.mark.asyncio

CODE = dict(
    operation="start", task_type=GITHUB_RESEARCH.name, request="分析 example/service 最近三笔提交"
)
WEB = dict(operation="start", task_type=BRAVE_RESEARCH.name, request="对比开源语音合成模型")
CHANGE = dict(
    operation="replace",
    investigation_ref="T2",
    task_type=BRAVE_RESEARCH.name,
    request="只调查支持中文的流式语音合成模型",
)


class IncorrectAnnouncement(AssertionError):
    """The TTS provider received a claim contradicted by the live task state."""


def incorrect_announcement(reason: str):
    return pytest.mark.xfail(strict=True, raises=IncorrectAnnouncement, reason=reason)


@dataclass
class Turn:
    """Observe the actual model inputs, downstream receipts and synthesis requests."""

    requests: list[dict] = field(default_factory=list)
    receipts: list[dict] = field(default_factory=list)
    speech: list[str] = field(default_factory=list)
    speech_modes: list[str] = field(default_factory=list)

    def exclude_claim(self, claim: str) -> None:
        """Compare across delta and sentence boundaries, ignoring whitespace."""
        spoken = "".join(self.speech)
        if "".join(claim.split()) in "".join(spoken.split()):
            raise IncorrectAnnouncement(f"TTS received {spoken!r}, receipts={self.receipts}")


async def chunks(parts: tuple, request_id: int):
    """Replay content deltas and separate native tool calls in a single completion."""
    index = 0
    for part in parts:
        if isinstance(part, str):
            delta = SimpleNamespace(content=part, tool_calls=None)
        else:
            function = SimpleNamespace(name="delegate", arguments=json.dumps(part))
            tool = SimpleNamespace(index=index, id=f"call_{request_id}_{index}", function=function)
            index += 1
            delta = SimpleNamespace(content=None, tool_calls=[tool])
        yield SimpleNamespace(model=None, usage=None, choices=[SimpleNamespace(delta=delta)])

    yield SimpleNamespace(
        model=None,
        usage=None,
        choices=[SimpleNamespace(delta=None, finish_reason="tool_calls" if index else "stop")],
    )


@pytest_asyncio.fixture
async def voice(app, request):
    """Replace only the provider stream, investigation work and audio synthesis."""
    registry = InvestigationRegistry()
    context = LLMContext()
    out = InvestigationAggregator(context, registry)
    user = InvestigationUserAggregator(context, LLMUserAggregatorParams(), out)
    ready = asyncio.Event()
    done = asyncio.Queue()
    turn = Turn()

    async def investigate(*args, **kwargs):
        await asyncio.Event().wait()

    tasks = {
        d.name: SimpleNamespace(definition=d, run=investigate)
        for d in (GITHUB_RESEARCH, BRAVE_RESEARCH)
    }
    instructions = app["frontend_instructions"](
        ToolsSchema(standard_tools=[]), tasks, max_concurrent=2
    )
    llm = app["RoutingLLM"](
        api_key="offline",
        settings=app["OpenAILLMService"].Settings(system_instruction=instructions),
    )
    mode = getattr(request, "param", False)
    parallel_starts = bool(mode)
    manager = InvestigationManager(
        llm,
        out,
        tasks,
        max_concurrent=2,
        parallel_starts=parallel_starts,
        multi_task_changes=not parallel_starts,
        max_queued=2 if mode == "queue" else 0,
        max_pending_reports=1 if mode == "limited" else 4,
    )
    llm.investigation = manager
    llm.call_id = "offline"
    llm.add_event_handler("on_before_push_frame", out.observe_llm_output)
    context.set_tools(ToolsSchema(standard_tools=[manager.tool()]))

    class OfflineTTS(InvestigationTTS):
        async def run_tts(self, text, context_id):
            turn.speech_modes.append(self._timing_for(context_id).mode)
            turn.speech.append(text)
            yield TTSAudioRawFrame(bytes(960), 24000, 1, context_id=context_id)

    tts = OfflineTTS(out, api_key="offline", speaker="offline")
    worker = PipelineWorker(Pipeline([user, llm, tts, out]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    @worker.event_handler("on_pipeline_started")
    async def started(worker, frame):
        ready.set()

    @out.event_handler("on_after_process_frame")
    async def observed(processor, frame):
        if isinstance(frame, FunctionCallResultFrame):
            turn.receipts.append(frame.result)
        if isinstance(frame, (FunctionCallResultFrame, LLMFullResponseEndFrame)):
            done.put_nowait(frame)

    completion = AsyncMock()
    llm._client.chat.completions.create = completion

    async def say(text: str, *responses: tuple, local_reply=False, receipts=None) -> Turn:
        nonlocal turn
        turn = Turn()
        expected = sum(isinstance(p, dict) for response in responses for p in response)

        async def respond(**params):
            turn.requests.append(params)
            return chunks(responses[len(turn.requests) - 1], completion.await_count)

        completion.side_effect = respond
        await worker.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
        )
        if receipts is not None:
            expected = receipts
        # A tool result and the preceding response end can cross in the TTS queue.
        ends = 0
        async with asyncio.timeout(4):
            while ends < len(responses) + int(local_reply) or len(turn.receipts) < expected:
                if isinstance(await done.get(), LLMFullResponseEndFrame):
                    ends += 1
        assert len(turn.requests) == len(responses)
        return turn

    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(ready.wait(), 4)
        yield SimpleNamespace(say=say, registry=registry, targets=manager.targets)
    finally:
        try:
            await manager.close()
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(running, 5)
        finally:
            await llm._client.close()


async def test_delegation_and_ordinary_speech(voice):
    reply = await voice.say(CODE["request"], (CODE,), ("T1 已受理。",))
    assert reply.receipts[0]["status"] == "delegated"
    assert reply.receipts[0]["investigation_ref"] == "T1"
    assert reply.speech == ["T1 已受理。"]
    poem = await voice.say("背一句唐诗。", ("床前", "明月光。"))
    assert poem.speech == ["床前明月光。"]
    assert poem.speech_modes == ["answer"]
    assert not poem.receipts
    assert voice.registry.current.ref.label == "T1"


@pytest.mark.parametrize(
    "promise",
    [
        pytest.param(False, id="clarification"),
        pytest.param(
            True,
            id="no-delegate",
            marks=incorrect_announcement(
                "A clarification can promise an investigation without any tool call."
            ),
        ),
    ],
)
async def test_clarification_without_a_delegate_must_not_promise_work(voice, promise):
    question = "请确认一下仓库名。"
    response = (question, "我这就开一项", "后台调查。") if promise else (question,)
    reply = await voice.say("分析一下那个仓库最近三笔提交。", response)
    assert not reply.receipts and not voice.registry.active_tasks()
    assert voice.registry.version == 0
    assert question in "".join(reply.speech)
    reply.exclude_claim("我这就开一项后台调查")


@incorrect_announcement("Speech can promise both tasks before the second start is rejected.")
async def test_cannot_announce_two_admissions_for_one_accepted_start(voice):
    await voice.say("分析一下那个仓库最近三笔提交。", ("请确认一下仓库名。",))
    reply = await voice.say("另外再对比一下开源语音合成模型。", ("两项都", "已受理。", CODE, WEB))
    assert [r["status"] for r in reply.receipts] == ["delegated", "stale_request"]
    assert reply.receipts[0]["investigation_ref"] == "T1"
    assert voice.registry.version == 1
    assert voice.registry.current.task_type == GITHUB_RESEARCH.name
    reply.exclude_claim("两项都已受理")


@pytest.mark.parametrize(
    "truthful",
    [
        pytest.param(True, id="correct-rejection"),
        pytest.param(
            False,
            id="false-success",
            marks=incorrect_announcement(
                "The explanation after stale_request can still claim successful replacement."
            ),
        ),
    ],
)
async def test_explanation_of_rejected_replacement(voice, truthful):
    await voice.say(CODE["request"], (CODE,), ("T1 已受理。",))
    first = voice.registry.current
    response = ("T2 不存在，未改查。",) if truthful else ("T2 已", "改为只调查中文流式合成。")
    reply = await voice.say("把第二项改为只调查中文流式合成。", (CHANGE,), response)
    assert reply.receipts == [{"status": "stale_request"}]
    assert voice.registry.active_tasks() == (first,) and voice.registry.version == 1
    followup = reply.requests[1]
    assert followup["tool_choice"] == "none"
    assert json.loads(followup["messages"][-1]["content"]) == reply.receipts[0]
    if truthful:
        assert "".join(reply.speech) == response[0]
    reply.exclude_claim("T2 已改为")


async def test_failed_cancel_can_explain_missing_task_without_reissuing_command(voice):
    await voice.say(CODE["request"], (CODE,), ("T1 已受理。",))
    first = voice.registry.current
    cancel = dict(operation="cancel", investigation_ref="T2")
    reply = await voice.say("取消第二项。", (cancel,), ("T2 取消没成功，目标已失效。",))
    assert reply.receipts == [{"status": "stale_request"}]
    assert reply.requests[1]["tool_choice"] == "none"
    assert voice.registry.active_tasks() == (first,)
    assert reply.speech == ["T2 取消没成功，目标已失效。"]


async def test_replacement_receipt_announces_new_number_and_preserves_sibling(voice):
    await voice.say(CODE["request"], (CODE,), ("T1 已受理。",))
    first = voice.registry.current
    await voice.say(WEB["request"], (WEB,), ("T2 已受理。",))
    reply = await voice.say("把第二项改为只调查中文流式合成。", (CHANGE,), ("已用 T3 替换 T2。",))
    (receipt,) = reply.receipts
    assert receipt["status"] == "delegated"
    assert receipt["investigation_ref"] == "T3" and receipt["replaced_ref"] == "T2"
    assert voice.registry.active_tasks()[0] is first
    assert reply.speech == ["已用 T3 替换 T2。"]


@pytest.mark.parametrize(
    "full",
    [
        pytest.param(True, id="full"),
        pytest.param(
            False,
            id="one-free",
            marks=incorrect_announcement(
                "A full-capacity claim can reach TTS even with a free slot in the model input."
            ),
        ),
    ],
)
async def test_capacity_speech_agrees_with_current_table(voice, full):
    for n, task in enumerate((CODE, WEB), 1):
        await voice.say(task["request"], (task,), (f"T{n} 已受理。",))
    if not full:
        for n in (1, 2):
            cancel = dict(operation="cancel", investigation_ref=f"T{n}")
            result = await voice.say(f"取消第{n}项。", (cancel,), (f"T{n} 已取消。",))
            assert result.receipts[0]["status"] == "cancelled"
        await voice.say(CODE["request"], (CODE,), ("T3 已受理。",))
    reply = await voice.say(
        "另外调查一下全双工语音模型。",
        (
            "后台调查名额",
            "已经满了。",
        ),
    )
    assert not reply.receipts
    state = reply.requests[0]["messages"][0]["content"]
    assert f"可用名额 {0 if full else 1}" in state
    if full:
        assert "名额已经满了" in "".join(reply.speech)
    else:
        assert voice.registry.current.ref.label == "T3"
        reply.exclude_claim("名额已经满了")


@pytest.mark.parametrize("voice", [True], indirect=True)
@pytest.mark.parametrize("task", [CODE, WEB])
async def test_single_start_uses_real_receipt_even_when_it_fills_last_slot(voice, task):
    first = await voice.say(
        "先查一个方向。", (dict(WEB, request="调研智能眼镜"),), local_reply=True
    )
    assert first.receipts[0]["investigation_ref"] == "T1"
    assert "".join(first.speech).count("T1") == 1
    assert set(first.speech_modes) == {"receipt"}
    reply = await voice.say(task["request"], ("名额已经满了。", task), local_reply=True)
    assert len(reply.requests) == 1
    assert reply.receipts == [
        dict(status="delegated", version=2, investigation_ref="T2", task_type=task["task_type"])
    ]
    assert "".join(reply.speech) == "调查已受理，编号是 T2，查好后我会汇报。"
    reply.exclude_claim("名额已经满了")
    active = voice.registry.active_tasks()
    blocked = await voice.say("再查一下展览。", ("已经开始了。", WEB), local_reply=True)
    assert blocked.receipts == [dict(status="investigation_limit_reached", available=0)]
    assert "".join(blocked.speech).count("名额已满") == 1
    blocked.exclude_claim("已经开始")
    assert voice.registry.active_tasks() == active


@pytest.mark.parametrize("voice", ["limited"], indirect=True)
async def test_small_report_limit_on_empty_call_does_not_invent_prior_work(voice):
    reply = await voice.say("分别调查这两项。", (CODE, WEB), local_reply=True)
    assert not voice.registry.version and not voice.registry.active_tasks()
    assert all(r["available"] == 1 and r["reason"] == "report_backlog" for r in reply.receipts)
    assert "最多能再受理 1 项" in "".join(reply.speech)
    reply.exclude_claim("还有待汇报的调查")


@pytest.mark.parametrize("voice", ["limited"], indirect=True)
async def test_free_worker_with_no_report_budget_does_not_promise_a_start(voice):
    await voice.say(CODE["request"], (CODE,), local_reply=True)
    reply = await voice.say("再查展览。", ("已经开始了。", WEB), local_reply=True)
    assert len(reply.requests) == 1 and voice.registry.version == 1
    state = reply.requests[0]["messages"][0]["content"]
    assert "执行空位 1" in state and "可用名额 0" in state and "预留共 1/1" in state
    assert "最多同时受理两项" not in state and "排队任务会自动补位" not in state
    assert reply.receipts == [
        dict(status="investigation_limit_reached", reason="report_backlog", available=0)
    ]
    assert "".join(reply.speech).count("没有受理") == 1
    reply.exclude_claim("已经开始")


@pytest.mark.parametrize("voice", [True], indirect=True)
async def test_parallel_receipt_followup_does_not_reintroduce_old_admission_rules(voice):
    await voice.say(CODE["request"], (CODE,), local_reply=True)
    cancel = dict(operation="cancel", investigation_ref="T2")
    reply = await voice.say("取消第二项。", (cancel,), ("T2 不存在，没有取消。",))
    followup = reply.requests[1]
    assert followup["tool_choice"] == "none"
    state = followup["messages"][0]["content"]
    assert "本次只根据工具回执" in state and "最多同时受理两项" not in state
    assert "每项独立新调查各调用一次" not in state


@pytest.mark.parametrize("voice", ["queue"], indirect=True)
async def test_queued_admissions_speak_once_from_receipts_and_show_actual_state(voice):
    cities = [dict(WEB, request=f"调查{city}的科技展览") for city in ("北京", "上海", "深圳")]
    reply = await voice.say("请给三份独立报告。", ("全部启动了。", *cities), local_reply=True)
    assert len(reply.requests) == 1
    rules = reply.requests[0]["messages"][0]["content"]
    assert "另可排队 2 项" in rules and "不排队" not in rules
    assert "最多同时受理两项" not in rules
    assert [r["execution_state"] for r in reply.receipts] == ["running", "running", "queued"]
    assert "".join(reply.speech) == "调查已受理，T1 和 T2 已启动，T3 已排队，有空位会依次启动。"
    over = await voice.say("再查两项。", (CODE, WEB), local_reply=True)
    assert len(over.requests) == 1
    state = over.requests[0]["messages"][0]["content"]
    assert "T3 web_research" in state and "正在排队，第 1 位，尚未启动" in state
    assert (
        over.receipts
        == [dict(status="investigation_limit_reached", available=0, queue_available=1)] * 2
    )
    assert "这次都没受理" in "".join(over.speech)
    last = await voice.say("那只查代码。", (CODE,), local_reply=True)
    assert last.receipts[0]["investigation_ref"] == "T4"
    assert last.receipts[0]["execution_state"] == "queued"
    assert "T4 已排队" in "".join(last.speech)
    last.exclude_claim("已启动")
    full = await voice.say("再查一项。", (WEB,), local_reply=True)
    assert "".join(full.speech) == "调查和排队名额都满了，这次没有受理。"
    assert voice.registry.version == 4


@pytest.mark.parametrize("voice", [True], indirect=True)
@pytest.mark.parametrize("count", [3, 5])
async def test_capacity_is_checked_after_all_native_starts_arrive(voice, count):
    parts = [dict(WEB, request=f"调查第{i}个城市") for i in range(count)]
    reply = await voice.say("分别调查这些城市。", ("已经安排好了。", *parts), local_reply=True)
    assert reply.receipts == [dict(status="investigation_limit_reached", available=2)] * count
    assert len(reply.requests) == 1
    assert "".join(reply.speech) == "目前有 2 个调查名额，这次还没启动，想优先查哪几项？"
    assert not voice.registry.active_tasks() and voice.registry.version == 0
    accepted = await voice.say("先查前两个。", tuple(parts[:2]), local_reply=True)
    assert [r["investigation_ref"] for r in accepted.receipts] == ["T1", "T2"]


@pytest.mark.parametrize("voice", [True], indirect=True)
@pytest.mark.parametrize(
    "parts,status,announcement",
    [
        ((WEB, CODE, WEB), "duplicate_request", "重复"),
        ((WEB, CODE, dict(WEB, request="")), "invalid_operation_or_request", "没能确认"),
        ((dict(CODE, task_type="unknown"),), "invalid_operation_or_request", "没能确认"),
        ((dict(CODE, target_ids=["abcdef1"]),), "investigation_target_required", "目标"),
    ],
)
async def test_invalid_start_batch_has_one_local_failure(voice, parts, status, announcement):
    reply = await voice.say("帮我调查。", ("已受理。", *parts), local_reply=True)
    assert [r["status"] for r in reply.receipts] == [status] * len(parts)
    assert "".join(reply.speech).count(announcement) == 1
    reply.exclude_claim("已受理")
    assert not voice.registry.active_tasks() and voice.registry.version == 0


@pytest.mark.parametrize("voice", [True], indirect=True)
async def test_single_target_clarification_preserves_choices_and_uses_one_model_call(voice):
    from examples.voice.volcengine_target_context import Candidate

    first, second = (Candidate("example/service", digit * 40, digit) for digit in "ab")
    target = voice.targets[CODE["task_type"]]
    target.present((first, second))
    task = dict(CODE, request="深入分析指定提交", target_ids=[first.key])
    reply = await voice.say("深入分析第二笔。", (task,), local_reply=True)
    assert reply.receipts[0]["status"] == "clarification_required"
    assert "".join(reply.speech) == "你指的是第一笔还是第二笔？"
    assert target.pending and not voice.registry.active_tasks()
    corrected = await voice.say(
        "第二笔。", (dict(task, target_ids=[second.key]),), local_reply=True
    )
    assert corrected.receipts[0]["investigation_ref"] == "T1"
    assert voice.registry.current.targets == ((second.source, second.key),)
    assert not target.pending


@pytest.mark.parametrize("voice", [True], indirect=True)
async def test_single_change_still_uses_existing_operation_handler(voice):
    await voice.say(CODE["request"], (CODE,), local_reply=True)
    cancel = dict(operation="cancel", investigation_ref="T1")
    reply = await voice.say("取消第一项。", (cancel,), ("T1 已取消。",))
    assert reply.receipts[0]["status"] == "cancelled"
    assert "".join(reply.speech) == "T1 已取消。"
    assert not voice.registry.active_tasks()


@pytest.mark.parametrize("voice", [True], indirect=True)
@pytest.mark.parametrize("prefix", [(), ("两项都", "已经开始了。")])
async def test_parallel_starts_one_local_receipt(voice, prefix):
    reply = await voice.say(
        "分析这个仓库，另外调研开源语音合成模型。", (*prefix, CODE, WEB), local_reply=True
    )
    assert [r["status"] for r in reply.receipts] == ["delegated", "delegated"]
    assert {r["investigation_ref"] for r in reply.receipts} == {"T1", "T2"}
    assert [e.task_type for e in voice.registry.active_tasks()] == [
        CODE["task_type"],
        WEB["task_type"],
    ]
    assert len(reply.requests) == 1
    rules = reply.requests[0]["messages"][0]["content"]
    assert "每项独立新调查各调用一次" in rules
    assert "每轮最多发起一个委派操作" not in rules
    assert "".join(reply.speech) == "两项调查都已受理，编号是 T1 和 T2，我会分别汇报。"
    plain = await voice.say("说句诗。", ("床前", "明月光。"))
    assert "".join(plain.speech) == "床前明月光。"
    assert not plain.receipts


@pytest.mark.parametrize("voice", [True], indirect=True)
async def test_pair_one_free_slot_has_one_refusal_and_no_partial_start(voice):
    await voice.say(CODE["request"], (CODE,), local_reply=True)
    first = voice.registry.current
    reply = await voice.say("另外再调查两个方向。", ("两项都已受理。", WEB, CODE), local_reply=True)
    assert [r["status"] for r in reply.receipts] == ["investigation_limit_reached"] * 2
    assert voice.registry.active_tasks() == (first,)
    assert voice.registry.version == 1
    assert "".join(reply.speech) == "目前只剩一个调查名额，想优先查哪一项？"


@pytest.mark.parametrize("voice", [True], indirect=True)
@pytest.mark.parametrize(
    "parts",
    [
        (CODE, CHANGE),
        (WEB, CODE, CHANGE),
        (CODE, {"operation": "cancel", "investigation_ref": "T1"}),
    ],
)
async def test_mixed_operations_never_reach_handler(voice, parts):
    reply = await voice.say("处理一下。", ("都已经办好了。", *parts), receipts=0)
    assert voice.registry.version == 0
    assert not reply.receipts
    assert "没能确认" in "".join(reply.speech)
    reply.exclude_claim("都已经办好了")
