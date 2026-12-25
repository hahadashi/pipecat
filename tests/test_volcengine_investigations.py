#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Regression coverage for background investigations in the voice studio."""

import asyncio
import json
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from examples.voice.volcengine_github_research import (
    GITHUB_RESEARCH,
    GitHubEvidencePolicy,
    _cited_patch_commits,
)
from examples.voice.volcengine_investigation_harness import (
    InvestigationBudget,
    InvestigationBudgetSettings,
    InvestigationConclusion,
    InvestigationHarness,
    InvestigationSpeech,
    InvestigationToolCache,
    _FinalReportText,
)
from examples.voice.volcengine_investigation_registry import (
    Investigation,
    InvestigationRef,
    InvestigationRegistry,
)
from examples.voice.volcengine_investigations import (
    INVESTIGATION_REPORT_TEXT_TYPE,
    InvestigationAggregator,
    InvestigationManager,
    InvestigationResultFrame,
    InvestigationSpeechUpdate,
    InvestigationTTS,
    InvestigationUserAggregator,
)
from examples.voice.volcengine_task_definition import (
    SPOKEN_REPORT_STYLE,
    EvidencePolicy,
    TaskDefinition,
)
from examples.voice.volcengine_web_research import web_research_definition
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.volcengine.tts import VolcengineTTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.llm.backend_llm_worker import BackendIdle, BackendOutput, BackendToolCall
from tests.volcengine_frames import output_frame


class TestInvestigationEvidence(TestCase):
    def test_citations_require_a_received_patch_and_unambiguous_sha(self):
        first_commit = "29b8c7e" + "a" * 33
        second_commit = "29b8c7e" + "b" * 33
        cited = _cited_patch_commits(
            f"提交 29B8C7E、{second_commit} 和 deadbeef。", {first_commit, second_commit}
        )
        self.assertEqual(cited, [second_commit])

    def test_chinese_summary_can_cite_a_short_sha(self):
        commit = "29b8c7e" + "a" * 33
        self.assertEqual(_cited_patch_commits("提交29b8c7e修复了停播。", {commit}), [commit])

    def test_final_marker_and_sentence_can_span_tokens(self):
        draft = _FinalReportText()
        self.assertEqual(draft.feed(">"), [])
        self.assertEqual(draft.feed("> 涉及 base_output."), [])
        self.assertEqual(draft.feed("py；修改了停播"), [])
        self.assertEqual(draft.feed("。接下来"), ["涉及 base_output.py；修改了停播。"])
        self.assertEqual(draft.pending, "接下来")

    def test_interim_notes_are_not_early_speech(self):
        draft = _FinalReportText()
        self.assertFalse(draft.feed("正在调查。"))
        self.assertFalse(draft.feed("\n>> 这句话出现在笔记之后。"))

    def test_repeated_report_markers_are_omitted_from_streamed_speech(self):
        draft = _FinalReportText()
        self.assertEqual(draft.feed(">> 核实了一个提交。\n>"), ["核实了一个提交。"])
        self.assertEqual(draft.feed("> 已经读过补丁。\n>> 其余仍待核实"), ["已经读过补丁。"])
        self.assertEqual(draft.remaining_text(), "其余仍待核实")


class TestInvestigationTTS(IsolatedAsyncioTestCase):
    async def test_stream_shares_context_and_flushes_only_when_text_ends(self):
        delivery = SimpleNamespace(
            accept_speech=AsyncMock(return_value=True), is_speech_current=Mock(return_value=True)
        )
        tts = InvestigationTTS(delivery, api_key="test", speaker="test")
        speech = InvestigationSpeech(deque(["首句。"]), accepted=True)
        report = InvestigationResultFrame(messages=[], spoken_text="首句。", speech=speech)
        report.interruptible = False

        async def start_synthesis(_frame, context_id):
            tts._sessions[context_id] = object()

        with (
            patch.object(
                VolcengineTTSService, "_handle_aggregated_text", side_effect=start_synthesis
            ) as speak,
            patch.object(tts, "flush_audio", new_callable=AsyncMock) as flush,
        ):
            await tts.process_frame(report, FrameDirection.DOWNSTREAM)
            self.assertTrue(report.interruptible)
            first, context_id = speak.await_args.args
            self.assertEqual(first.text, "首句。")
            self.assertEqual(first.text_type, INVESTIGATION_REPORT_TEXT_TYPE)
            flush.assert_not_awaited()

            speech.sentences.append("后续细节。")
            speech.finished = True
            await tts.process_frame(InvestigationSpeechUpdate(report), FrameDirection.DOWNSTREAM)
            second, second_context = speak.await_args.args
            self.assertEqual(second.text, "后续细节。")
            self.assertEqual(second.text_type, TextType.SENTENCE)
            self.assertEqual(context_id, second_context)
            flush.assert_awaited_once_with(context_id)

    async def test_interruption_prevents_late_stream_updates_from_reopening_tts(self):
        delivery = SimpleNamespace(
            accept_speech=AsyncMock(return_value=True), is_speech_current=Mock(return_value=True)
        )
        tts = InvestigationTTS(delivery, api_key="test", speaker="test")
        speech = InvestigationSpeech(deque(["首句。"]), accepted=True)
        report = InvestigationResultFrame(messages=[], spoken_text="首句。", speech=speech)
        direction = FrameDirection.DOWNSTREAM
        with (
            patch.object(
                VolcengineTTSService, "_handle_aggregated_text", new_callable=AsyncMock
            ) as speak,
            patch.object(VolcengineTTSService, "_handle_interruption", new_callable=AsyncMock),
        ):
            await tts.process_frame(report, direction)
            await tts._handle_interruption(InterruptionFrame(), direction)
            speech.sentences.append("旧回复的下一句。")
            await tts.process_frame(InvestigationSpeechUpdate(report), direction)
            speak.assert_awaited_once()

    async def test_report_segments_share_one_interruptible_tts_turn(self):
        approval = AsyncMock(return_value=True)
        tts = InvestigationTTS(
            SimpleNamespace(accept_speech=approval), api_key="test", speaker="test"
        )
        report = InvestigationResultFrame(
            messages=[],
            spoken_text="先清理队列；再拦截迟到的音频。 base_output.py 也清理待播帧。 最后一段没有句号",
        )
        report.interruptible = False
        buffer_sizes = []

        async def capture_buffer(_frame, context_id):
            buffer_sizes.append(tts._startup_buffer_ms(context_id))

        with (
            patch.object(
                VolcengineTTSService, "_handle_aggregated_text", side_effect=capture_buffer
            ) as speak,
            patch.object(
                tts, "on_turn_context_completed", wraps=tts.on_turn_context_completed
            ) as finish,
        ):
            await tts.process_frame(report, FrameDirection.DOWNSTREAM)

        approval.assert_awaited_once_with(report)
        self.assertTrue(report.interruptible)
        frames, contexts = zip(*(call.args for call in speak.await_args_list), strict=True)
        self.assertEqual(len(frames), 4)
        self.assertEqual("".join(frame.raw_text for frame in frames), report.spoken_text)
        self.assertEqual(
            [frame.text_type for frame in frames],
            [INVESTIGATION_REPORT_TEXT_TYPE] + [TextType.SENTENCE] * 3,
        )
        self.assertTrue(all(frame.interruptible for frame in frames))
        self.assertIsNotNone(contexts[0])
        self.assertEqual(len(set(contexts)), 1)
        self.assertEqual(buffer_sizes, [500] * 4)
        self.assertEqual(tts._startup_buffer_ms(contexts[0]), 0)
        finish.assert_awaited_once()

    async def test_normal_tts_speak_frame_keeps_its_single_segment(self):
        tts = InvestigationTTS(
            SimpleNamespace(accept_speech=AsyncMock()), api_key="test", speaker="test"
        )
        frame = TTSSpeakFrame("第一句。第二句。")
        with patch.object(
            VolcengineTTSService, "_handle_aggregated_text", new_callable=AsyncMock
        ) as speak:
            await tts.process_frame(frame, FrameDirection.DOWNSTREAM)
        speak.assert_awaited_once()
        self.assertEqual(speak.await_args.args[0].text, frame.text)


class TestInvestigationToolCache(IsolatedAsyncioTestCase):
    async def test_reuses_the_same_parameters_within_a_task(self):
        cache = InvestigationToolCache("")
        fetch = AsyncMock(return_value=("diff", True))
        self.assertEqual(await cache.call("get_commit", {"sha": "A", "page": 1}, fetch), "diff")
        self.assertEqual(await cache.call("get_commit", {"page": 1, "sha": "A"}, fetch), "diff")
        fetch.assert_awaited_once()

        await cache.call("get_commit", {"sha": "B", "page": 1}, fetch)
        await cache.call("get_commit", {"sha": "A", "page": 2}, fetch)
        await cache.call("get_file_contents", {"sha": "A", "page": 1}, fetch)
        await InvestigationToolCache("").call("get_commit", {"sha": "A", "page": 1}, fetch)
        self.assertEqual(fetch.await_count, 5)

    async def test_parallel_calls_share_a_successful_fetch(self):
        cache = InvestigationToolCache("")
        started = asyncio.Event()
        complete = asyncio.Event()

        async def fetch_diff():
            started.set()
            await complete.wait()
            return "diff", True

        fetch = AsyncMock(side_effect=fetch_diff)
        first = asyncio.create_task(cache.call("get_commit", {"sha": "A"}, fetch))
        await started.wait()
        second = asyncio.create_task(cache.call("get_commit", {"sha": "A"}, fetch))
        await asyncio.sleep(0)
        self.assertFalse(second.done())
        complete.set()
        self.assertEqual(await asyncio.gather(first, second), ["diff", "diff"])
        fetch.assert_awaited_once()

    async def test_failed_or_cancelled_fetches_can_be_retried(self):
        cache = InvestigationToolCache("")
        fetch = AsyncMock(side_effect=[("failed", False), asyncio.CancelledError(), ("diff", True)])
        arguments = {"sha": "A"}
        self.assertEqual(await cache.call("get_commit", arguments, fetch), "failed")
        with self.assertRaises(asyncio.CancelledError):
            await cache.call("get_commit", arguments, fetch)
        self.assertEqual(await cache.call("get_commit", arguments, fetch), "diff")
        self.assertEqual(await cache.call("get_commit", arguments, fetch), "diff")
        self.assertEqual(fetch.await_count, 3)


class TestInvestigationBudget(IsolatedAsyncioTestCase):
    async def test_batches_distinguish_proposals_remote_overlap_and_final_inference(self):
        budget = InvestigationBudget(
            "test", InvestigationBudgetSettings(mode="enforce", max_mcp_calls=3)
        )
        budget.start()
        cache = InvestigationToolCache("test", budget)
        context = LLMContextFrame(LLMContext())
        barrier = asyncio.Barrier(2)

        async def parallel_fetch():
            await barrier.wait()
            return "private response", True

        with (
            patch("examples.voice.volcengine_investigation_harness.log_benchmark_event") as log,
            patch("examples.voice.volcengine_investigation_harness.monotonic_ns") as clock,
        ):
            clock.side_effect = [0, 100_000_000, 200_000_000, 250_000_000]
            budget.start_inference()
            # Pipecat broadcasts the same proposals downstream and upstream.
            budget.start_batch(3)
            budget.start_batch(3)
            async with asyncio.timeout(2):
                await asyncio.gather(
                    *(cache.call("search", {"query": q}, parallel_fetch) for q in ("x", "y", "x"))
                )
            budget.prepare_response(context)
            budget.start_inference()
            budget.start_batch(3)
            fetch = AsyncMock(return_value=("private response", True))
            for q in ("x", "z", "overflow"):
                await cache.call("search", {"query": q}, fetch)
            fetch.assert_awaited_once()
            budget.prepare_response(context)
            budget.start_inference()
            budget.finish_batch(completed=False)

        def rows(event):
            return [c.kwargs for c in log.call_args_list if c.args[1] == event]

        rounds = rows("research_inference")
        self.assertEqual([r["inference_round"] for r in rounds], [1, 2, 3])
        self.assertEqual([r["remaining_budget"] for r in rounds], [3, 1, 0])
        batches = rows("research_batch")
        self.assertEqual([b["search_batch"] for b in batches], [1, 2])
        self.assertEqual([b["inference_round"] for b in batches], [1, 2])
        self.assertEqual([b["batch_size"] for b in batches], [3, 3])
        self.assertEqual([b["remote_calls"] for b in batches], [2, 1])
        self.assertEqual([b["parallelism"] for b in batches], [2, 1])
        self.assertEqual([b["batch_elapsed_ms"] for b in batches], [100, 50])
        self.assertTrue(all(b["completed"] for b in batches))
        self.assertNotIn("query", str(batches))
        self.assertNotIn("private", str(batches))

    async def test_cancelled_batch_does_not_count_as_a_completed_round_trip(self):
        budget = InvestigationBudget("test", InvestigationBudgetSettings())
        budget.start()
        cache = InvestigationToolCache("test", budget)
        started = asyncio.Barrier(3)
        stopped = []

        async def fetch():
            try:
                await started.wait()
                await asyncio.Event().wait()
            finally:
                stopped.append(True)

        with patch("examples.voice.volcengine_investigation_harness.log_benchmark_event") as log:
            budget.start_inference()
            budget.start_batch(2)
            async with asyncio.timeout(2), asyncio.TaskGroup() as group:
                jobs = [group.create_task(cache.call("search", {"id": i}, fetch)) for i in range(2)]
                await started.wait()
                for job in jobs:
                    job.cancel()
            budget.finish_batch(completed=False)
            budget.finish_batch(completed=False)
        self.assertEqual(len(stopped), 2)
        (batch,) = [c.kwargs for c in log.call_args_list if c.args[1] == "research_batch"]
        self.assertFalse(batch["completed"])
        self.assertEqual(batch["parallelism"], 2)
        self.assertEqual(batch["remote_calls"], 2)

    async def test_observe_mode_records_excess_queries_without_restricting_tools(self):
        budget = InvestigationBudget("test", InvestigationBudgetSettings(max_mcp_calls=1))
        cache = InvestigationToolCache("test", budget)
        context = LLMContext()
        fetch = AsyncMock(return_value=("result", True))

        with patch("examples.voice.volcengine_investigation_harness.log_benchmark_event") as log:
            budget.start()
            await cache.call("list_commits", {}, fetch)
            budget.prepare_response(LLMContextFrame(context))
            await cache.call("get_commit", {"sha": "29b8c7e"}, fetch)

        self.assertEqual(fetch.await_count, 2)
        self.assertNotEqual(context.tool_choice, "none")
        self.assertEqual(context.get_messages(), [])
        self.assertIn(
            "would_block",
            [
                entry.kwargs["decision"]
                for entry in log.call_args_list
                if "decision" in entry.kwargs
            ],
        )

    async def test_enforcement_keeps_evidence_and_disables_tools_for_the_next_inference(self):
        policy = GitHubEvidencePolicy()
        budget = InvestigationBudget(
            "test", InvestigationBudgetSettings(mode="enforce", max_mcp_calls=1), policy
        )
        budget.start()
        cache = InvestigationToolCache("test", budget)
        patch_result = json.dumps({"sha": "29b8c7e", "files": [{"patch": "diff"}]})
        fetch = AsyncMock(return_value=(patch_result, True))
        arguments = {"sha": "29b8c7e"}
        self.assertEqual(await cache.call("get_commit", arguments, fetch), patch_result)
        self.assertEqual(await cache.call("get_commit", arguments, fetch), patch_result)
        self.assertIn("预算", await cache.call("get_file_contents", {"path": "example.py"}, fetch))
        fetch.assert_awaited_once()
        self.assertEqual(policy.patch_commits, {"29b8c7e"})

        context = LLMContext(
            messages=[{"role": "tool", "tool_call_id": "diff", "content": patch_result}]
        )
        frame = LLMContextFrame(context)
        budget.prepare_response(frame)
        budget.prepare_response(frame)
        self.assertEqual(context.tool_choice, "none")
        evidence, instructions = context.get_messages()
        self.assertEqual(evidence["content"], patch_result)
        self.assertIn("已核实和仍缺失", instructions["content"])

    async def test_parallel_uncached_queries_cannot_overspend(self):
        budget = InvestigationBudget(
            "test", InvestigationBudgetSettings(mode="enforce", max_mcp_calls=1)
        )
        budget.start()
        cache = InvestigationToolCache("test", budget)
        started = asyncio.Event()
        finish = asyncio.Event()

        async def fetch():
            started.set()
            await finish.wait()
            return "result", True

        first = asyncio.create_task(cache.call("get_commit", {"sha": "A"}, fetch))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            rejected = AsyncMock()
            self.assertIn("预算", await cache.call("get_commit", {"sha": "B"}, rejected))
            rejected.assert_not_awaited()
        finally:
            finish.set()
            self.assertEqual(await first, "result")

    async def test_research_deadline_returns_control_for_summary_with_tool_still_running(self):
        budget = InvestigationBudget("test", InvestigationBudgetSettings(mode="enforce"))
        budget.start()
        budget.research_deadline = asyncio.get_running_loop().time() + 0.025
        cache = InvestigationToolCache("test", budget)
        stopped = asyncio.Event()

        async def fetch():
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        self.assertIn(
            "取证窗口内未返回",
            await asyncio.wait_for(cache.call("list_commits", {}, fetch), timeout=2),
        )
        self.assertTrue(stopped.is_set())
        context = LLMContext()
        budget.prepare_response(LLMContextFrame(context))
        self.assertEqual(context.tool_choice, "none")
        self.assertEqual(len(context.get_messages()), 1)


class TestInvestigationDelivery(IsolatedAsyncioTestCase):
    async def test_cancel_discards_old_results(self):
        await self.check_invalidation("cancel")

    async def test_replace_allows_only_new_result(self):
        await self.check_invalidation("replace")

    async def test_successful_delegate_reuses_existing_spoken_confirmation(self):
        for spoke in (True, False):
            with self.subTest(spoke=spoke):
                context = LLMContext()
                aggregator = InvestigationAggregator(context, InvestigationRegistry())
                frontend = SimpleNamespace(
                    create_task=lambda coroutine, name: asyncio.create_task(coroutine, name=name)
                )
                manager = InvestigationManager(
                    frontend, aggregator, {"github_research": SimpleNamespace(run=AsyncMock())}
                )
                callback = AsyncMock()
                await aggregator.observe_llm_output(None, LLMFullResponseStartFrame())
                if spoke:
                    await aggregator.observe_llm_output(None, LLMTextFrame("我这就去查一下。"))
                await aggregator.observe_llm_output(
                    None,
                    FunctionCallsStartedFrame(
                        [FunctionCallFromLLM("delegate", "one", {}, context)]
                    ),
                )
                await manager.delegate(
                    SimpleNamespace(
                        arguments={"operation": "start", "request": "查仓库"},
                        tool_call_id="one",
                        result_callback=callback,
                        pipeline_worker=None,
                    )
                )
                await manager.registry.current.task
                if spoke:
                    callback.assert_awaited_once_with(
                        {"status": "delegated", "version": 1},
                        properties=FunctionCallResultProperties(run_llm=False),
                    )
                else:
                    callback.assert_awaited_once_with({"status": "delegated", "version": 1})

    async def check_invalidation(self, operation):
        context = LLMContext()
        aggregator = InvestigationAggregator(context, InvestigationRegistry())
        aggregator.queue_frame = AsyncMock()
        aggregator._maybe_push_context = AsyncMock()
        frontend = SimpleNamespace(
            create_task=lambda coroutine, name: asyncio.create_task(coroutine, name=name),
            cancel_task=AsyncMock(),
        )
        manager = InvestigationManager(
            frontend, aggregator, {"github_research": SimpleNamespace(run=AsyncMock())}
        )

        async def delegate(action, request=""):
            reply = AsyncMock()
            await manager.delegate(
                SimpleNamespace(
                    arguments={"operation": action, "request": request},
                    tool_call_id=action,
                    result_callback=reply,
                    pipeline_worker=None,
                )
            )
            return reply.await_args.args[0]

        self.assertEqual(await delegate("start", "fork"), {"status": "delegated", "version": 1})
        first = manager.registry.current.ref
        await manager._deliver(first, "An old conclusion already waiting in the queue")
        queued = aggregator.queue_frame.await_args.args[0]

        if operation == "replace":
            self.assertEqual(
                await delegate("replace", "upstream"), {"status": "delegated", "version": 2}
            )
        else:
            self.assertEqual(await delegate("cancel"), {"status": "cancelled", "version": 1})

        await aggregator._handle_llm_messages_append(queued)
        await manager._deliver(first, "A late conclusion from the same invalidated run")
        aggregator.queue_frame.assert_awaited_once()
        aggregator._maybe_push_context.assert_not_awaited()
        self.assertEqual(context.get_messages(), [])

        if operation == "replace":
            await manager._deliver(manager.registry.current.ref, "The upstream conclusion")
            await aggregator._handle_llm_messages_append(aggregator.queue_frame.await_args.args[0])
            (message,) = context.get_messages()
            self.assertIn("The upstream conclusion", message["content"])
            aggregator._maybe_push_context.assert_awaited_once()


class TestInvestigationDeliveryTiming(IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = LLMContext()
        self.registry = InvestigationRegistry()
        self.registry.register(Investigation(InvestigationRef("one", 1), "github", "test"))
        self.queue_speech = AsyncMock()
        self.aggregator = InvestigationAggregator(self.context, self.registry, self.queue_speech)
        self.aggregator.queue_frame = AsyncMock()
        self.aggregator._maybe_push_context = AsyncMock()
        self.result = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Investigation conclusion"}],
            run_llm=True,
            version=1,
            task_id="one",
        )

    async def output(self, frame):
        # These synthetic receipts have no matching tool call in the native aggregator.
        if isinstance(frame, FunctionCallResultFrame):
            with patch.object(LLMAssistantAggregator, "process_frame", new_callable=AsyncMock):
                await self.aggregator.process_frame(frame, FrameDirection.DOWNSTREAM)
        else:
            await output_frame(self.aggregator, frame)

    async def test_reused_confirmation_releases_result_after_audio_and_receipt(self):
        for receipt_first in (True, False):
            with self.subTest(receipt_first=receipt_first):
                self.aggregator.queue_frame.reset_mock()
                turn = self.aggregator.start_user_input()
                await self.aggregator.finish_user_input(turn, has_reply=True)
                await self.aggregator.observe_llm_output(None, LLMFullResponseStartFrame())
                await self.aggregator.observe_llm_output(None, LLMTextFrame("我这就去查一下。"))
                await self.aggregator.observe_llm_output(
                    None,
                    FunctionCallsStartedFrame(
                        [FunctionCallFromLLM("delegate", "ack", {}, self.context)]
                    ),
                )
                end = LLMFullResponseEndFrame()
                await self.aggregator.observe_llm_output(None, end)
                await self.aggregator._handle_llm_messages_append(self.result)
                properties = FunctionCallResultProperties(run_llm=False)
                receipt = FunctionCallResultFrame("delegate", "ack", {}, {}, properties=properties)
                first, second = (receipt, end) if receipt_first else (end, receipt)
                await self.output(first)
                await self.output(
                    FunctionCallResultFrame("delegate", "old", {}, {}, properties=properties)
                )
                self.aggregator.queue_frame.assert_not_awaited()
                await self.output(second)
                self.aggregator.queue_frame.assert_awaited_once_with(self.result)

    async def test_unspoken_text_or_sibling_tool_keeps_the_followup(self):
        await self.aggregator.observe_llm_output(None, LLMFullResponseStartFrame())
        hidden = LLMTextFrame("我去查一下。")
        hidden.skip_tts = True
        await self.aggregator.observe_llm_output(None, hidden)
        delegate = FunctionCallFromLLM("delegate", "ack", {}, self.context)
        await self.aggregator.observe_llm_output(None, FunctionCallsStartedFrame([delegate]))
        self.assertFalse(self.aggregator.can_reuse_confirmation("ack"))

        await self.aggregator.observe_llm_output(None, LLMTextFrame("我这就去查一下。"))
        another_call = FunctionCallFromLLM("get_current_time", "time", {}, self.context)
        await self.aggregator.observe_llm_output(
            None, FunctionCallsStartedFrame([delegate, another_call])
        )
        self.assertFalse(self.aggregator.can_reuse_confirmation("ack"))

    async def llm_reply_end(self, *, tool_call=False):
        await self.aggregator.observe_llm_output(None, LLMFullResponseStartFrame())
        if tool_call:
            await self.aggregator.observe_llm_output(None, FunctionCallsStartedFrame([]))
        frame = LLMFullResponseEndFrame()
        await self.aggregator.observe_llm_output(None, frame)
        return frame

    async def test_holds_result_through_transcript_tool_call_and_playout(self):
        turn = self.aggregator.start_user_input()
        await self.aggregator._handle_llm_messages_append(self.result)
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.output(await self.llm_reply_end(tool_call=True))
        final_reply = await self.llm_reply_end()
        await self.output(BotStartedSpeakingFrame())
        await self.output(final_reply)
        self.assertEqual(self.context.get_messages(), [])
        self.aggregator.queue_frame.assert_not_awaited()

        await self.output(BotStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.aggregator._handle_llm_messages_append(self.result)
        self.assertEqual(self.context.get_messages(), self.result.messages)

    async def test_result_after_transcript_is_held_and_cancelled_before_context_write(self):
        turn = self.aggregator.start_user_input()
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.aggregator._handle_llm_messages_append(self.result)
        self.aggregator.discard_result(self.registry.invalidate(self.result.ref, "cancel"))
        await self.output(await self.llm_reply_end())
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

    async def test_replacement_discards_held_result_and_waits_through_confirmation(self):
        turn = self.aggregator.start_user_input()
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.aggregator._handle_llm_messages_append(self.result)

        self.aggregator.discard_result(self.registry.invalidate(self.result.ref, "replace"))
        self.registry.register(Investigation(InvestigationRef("two", 2), "github", "test"))
        replacement = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Replacement conclusion"}],
            run_llm=True,
            version=2,
            task_id="two",
        )
        await self.aggregator._handle_llm_messages_append(replacement)
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

        await self.output(await self.llm_reply_end())
        self.aggregator.queue_frame.assert_awaited_once_with(replacement)
        await self.aggregator._handle_llm_messages_append(replacement)
        self.assertEqual(self.context.get_messages(), replacement.messages)

    async def test_old_reply_end_cannot_release_during_a_new_turn(self):
        old_reply = await self.llm_reply_end()
        turn = self.aggregator.start_user_input()
        await self.aggregator._handle_llm_messages_append(self.result)
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.output(old_reply)
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

        # A new speech start between queuing and handling must also close the gate.
        await self.output(await self.llm_reply_end())
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        self.aggregator.start_user_input()
        await self.aggregator._handle_llm_messages_append(self.result)
        self.assertEqual(self.context.get_messages(), [])

    async def test_empty_turn_without_reply_releases_held_result(self):
        turn = self.aggregator.start_user_input()
        await self.aggregator._handle_llm_messages_append(self.result)
        await self.aggregator.finish_user_input(turn, has_reply=False)
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)

    async def test_same_turn_uses_prepared_text_after_playout(self):
        turn = self.aggregator.start_user_input()
        self.result.origin_turn = turn
        self.result.spoken_text = "这项改动清理了待发送音频。"
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.output(BotStartedSpeakingFrame())
        await self.aggregator._handle_llm_messages_append(self.result)
        await self.output(await self.llm_reply_end())
        self.queue_speech.assert_not_awaited()

        await self.output(BotStoppedSpeakingFrame())
        await self.aggregator._handle_llm_messages_append(self.result)
        self.queue_speech.assert_awaited_once_with(self.result)
        self.assertTrue(await self.aggregator.accept_speech(self.result))
        self.aggregator._maybe_push_context.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

    async def test_new_user_turn_after_release_returns_to_foreground_delivery(self):
        self.result.origin_turn = self.aggregator.current_turn
        self.result.spoken_text = "原调查结论。"
        await self.aggregator._handle_llm_messages_append(self.result)
        self.queue_speech.assert_awaited_once_with(self.result)

        turn = self.aggregator.start_user_input()
        self.assertFalse(await self.aggregator.accept_speech(self.result))
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.aggregator._handle_llm_messages_append(self.result)
        self.aggregator._maybe_push_context.assert_not_awaited()

        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.output(await self.llm_reply_end())
        await self.aggregator._handle_llm_messages_append(self.result)
        self.queue_speech.assert_awaited_once()
        self.aggregator._maybe_push_context.assert_awaited_once()
        self.assertEqual(self.context.get_messages(), self.result.messages)

    async def test_invalid_result_cannot_start_tts_after_release(self):
        self.result.origin_turn = self.aggregator.current_turn
        self.result.spoken_text = "旧调查结论。"
        await self.aggregator._handle_llm_messages_append(self.result)
        self.queue_speech.assert_awaited_once_with(self.result)

        self.registry.register(self.registry.prepare("github", "test"), replacing=self.result.ref)
        self.assertFalse(await self.aggregator.accept_speech(self.result))
        self.aggregator.queue_frame.assert_not_awaited()
        self.aggregator._maybe_push_context.assert_not_awaited()

    async def test_provisional_sentence_is_held_and_does_not_enter_a_new_turn(self):
        turn = self.aggregator.start_user_input()
        self.result.origin_turn = turn
        self.result.spoken_text = "提早准备的首句。"
        self.result.speech = InvestigationSpeech(deque([self.result.spoken_text]))
        await self.aggregator._handle_llm_messages_append(self.result)
        self.queue_speech.assert_not_awaited()

        new_turn = self.aggregator.start_user_input()
        await self.aggregator.finish_user_input(new_turn, has_reply=False)
        await self.aggregator._handle_llm_messages_append(self.result)
        self.queue_speech.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])


class TestInvestigationForegroundHandoff(IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = LLMContext()
        self.registry = InvestigationRegistry()
        self.registry.register(Investigation(InvestigationRef("one", 1), "github", "test"))
        self.aggregator = InvestigationAggregator(self.context, self.registry)
        self.aggregator.queue_frame = AsyncMock()
        self.aggregator.push_frame = AsyncMock()
        self.result = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Investigation conclusion"}],
            run_llm=True,
            version=1,
            task_id="one",
            origin_turn=0,
        )

    async def process(self, frame):
        await self.aggregator.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def start_with_held_result(self):
        turn = self.aggregator.start_user_input()
        await self.process(UserStartedSpeakingFrame())
        await self.process(self.result)
        self.aggregator.queue_frame.assert_not_awaited()
        return turn

    def inference_frames(self):
        return [
            call.args[0]
            for call in self.aggregator.push_frame.await_args_list
            if isinstance(call.args[0], LLMContextFrame)
        ]

    async def test_empty_turn_ending_before_stop_waits_and_delivers_once(self):
        turn = await self.start_with_held_result()
        await self.aggregator.finish_user_input(turn, has_reply=False)
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

        await self.process(UserStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.process(UserStoppedSpeakingFrame())
        await self.process(self.result)
        await self.process(UserStoppedSpeakingFrame())

        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        self.assertEqual(self.context.get_messages(), self.result.messages)
        self.assertEqual(len(self.inference_frames()), 1)

    async def test_stop_arriving_before_empty_turn_ends_waits_for_turn_end(self):
        turn = await self.start_with_held_result()
        await self.process(UserStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_not_awaited()

        await self.aggregator.finish_user_input(turn, has_reply=False)
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.process(self.result)
        self.assertEqual(len(self.inference_frames()), 1)

    async def test_result_arriving_between_turn_end_and_stop_stays_outside_context(self):
        turn = self.aggregator.start_user_input()
        await self.process(UserStartedSpeakingFrame())
        await self.aggregator.finish_user_input(turn, has_reply=False)
        await self.process(self.result)
        self.assertEqual(self.context.get_messages(), [])
        self.assertEqual(self.inference_frames(), [])

        await self.process(UserStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.process(self.result)
        self.assertEqual(len(self.inference_frames()), 1)

    async def test_cancel_while_waiting_for_stop_discards_result(self):
        turn = await self.start_with_held_result()
        await self.aggregator.finish_user_input(turn, has_reply=False)
        self.aggregator.discard_result(self.registry.invalidate(self.result.ref, "cancel"))
        await self.process(UserStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])
        self.assertEqual(self.inference_frames(), [])

    async def test_replacement_while_waiting_for_stop_delivers_only_current_result(self):
        turn = await self.start_with_held_result()
        await self.aggregator.finish_user_input(turn, has_reply=False)
        self.aggregator.discard_result(self.registry.invalidate(self.result.ref, "replace"))
        self.registry.register(Investigation(InvestigationRef("two", 2), "github", "test"))
        replacement = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Replacement conclusion"}],
            run_llm=True,
            version=2,
            task_id="two",
            origin_turn=turn,
        )
        await self.process(replacement)
        await self.process(self.result)
        self.assertEqual(self.context.get_messages(), [])

        await self.process(UserStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_awaited_once_with(replacement)
        await self.process(replacement)
        self.assertEqual(self.context.get_messages(), replacement.messages)
        self.assertEqual(len(self.inference_frames()), 1)

    async def test_stop_with_pending_foreground_reply_waits_until_playout_ends(self):
        turn = await self.start_with_held_result()
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.process(UserStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_not_awaited()

        start = LLMFullResponseStartFrame()
        await self.aggregator.observe_llm_output(None, start)
        await self.process(start)
        await self.process(BotStartedSpeakingFrame())
        end = LLMFullResponseEndFrame()
        await self.aggregator.observe_llm_output(None, end)
        await self.process(end)
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

        await self.process(BotStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.process(self.result)
        self.assertEqual(len(self.inference_frames()), 1)


class TestInvestigationEmptyTurnPipeline(IsolatedAsyncioTestCase):
    async def test_interim_only_turn_resumes_report_after_delayed_stop(self):
        @dataclass
        class ReleaseStop(Frame):
            pass

        class DelayedUserStop(FrameProcessor):
            stopped_frame: UserStoppedSpeakingFrame | None = None
            messages_before_release = None

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, UserStoppedSpeakingFrame):
                    self.stopped_frame = frame
                elif isinstance(frame, ReleaseStop):
                    self.messages_before_release = list(context.get_messages())
                    if self.stopped_frame is not None:
                        await self.push_frame(self.stopped_frame, direction)
                else:
                    await self.push_frame(frame, direction)

        context = LLMContext()
        registry = InvestigationRegistry()
        registry.register(Investigation(InvestigationRef("one", 1), "github", "test"))
        assistant = InvestigationAggregator(context, registry)
        user = InvestigationUserAggregator(
            context,
            LLMUserAggregatorParams(
                user_turn_strategies=ExternalUserTurnStrategies(),
                user_turn_stop_timeout=0.15,
            ),
            assistant,
        )
        delayed_stop = DelayedUserStop()
        result = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Investigation conclusion"}],
            run_llm=True,
            version=1,
            task_id="one",
            origin_turn=0,
        )
        stopped_turns = []

        @user.event_handler("on_user_turn_started")
        async def on_turn_started(aggregator, strategy):
            await assistant.queue_frame(result)

        @user.event_handler("on_user_turn_stopped")
        async def on_turn_stopped(aggregator, strategy, message):
            stopped_turns.append((strategy, message.content))

        down, up = await run_test(
            Pipeline([user, delayed_stop, assistant]),
            frames_to_send=[
                BotStartedSpeakingFrame(),
                BotStoppedSpeakingFrame(),
                ProposedUserStartedSpeakingFrame(),
                InterimTranscriptionFrame("你", "user", time_now_iso8601()),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.4),
                ReleaseStop(),
                SleepFrame(sleep=0.05),
            ],
        )
        self.assertEqual(stopped_turns, [(None, "")])
        self.assertEqual(delayed_stop.messages_before_release, [])
        self.assertEqual(self.context_messages(up), [result.messages])
        self.assertEqual(self.context_messages(down), [])

    def context_messages(self, frames):
        return [
            frame.context.get_messages() for frame in frames if isinstance(frame, LLMContextFrame)
        ]


class TestInvestigationStreaming(IsolatedAsyncioTestCase):
    async def test_only_supported_sentence_is_eligible_before_backend_idle(self):
        for cited, enabled in [(True, True), (False, True), (True, False)]:
            with self.subTest(cited=cited, enabled=enabled):
                await self.check_report_path(cited=cited, enabled=enabled)

    async def test_missing_body_blocks_stream_and_limits_both_delivery_paths(self):
        await self.check_report_path(cited=True, enabled=True, missing_body=True)

    async def test_draft_after_standalone_marker_is_not_spoken_or_saved_for_retry(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                await self.check_report_path(
                    cited=True, enabled=enabled, suffix=("\n<", "\n待核对的草稿。", "后续草稿。")
                )

    async def check_report_path(self, *, cited, enabled, missing_body=False, suffix=()):
        backend = SimpleNamespace(
            llm=SimpleNamespace(add_event_handler=Mock()), name="test", cancel=AsyncMock()
        )
        aggregator = SimpleNamespace(
            registry=InvestigationRegistry(), queue_frame=AsyncMock(), update_speech=AsyncMock()
        )
        create_backend = Mock(return_value=backend)
        manager = InvestigationManager(
            SimpleNamespace(push_frame=AsyncMock()),
            aggregator,
            {
                "github_research": InvestigationHarness(
                    create_backend, GITHUB_RESEARCH, stream_reports=enabled
                )
            },
        )
        investigation = manager.registry.prepare(
            "github_research", "核实文件全文" if missing_body else "查提交", origin_turn=2
        )
        manager.registry.register(investigation)
        commit = "29b8c7e" + "a" * 33
        first = f"改动来自 {'29b8c7e' if cited else 'deadbee'}，它清理了待播音频。"
        tail = "已核实完整源码。" if missing_body else "等待时间 < 1 秒，额外细节没有句号"

        async def events():
            yield BackendToolCall(
                "result",
                "get_commit",
                "get_commit_1",
                result=json.dumps({"sha": commit, "files": [{"patch": "diff"}]}),
                is_final=True,
            )
            push = backend.llm.add_event_handler.call_args.args[1]
            await push(backend.llm, LLMFullResponseStartFrame())
            await push(backend.llm, LLMTextFrame(f">> {first}"))
            if cited and enabled and not missing_body:
                aggregator.queue_frame.assert_awaited_once()
                report = aggregator.queue_frame.await_args.args[0]
                self.assertEqual(report.spoken_text, first)
                self.assertEqual(list(report.speech.sentences), [first])
                report.speech.accepted = True
            else:
                aggregator.queue_frame.assert_not_awaited()
            await push(backend.llm, LLMTextFrame(tail))
            for part in suffix:
                await push(backend.llm, LLMTextFrame(part))
            yield BackendOutput(first + tail + "".join(suffix))
            yield BackendIdle()

        session = Mock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock()
        session.__aiter__ = Mock(side_effect=events)
        session.send = AsyncMock()
        with patch(
            "examples.voice.volcengine_investigation_harness._BackendSession", return_value=session
        ):
            await manager._run(
                SimpleNamespace(add_workers=AsyncMock()),
                investigation,
            )

        self.assertIsInstance(create_backend.call_args.args[0], InvestigationToolCache)
        backend.cancel.assert_awaited_once_with(reason="investigation finished")
        aggregator.queue_frame.assert_awaited_once()
        result = aggregator.queue_frame.await_args.args[0]
        if cited and enabled and not missing_body:
            aggregator.update_speech.assert_awaited_once_with(result)
            self.assertTrue(result.speech.finished)
            self.assertEqual(result.speech.final_text, first + tail)
            self.assertEqual(list(result.speech.sentences), [first, tail])
        else:
            self.assertIsNone(result.speech)
            if missing_body:
                for text in (result.spoken_text, result.messages[0]["content"]):
                    self.assertIn(first, text)
                    self.assertIn("没能核实", text)
                    self.assertNotIn(tail, text)
            else:
                self.assertEqual(result.spoken_text, first + tail)


class TestInvestigationHarnessLifecycle(IsolatedAsyncioTestCase):
    async def test_cancellation_closes_worker_and_clears_outstanding_tool(self):
        backend = SimpleNamespace(
            llm=SimpleNamespace(add_event_handler=Mock()), name="test", cancel=AsyncMock()
        )
        running = asyncio.Event()
        tool = BackendToolCall("in_progress", "get_commit", "call-1")

        async def events():
            yield tool
            running.set()
            await asyncio.Future()

        session = Mock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        session.__aiter__ = Mock(side_effect=events)
        session.send = AsyncMock()
        emit = AsyncMock()
        parent = SimpleNamespace(add_workers=AsyncMock())
        harness = InvestigationHarness(lambda *_: backend, GITHUB_RESEARCH)
        with patch(
            "examples.voice.volcengine_investigation_harness._BackendSession", return_value=session
        ):
            task = asyncio.create_task(
                harness.run(
                    parent,
                    "读取提交",
                    task_id="test",
                    version=1,
                    is_current=lambda: True,
                    emit=emit,
                )
            )
            try:
                await asyncio.wait_for(running.wait(), timeout=2)
            finally:
                task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        parent.add_workers.assert_awaited_once_with(backend, watch=False)
        session.send.assert_awaited_once_with("读取提交")
        session.__aexit__.assert_awaited_once()
        backend.cancel.assert_awaited_once_with(reason="investigation finished")
        self.assertEqual(
            [call.args[0] for call in emit.await_args_list],
            [tool, BackendToolCall("cancelled", "get_commit", "call-1")],
        )

    async def test_invalidated_harness_callback_cannot_queue_late_speech_or_result(self):
        entered = asyncio.Event()
        released = asyncio.Event()
        aggregator = SimpleNamespace(
            registry=InvestigationRegistry(), queue_frame=AsyncMock(), discard_result=Mock()
        )
        frontend = SimpleNamespace(push_frame=AsyncMock())

        async def run(_parent, _request, *, task_id, version, is_current, emit):
            self.assertEqual((task_id, version), ("old", 1))
            self.assertTrue(is_current())
            entered.set()
            await released.wait()
            self.assertFalse(is_current())
            await emit(InvestigationSpeech(deque(["迟到的首句。"])))
            await emit(InvestigationConclusion("迟到的旧结论。"))
            await emit(BackendToolCall("cancelled", "get_commit", "call-1"))

        manager = InvestigationManager(
            frontend, aggregator, {"github_research": SimpleNamespace(run=run)}
        )
        investigation = Investigation(
            InvestigationRef("old", 1), "github_research", "查旧仓库", origin_turn=1
        )
        manager.registry.register(investigation)
        task = asyncio.create_task(manager._run(None, investigation))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            self.assertEqual(manager.invalidate("replace"), 1)
            manager.registry.register(
                manager.registry.prepare("github_research", "查新仓库", origin_turn=2)
            )
        finally:
            released.set()
            await task

        aggregator.discard_result.assert_called_once_with(investigation)
        aggregator.queue_frame.assert_not_awaited()
        frontend.push_frame.assert_awaited_once()
        self.assertEqual(frontend.push_frame.await_args.args[0].tool_call_id, "call-1")


class TestTaskDefinition(IsolatedAsyncioTestCase):
    def test_spoken_guidance_keeps_each_tasks_evidence_and_output_protocol(self):
        for mode in ("baseline", "guided", "dated", "parallel"):
            with self.subTest(mode=mode):
                definition = web_research_definition(mode)
                prompt = definition.prompt_for_run()
                self.assertIn("依据搜索摘要", prompt)
                self.assertIn(">>", prompt)
                self.assertEqual(prompt.count(SPOKEN_REPORT_STYLE), 1)
                self.assertNotIn(SPOKEN_REPORT_STYLE, definition.routing_instruction)
        github = GITHUB_RESEARCH.prompt_for_run()
        self.assertIn("已核实的提交 SHA", github)
        self.assertIn(">>", github)
        self.assertEqual(github.count(SPOKEN_REPORT_STYLE), 1)

    def test_only_actual_patches_can_enable_github_streaming(self):
        policy = GITHUB_RESEARCH.create_evidence_policy()
        args = {"sha": "29b8c7e", "path": "a.py", "extra": "private"}
        self.assertEqual(policy.tool_target(args), {"sha": "29b8c7e", "path": "a.py"})
        for tool, value in [
            ("get_commit", "malformed"),
            ("get_commit", {"files": [{"patch": ""}]}),
            ("get_file_contents", {"files": [{"patch": "diff"}]}),
            ("get_file_contents", "File downloaded successfully"),
        ]:
            self.assertIsNone(policy.observe_tool_result(tool, args, value))
        self.assertFalse(policy.can_stream_first_sentence("提交 29b8c7e。"))
        self.assertTrue(policy.report_metadata("")["file_gap"])
        policy = GITHUB_RESEARCH.create_evidence_policy()
        for _ in range(2):
            self.assertEqual(
                policy.observe_tool_result("get_commit", args, {"files": [{"patch": "diff"}]}),
                ("patch_received", {"commit": "29b8c7e"}),
            )
        self.assertEqual(policy.budget_metadata(), {"patch_commits": ["29b8c7e"]})
        self.assertEqual(
            policy.report_metadata("提交 29b8c7e。")["cited_patch_commits"], ["29b8c7e"]
        )
        self.assertTrue(policy.can_stream_first_sentence("提交 29b8c7e。"))
        self.assertFalse(
            GITHUB_RESEARCH.create_evidence_policy().can_stream_first_sentence("提交 29b8c7e。")
        )

    async def test_non_repository_task_streams_only_with_current_run_evidence(self):
        class WeatherEvidence(EvidencePolicy):
            forecast = None

            def observe_tool_result(self, name, arguments, result):
                if name == "forecast":
                    self.forecast = result

            def can_stream_first_sentence(self, sentence):
                return self.forecast == sentence

        definition = TaskDefinition(
            name="weather",
            description="天气调查",
            request_description="要查询的城市",
            system_prompt="只报告已取得的天气预报。",
            tool_names=("forecast",),
            create_evidence_policy=WeatherEvidence,
        )
        answer = "上海晴天。"
        create = Mock()
        harness = InvestigationHarness(create, definition)
        manager = InvestigationManager(
            Mock(), Mock(registry=InvestigationRegistry()), {"weather": harness}
        )
        tool = manager.tool()
        self.assertEqual(tool.description, definition.description)
        self.assertEqual(tool.properties["request"]["description"], definition.request_description)
        parent = SimpleNamespace(add_workers=AsyncMock())

        async def run_version(version):
            backend = SimpleNamespace(
                llm=SimpleNamespace(add_event_handler=Mock()), name="weather", cancel=AsyncMock()
            )
            create.return_value = backend
            emit = AsyncMock()
            fetch = AsyncMock(return_value=(answer, True))

            async def events():
                cache, task = create.call_args.args
                self.assertIs(task, definition)
                push = backend.llm.add_event_handler.call_args.args[1]
                await push(backend.llm, LLMFullResponseStartFrame())
                if version == 1:
                    for _ in range(2):
                        await cache.call(task.tool_names[0], {"city": "上海"}, fetch)
                    fetch.assert_awaited_once()
                await push(backend.llm, LLMTextFrame(">> " + answer))
                if version == 1:
                    self.assertIsInstance(emit.await_args.args[0], InvestigationSpeech)
                    emit.await_args.args[0].accepted = True
                else:
                    emit.assert_not_awaited()
                yield BackendOutput(answer)
                yield BackendIdle()

            session = Mock(send=AsyncMock())
            session.__aenter__ = AsyncMock(return_value=session)
            session.__aexit__ = AsyncMock(return_value=False)
            session.__aiter__ = Mock(side_effect=events)
            with patch(
                "examples.voice.volcengine_investigation_harness._BackendSession",
                return_value=session,
            ):
                await harness.run(
                    parent,
                    "查天气",
                    task_id=str(version),
                    version=version,
                    is_current=lambda: True,
                    emit=emit,
                )
            session.send.assert_awaited_once_with("查天气")
            backend.cancel.assert_awaited_once()
            if version == 1:
                self.assertTrue(emit.await_args.args[0].finished)
            else:
                emit.assert_awaited_once_with(InvestigationConclusion(answer, spoken_text=answer))

        await run_version(1)
        await run_version(2)

    def test_default_policy_waits_and_does_not_log_tool_arguments(self):
        policy = EvidencePolicy()
        self.assertFalse(policy.can_stream_first_sentence("数据已核实。"))
        self.assertEqual(policy.tool_target({"query": "sensitive"}), {})
        self.assertEqual(policy.report_metadata("已核实"), {})

    def test_embedded_file_receipt_does_not_prove_a_patch_was_seen(self):
        try:
            from mcp import StdioServerParameters
            from mcp.types import (
                CallToolResult,
                EmbeddedResource,
                TextContent,
                TextResourceContents,
            )
        except ImportError:
            self.skipTest("MCP is optional")
        from pipecat.services.mcp_service import MCPClient

        client = MCPClient(server_params=StdioServerParameters(command="unused"))
        receipt = "File downloaded successfully"
        response = CallToolResult(
            content=[
                TextContent(type="text", text=receipt),
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri="file:///example.py", text="def example(): pass"
                    ),
                ),
            ]
        )
        visible = client._results_text("get_file_contents", response)
        self.assertEqual(visible, receipt)
        policy = GitHubEvidencePolicy()
        self.assertIsNone(
            policy.observe_tool_result("get_file_contents", {"sha": "29b8c7e"}, visible)
        )
        self.assertEqual(policy.budget_metadata(), {"patch_commits": []})
