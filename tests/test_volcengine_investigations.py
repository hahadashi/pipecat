#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Regression coverage for GitHub investigations in the voice studio."""

import asyncio
import json
from collections import deque
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from examples.voice.volcengine_investigations import (
    INVESTIGATION_REPORT_TEXT_TYPE,
    Investigation,
    InvestigationAggregator,
    InvestigationManager,
    InvestigationResultFrame,
    InvestigationSpeech,
    InvestigationSpeechUpdate,
    InvestigationToolCache,
    InvestigationTTS,
    _cited_patch_commits,
    _FinalReportText,
)
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.volcengine.tts import VolcengineTTSService
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.workers.llm.backend_llm_worker import BackendIdle, BackendOutput, BackendToolCall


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


class TestInvestigationDelivery(IsolatedAsyncioTestCase):
    async def test_cancel_discards_old_results(self):
        await self.check_invalidation("cancel")

    async def test_replace_allows_only_new_result(self):
        await self.check_invalidation("replace")

    async def check_invalidation(self, operation):
        context = LLMContext()
        aggregator = InvestigationAggregator(context, lambda version: manager.is_current(version))
        aggregator.queue_frame = AsyncMock()
        aggregator._maybe_push_context = AsyncMock()
        frontend = SimpleNamespace(
            create_task=lambda coroutine, name: asyncio.create_task(coroutine, name=name),
            cancel_task=AsyncMock(),
        )
        manager = InvestigationManager(frontend, aggregator, lambda _task_id: None)
        manager._run = AsyncMock()

        async def delegate(action, request=""):
            reply = AsyncMock()
            await manager.delegate(
                SimpleNamespace(
                    arguments={"operation": action, "request": request},
                    result_callback=reply,
                    pipeline_worker=None,
                )
            )
            return reply.await_args.args[0]

        self.assertEqual(await delegate("start", "fork"), {"status": "delegated", "version": 1})
        await manager._deliver(1, "An old conclusion already waiting in the queue")
        queued = aggregator.queue_frame.await_args.args[0]

        if operation == "replace":
            self.assertEqual(
                await delegate("replace", "upstream"), {"status": "delegated", "version": 2}
            )
        else:
            self.assertEqual(await delegate("cancel"), {"status": "cancelled", "version": 1})

        await aggregator._handle_llm_messages_append(queued)
        await manager._deliver(1, "A late conclusion from the same invalidated run")
        aggregator.queue_frame.assert_awaited_once()
        aggregator._maybe_push_context.assert_not_awaited()
        self.assertEqual(context.get_messages(), [])

        if operation == "replace":
            await manager._deliver(2, "The upstream conclusion")
            await aggregator._handle_llm_messages_append(aggregator.queue_frame.await_args.args[0])
            (message,) = context.get_messages()
            self.assertIn("The upstream conclusion", message["content"])
            aggregator._maybe_push_context.assert_awaited_once()


class TestInvestigationDeliveryTiming(IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = LLMContext()
        self.current_version = 1
        self.queue_speech = AsyncMock()
        self.aggregator = InvestigationAggregator(
            self.context, lambda version: version == self.current_version, self.queue_speech
        )
        self.aggregator.queue_frame = AsyncMock()
        self.aggregator._maybe_push_context = AsyncMock()
        self.result = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Investigation conclusion"}],
            run_llm=True,
            version=1,
        )

    async def output(self, frame):
        with patch.object(LLMAssistantAggregator, "process_frame", new_callable=AsyncMock):
            await self.aggregator.process_frame(frame, FrameDirection.DOWNSTREAM)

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
        self.aggregator._bot_speaking = True
        await self.output(final_reply)
        self.assertEqual(self.context.get_messages(), [])
        self.aggregator.queue_frame.assert_not_awaited()

        self.aggregator._bot_speaking = False
        await self.output(BotStoppedSpeakingFrame())
        self.aggregator.queue_frame.assert_awaited_once_with(self.result)
        await self.aggregator._handle_llm_messages_append(self.result)
        self.assertEqual(self.context.get_messages(), self.result.messages)

    async def test_result_after_transcript_is_held_and_cancelled_before_context_write(self):
        turn = self.aggregator.start_user_input()
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.aggregator._handle_llm_messages_append(self.result)
        self.current_version = None
        self.aggregator.discard_result(1)
        await self.output(await self.llm_reply_end())
        self.aggregator.queue_frame.assert_not_awaited()
        self.assertEqual(self.context.get_messages(), [])

    async def test_replacement_discards_held_result_and_waits_through_confirmation(self):
        turn = self.aggregator.start_user_input()
        await self.aggregator.finish_user_input(turn, has_reply=True)
        await self.aggregator._handle_llm_messages_append(self.result)

        self.current_version = 2
        self.aggregator.discard_result(1)
        replacement = InvestigationResultFrame(
            messages=[{"role": "developer", "content": "Replacement conclusion"}],
            run_llm=True,
            version=2,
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
        self.aggregator._bot_speaking = True
        await self.aggregator._handle_llm_messages_append(self.result)
        await self.output(await self.llm_reply_end())
        self.queue_speech.assert_not_awaited()

        self.aggregator._bot_speaking = False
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

        self.current_version = 2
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


class TestInvestigationStreaming(IsolatedAsyncioTestCase):
    async def test_only_supported_sentence_is_eligible_before_backend_idle(self):
        for cited, enabled in [(True, True), (False, True), (True, False)]:
            with self.subTest(cited=cited, enabled=enabled):
                await self.check_report_path(cited=cited, enabled=enabled)

    async def check_report_path(self, *, cited, enabled):
        backend = SimpleNamespace(
            llm=SimpleNamespace(add_event_handler=Mock()), name="test", cancel=AsyncMock()
        )
        aggregator = SimpleNamespace(queue_frame=AsyncMock(), update_speech=AsyncMock())
        manager = InvestigationManager(
            SimpleNamespace(push_frame=AsyncMock()),
            aggregator,
            lambda _: backend,
            stream_reports=enabled,
        )
        investigation = manager._current = Investigation(1, task_id="test", origin_turn=2)
        commit = "29b8c7e" + "a" * 33
        first = f"改动来自 {'29b8c7e' if cited else 'deadbee'}，它清理了待播音频。"
        tail = "额外细节没有句号"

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
            if cited and enabled:
                aggregator.queue_frame.assert_awaited_once()
                report = aggregator.queue_frame.await_args.args[0]
                self.assertEqual(report.spoken_text, first)
                self.assertEqual(list(report.speech.sentences), [first])
                report.speech.accepted = True
            else:
                aggregator.queue_frame.assert_not_awaited()
            await push(backend.llm, LLMTextFrame(tail))
            yield BackendOutput(first + tail)
            yield BackendIdle()

        session = Mock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock()
        session.__aiter__ = Mock(side_effect=events)
        session.send = AsyncMock()
        with patch(
            "examples.voice.volcengine_investigations._BackendSession", return_value=session
        ):
            await manager._run(SimpleNamespace(add_workers=AsyncMock()), investigation, "查提交")

        aggregator.queue_frame.assert_awaited_once()
        result = aggregator.queue_frame.await_args.args[0]
        if cited and enabled:
            aggregator.update_speech.assert_awaited_once_with(result)
            self.assertTrue(result.speech.finished)
            self.assertEqual(list(result.speech.sentences), [first, tail])
        else:
            self.assertIsNone(result.speech)
            self.assertEqual(result.spoken_text, first + tail)
