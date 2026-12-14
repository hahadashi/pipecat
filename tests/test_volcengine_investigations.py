#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Regression coverage for stale GitHub investigation results in the voice studio."""

import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from examples.voice.volcengine_investigations import (
    InvestigationAggregator,
    InvestigationManager,
    InvestigationResultFrame,
)
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection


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
        manager = InvestigationManager(frontend, aggregator, lambda: None)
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
        self.aggregator = InvestigationAggregator(
            self.context, lambda version: version == self.current_version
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
