#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Drive foreground delivery checks through the same frames as a live call."""

from unittest.mock import AsyncMock, patch

from examples.voice.volcengine_investigations import InvestigationAggregator
from pipecat.frames.frames import Frame, LLMFullResponseEndFrame
from pipecat.processors.frame_processor import FrameDirection


async def output_frame(delivery: InvestigationAggregator, frame: Frame) -> None:
    """Run both aggregators' frame handling without forwarding into a transport."""
    with patch.object(delivery, "push_frame", AsyncMock()):
        await delivery.process_frame(frame, FrameDirection.DOWNSTREAM)


async def end_reply(delivery: InvestigationAggregator) -> None:
    """Send the same tagged response marker through the LLM and output boundaries."""
    end = LLMFullResponseEndFrame()
    await delivery.observe_llm_output(None, end)
    await output_frame(delivery, end)
