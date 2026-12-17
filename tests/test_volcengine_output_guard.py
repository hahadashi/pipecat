#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exercise the OpenAI stream before any Voice Studio frame consumer sees text."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from examples.voice.volcengine_github_research import GitHubTargets
from examples.voice.volcengine_output_guard import GuardedLLM
from pipecat.frames.frames import LLMTextFrame
from pipecat.services.openai.llm import OpenAILLMService

WIRE = '<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="delegate">secret</｜｜DSML｜｜ invoke>'


async def replay(parts, count=0):
    llm = object.__new__(GuardedLLM)
    llm._reports_ttfat = False
    target = GitHubTargets()
    target.candidates = (None,) * count
    llm.clarification_target = lambda: target if count else None
    llm.clarification_timeout = 0.1
    llm.push_frame = AsyncMock()
    llm.start_ttfb_metrics = AsyncMock()
    llm.stop_ttfb_metrics = AsyncMock()
    llm.stop_ttfat_metrics = AsyncMock()
    closed = asyncio.Event()

    async def chunks():
        try:
            for part in parts:
                if part is None:
                    await asyncio.sleep(10)
                if isinstance(part, Exception):
                    raise part
                tool = SimpleNamespace(
                    index=0, id="id", function=SimpleNamespace(name="delegate", arguments="{}")
                )
                delta = SimpleNamespace(content=part, tool_calls=[tool] if part is True else None)
                yield SimpleNamespace(
                    usage=None, model=None, choices=[SimpleNamespace(delta=delta)]
                )
        finally:
            closed.set()

    llm.get_chat_completions = AsyncMock(return_value=chunks())
    with patch.object(OpenAILLMService, "run_function_calls", AsyncMock()) as dispatch:
        await llm._process_context(None)
    assert closed.is_set()
    assert llm.get_chat_completions.await_count == 1
    return [
        c.args[0].text
        for c in llm.push_frame.await_args_list
        if isinstance(c.args[0], LLMTextFrame)
    ], dispatch.await_count


@pytest.mark.asyncio
async def test_protocol_split_at_every_boundary():
    for i in range(1, 14):
        assert await replay(["正常文字" + WIRE[:i], WIRE[i:]]) == (["正常文字"], 0)
    assert await replay(list(WIRE), 2) == (["你指的是第一笔还是第二笔？"], 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parts",
    [
        [],
        ["  "],
        ["回答不完整"],
        ["选哪一笔？", WIRE],
        ["<||DSML"],
        ["</｜｜DS"],
        [True],
        [None],
        [OSError("socket")],
        ["哪笔？" * 50],
    ],
)
async def test_one_fallback_without_dispatch(parts):
    assert await replay(parts, 3) == (["你想了解第一笔、第二笔还是第三笔？"], 0)


@pytest.mark.asyncio
async def test_preserve_question_html_and_native_tools():
    assert await replay(["你要看", "部署还是代理？"], 2) == (["你要看部署还是代理？"], 0)
    assert await replay(["正常", "<", "div>", "1 < 2"]) == (["正常", "<div>", "1 < 2"], 0)
    assert await replay([True]) == ([], 1)
    assert await replay([WIRE], 7) == (["你想了解哪一个？可以告诉我序号或关键词。"], 0)


@pytest.mark.asyncio
async def test_user_interruption_propagates_without_fallback():
    task = asyncio.create_task(replay(["哪一个？", None], 2))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
