#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Keep serialized tool syntax out of Voice Studio text frames."""

import asyncio
import re
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from loguru import logger
from openai import APIError

from pipecat.services.openai.llm import OpenAILLMService

# Preserve offsets when normalizing the two spellings of the vertical bar.
_PREFIXES = ("<||dsml", "</||dsml", "<|dsml", "</|dsml")
_QUESTION = re.compile(r"[?？]|哪[一个笔条项]|还是|请[选说]|能否")


class _Rejected(Exception):
    """Abort this completion before it can dispatch tools or emit unsafe text."""


@dataclass
class _Response:
    target: Any = None
    suffix: str = ""
    question: str = ""
    emitted: bool = False

    def feed(self, text: str) -> tuple[str, bool]:
        """Hold only a possible marker prefix across deltas."""
        text = self.suffix + text
        self.suffix = ""
        normalized = text.replace("｜", "|").translate(_ASCII_LOWER)
        pos = normalized.find("<")
        while pos != -1:
            if normalized.startswith(_PREFIXES, pos):
                return text[:pos], True
            if len(text) - pos < 8 and any(p.startswith(normalized[pos:]) for p in _PREFIXES):
                self.suffix = text[pos:]
                return text[:pos], False
            pos = normalized.find("<", pos + 1)
        return text, False


_ASCII_LOWER = str.maketrans("DSML", "dsml")


def contains_tool_markup(text: str) -> bool:
    """Apply the same protocol guard even when pre-tool speech will be suppressed."""
    state = _Response()
    _, blocked = state.feed(text)
    return blocked or "|" in state.suffix.replace("｜", "|")


_response: ContextVar[_Response | None] = ContextVar("voice_response", default=None)


class GuardedLLM(OpenAILLMService):
    """Filter before Pipecat publishes text to observers, TTS or a backend worker."""

    clarification_timeout = 5.0

    def clarification_target(self):
        """Only the foreground model asks the user for a choice."""
        return None

    async def _push_llm_text(self, text):
        state = _response.get()
        if state is None:
            return await super()._push_llm_text(text)
        safe, blocked = state.feed(text)
        if state.target is not None:
            state.question += safe
            if len(state.question) > 120:
                raise _Rejected("long_clarification")
        elif safe:
            state.emitted |= bool(safe.strip())
            await super()._push_llm_text(safe)
        if blocked:
            raise _Rejected("protocol")

    async def run_function_calls(self, function_calls):
        state = _response.get()
        if state and state.target is not None:
            raise _Rejected("unexpected_tool")
        await super().run_function_calls(function_calls)

    async def _process_context(self, context):
        target = self.clarification_target()
        state = _Response(target)
        token = _response.set(state)
        try:
            try:
                async with asyncio.timeout(self.clarification_timeout if target else None):
                    await super()._process_context(context)
                if state.suffix and "|" in state.suffix.replace("｜", "|"):
                    raise _Rejected("partial_protocol")
                if target is None:
                    if state.suffix:
                        await super()._push_llm_text(state.suffix)
                    return
                reply = state.question.strip()
                if not _QUESTION.search(reply):
                    raise _Rejected("missing_question")
            except (_Rejected, TimeoutError, APIError, OSError) as exc:
                if target is None and not isinstance(exc, _Rejected):
                    raise
                reason = str(exc) if isinstance(exc, _Rejected) else type(exc).__name__
                logger.warning(
                    "voice_output event=blocked reason={} clarification={}",
                    reason,
                    target is not None,
                )
                if target is None:
                    if not state.emitted:
                        await super()._push_llm_text("这次没能生成有效回答。")
                    return
                reply = target.fallback_question()
            if self.clarification_target() is target:
                await super()._push_llm_text(reply)
        finally:
            _response.reset(token)
