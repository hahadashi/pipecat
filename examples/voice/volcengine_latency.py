#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Call-local timing for the foreground stream and its eventual speech attempt."""

import asyncio
import json
from time import monotonic_ns
from uuid import uuid4

from loguru import logger

from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator


class SpeechTrace:
    """Correlate one reply across asynchronous queues without storing any text."""

    def __init__(self, call_id: str, turn: int | None, mode: str, **report):
        self._ids = dict(call_id=call_id, turn=turn, reply_id=uuid4().hex, **report)
        self.mode = mode
        self._seen = set()

    def __call__(self, event: str, *, time_ns: int | None = None, **fields):
        """Emit the first occurrence only. All timestamps use the same monotonic clock."""
        if event in self._seen:
            return
        self._seen.add(event)
        data = dict(
            self._ids,
            mode=self.mode,
            event=event,
            time_ns=monotonic_ns() if time_ns is None else time_ns,
            **fields,
        )
        logger.info("voice_latency {}", json.dumps(data))

    async def observe(self, stream):
        """Observe provider deltas *before* routing. Never release or alter a chunk here."""
        sentence = SimpleTextAggregator()
        iterator = stream.__aiter__()
        try:
            async for chunk in iterator:
                choice = chunk.choices[0] if chunk.choices else None
                delta = choice.delta if choice else None
                if delta and getattr(delta, "tool_calls", None):
                    self("llm_raw_tool")
                text = getattr(delta, "content", None)
                if sentence is not None and isinstance(text, str) and text:
                    now = monotonic_ns()
                    if text.strip():
                        self("llm_raw_first_text", time_ns=now)
                    async for _ in sentence.aggregate(text):
                        self("llm_first_sentence", time_ns=now)
                        sentence = None
                        break
                yield chunk
            if sentence is not None and "llm_raw_first_text" in self._seen:
                self("llm_first_sentence", boundary="eof")
            self("llm_stream_end")
        except (GeneratorExit, asyncio.CancelledError):
            self("llm_stream_interrupted")
            raise
        finally:
            if iterator is not stream and hasattr(iterator, "aclose"):
                await iterator.aclose()
            close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
            if close:
                await close()
