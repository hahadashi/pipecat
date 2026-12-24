#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Assemble a single foreground completion before admitting two independent starts."""

import json
from copy import copy
from dataclasses import dataclass, field

from loguru import logger

if __package__:
    from .volcengine_confirmation_policy import unique_fields
    from .volcengine_output_guard import contains_tool_markup
else:
    from volcengine_confirmation_policy import unique_fields
    from volcengine_output_guard import contains_tool_markup


@dataclass
class StartPair:
    """One response, shared only by the two native callbacks spawned in its scope."""

    arguments: dict[str, dict]
    receipts: dict[str, dict] = field(default_factory=dict)
    consumed: set[str] = field(default_factory=set)


def valid_start(args: dict, kinds) -> bool:
    """Check the read-only subset of the registered delegate protocol."""
    allowed = {
        "task_type",
        "operation",
        "request",
        "selection_type",
        "target_ids",
        "selection_evidence",
    }
    ids = args.get("target_ids", [])
    return (
        set(args) <= allowed
        and args.get("operation") == "start"
        and isinstance(args.get("task_type"), str)
        and args["task_type"] in kinds
        and isinstance(args.get("request"), str)
        and bool(args["request"].strip())
        and args.get("selection_type", "new_query")
        in ("new_query", "explicit", "reference", "semantic", "multiple")
        and isinstance(args.get("selection_evidence", ""), str)
        and isinstance(ids, list)
        and all(isinstance(item, str) and item.strip() for item in ids)
    )


def _assembled(chunks):
    """Return complete calls in model order. Never salvage a valid prefix of a tool group."""
    calls = {}
    response_id = None
    finish = None
    for chunk in chunks:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        response_id = response_id or getattr(chunk, "id", None)
        if getattr(chunk, "id", None) not in (None, response_id):
            raise ValueError("changed_response")
        for part in (choice.delta and choice.delta.tool_calls) or ():
            if type(part.index) is not int or finish:
                raise ValueError("invalid_index")
            if part.index not in calls:
                full = copy(part)
                full.id = None
                full.function = None
                calls[part.index] = full
            full = calls[part.index]
            if part.id:
                if full.id and full.id != part.id:
                    raise ValueError("changed_call")
                full.id = part.id
            if part.function:
                if full.function is None:
                    full.function = copy(part.function)
                    full.function.name = ""
                    full.function.arguments = ""
                full.function.name += part.function.name or ""
                full.function.arguments += part.function.arguments or ""
        finish = getattr(choice, "finish_reason", None) or finish
    if not calls:
        return []
    if sorted(calls) != list(range(len(calls))) or finish not in ("tool_calls", "stop"):
        raise ValueError("incomplete")
    ordered = [calls[i] for i in range(len(calls))]
    if any(not call.function or not call.function.name for call in ordered):
        raise ValueError("missing_name")
    if not any(call.function.name == "delegate" for call in ordered):
        return []
    if contains_tool_markup(
        "".join(
            c.choices[0].delta.content or "" for c in chunks if c.choices and c.choices[0].delta
        )
    ):
        raise ValueError("protocol")
    if len(ordered) > 2 or any(call.function.name != "delegate" for call in ordered):
        raise ValueError("mixed_or_excess")
    ids = [call.id for call in ordered]
    if not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid_id")
    for call in ordered:
        args = json.loads(call.function.arguments, object_pairs_hook=unique_fields)
        if not isinstance(args, dict) or (len(ordered) == 2 and args.get("operation") != "start"):
            raise ValueError("mixed_operation")
    return ordered


def _delta(template, *, call=None, text=None):
    """Adapt one decision to Pipecat's sequential tool-delta parser."""
    chunk = copy(template)
    choice = copy(template.choices[0])
    choice.delta = copy(choice.delta)
    choice.delta.content = text
    choice.delta.tool_calls = [call] if call else None
    choice.finish_reason = None
    chunk.choices = [choice]
    chunk.usage = None
    return chunk


async def route_starts(stream, manager):
    """Do not send an announcement to TTS before discovering a later tool delta."""
    chunks = []
    try:
        async for chunk in stream:
            chunks.append(chunk)
    finally:
        close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
        if close:
            await close()
    if not manager.inference_current() or manager.registry.closed:
        return
    template = next((c for c in chunks if c.choices and c.choices[0].delta), None)
    try:
        calls = _assembled(chunks)
    except (ValueError, RecursionError):
        logger.info("investigation event=multi_start_invalid_stream")
        manager.reject_multi_start()
        if template:
            yield _delta(template, text="这次没能确认调查请求，请再说一下要查的内容。")
        return
    if not calls:
        for chunk in chunks:
            yield chunk
        return

    # Suppress any speculative text, including text before the first call. Preserve usage.
    for call in calls:
        yield _delta(template, call=call)
    for chunk in chunks:
        if chunk.usage:
            usage = copy(chunk)
            usage.choices = []
            yield usage
