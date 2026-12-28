#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Assemble independent starts from one completion and acknowledge the whole batch."""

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
class StartBatch:
    """Share one admission decision across native callbacks from the same response.

    Parameters:
        arguments: Tool arguments keyed by call ID in model order.
        receipts: Committed results in the same order, independent of callback order.
        consumed: Calls that have already claimed their result.
    """

    arguments: dict[str, dict]
    receipts: dict[str, dict] = field(default_factory=dict)
    consumed: set[str] = field(default_factory=set)

    def feedback(self, *, question: str = "") -> str:
        """Speak only trusted admission facts, never the model's pre-tool announcement."""
        first = next(iter(self.receipts.values()))
        status = first["status"]
        if status == "delegated":
            labels = [receipt["investigation_ref"] for receipt in self.receipts.values()]
            queued = [
                r["investigation_ref"]
                for r in self.receipts.values()
                if r.get("execution_state") == "queued"
            ]
            if queued:
                started = labels[: len(labels) - len(queued)]
                running = " 和 ".join(started) + " 已启动，" if started else ""
                return f"调查已受理，{running}{'、'.join(queued)} 已排队，有空位会依次启动。"
            if len(labels) == 1:
                return f"调查已受理，编号是 {labels[0]}，查好后我会汇报。"
            count = "两" if len(labels) == 2 else str(len(labels))
            names = "、".join(labels[:-1]) + " 和 " + labels[-1]
            return f"{count}项调查都已受理，编号是 {names}，我会分别汇报。"
        if status == "investigation_limit_reached":
            available = first["available"]
            if first.get("reason") == "report_backlog":
                total = available + first.get("queue_available", 0)
                if total:
                    return f"按待汇报数量上限，目前最多能再受理 {total} 项。这次都没受理，想优先查哪几项？"
                return "还有待汇报的调查，暂时不能再接新任务。这次没有受理。"
            if "queue_available" in first:
                waiting = first["queue_available"]
                return (
                    f"目前能启动 {available} 项，还能排队 {waiting} 项。"
                    "这次都没受理，想优先查哪几项？"
                    if available + waiting
                    else "调查和排队名额都满了，这次没有受理。"
                )
            if not available:
                return "目前调查名额已满，新的调查还没启动，也没有排队。"
            if available == 1:
                return "目前只剩一个调查名额，想优先查哪一项？"
            return f"目前有 {available} 个调查名额，这次还没启动，想优先查哪几项？"
        if status == "duplicate_request":
            return "调查内容有重复，这次还没启动。你希望分别查什么？"
        if status in ("clarification_required", "investigation_target_required"):
            return question or "这次调查还没启动，请再说明一下要查的目标。"
        if status == "start_failed":
            return "这次调查没能启动，请稍后再试。"
        return "这次没能确认调查请求，请再说一下要查的内容。"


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
    return ordered


def _validate_delegations(ordered, chunks):
    """Validate the complete group before forwarding any native delegate callback."""
    if contains_tool_markup(
        "".join(
            c.choices[0].delta.content or "" for c in chunks if c.choices and c.choices[0].delta
        )
    ):
        raise ValueError("protocol")
    if any(call.function.name != "delegate" for call in ordered):
        raise ValueError("mixed_tools")
    ids = [call.id for call in ordered]
    if not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid_id")
    for call in ordered:
        args = json.loads(call.function.arguments, object_pairs_hook=unique_fields)
        if not isinstance(args, dict) or (len(ordered) > 1 and args.get("operation") != "start"):
            raise ValueError("mixed_operation")
        if args.get("operation") not in ("start", "cancel", "replace", "retry_delivery"):
            raise ValueError("unknown_operation")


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


async def read_chunks(stream):
    """Close the provider even if a buffered decision is interrupted."""
    chunks = []
    iterator = stream.__aiter__()
    try:
        async for chunk in iterator:
            chunks.append(chunk)
    finally:
        if iterator is not stream and hasattr(iterator, "aclose"):
            await iterator.aclose()
        close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
        if close:
            await close()
    return chunks


async def route_starts(stream, manager, *, query=None):
    """Keep read-only status turns and speculative speech out of native delegate callbacks."""
    chunks = await read_chunks(stream)
    if not manager.inference_current() or manager.registry.closed:
        return
    template = next((c for c in chunks if c.choices and c.choices[0].delta), None)
    try:
        calls = _assembled(chunks)
        is_query = query is not None and any(c.function.name == query.name for c in calls)
        delegated = (query is None or manager.parallel_starts) and any(
            c.function.name == "delegate" for c in calls
        )
        if delegated and not is_query:
            _validate_delegations(calls, chunks)
    except (ValueError, RecursionError):
        if query is not None and template and query.is_invalid_lookup(chunks):
            yield _delta(template, text=query.reject())
            return
        logger.info("investigation event=multi_start_invalid_stream")
        manager.reject_multi_start()
        if template:
            yield _delta(template, text="这次没能确认调查请求，请再说一下要查的内容。")
        return
    if is_query:
        reply = await query.answer(calls, chunks)
        if reply and manager.inference_current() and not manager.registry.closed:
            yield _delta(template, text=reply)
    elif not delegated:
        for chunk in chunks:
            yield chunk
        return
    else:
        # Suppress speculative text before the first call.
        for call in calls:
            yield _delta(template, call=call)
    for chunk in chunks:
        if chunk.usage:
            usage = copy(chunk)
            usage.choices = []
            yield usage
