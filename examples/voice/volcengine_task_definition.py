#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Task configuration and per-run evidence hooks for background investigations."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

if __package__:
    from .volcengine_delegation_coordinator import DelegationCoordinator
    from .volcengine_target_context import TargetContext
else:
    from volcengine_delegation_coordinator import DelegationCoordinator
    from volcengine_target_context import TargetContext


# Both the worker's speakable draft and a later foreground retelling use this guidance.
SPOKEN_REPORT_STYLE = (
    "用简短自然的中文口语，第一句点明对象，直接说最有用的发现，没查到就直说缺口。"
    "省去开场白、内部任务编号和执行状态，不预告接下来要讲什么。"
)


class EvidencePolicy:
    """Default to waiting for the complete answer and logging no tool arguments."""

    def begin_request(self, request: str) -> None:
        """Record explicit evidence requirements before any tool runs."""

    def expect_tool_result(self, name: str, arguments: Mapping[str, Any]) -> None:
        """Track requested evidence even when a query is cancelled or budget-blocked."""

    def review_text(self, text: str, *, final: bool) -> str:
        """Bound a streamed sentence or complete report to available evidence."""
        return text

    def observe_tool_fetch(self, name: str, arguments: Mapping[str, Any], result: Any) -> None:
        """Receive a fresh response once, before caching and Worker notification."""
        self.observe_tool_result(name, arguments, result)

    def summary_event(self, calls_started: int) -> tuple[str, dict[str, Any]] | None:
        """Optionally publish aggregate telemetry once when the worker exits."""
        return None

    def observe_tool_result(
        self, name: str, arguments: Mapping[str, Any], result: Any
    ) -> tuple[str, dict[str, Any]] | None:
        """Record evidence idempotently and optionally describe a benchmark event.

        A reusable result can arrive before the worker forwards its final tool event.
        Only the forwarded event publishes the benchmark.
        """
        return None

    def can_stream_first_sentence(self, sentence: str) -> bool:
        """Check whether the available evidence supports early submission."""
        return False

    def tool_target(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Select non-sensitive fields for tool decision logs."""
        return {}

    def budget_metadata(self) -> dict[str, Any]:
        """Describe the evidence available when evaluating the budget."""
        return {}

    def report_metadata(self, result: str) -> dict[str, Any]:
        """Describe evidence cited in a completed report."""
        return {}


@dataclass(frozen=True)
class TaskDefinition:
    """Share task instructions and tool names, creating fresh evidence for each run."""

    name: str
    description: str
    request_description: str
    system_prompt: str | Callable[[], str]
    tool_names: tuple[str, ...]
    source: str = ""
    routing_instruction: str = ""
    create_target_context: Callable[[], TargetContext] | None = None
    create_evidence_policy: Callable[[], EvidencePolicy] = EvidencePolicy
    # Pre-admission recovery is opt-in. Sharing an MCP tool with a worker
    # does not by itself make foreground calls candidates for arbitration.
    create_coordinator: Callable[[str, str], DelegationCoordinator | None] | None = None
    reference_terms: tuple[str, ...] = ()

    def prompt_for_run(self) -> str:
        """Resolve dynamic instructions once at worker creation, never at tool registration."""
        return self.system_prompt() if callable(self.system_prompt) else self.system_prompt


@dataclass(frozen=True)
class RegisteredTask:
    """A task and its own allowlist of handlers from one discovered source."""

    definition: TaskDefinition
    tools: tuple[FunctionSchema, ...]


def register_tasks(
    definitions: Iterable[TaskDefinition],
    sources: Mapping[str, Iterable[FunctionSchema]],
    *,
    enabled: bool,
) -> dict[str, RegisteredTask]:
    """Bind complete tool sets independently. Never substitute a same-named tool from another source."""
    if not enabled:
        return {}
    available = {}
    for source, tools in sources.items():
        handlers = {}
        for tool in tools:
            if tool.name in handlers:
                raise ValueError(f"Duplicate tool in {source}: {tool.name}")
            if tool.handler is not None:
                handlers[tool.name] = tool
        available[source] = handlers
    tasks = {}
    for definition in definitions:
        handlers = available.get(definition.source, {})
        if not all(name in handlers for name in definition.tool_names):
            continue
        if definition.name in tasks:
            raise ValueError(f"Duplicate task: {definition.name}")
        tasks[definition.name] = RegisteredTask(
            definition, tuple(handlers[name] for name in definition.tool_names)
        )
    return tasks


def delegation_tool(tasks, handler, *, max_concurrent: int = 1) -> FunctionSchema:
    """Expose registered tasks and explicit investigation references in dual mode."""
    definitions = [task.definition for task in tasks.values()]
    if not definitions:
        raise ValueError("No available investigation tasks")
    selection = {}
    if any(d.create_target_context for d in definitions):
        selection = {
            "selection_type": {
                "type": "string",
                "enum": ["new_query", "explicit", "reference", "semantic", "multiple"],
                "description": "新查询、明确指定、引用、语义选择或多目标。",
            },
            "target_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "引用已展示目标时传入对应 ID 列表。",
            },
            "selection_evidence": {
                "type": "string",
                "description": "逐字引用本轮用户选择目标的原话，不要改写或猜测。新查询省略。",
            },
        }
    if max_concurrent > 1:
        selection["investigation_ref"] = {
            "type": "string",
            "description": (
                "操作已有调查时必填当前任务表中的编号。第 N 项固定指 TN，第一项为 T1，旧编号不重排。"
                "replace 填被替换的旧编号。"
                "start 必须省略。不是提交 SHA 或任务类型，不确定时先问用户。"
            ),
        }
    return FunctionSchema(
        name="delegate",
        description=definitions[0].description
        if len(tasks) == 1
        else " ".join(f"{d.name}：{d.description}" for d in definitions),
        properties={
            **selection,
            "operation": {
                "type": "string",
                "enum": ["start", "replace", "cancel", "retry_delivery"],
                "description": "开始、替换或取消调查。仅在结论因无音频暂停且用户要求重播时用 retry_delivery，不重新调查。",
            },
            "task_type": {
                "type": "string",
                "enum": list(tasks),
                "description": "开始或替换时必须指定任务类型，取消或重播时省略。",
            },
            "request": {
                "type": "string",
                "description": definitions[0].request_description
                if len(tasks) == 1
                else " ".join(f"{d.name}：{d.request_description}" for d in definitions),
            },
        },
        required=["operation"],
        handler=handler,
    )
