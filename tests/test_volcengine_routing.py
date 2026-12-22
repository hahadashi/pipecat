#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline checks for task discovery, foreground routing and GitHub file coverage."""

import asyncio
import hashlib
import json
import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from examples.voice.volcengine_github_research import GITHUB_RESEARCH, GitHubEvidencePolicy
from examples.voice.volcengine_investigation_harness import (
    InvestigationBudget,
    InvestigationBudgetSettings,
    InvestigationToolCache,
)
from examples.voice.volcengine_investigation_registry import InvestigationRegistry
from examples.voice.volcengine_investigations import InvestigationManager
from examples.voice.volcengine_task_definition import (
    TaskDefinition,
    delegation_tool,
    register_tasks,
)
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

pytest.importorskip("mcp")
from mcp.types import CallToolResult, EmbeddedResource, TextContent, TextResourceContents

from examples.voice.volcengine_github_files import MAX_FILE_CHARS, file_result

CLOCK = TaskDefinition(
    "clock_test", "时间调查", "提供时区", "用时间工具。", ("get_current_time",), source="clock"
)
SHA = "a" * 40
ARGS = dict(owner="owner", repo="demo", sha=SHA, path="src/example.py")


def tool(name):
    return FunctionSchema(name, "test", {}, [], AsyncMock())


@pytest.mark.parametrize(
    ("enabled", "clock", "github", "names"),
    [
        (False, True, True, []),
        (True, False, False, []),
        (True, True, False, ["clock_test"]),
        (True, False, True, ["github_research"]),
        (True, True, True, ["github_research", "clock_test"]),
    ],
)
def test_registry_requires_every_handler_and_only_exposes_available_types(
    enabled, clock, github, names
):
    sources = {
        "clock": [tool("get_current_time")] if clock else [],
        "github": [tool(n) for n in GITHUB_RESEARCH.tool_names if github or n != "get_commit"],
    }
    tasks = register_tasks([GITHUB_RESEARCH, CLOCK], sources, enabled=enabled)
    assert list(tasks) == names
    if tasks:
        assert delegation_tool(tasks, None).properties["task_type"]["enum"] == names
    else:
        with pytest.raises(ValueError):
            delegation_tool(tasks, None)


def test_source_bound_tools_cannot_be_substituted():
    other = replace(CLOCK, name="second", source="other")
    a, b = tool("get_current_time"), tool("get_current_time")
    tasks = register_tasks([CLOCK, other], {"clock": [a], "other": [b]}, enabled=True)
    assert tasks["clock_test"].tools == (a,)
    assert tasks["second"].tools == (b,)
    assert not register_tasks([other], {"clock": [a]}, enabled=True)


@pytest.mark.asyncio
async def test_invalid_replacement_does_not_cancel_or_reroute_live_task():
    workers = {
        d.name: SimpleNamespace(definition=d, run=AsyncMock()) for d in (CLOCK, GITHUB_RESEARCH)
    }
    frontend = SimpleNamespace(
        create_task=lambda coro, name: asyncio.create_task(coro), cancel_task=AsyncMock()
    )
    aggregator = SimpleNamespace(
        registry=InvestigationRegistry(),
        current_turn=1,
        discard_result=Mock(),
        can_reuse_confirmation=lambda _: False,
    )
    manager = InvestigationManager(frontend, aggregator, workers)

    async def call(**arguments):
        callback = AsyncMock()
        await manager.delegate(
            SimpleNamespace(
                arguments=arguments,
                tool_call_id="test",
                result_callback=callback,
                pipeline_worker=None,
            )
        )
        return callback.await_args.args[0]["status"]

    assert await call(operation="start", request="查询") == "invalid_task_type"
    assert await call(operation="start", task_type="clock_test", request="测试") == "delegated"
    current = manager.registry.current
    assert "正在执行" in manager.routing_state()
    for invalid in ("unavailable", [], None):
        assert (
            await call(operation="replace", task_type=invalid, request="改查")
            == "invalid_task_type"
        )
    assert (
        await call(operation="replace", task_type="github_research", request=" ")
        == "invalid_operation_or_request"
    )
    assert manager.registry.current is current
    aggregator.discard_result.assert_not_called()
    frontend.cancel_task.assert_not_awaited()
    await current.task
    workers["clock_test"].run.assert_awaited_once()
    assert "已结束执行" in manager.routing_state()
    assert (
        await call(operation="replace", task_type="github_research", request="改查提交")
        == "delegated"
    )
    await manager.registry.current.task
    workers["github_research"].run.assert_awaited_once()
    assert await call(operation="cancel") == "cancelled"
    assert manager.registry.current is None


@pytest.fixture
def app(monkeypatch):
    pytest.importorskip("aiortc")
    root = Path(__file__).resolve().parents[1] / "examples/voice"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")
    monkeypatch.setenv("BRAVE_API_KEY", "")
    monkeypatch.setenv("VOLCENGINE_BACKEND_AGENT", "1")
    with patch("dotenv.load_dotenv", return_value=False):
        return runpy.run_path(str(root / "volcengine-cascade.py"))


@pytest.mark.asyncio
async def test_no_github_with_real_clock_and_independent_registration(app):
    async with app["load_tools"](definitions=[GITHUB_RESEARCH, CLOCK]) as (tools, tasks):
        assert list(tasks) == ["clock_test"]
        prompt = app["frontend_instructions"](tools, tasks)
        assert "clock_test" in prompt and "GitHub" not in prompt
        assert "delegate" not in app["frontend_instructions"](tools, {})
        received = AsyncMock()
        await (
            tasks["clock_test"]
            .tools[0]
            .handler(
                SimpleNamespace(
                    function_name="get_current_time",
                    arguments={"timezone": "UTC"},
                    tool_call_id="t",
                    result_callback=received,
                )
            )
        )
        assert "UTC" in str(received.await_args)
    async with app["load_tools"]() as (_, tasks):
        assert not tasks


def response(
    path="src/example.py",
    revision=SHA,
    body="def example(): pass",
    repo="owner/demo",
    receipt=None,
):
    if receipt is None:
        raw = body.encode()
        digest = hashlib.sha1(
            f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False
        ).hexdigest()
        receipt = f"downloaded (SHA: {digest})"
    resource = TextResourceContents(uri=f"repo://{repo}/sha/{revision}/contents/{path}", text=body)
    return CallToolResult(
        content=[
            TextContent(type="text", text=receipt),
            EmbeddedResource(type="resource", resource=resource),
        ]
    )


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        (dict(path="other.py"), "source_mismatch"),
        (dict(repo="other/demo"), "source_mismatch"),
        (dict(revision="b" * 40), "version_mismatch"),
        (dict(body=""), "no_body"),
        (dict(body="x" * (MAX_FILE_CHARS + 1)), "partial"),
        (dict(receipt="downloaded"), "unverified"),
        (dict(receipt="truncated"), "partial"),
        (dict(receipt="SHA: " + "0" * 40), "content_mismatch"),
    ],
)
def test_invalid_resource_is_never_full_evidence(kwargs, status):
    text, reusable = file_result(ARGS, response(**kwargs), None)
    data = json.loads(text)
    assert not reusable and data["status"] == status
    assert len(data["text"]) <= MAX_FILE_CHARS
    if "mismatch" in status:
        assert not data["text"]


@pytest.mark.asyncio
async def test_file_payload_reaches_frontend_and_backend_and_only_full_result_reused(app):
    raw = b"print(42)"
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    res = response(body=raw.decode(), receipt=f"downloaded (SHA: {digest})")
    client = app["InvestigationMCPClient"](
        server_params=app["StdioServerParameters"](command="unused")
    )
    client._run_tool = AsyncMock(return_value=(res, None))
    direct = await client._call_tool_text("get_file_contents", ARGS)
    assert json.loads(direct)["text"] == raw.decode()
    policy = GitHubEvidencePolicy()
    policy.begin_request(f"核对 owner/demo 的提交 {SHA} 的 src/example.py 全文")
    cache = InvestigationToolCache(
        "", InvestigationBudget("", InvestigationBudgetSettings(), policy)
    )
    callback = AsyncMock()
    for _ in range(2):
        await client.call_for_investigation(
            SimpleNamespace(
                function_name="get_file_contents",
                arguments=ARGS,
                app_resources=cache,
                result_callback=callback,
            )
        )
    assert client._run_tool.await_count == 2
    assert callback.await_args.args[0] == direct
    assert not policy.report_metadata("")["file_gap"]
    assert policy.review_text("已核实全文。", final=True) == "已核实全文。"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason", ["receipt", "timeout", "budget", "wrong_path", "other_revision", "partial"]
)
async def test_missing_file_blocks_early_speech_and_preserves_supported_details(reason):
    policy = GitHubEvidencePolicy()
    policy.begin_request(f"核实 owner/demo 提交 {SHA} 的 src/example.py 全文")
    budget = InvestigationBudget(
        "", InvestigationBudgetSettings(mode="enforce", max_mcp_calls=1), policy
    )
    budget.start()
    cache = InvestigationToolCache("", budget)
    policy.observe_tool_result("get_commit", ARGS, {"sha": SHA, "files": [{"patch": "diff"}]})
    args = ARGS.copy()
    res = response()
    if reason == "receipt":
        res = CallToolResult(
            content=[TextContent(type="text", text="File downloaded successfully")]
        )
    elif reason == "partial":
        res = response(receipt="partial content")
    elif reason == "budget":
        budget.calls_started = 1
    elif reason == "wrong_path":
        args["path"] = "other.py"
        res = response(path="other.py")
    elif reason == "other_revision":
        args["sha"] = "b" * 40
        res = response(revision=args["sha"])
    fetch = AsyncMock(return_value=file_result(args, res, None))
    if reason == "timeout":
        fetch.side_effect = TimeoutError()
        with pytest.raises(TimeoutError):
            await cache.call("get_file_contents", args, fetch)
    else:
        await cache.call("get_file_contents", args, fetch)
    assert not policy.can_stream_first_sentence("提交 aaaaaaa 修复了超时。")
    assert policy.report_metadata("")["file_gap"]
    reviewed = policy.review_text("补丁增加了超时。两个文件均已核对完整源码。", final=True)
    assert "补丁增加了超时" in reviewed and "没能核实" in reviewed and "均已核对" not in reviewed


def test_routing_state_is_refreshed_without_modifying_history(app):
    history = [{"role": "system", "content": "语音助手"}, {"role": "user", "content": "进度如何"}]
    state = SimpleNamespace(routing_state=lambda: "任务执行中")
    llm = object.__new__(app["RoutingLLM"])
    llm.investigation = state
    with patch.object(
        app["OpenAILLMService"],
        "build_chat_completion_params",
        side_effect=lambda _: {"messages": history},
    ):
        build = app["RoutingLLM"].build_chat_completion_params
        first = build(llm, {})["messages"][0]["content"]
        state.routing_state = lambda: "已结束"
        second = build(llm, {})["messages"][0]["content"]
    assert "任务执行中" in first and "当前日期" in first
    assert "已结束" in second and "任务执行中" not in second
    assert history[0]["content"] == "语音助手"


def test_clarification_keeps_tool_schema_and_disables_execution(app):
    llm = object.__new__(app["RoutingLLM"])
    state = SimpleNamespace(ask_now=True, dismissed=False)
    llm.investigation = SimpleNamespace(targets={"github_research": state})
    tools = [{"type": "function"}]
    with patch.object(
        app["OpenAILLMService"],
        "build_chat_completion_params",
        side_effect=lambda _: dict(tools=tools, tool_choice="auto"),
    ):
        assert llm.build_chat_completion_params({}) == dict(tools=tools, tool_choice="none")
        state.ask_now = False
        assert llm.build_chat_completion_params({})["tool_choice"] == "auto"


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
async def test_routing_inference_binds_native_parallel_delegate(app, interrupt):
    from pipecat.frames.frames import FunctionCallFromLLM, FunctionCallResultFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from tests.frame_processor_helpers import frame_processor_setup

    llm = app["RoutingLLM"](api_key="offline")
    llm._setup = frame_processor_setup(
        pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
    )
    llm.broadcast_frame = AsyncMock()
    llm._call_event_handler = AsyncMock()
    llm.create_task = asyncio.create_task
    aggregator = SimpleNamespace(
        registry=InvestigationRegistry(), current_turn=1, transcript_turn=1
    )
    manager = InvestigationManager(
        llm, aggregator, {"github_research": SimpleNamespace(definition=GITHUB_RESEARCH)}
    )
    llm.investigation = manager
    manager.delegate = AsyncMock()
    llm.register_function("delegate", manager.tool().handler)
    tasks = []

    async def infer(context):
        await llm.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="delegate",
                    tool_call_id="test",
                    arguments={"operation": "cancel"},
                    context=context,
                )
            ]
        )
        tasks.extend(llm._function_call_tasks)

    with patch.object(app["OpenAILLMService"], "_process_context", side_effect=infer):
        await llm._process_context(LLMContext())
    if interrupt:
        aggregator.current_turn += 1
    assert tasks
    await asyncio.gather(*tasks)
    if interrupt:
        manager.delegate.assert_not_awaited()
        assert any(
            item.args[0] is FunctionCallResultFrame
            and item.kwargs["result"]["status"] == "stale_request"
            for item in llm.broadcast_frame.await_args_list
        )
    else:
        manager.delegate.assert_awaited_once()
    await llm._client.close()
