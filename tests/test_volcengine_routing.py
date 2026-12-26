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
from examples.voice.volcengine_investigations import InvestigationAggregator, InvestigationManager
from examples.voice.volcengine_task_definition import (
    TaskDefinition,
    delegation_tool,
    register_tasks,
)
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.processors.aggregators.llm_context import LLMContext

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
    aggregator = InvestigationAggregator(LLMContext(), InvestigationRegistry())
    aggregator.discard_result = Mock(wraps=aggregator.discard_result)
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


@pytest.fixture
def offline_bot(app, monkeypatch):
    """Use the app's real pipeline assembly without creating any cloud clients."""
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
    from pipecat.processors.filters.identity_filter import IdentityFilter

    for key in ("ARK_API_KEY", "VOLCENGINE_VOICE_API_KEY", "VOLCENGINE_TTS_SPEAKER"):
        monkeypatch.setenv(key, "offline")
    setup = app["run_bot"].__globals__
    for name in ("VolcengineSTTService", "VolcengineTTSService", "InvestigationTTS", "RoutingLLM"):
        monkeypatch.setitem(setup, name, Mock(return_value=IdentityFilter()))
    monkeypatch.setitem(setup, "SileroVADAnalyzer", Mock(return_value=None))
    transport = Mock()
    transport.input.return_value = IdentityFilter()
    transport.output.return_value = IdentityFilter()
    tools = [tool("get_current_time")]

    def call(investigate, *, enabled=True):
        tasks = register_tasks([CLOCK], {"clock": tools}, enabled=enabled)
        monkeypatch.setitem(
            setup,
            "InvestigationHarness",
            Mock(return_value=SimpleNamespace(run=investigate, definition=CLOCK)),
        )
        return app["run_bot"](
            transport,
            SimpleNamespace(pipeline_idle_timeout_secs=0.15, handle_sigint=False),
            ToolsSchema(standard_tools=tools),
            tasks=tasks,
        )

    return setup, transport, call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capacity,setting,limited", [("1", "0", False), ("2", "0", True), ("2", "1", False)]
)
async def test_change_limit_is_separate_from_capacity_and_confirmation(
    offline_bot, monkeypatch, capacity, setting, limited
):
    setup, _, call = offline_bot
    monkeypatch.setenv("VOLCENGINE_INVESTIGATION_MAX_CONCURRENT", capacity)
    monkeypatch.setenv("VOLCENGINE_MULTI_TASK_CHANGES", setting)
    monkeypatch.setenv("VOLCENGINE_TASK_CONFIRMATION_MODE", "single")
    await call(AsyncMock())
    manager = setup["RoutingLLM"].return_value.investigation
    assert manager.limit_changes is limited
    assert (manager.confirmation is not None) == (capacity == "2")


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_studio_sends_capacity_at_client_ready(offline_bot, monkeypatch, enabled):
    setup, _, call = offline_bot
    monkeypatch.setenv("VOLCENGINE_INVESTIGATION_MAX_CONCURRENT", "1")
    worker_type = setup["PipelineWorker"]
    publish = AsyncMock()

    async def on_started(worker, _frame):
        await worker.rtvi.set_client_ready()

    def make_worker(*args, **kwargs):
        worker = worker_type(*args, **kwargs)
        worker.rtvi.send_server_message = publish
        worker.add_event_handler("on_pipeline_started", on_started)
        return worker

    monkeypatch.setitem(setup, "PipelineWorker", make_worker)
    await call(AsyncMock(), enabled=enabled)
    publish.assert_awaited_once()
    payload = publish.await_args.args[0]
    assert payload["type"] == "voice-investigation-state"
    if enabled:
        assert payload["limits"] == dict(running=1, waiting=0, reserved=None, playing=1)
        assert not payload["tasks"] and not payload["history"]
    else:
        assert payload["enabled"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [0, 3])
async def test_dual_call_enables_parallel_starts_independently(offline_bot, monkeypatch, waiting):
    setup, _, call = offline_bot
    monkeypatch.setenv("VOLCENGINE_INVESTIGATION_MAX_CONCURRENT", "2")
    monkeypatch.setenv("VOLCENGINE_MULTI_TASK_CHANGES", "0")
    monkeypatch.setenv("VOLCENGINE_TASK_CONFIRMATION_MODE", "off")
    monkeypatch.setenv("VOLCENGINE_MULTI_START_MODE", "parallel")
    monkeypatch.setenv("VOLCENGINE_INVESTIGATION_MAX_QUEUED", str(waiting))
    monkeypatch.setenv("VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS", "5")
    worker_type = setup["PipelineWorker"]
    connected = []

    async def on_started(worker, _frame):
        manager = setup["RoutingLLM"].return_value.investigation
        connected.append(manager.publish_receipt == worker.rtvi.send_server_message)

    def make_worker(*args, **kwargs):
        worker = worker_type(*args, **kwargs)
        worker.add_event_handler("on_pipeline_started", on_started)
        return worker

    monkeypatch.setitem(setup, "PipelineWorker", make_worker)
    await call(AsyncMock())
    manager = setup["RoutingLLM"].return_value.investigation
    assert manager.parallel_starts and manager.limit_changes and manager.confirmation is None
    assert manager.max_queued == waiting
    assert "预留共 0/5" in manager.routing_state()
    assert connected == [True]
    assert manager.registry.closed and manager.publish_receipt is None


@pytest.mark.asyncio
async def test_dual_call_attaches_requested_confirmation(offline_bot, monkeypatch):
    setup, _, call = offline_bot
    monkeypatch.setenv("VOLCENGINE_INVESTIGATION_MAX_CONCURRENT", "2")
    monkeypatch.setenv("VOLCENGINE_TASK_CONFIRMATION_MODE", "single")
    await call(AsyncMock())
    manager = setup["RoutingLLM"].return_value.investigation
    assert manager.confirmation.on_decision == manager._handle_confirmation
    assert manager.registry.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [None, "1", "2"])
async def test_call_capacity_controls_tool_and_system_prompt(offline_bot, monkeypatch, capacity):
    setup, _, call = offline_bot
    key = "VOLCENGINE_INVESTIGATION_MAX_CONCURRENT"
    monkeypatch.delenv(key, raising=False)
    if capacity:
        monkeypatch.setenv(key, capacity)
    await call(AsyncMock())
    frontend = setup["RoutingLLM"]
    manager = frontend.return_value.investigation
    assert manager.confirmation is None
    instructions = frontend.call_args.kwargs["settings"].system_instruction
    dual = capacity == "2"
    assert manager.dual_mode == dual
    assert ("investigation_ref" in manager.tool().properties) == dual
    assert ("最多同时受理两项调查" in instructions) == dual
    assert ("仅一项后台调查" in instructions) != dual


@pytest.mark.asyncio
async def test_native_idle_shutdown_drains_before_runner_exits(offline_bot, monkeypatch):
    """The real runner checks for dangling tasks before returning to run_bot."""
    setup, _, call = offline_bot
    frontend = setup["RoutingLLM"].return_value
    runner = setup["WorkerRunner"](handle_sigint=False)
    run = runner.run
    events = []

    async def investigate(*args, **kwargs):
        events.append("started")
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            events.append("stopped")

    async def run_with_investigation():
        await run()
        events.append("runner_finished")

    async def on_started(worker, _frame):
        await frontend.investigation.delegate(
            SimpleNamespace(
                arguments={"operation": "start", "request": "test"},
                result_callback=AsyncMock(),
                tool_call_id="test",
                pipeline_worker=worker,
            )
        )

    worker_type = setup["PipelineWorker"]

    def make_worker(*args, **kwargs):
        worker = worker_type(*args, **kwargs)
        worker.add_event_handler("on_pipeline_started", on_started)
        return worker

    monkeypatch.setitem(setup, "PipelineWorker", make_worker)
    monkeypatch.setattr(runner, "run", run_with_investigation)
    monkeypatch.setitem(setup, "WorkerRunner", Mock(return_value=runner))
    await asyncio.wait_for(call(investigate), 5)
    assert events == ["started", "stopped", "runner_finished"]
    assert frontend.investigation.registry.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_path", ["disconnect", "error", "disabled"])
async def test_run_bot_closes_investigations_without_finish_event(
    offline_bot, monkeypatch, exit_path
):
    """A missing pipeline finish event still needs the runner's final cleanup."""
    setup, transport, call = offline_bot
    if exit_path == "error":
        monkeypatch.setenv("VOLCENGINE_TTS_REUSE_CONNECTION", "0")
    else:
        monkeypatch.delenv("VOLCENGINE_TTS_REUSE_CONNECTION", raising=False)
    started = asyncio.Event()
    stopped = asyncio.Event()
    handlers = {}
    transport.event_handler.side_effect = lambda event: lambda fn: handlers.setdefault(event, fn)
    runner = Mock(add_workers=AsyncMock(), cancel=AsyncMock())
    frontend = Mock(investigation=None)
    frontend.create_task.side_effect = lambda coro, name: asyncio.create_task(coro, name=name)

    async def cancel(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    frontend.cancel_task = AsyncMock(side_effect=cancel)

    async def investigate(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            stopped.set()

    async def run():
        manager = frontend.investigation
        if exit_path == "disabled":
            assert manager is None
            return
        registry = manager.registry
        registry.register(registry.prepare("clock_test", "history"))
        registry.invalidate(registry.current.ref, "cancel")
        callback = AsyncMock()
        await manager.delegate(
            SimpleNamespace(
                arguments={"operation": "start", "request": "investigate"},
                result_callback=callback,
                tool_call_id="request",
                pipeline_worker=None,
            )
        )
        assert callback.await_args.args[0] == {"status": "delegated", "version": 2}
        await asyncio.wait_for(started.wait(), 1)
        if exit_path == "disconnect":
            await handlers["on_client_disconnected"](transport, None)
            assert registry.closed
        if exit_path == "error":
            raise RuntimeError("runner failed")

    runner.run = run
    for name in ("VoiceTimingObserver", "PipelineWorker", "Pipeline"):
        monkeypatch.setitem(setup, name, Mock())
    monkeypatch.setitem(setup, "RoutingLLM", Mock(return_value=frontend))
    monkeypatch.setitem(setup, "WorkerRunner", Mock(return_value=runner))
    if exit_path == "error":
        with pytest.raises(RuntimeError, match="runner failed"):
            await call(investigate)
    else:
        await call(investigate, enabled=exit_path != "disabled")
    if exit_path == "disabled":
        setup["InvestigationTTS"].assert_not_called()
        setup["VolcengineTTSService"].assert_called_once()
        assert setup["VolcengineTTSService"].call_args.kwargs["reuse_connection"] is True
        return
    assert setup["InvestigationTTS"].call_args.kwargs["reuse_connection"] is (exit_path != "error")
    registry = frontend.investigation.registry
    assert registry.closed and not registry.history and not registry.active_tasks()
    assert stopped.is_set()
    frontend.cancel_task.assert_awaited_once()
    assert runner.cancel.await_count == (1 if exit_path == "disconnect" else 0)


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


@pytest.mark.parametrize(
    "dual,completed,report,choice",
    [
        (True, True, False, "none"),
        (True, False, True, "none"),
        (True, False, False, "auto"),
        (False, False, True, "auto"),
    ],
)
def test_dual_receipts_and_report_rephrasing_cannot_launch_tools(
    app, dual, completed, report, choice
):
    llm = object.__new__(app["RoutingLLM"])
    llm.investigation = SimpleNamespace(dual_mode=dual, action_completed=completed)
    llm._report_playback = object() if report else None
    tools = [{"type": "function"}]
    with patch.object(
        app["OpenAILLMService"],
        "build_chat_completion_params",
        side_effect=lambda _: dict(tools=tools, tool_choice="auto"),
    ):
        assert llm.build_chat_completion_params({}) == dict(tools=tools, tool_choice=choice)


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
    from tests.frame_processor_helpers import frame_processor_setup

    llm = app["RoutingLLM"](api_key="offline")
    llm._setup = frame_processor_setup(
        pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
    )
    llm.broadcast_frame = AsyncMock()
    llm._call_event_handler = AsyncMock()
    llm.create_task = asyncio.create_task
    aggregator = InvestigationAggregator(LLMContext(), InvestigationRegistry())
    aggregator.transcript_turn = aggregator.start_user_input()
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
        aggregator.start_user_input()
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
