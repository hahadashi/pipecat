#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline deployment and lifecycle checks for Voice Studio's optional Brave search."""

import asyncio
import importlib.util
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from examples.voice import volcengine_brave as brave

ROOT = Path(__file__).resolve().parents[1]


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def studio(monkeypatch):
    pytest.importorskip("mcp")
    pytest.importorskip("aiortc")
    monkeypatch.syspath_prepend(str(ROOT / "examples/voice"))
    monkeypatch.setitem(sys.modules, "volcengine_brave", brave)
    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")
    monkeypatch.setenv("VOLCENGINE_BACKEND_AGENT", "0")
    for key in (
        "BRAVE_PROXY",
        "BRAVE_EXTRA_CA_CERTS",
        "BRAVE_USE_SYSTEM_CA",
        "BRAVE_MCP_STARTUP_TIMEOUT_SECS",
        "BRAVE_MCP_CALL_TIMEOUT_SECS",
        "VOLCENGINE_WEB_SEARCH_PROVIDER",
        "VOLCENGINE_WEB_EVIDENCE_MODE",
        "VOLCENGINE_WEB_PROMPT_MODE",
    ):
        monkeypatch.delenv(key, raising=False)
    with patch("dotenv.load_dotenv", return_value=False):
        return load_module(ROOT / "examples/voice/volcengine-cascade.py")


def test_default_runtime_does_not_forward_other_settings():
    config = {
        "BRAVE_API_KEY": "search",
        "ARK_API_KEY": "text",
        "GITHUB_PERSONAL_ACCESS_TOKEN": "github",
        "VOLCENGINE_VOICE_API_KEY": "voice",
        "VOLCENGINE_VOICE_PROXY": "http://voice",
        "HTTPS_PROXY": "http://global",
        "NODE_OPTIONS": "--inspect",
        "NODE_TLS_REJECT_UNAUTHORIZED": "0",
    }
    assert brave.node_environment(config) == {"BRAVE_API_KEY": "search"}


def test_proxy_and_ca_are_scoped_to_install_and_runtime(tmp_path, monkeypatch):
    ca = tmp_path / "test ca.pem"
    ca.touch()
    proxy = "http://127.0.0.1:8080"
    config = {
        "BRAVE_API_KEY": "search",
        "BRAVE_PROXY": proxy,
        "BRAVE_EXTRA_CA_CERTS": str(ca),
        "BRAVE_USE_SYSTEM_CA": "1",
    }
    monkeypatch.setenv("ARK_API_KEY", "private")
    monkeypatch.setenv("BRAVE_API_KEY", "private")
    install = brave.node_environment(config, install=True)
    runtime = brave.node_environment(config)
    for env in (install, runtime):
        assert env["HTTP_PROXY"] == env["HTTPS_PROXY"] == proxy
        assert env["NODE_USE_SYSTEM_CA"] == "1"
        assert env["NODE_EXTRA_CA_CERTS"] == str(ca)
        assert "ARK_API_KEY" not in env
    assert "BRAVE_API_KEY" not in install
    assert install["npm_config_https_proxy"] == install["npm_config_proxy"] == proxy
    assert runtime["NODE_USE_ENV_PROXY"] == "1"
    assert "npm_config_proxy" not in runtime


@pytest.mark.parametrize("value", ["-1", "0", "inf", "nan", "secret"])
def test_invalid_timeout_cannot_disable_the_limit(value, monkeypatch):
    monkeypatch.setenv("BRAVE_MCP_STARTUP_TIMEOUT_SECS", value)
    with pytest.raises(brave.BraveConfigError, match="^invalid_timeout$"):
        brave.timeout_seconds("BRAVE_MCP_STARTUP_TIMEOUT_SECS", 10)


def test_invalid_configuration_does_not_echo_credentials(tmp_path):
    with pytest.raises(brave.BraveConfigError, match="^invalid_proxy$"):
        brave.node_environment({"BRAVE_PROXY": "http://user:private@localhost:bad"}, install=True)
    with pytest.raises(brave.BraveConfigError, match="^ca_file_missing$"):
        brave.node_environment({"BRAVE_EXTRA_CA_CERTS": str(tmp_path / "missing")}, install=True)


def test_entrypoint_follows_the_locked_bin_in_a_path_with_spaces(monkeypatch, tmp_path):
    root = tmp_path / "语音 工具"
    monkeypatch.setattr(brave, "MCP_DIR", root)
    monkeypatch.setattr(brave.shutil, "which", lambda name: None)
    with pytest.raises(brave.BraveConfigError, match="node_missing"):
        brave.node_entrypoint()
    monkeypatch.setattr(brave.shutil, "which", lambda name: "/Node JS/node")
    with pytest.raises(brave.BraveConfigError, match="package_missing"):
        brave.node_entrypoint()
    package = root / "node_modules" / brave.PACKAGE
    package.mkdir(parents=True)
    (root / "package.json").write_text(json.dumps({"dependencies": {brave.PACKAGE: "2.2.0"}}))
    manifest = {"version": "2.2.0", "bin": {"brave-search-mcp-server": "run.js"}}
    (package / "package.json").write_text(json.dumps(manifest))
    with pytest.raises(brave.BraveConfigError, match="entry_missing"):
        brave.node_entrypoint()
    (package / "run.js").touch()
    assert brave.node_entrypoint() == ("/Node JS/node", (package / "run.js").resolve())
    (package / "package.json").write_text(json.dumps({**manifest, "version": "1.0.0"}))
    with pytest.raises(brave.BraveConfigError, match="version_mismatch"):
        brave.node_entrypoint()


def test_studio_setup_copies_only_the_studio_section_once(tmp_path, monkeypatch):
    """Install the complete annotated template once and preserve local edits on re-install."""
    dotenv = pytest.importorskip("dotenv")
    script = load_module(ROOT / "scripts/voice-studio/check-env.py")
    config = tmp_path / ".env"
    monkeypatch.setattr(script, "ENV_FILE", config)
    monkeypatch.setattr(script, "setup", Mock())
    monkeypatch.setitem(sys.modules, "volcengine_brave", brave)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["check-env.py", "--setup", "--python-only"])
    monkeypatch.setenv("BRAVE_API_KEY", "shell-only")
    assert script.main() is None

    generated = config.read_text(encoding="utf-8")
    example = (ROOT / "env.example").read_text(encoding="utf-8")
    assert generated == example.split(script.STUDIO_END)[0].rstrip("\n") + "\n"
    settings = dotenv.dotenv_values(config, interpolate=False)
    names = [
        line.split("=", 1)[0]
        for line in generated.splitlines()
        if line and not line.startswith("#")
    ]
    assert len(names) == len(settings) == 39
    assert list(settings) == names
    assert set(script.REQUIRED) <= settings.keys()
    expected = {
        "VOLCENGINE_VOICE_API_KEY": "",
        "VOLCENGINE_TTS_REUSE_CONNECTION": "1",
        "ARK_API_KEY": "",
        "BRAVE_API_KEY": "",
        "GITHUB_PERSONAL_ACCESS_TOKEN": "",
        "VOLCENGINE_VOICE_PROXY": "",
        "HTTPS_PROXY": "",
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "BRAVE_PROXY": "",
        "VOLCENGINE_BACKEND_AGENT": "1",
        "VOLCENGINE_INVESTIGATION_MAX_CONCURRENT": "1",
        "VOLCENGINE_INVESTIGATION_MAX_QUEUED": "0",
        "VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS": "4",
        "VOLCENGINE_MULTI_TASK_CHANGES": "1",
        "VOLCENGINE_MULTI_START_MODE": "off",
        "VOLCENGINE_TASK_CONFIRMATION_MODE": "off",
        "VOLCENGINE_TASK_SNAPSHOT_MODE": "off",
        "VOLCENGINE_EMPTY_TURN_RECOVERY_MODE": "native",
        "VOLCENGINE_WEB_SEARCH_PROVIDER": "api",
        "VOLCENGINE_WEB_EVIDENCE_MODE": "enhance",
        "VOLCENGINE_WEB_PROMPT_MODE": "parallel",
        "VOLCENGINE_STREAM_INVESTIGATION_REPORT": "1",
        "VOLCENGINE_INVESTIGATION_CLOSEOUT_MODE": "enforce",
        "VOLCENGINE_INVESTIGATION_MAX_MCP_CALLS": "6",
        "VOLCENGINE_INVESTIGATION_SUMMARY_RESERVE_SECS": "20",
        "VOLCENGINE_PENDING_INTENT_MODE": "observe",
        "VOLCENGINE_PENDING_INTENT_TTL_SECS": "30",
        "VOLCENGINE_INTENT_ARBITRATION_MODE": "observe",
        "VOLCENGINE_INTENT_ARBITRATION_MODEL": "",
        "VOLCENGINE_INTENT_ARBITRATION_TIMEOUT_SECS": "3",
        "VOLCENGINE_INTENT_ARBITRATION_MAX_TOKENS": "256",
        "VOLCENGINE_DELEGATION_COORDINATOR_MODE": "revise",
        "VOLCENGINE_COORDINATION_TIMEOUT_SECS": "10",
        "VOLCENGINE_BACKGROUND_DEMO": "0",
    }
    assert {key: settings.get(key) for key in expected} == expected
    assert script.read_environment()["BRAVE_API_KEY"] == "shell-only"

    custom = b"VOLCENGINE_BACKEND_AGENT=0\r\nBRAVE_API_KEY=local-only\r\n"
    config.write_bytes(custom)
    assert script.main() is None
    assert config.read_bytes() == custom


def test_studio_template_handles_windows_encoding_and_rejects_missing_boundary(
    tmp_path, monkeypatch
):
    """A damaged example must not copy unrelated settings or leave a partial .env behind."""
    script = load_module(ROOT / "scripts/voice-studio/check-env.py")
    monkeypatch.setattr(script, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(script, "ENV_EXAMPLE", tmp_path / "env.example")
    with pytest.raises(SystemExit, match="env.example"):
        script.create_template()
    example = (ROOT / "env.example").read_text(encoding="utf-8")
    script.ENV_EXAMPLE.write_text(example.replace(script.STUDIO_END, ""), encoding="utf-8")
    with pytest.raises(SystemExit, match="结束标记"):
        script.create_template()
    assert not script.ENV_FILE.exists()
    script.ENV_EXAMPLE.write_text(example, encoding="utf-8-sig", newline="\r\n")
    script.create_template()
    assert (
        script.ENV_FILE.read_text(encoding="utf-8")
        == example.split(script.STUDIO_END)[0].rstrip("\n") + "\n"
    )


@pytest.mark.parametrize(
    "args,key,expected_calls,status",
    [
        (["--setup"], "", 0, None),
        (["--setup", "--python-only"], "key", 0, None),
        (["--setup"], "key", 1, None),
        (["--setup", "--brave-only"], "", 1, 1),
    ],
)
def test_optional_install_failure_and_explicit_repair(
    args, key, expected_calls, status, monkeypatch, tmp_path, capsys
):
    script = load_module(ROOT / "scripts/voice-studio/check-env.py")
    config = tmp_path / ".env"
    config.write_text("BRAVE_API_KEY=" + key)
    monkeypatch.setattr(script, "ENV_FILE", config)
    monkeypatch.setitem(sys.modules, "volcengine_brave", brave)
    monkeypatch.setattr(sys, "argv", ["check-env.py", *args])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.setattr(script, "setup", Mock())
    monkeypatch.setattr(script.shutil, "which", lambda name: name)
    failed = SimpleNamespace(returncode=1, stderr=b"http://private:password@localhost")
    with patch.object(script.subprocess, "run", return_value=failed) as run:
        assert script.main() == status
        assert run.call_count == expected_calls
        if expected_calls:
            assert run.call_args.args[0][:2] == ["npm", "ci"]
            assert "BRAVE_API_KEY" not in run.call_args.kwargs["env"]
            assert run.call_args.kwargs["cwd"] == brave.MCP_DIR
    assert "password" not in capsys.readouterr().out
    assert config.read_text() == "BRAVE_API_KEY=" + key


@pytest.mark.asyncio
async def test_disabled_brave_does_not_require_node(studio, monkeypatch):
    monkeypatch.delenv("BRAVE_API_KEY")
    async with AsyncExitStack() as stack:
        with patch.object(brave, "node_entrypoint") as resolve:
            assert await studio.load_brave_tools(stack) == []
            resolve.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["failure", "timeout", "empty", "success"])
async def test_only_ready_search_clients_belong_to_the_service(studio, mode, monkeypatch):
    monkeypatch.setattr(brave, "node_entrypoint", lambda: ("/Node JS/node", Path("brave path.js")))
    monkeypatch.setenv("BRAVE_MCP_STARTUP_TIMEOUT_SECS", "0.02")
    tool = SimpleNamespace(name=brave.TOOL)
    client = Mock(start=AsyncMock(), close=AsyncMock())

    async def tools():
        if mode == "failure":
            raise OSError
        if mode == "timeout":
            await asyncio.Event().wait()
        return SimpleNamespace(standard_tools=[] if mode == "empty" else [tool])

    client.tools = tools
    with patch.object(studio, "BraveMCPClient", return_value=client) as make_client:
        async with AsyncExitStack() as stack:
            result = await studio.load_brave_tools(stack)
            params = make_client.call_args.kwargs["server_params"]
            assert params.command == "/Node JS/node"
            assert params.args == [
                "brave path.js",
                "--transport",
                "stdio",
                "--enabled-tools",
                brave.TOOL,
            ]
            assert params.cwd == brave.MCP_DIR
            assert params.env == {"BRAVE_API_KEY": "test-key"}
            assert result == ([tool] if mode == "success" else [])
            if mode != "timeout":
                assert client.close.await_count == (0 if mode == "success" else 1)
        client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_timeout_and_errors_do_not_poison_subsequent_calls(studio, monkeypatch):
    monkeypatch.setenv("BRAVE_MCP_CALL_TIMEOUT_SECS", "0.02")
    client = studio.BraveMCPClient(server_params=studio.StdioServerParameters(command="node"))
    assert client._tools_filter == [brave.TOOL]

    def response(text, failed):
        return SimpleNamespace(
            content=[studio.TextContent(type="text", text=text)], is_error=failed
        )

    async def hang(*args):
        await asyncio.Event().wait()

    with patch.object(client, "_run_tool", side_effect=hang):
        assert "超时" in await client._call_tool_text(brave.TOOL, {})
    with patch.object(
        client,
        "_run_tool",
        side_effect=[
            (response("401 Unauthorized: secret", True), None),
            (None, "fetch failed"),
            (response("web results", False), None),
        ],
    ):
        assert await client._call_tool_text(brave.TOOL, {}) == "网页搜索服务鉴权失败。"
        assert "不可用" in await client._call_tool_text(brave.TOOL, {})
        assert await client._call_tool_text(brave.TOOL, {}) == "web results"


def test_service_keeps_explicit_empty_key_over_dotenv(monkeypatch, tmp_path):
    script = load_module(ROOT / "scripts/voice-studio/check-env.py")
    config = tmp_path / ".env"
    config.write_text("BRAVE_API_KEY=from-file")
    monkeypatch.setattr(script, "ENV_FILE", config)
    monkeypatch.setattr(script, "LOG", tmp_path / "service.log")
    monkeypatch.setenv("BRAVE_API_KEY", "")
    with (
        patch.object(script.subprocess, "Popen") as launch,
        patch.object(script, "studio_ready", return_value=True),
    ):
        script.launch(script.read_environment(), 7860, False)
    env = launch.call_args.kwargs["env"]
    assert env["BRAVE_API_KEY"] == ""
    assert env["PYTHON_DOTENV_DISABLED"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize("block_on", ["initialize", "tools/list"])
async def test_stuck_stdio_process_exits_while_clock_stays_usable(
    studio, monkeypatch, tmp_path, block_on
):
    # Accept stdin until the SDK closes it, without replying to the selected request.
    entry = tmp_path / "slow server.py"
    entry.write_text(
        """
import json, sys
from pathlib import Path

for line in sys.stdin:
    request = json.loads(line)
    if request.get("method") == "BLOCK_ON":
        Path("blocked").touch()
    elif request.get("method") == "initialize":
        result = {"protocolVersion": request["params"]["protocolVersion"],
                  "capabilities":{"tools":{}}, "serverInfo":{"name":"fake","version":"1"}}
        print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}), flush=True)
Path("closed").touch()
""".replace("BLOCK_ON", block_on),
        encoding="utf-8",
    )
    monkeypatch.setattr(brave, "MCP_DIR", tmp_path)
    monkeypatch.setattr(brave, "node_entrypoint", lambda: (sys.executable, entry))
    monkeypatch.setenv("BRAVE_MCP_STARTUP_TIMEOUT_SECS", "1")
    async with asyncio.timeout(15), studio.load_tools() as (tools, _):
        assert (tmp_path / "blocked").is_file()
        assert [tool.name for tool in tools.standard_tools] == ["get_current_time"]
        # The session owner releases a cancelled handshake in its own task.
        async with asyncio.timeout(5):
            while not (tmp_path / "closed").is_file():
                await asyncio.sleep(0.02)
        received = AsyncMock()
        await tools.standard_tools[0].handler(
            SimpleNamespace(
                function_name="get_current_time",
                arguments={"timezone": "Asia/Shanghai"},
                tool_call_id="clock",
                result_callback=received,
            )
        )
        assert json.loads(received.await_args.args[0])["timezone"] == "Asia/Shanghai"


@pytest.mark.asyncio
async def test_cleanup_grace_period_does_not_extend_startup_timeout(studio, monkeypatch):
    monkeypatch.setattr(brave, "node_entrypoint", lambda: ("node", Path("server.js")))
    monkeypatch.setenv("BRAVE_MCP_STARTUP_TIMEOUT_SECS", "0.02")
    closing = asyncio.Event()
    release = asyncio.Event()

    async def close():
        closing.set()
        await release.wait()

    client = Mock(start=AsyncMock(), tools=asyncio.Event().wait, close=close)
    with patch.object(studio, "BraveMCPClient", return_value=client):
        async with AsyncExitStack() as stack:
            try:
                async with asyncio.timeout(1):
                    assert await studio.load_brave_tools(stack) == []
                    await closing.wait()
            finally:
                release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled,search,github,expected",
    [
        (True, True, True, ["github_research", "web_research"]),
        (True, True, False, ["web_research"]),
        (True, False, True, ["github_research"]),
        (True, False, False, []),
        (False, True, True, []),
    ],
)
async def test_studio_discovery_routes_only_available_tasks(
    studio, monkeypatch, enabled, search, github, expected
):
    def tool(name):
        return studio.FunctionSchema(name, "test", {}, [], AsyncMock())

    monkeypatch.setenv("VOLCENGINE_BACKEND_AGENT", str(int(enabled)))
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "offline" if github else "")
    clock = MagicMock()
    clock.__aenter__.return_value.tools = AsyncMock(
        return_value=SimpleNamespace(standard_tools=[tool("get_current_time")])
    )
    repo = Mock(
        close=AsyncMock(),
        tools=AsyncMock(
            return_value=SimpleNamespace(
                standard_tools=[tool(name) for name in studio.GITHUB_RESEARCH.tool_names]
            )
        ),
    )
    with (
        patch.object(studio, "MCPClient", return_value=clock),
        patch.object(studio, "InvestigationMCPClient", return_value=repo),
        patch.object(studio, "load_brave_tools", return_value=[tool(brave.TOOL)] if search else []),
    ):
        async with studio.load_tools() as (front, tasks):
            assert list(tasks) == expected
            assert (brave.TOOL in {t.name for t in front.standard_tools}) == search
            prompt = studio.frontend_instructions(front, tasks)
            assert ("web_research" in prompt) == ("web_research" in expected)
            assert ("delegate" in prompt) == bool(expected)
            if "web_research" in tasks:
                assert [t.name for t in tasks["web_research"].tools] == [brave.TOOL]
            if "github_research" in tasks:
                assert brave.TOOL not in {t.name for t in tasks["github_research"].tools}


def search_client(studio):
    return studio.BraveMCPClient(server_params=studio.StdioServerParameters(command="node"))


def search_result(studio, text, *, failed=False):
    return SimpleNamespace(
        content=[studio.TextContent(type="text", text=text)], is_error=failed
    ), None


def search_cache(studio, limit=6):
    from volcengine_investigation_harness import InvestigationBudget

    policy = studio.BRAVE_RESEARCH.create_evidence_policy()
    budget = InvestigationBudget(
        "web",
        studio.InvestigationBudgetSettings(mode="enforce", max_mcp_calls=limit),
        policy,
    )
    budget.start()
    return studio.InvestigationToolCache("web", budget), policy


async def search_call(client, query, cache=None, **kwargs):
    callback = AsyncMock()
    await client._tool_wrapper(
        SimpleNamespace(
            function_name=brave.TOOL,
            tool_call_id=query,
            app_resources=cache,
            arguments={"query": query, **kwargs},
            result_callback=callback,
        )
    )
    callback.assert_awaited_once()
    return callback.await_args.args[0]


def snippet(topic):
    return json.dumps(
        {"url": f"https://example.org/{topic}", "title": topic, "description": "summary"}
    )


@pytest.mark.asyncio
async def test_brave_mcp_normalizes_chinese_before_dispatch_and_cache(studio):
    client = search_client(studio)
    cache, _ = search_cache(studio, limit=1)
    args = {"query": "q", "search_lang": "zh-hans", "ui_lang": "zh-CN"}
    with patch.object(client, "_run_tool", return_value=search_result(studio, snippet("q"))) as run:
        assert "参数无效" in await search_call(client, "q", search_lang="zz")
        assert "参数无效" in await search_call(client, "q", ui_lang="el-GR")
        assert await search_call(client, "q", search_lang="zh", ui_lang="zh-CN") == snippet("q")
        run.assert_awaited_once_with(brave.TOOL, args)
        assert "参数无效" in await search_call(client, "q", cache, ui_lang="zh-hant")
        one = await search_call(client, "q", cache, search_lang="zh", ui_lang="zh-CN")
        two = await search_call(client, "q", cache, search_lang="zh-hans", ui_lang="zh-CN")
        assert one == two and json.loads(one)["results"]
        assert run.await_count == 2
        run.assert_awaited_with(brave.TOOL, dict(args, count=3))


@pytest.mark.asyncio
async def test_brave_api_language_aliases_share_one_remote_budget_slot(studio):
    import httpx

    provider = studio.BraveAPIProvider({"BRAVE_API_KEY": "test-key"})
    cache, _ = search_cache(studio, limit=1)

    async def search(language):
        callback = AsyncMock()
        params = SimpleNamespace(
            function_name=brave.TOOL,
            app_resources=cache,
            arguments={"query": "q", "search_lang": language, "ui_lang": "zh-CN"},
            result_callback=callback,
        )
        await studio._background_search(params, provider, evidence_mode="enhance")
        callback.assert_awaited_once()
        return callback.await_args.args[0]

    async def delayed(*args, **kwargs):
        await asyncio.sleep(0.01)
        return httpx.Response(200, json={"web": {"results": [json.loads(snippet("q"))]}})

    try:
        with patch.object(provider._client, "get", side_effect=delayed) as get:
            assert "参数无效" in await search("zz")
            get.assert_not_awaited()
            one, two = await asyncio.gather(search("zh"), search("zh-hans"))
            assert json.loads(one)["results"] and one == two == await search("zh-CN")
            assert "预算" in await search("zh-hant")
            get.assert_awaited_once()
            sent = get.await_args.kwargs["params"]
            assert sent["search_lang"] == "zh-hans" and sent["ui_lang"] == "zh-CN"
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_brave_api_http_status_is_log_only(studio):
    import httpx

    provider = studio.BraveAPIProvider({"BRAVE_API_KEY": "private-key"})
    cache, _ = search_cache(studio)
    params = SimpleNamespace(
        function_name=brave.TOOL,
        app_resources=cache,
        arguments={"query": "private-query"},
        result_callback=AsyncMock(),
    )
    logs = []
    sink = studio.logger.add(lambda msg: logs.append(msg.record["message"]), level="WARNING")
    try:
        with patch.object(
            provider._client, "get", return_value=httpx.Response(422, text="private-body")
        ):
            await studio._background_search(params, provider, evidence_mode="observe")
    finally:
        studio.logger.remove(sink)
        await provider.close()
    message = next(m for m in logs if "event=call_failed" in m)
    assert "http_status=422" in message and "reason=http_error" in message
    reply = params.result_callback.await_args.args[0]
    assert "422" not in reply
    assert "private" not in message + reply


@pytest.mark.asyncio
async def test_simultaneous_searches_keep_frontend_out_of_worker_cache(studio):
    client = search_client(studio)
    cache, policy = search_cache(studio, limit=1)
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(name, args):
        if args["query"] == "background":
            started.set()
            await release.wait()
        return search_result(studio, snippet(args["query"]))

    with patch.object(client, "_run_tool", side_effect=fetch) as run:
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            one = group.create_task(search_call(client, "background", cache))
            await started.wait()
            two = group.create_task(search_call(client, "background", cache))
            assert await search_call(client, "foreground") == snippet("foreground")
            assert not policy.urls
            release.set()
        assert one.result() == two.result()
        assert json.loads(one.result())["results"][0]["title"] == "background"
        assert await search_call(client, "background", cache) == one.result()
        assert "预算" in await search_call(client, "new", cache)
        assert run.await_count == 2
        assert policy.urls == {"https://example.org/background"}
        assert policy.summary_event(1)[1]["raw_result_count"] == 1
        fresh, other = search_cache(studio)
        assert not other.urls and not other.evidence.entries
        await search_call(client, "background", fresh)
        assert run.await_count == 3
        assert other.summary_event(1)[1]["raw_result_count"] == 1
        assert policy.summary_event(1)[1]["raw_result_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["observe", "enforce"])
async def test_web_budget_closes_after_six_attempts_with_partial_evidence(studio, mode):
    from volcengine_investigation_harness import InvestigationBudget

    client = search_client(studio)
    policy = studio.BRAVE_RESEARCH.create_evidence_policy()
    settings = studio.InvestigationBudgetSettings(mode=mode, max_mcp_calls=6)
    budget = InvestigationBudget("web", settings, policy)
    budget.start()
    cache = studio.InvestigationToolCache("web", budget)
    context = studio.LLMContext()
    frame = studio.LLMContextFrame(context)

    async def fetch(name, args):
        await asyncio.sleep(0)
        if args["query"] == "timeout":
            raise TimeoutError
        return search_result(studio, snippet(args["query"]))

    with patch.object(client, "_run_tool", side_effect=fetch) as run:
        for query in ("a", "b", "timeout", "c", "d"):
            await search_call(client, query, cache)
        budget.prepare_response(frame)
        assert context.tool_choice != "none" and not context.get_messages()
        assert run.await_count == budget.calls_started == 5

        # The last batch spans the limit and also reuses a previous success.
        results = await asyncio.gather(
            *(search_call(client, query, cache) for query in ("e", "f", "a"))
        )
        assert json.loads(results[2])["results"][0]["title"] == "a"
        allowed = 6 if mode == "enforce" else 7
        assert run.await_count == budget.calls_started == allowed
        assert sum("预算" in text for text in results) == 7 - allowed
        assert len(policy.urls) == allowed - 1
        assert "https://example.org/a" in policy.urls

    budget.prepare_response(frame)
    budget.prepare_response(frame)
    if mode == "enforce":
        assert context.tool_choice == "none"
        (instruction,) = context.get_messages()
        assert "仍缺失" in instruction["content"]
    else:
        assert context.tool_choice != "none" and not context.get_messages()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["timeout", "empty", "malformed", "authentication", "network"])
async def test_search_failures_never_cached_or_used_as_evidence(studio, error):
    client = search_client(studio)
    cache, policy = search_cache(studio)
    failures = {
        "timeout": TimeoutError(),
        "empty": search_result(studio, "No web results found", failed=True),
        "malformed": search_result(studio, "not evidence"),
        "authentication": search_result(studio, "401 Unauthorized: secret", failed=True),
        "network": (None, "fetch failed"),
    }
    valid = search_result(studio, snippet("valid"))
    with patch.object(
        client, "_run_tool", side_effect=[failures[error], valid, failures[error]]
    ) as run:
        result = await search_call(client, "topic", cache)
        assert "secret" not in result
        assert not policy.urls
        assert "无法确认" in policy.review_text("我查到了答案。", final=True)
        await search_call(client, "topic", cache)
        await search_call(client, "other", cache)
        assert run.await_count == 3
        assert policy.urls == {"https://example.org/valid"}
        assert policy.summary_event(3)[1]["raw_result_count"] == 1
        assert "摘要" in policy.review_text("已经查到一部分。", final=True)
        assert not policy.can_stream_first_sentence("我查到了答案。")


def test_web_policy_accepts_only_attributable_snippets_and_waits_for_complete_report(studio):
    invalid = [
        "",
        "[]",
        "null",
        '{"title":"a","url":"https://example.org"}',
        '{"url":"file:///notes","title":"t","description":"d"}',
        '{"url":"https://[bad","title":"t","description":"d"}',
    ]
    assert studio.search_evidence(invalid) is None
    result = studio.search_evidence([*invalid, snippet("a"), "[" + snippet("b") + "]"])
    data = json.loads(result)
    assert [r["title"] for r in data["results"]] == ["a", "b"]
    assert data["scope"] == "search_snippets" and data["retrieved_at"]
    policy = studio.BRAVE_RESEARCH.create_evidence_policy()
    for payload in (*invalid, "{}", {"scope": "search_snippets"}):
        assert policy.observe_tool_result(brave.TOOL, {}, payload) is None
    assert policy.observe_tool_result("other", {}, result) is None
    assert not policy.urls
    for _ in range(2):
        assert policy.observe_tool_result(brave.TOOL, {}, result) == (
            "web_snippets_received",
            {"url_count": 2},
        )
    assert policy.report_metadata("报告")["web_url_count"] == 2
    assert not policy.can_stream_first_sentence("首句。")
    assert "核心区别" in policy.review_text(
        "仅查到摘要，未阅读全文。核心区别是部署方式。", final=True
    )
    assert "暂时无法核实" in policy.review_text("我已阅读网页全文。", final=True)
    assert policy.review_text("依据摘要得出结论。", final=True) == "依据摘要得出结论。"


@pytest.mark.asyncio
async def test_cancelled_foreground_call_does_not_cancel_concurrent_worker_search(studio):
    client = search_client(studio)
    cache, policy = search_cache(studio)
    frontend_started = asyncio.Event()
    worker_started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(name, args):
        (frontend_started if args["query"] == "front" else worker_started).set()
        await release.wait()
        return search_result(studio, snippet(args["query"]))

    with patch.object(client, "_run_tool", side_effect=fetch):
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            front = group.create_task(search_call(client, "front"))
            worker = group.create_task(search_call(client, "worker", cache))
            await frontend_started.wait()
            await worker_started.wait()
            front.cancel()
            with pytest.raises(asyncio.CancelledError):
                await front
            release.set()
        assert "worker" in worker.result()
        assert policy.urls == {"https://example.org/worker"}
        (entry,) = policy.evidence.entries.values()
        assert [o.query for o in entry.observations] == ["worker"]
        assert await search_call(client, "again") == snippet("again")


@pytest.mark.asyncio
@pytest.mark.parametrize("observer_failure", [False, True])
async def test_search_observation_preserves_model_input_and_cache(studio, observer_failure):
    client = search_client(studio)
    cache, policy = search_cache(studio, limit=1)
    originals = [
        {"url": "https://a.example/doc?utm_source=test", "title": "A", "description": "摘要"},
        {"url": "https://a.example/doc", "title": "B", "description": "<strong>摘要</strong>"},
        {"url": "https://b.example/doc", "title": "C", "description": "摘要"},
    ]
    if observer_failure:
        policy.evidence.record = Mock(side_effect=ValueError("private text"))
    with patch.object(
        client, "_run_tool", return_value=search_result(studio, json.dumps(originals))
    ) as run:
        result = await search_call(client, "query", cache)
        assert await search_call(client, "query", cache) == result
        run.assert_awaited_once_with(brave.TOOL, {"query": "query", "count": 3})
    payload = json.loads(result)
    assert payload == {
        "scope": "search_snippets",
        "retrieved_at": payload["retrieved_at"],
        "results": originals,
    }
    assert policy.report_metadata("")["web_url_count"] == 3
    assert policy.review_text("根据摘要，结果如下。", final=True) == "根据摘要，结果如下。"
    _, summary = policy.summary_event(run.await_count)
    if observer_failure:
        assert summary["observation_errors"] == 1
    else:
        assert summary["raw_result_count"] == 3
        assert summary["unique_url_count"] == summary["unique_evidence_count"] == 2
        assert summary["unique_content_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["observe", "off", "enhance"])
@pytest.mark.parametrize("source", ["mcp", "api"])
async def test_worker_records_once_and_returns_only_allowed_fields(
    studio, monkeypatch, mode, source
):
    import httpx

    monkeypatch.setenv("VOLCENGINE_WEB_EVIDENCE_MODE", mode)
    monkeypatch.setenv("VOLCENGINE_WEB_SEARCH_PROVIDER", source)
    data = dict(
        json.loads(snippet("subject")),
        extra_snippets=["private detail"],
        page_age="2026-12-19",
        profile={"name": "site"},
        article={"date": "Dec 18, 2026"},
    )
    client = search_client(studio)
    front = studio.FunctionSchema(brave.TOOL, "test", {}, [], client._tool_wrapper)
    cache, policy = search_cache(studio, limit=1)
    async with AsyncExitStack() as stack:
        (tool,) = studio._web_research_tools(stack, [front])

        async def call(**args):
            reply = AsyncMock()
            await tool.handler(
                SimpleNamespace(
                    function_name=brave.TOOL,
                    app_resources=cache,
                    tool_call_id="1",
                    arguments=args,
                    result_callback=reply,
                )
            )
            reply.assert_awaited_once()
            return reply.await_args.args[0]

        async def delayed(*args, **kwargs):
            await asyncio.sleep(0.01)
            return httpx.Response(200, json={"web": {"results": [data]}})

        with (
            patch.object(
                client, "_run_tool", return_value=search_result(studio, json.dumps(data))
            ) as mcp,
            patch.object(httpx.AsyncClient, "get", side_effect=delayed) as get,
        ):
            first, second = await asyncio.gather(call(query="q", count=10), call(query="q"))
            assert first == second == await call(query="q", count=3)
            expected = json.loads(snippet("subject"))
            if mode == "enhance":
                expected["evidence"] = {
                    "article_date": "2026-12-18",
                    "page_date": "2026-12-19",
                    "date_disagreement": True,
                }
            assert json.loads(first)["results"] == [expected]
            assert "private detail" not in first and "page_age" not in first
            assert "预算" in await call(query="next")
            assert (get.await_count, mcp.await_count) == ((1, 0) if source == "api" else (0, 1))
            if source == "api":
                assert get.await_args.kwargs["params"]["count"] == 3
                assert first == await call(query="q", country="US", search_lang="en")
            policy.observe_tool_result(brave.TOOL, {"query": "q"}, first)
            (entry,) = policy.evidence.entries.values()
            (obs,) = entry.observations
            fields = policy.summary_event(1)[1]
            assert fields["raw_result_count"] == 1
            assert fields.get("enhanced_result_count") == (1 if mode == "enhance" else None)
            if mode != "off":
                assert obs.metadata.page_age == "2026-12-19"
                assert obs.metadata.extra_snippets == ("private detail",)
                assert fields["source_name_count"] == fields["page_age_count"] == 1
                assert fields["article_date_count"] == fields["extra_snippet_count"] == 1
                assert obs.features.date_delta_days == 1
                assert fields["analyzed_count"] == fields["date_disagreement_count"] == 1
                assert fields["analysis_errors"] == 0
            else:
                assert obs.features is None and "analyzed_count" not in fields
                assert obs.metadata is None and "page_age_count" not in fields
            assert "private" not in str(fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("mcp_ok", [True, False])
async def test_api_registration_independent_of_mcp_and_closes_once(studio, monkeypatch, mcp_ok):
    monkeypatch.setenv("VOLCENGINE_BACKEND_AGENT", "1")
    monkeypatch.setenv("VOLCENGINE_WEB_SEARCH_PROVIDER", "api")
    clock = MagicMock()
    clock.__aenter__.return_value.tools = AsyncMock(
        return_value=studio.ToolsSchema(standard_tools=[])
    )
    front = studio.FunctionSchema(brave.TOOL, "front", {}, [], AsyncMock())
    with (
        patch.object(studio, "MCPClient", return_value=clock),
        patch.object(studio, "load_brave_tools", return_value=[front] if mcp_ok else []),
        patch.object(studio.BraveAPIProvider, "close", new_callable=AsyncMock) as close,
    ):
        async with studio.load_tools() as (tools, tasks):
            assert list(tasks) == ["web_research"]
            (tool,) = tasks["web_research"].tools
            assert tool.name == brave.TOOL and tool.required == ["query"]
            assert tool.handler is not front.handler
            assert [t.name for t in tools.standard_tools] == ([brave.TOOL] if mcp_ok else [])
            prompt = studio.frontend_instructions(tools, tasks)
            assert "web_research" in prompt
            assert (brave.TOOL in prompt) == mcp_ok
            close.assert_not_awaited()
        close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key,value",
    [
        ("BRAVE_API_KEY", ""),
        ("BRAVE_PROXY", "ftp://invalid"),
        ("VOLCENGINE_WEB_SEARCH_PROVIDER", "bad"),
        ("VOLCENGINE_WEB_EVIDENCE_MODE", "invalid"),
        ("BRAVE_MCP_CALL_TIMEOUT_SECS", "nan"),
    ],
)
async def test_invalid_api_configuration_does_not_substitute_mcp(studio, monkeypatch, key, value):
    monkeypatch.setenv("VOLCENGINE_WEB_SEARCH_PROVIDER", "api")
    monkeypatch.setenv(key, value)
    mcp = studio.FunctionSchema(brave.TOOL, "mcp", {}, [], AsyncMock())
    async with AsyncExitStack() as stack:
        assert not studio._web_research_tools(stack, [mcp])
        assert mcp.name == brave.TOOL


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["cancel", "deadline", "invalid", "limit", "network"])
async def test_http_cancel_and_failure_do_not_commit_or_reissue_search(studio, monkeypatch, end):
    import httpx
    from volcengine_investigation_harness import InvestigationBudget

    monkeypatch.setenv("VOLCENGINE_WEB_SEARCH_PROVIDER", "api")
    policy = studio.BRAVE_RESEARCH.create_evidence_policy()
    budget = InvestigationBudget(
        "pending", studio.InvestigationBudgetSettings(mode="enforce"), policy
    )
    budget.start()
    cache = studio.InvestigationToolCache("pending", budget)
    started, terminated = asyncio.Event(), asyncio.Event()

    async def request(*args, **kwargs):
        started.set()
        if end == "network":
            raise httpx.ConnectError("private")
        if end == "limit":
            return httpx.Response(429, text="private")
        try:
            await asyncio.Event().wait()
        finally:
            terminated.set()

    async with AsyncExitStack() as stack:
        (tool,) = studio._web_research_tools(stack, [])
        cb = AsyncMock()
        params = SimpleNamespace(
            function_name=brave.TOOL,
            app_resources=cache,
            tool_call_id="test",
            arguments={"query": "" if end == "invalid" else "q"},
            result_callback=cb,
        )
        if end == "deadline":
            budget.research_deadline = asyncio.get_running_loop().time() + 0.05
        with patch.object(httpx.AsyncClient, "get", side_effect=request) as get:
            async with asyncio.timeout(2), asyncio.TaskGroup() as group:
                job = group.create_task(tool.handler(params))
                if end == "cancel":
                    await started.wait()
                    job.cancel()
            if end == "cancel":
                assert job.cancelled()
                cb.assert_not_awaited()
            else:
                cb.assert_awaited_once()
                assert "private" not in str(cb.await_args)
            if end in ("cancel", "deadline"):
                assert terminated.is_set()
            assert not policy.urls and not policy.evidence.entries
            assert get.await_count == budget.calls_started == (0 if end == "invalid" else 1)
        params.arguments = {"query": "q"}
        budget.research_deadline = asyncio.get_running_loop().time() + 5
        with patch.object(
            httpx.AsyncClient,
            "get",
            return_value=httpx.Response(
                200, json={"web": {"results": [json.loads(snippet("retry"))]}}
            ),
        ) as get:
            await tool.handler(params)
            get.assert_awaited_once()
            assert policy.urls == {"https://example.org/retry"}


@pytest.mark.asyncio
async def test_enhance_only_applies_to_fresh_worker_fetches(studio, monkeypatch):
    import volcengine_web_analysis as analysis

    monkeypatch.setenv("VOLCENGINE_WEB_EVIDENCE_MODE", " ENHANCE ")
    client = search_client(studio)
    cache, policy = search_cache(studio)
    data = json.dumps(dict(json.loads(snippet("doc")), page_age="2026-12-01"))
    with (
        patch.object(client, "_run_tool", return_value=search_result(studio, data)) as fetch,
        patch.object(analysis, "analyze", wraps=analysis.analyze) as analyze,
    ):
        assert await search_call(client, "q") == data
        analyze.assert_not_called()
        first, second = await asyncio.gather(
            search_call(client, "q", cache), search_call(client, "q", cache)
        )
        assert first == second == await search_call(client, "q", cache)
        assert json.loads(first)["results"][0]["evidence"] == {"page_date": "2026-12-01"}
        assert await search_call(client, "q") == data
        assert fetch.await_count == 3 and analyze.call_count == 1
        assert policy.summary_event(1)[1]["enhanced_result_count"] == 1


@pytest.mark.asyncio
async def test_invalid_evidence_setting_keeps_frontend_available(studio, monkeypatch):
    monkeypatch.setenv("VOLCENGINE_WEB_EVIDENCE_MODE", "invalid")
    client = search_client(studio)
    front = studio.FunctionSchema(brave.TOOL, "test", {}, [], client._tool_wrapper)
    async with AsyncExitStack() as stack:
        assert studio._web_research_tools(stack, [front]) == []
    with patch.object(client, "_run_tool", return_value=search_result(studio, snippet("front"))):
        assert await search_call(client, "q") == snippet("front")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured,expected",
    [
        (None, "baseline"),
        ("invalid", "baseline"),
        ("guided", "guided"),
        (" DATED ", "dated"),
        (" PARALLEL ", "parallel"),
    ],
)
async def test_web_prompt_is_per_task_and_does_not_change_routing(
    studio, monkeypatch, configured, expected
):
    monkeypatch.setenv("VOLCENGINE_BACKEND_AGENT", "1")
    if configured is not None:
        monkeypatch.setenv("VOLCENGINE_WEB_PROMPT_MODE", configured)
    clock = MagicMock()
    clock.__aenter__.return_value.tools = AsyncMock(return_value=SimpleNamespace(standard_tools=[]))
    front = studio.FunctionSchema(brave.TOOL, "front", {}, [], AsyncMock())
    with (
        patch.object(studio, "MCPClient", return_value=clock),
        patch.object(studio, "load_brave_tools", return_value=[front]),
    ):
        async with studio.load_tools() as (tools, tasks):
            web = tasks["web_research"].definition
            assert web.prompt_for_run() == studio.web_research_definition(expected).prompt_for_run()
            assert web.routing_instruction == studio.BRAVE_RESEARCH.routing_instruction
            assert web.tool_names == studio.BRAVE_RESEARCH.tool_names
            assert web.create_evidence_policy is studio.BRAVE_RESEARCH.create_evidence_policy
            routing = studio.frontend_instructions(tools, tasks)
            assert "调查日历" not in routing and "article_date" not in routing
            assert "检索规划" not in routing
            assert studio.GITHUB_RESEARCH.prompt_for_run() == studio.GITHUB_RESEARCH.system_prompt


@pytest.mark.parametrize("mode", ["dated", "parallel"])
def test_web_prompt_recomputes_dates_per_worker_after_midnight(studio, mode):
    from datetime import datetime

    import volcengine_web_research as web

    with patch.object(web, "datetime") as clock:
        clock.now.side_effect = [
            datetime.fromisoformat("2026-12-31T23:59:59+08:00"),
            datetime.fromisoformat("2027-01-01T00:00:00+08:00"),
        ]
        task = web.web_research_definition(mode)
        clock.now.assert_not_called()
        first = task.prompt_for_run()
        second = task.prompt_for_run()
        assert clock.now.call_count == 2
        assert clock.now.call_args.args[0].key == "Asia/Shanghai"
    assert "今天=2026-12-31，明天=2027-01-01" in first
    assert "今年=2027年，去年=2026年，上个月=2026年12月" in second
    assert first.split("\n", 1)[1] == second.split("\n", 1)[1]


def test_web_prompt_validates_replay_clock(studio):
    from datetime import datetime

    with pytest.raises(ValueError, match="timezone"):
        studio.web_research_definition("dated", reference_time=datetime(2026, 12, 31))
    with pytest.raises(ValueError, match="prompt mode"):
        studio.web_research_definition("typo")
    leap = studio.web_research_definition(
        "dated", reference_time=datetime.fromisoformat("2024-02-28T13:00:00Z")
    )
    assert "明天=2024-02-29" in leap.prompt_for_run()
