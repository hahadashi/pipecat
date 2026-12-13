#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Run a local SmallWebRTC voice agent using Volcengine cloud services.

From the repository root, install the editable project with the runner and
webrtc and mcp extras, fill in the three Volcengine variables from env.example, and run
`python examples/voice/volcengine-cascade.py -t webrtc --host 127.0.0.1`.
Redirect console output to log/pipecat-volc-timing.log to keep local diagnostics.
Open http://127.0.0.1:7860/studio to connect.
"""

import asyncio
import os
import shutil
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from mcp import StdioServerParameters
from mcp.client.session_group import StreamableHttpParameters

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.llm_with_backend import BackendConnector, LLMWithBackend
from pipecat.pipeline.llm_with_backend.request_strategies import ExplicitBackendRequestStrategy
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.observer import (
    RTVIFunctionCallReportLevel,
    RTVIObserverParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.mcp_service import MCPClient
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.volcengine.stt import VolcengineSTTService
from pipecat.services.volcengine.tts import VolcengineTTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.llm import BackendLLMWorker
from pipecat.workers.runner import WorkerRunner

load_dotenv()


GITHUB_READ_TOOLS = (
    "get_file_contents",
    "issue_read",
    "list_commits",
    "list_issues",
    "list_pull_requests",
    "pull_request_read",
)


GITHUB_BACKEND_TOOLS = ("list_commits", "get_commit", "get_file_contents")
ARK_MODEL = "deepseek-v4-1-flash-economy-261017"
ARK_URL = "https://ark.cn-beijing.volces.com/api/v3"


BACKGROUND_DEMO_INSTRUCTION = (
    "用户明确要求做后台任务测试时，调用 run_background_demo。"
    "任务启动后简短确认，用户继续提问就正常回答。"
    "收到后台测试结果后，主动播报结果中的 code。"
    "用户明确要求取消后台测试时，调用对应的取消工具。"
)


@tool_options(cancel_on_interruption=False, cancellable_by_llm=True, timeout_secs=35)
async def run_background_demo(params: FunctionCallParams):
    """Run a local 20-second background test and return its completion code."""
    await asyncio.sleep(20)
    await params.result_callback({"status": "finished", "code": "琥珀七号"})


class VoiceTimingObserver(BaseObserver):
    """Log turn boundaries and time to first output without transcript contents."""

    def __init__(
        self,
        stt: VolcengineSTTService,
        llm: OpenAILLMService,
        publish_timing: Callable[[dict[str, int | None]], Awaitable[None]],
    ):
        """Track timings for this session and correlate them with ASR logs."""
        super().__init__()
        self._label = stt.name
        self._llm = llm
        self._local_stop = None
        self._speech_end = None
        self._reply_speech_end = None
        self._publish_timing = publish_timing
        self._llm_request = None
        self._first_text = None
        self._first_audio = None
        self._tts_first_audio_ms = None

    def _log(self, event: str, now: int, since: int | None = None):
        elapsed_ms = round((now - since) / 1_000_000) if since is not None else None
        logger.info("voice_timing asr={} event={} elapsed_ms={}", self._label, event, elapsed_ms)

    async def on_push_frame(self, data: FramePushed):
        """Record each event once at its first push through the pipeline."""
        # A nested LLMWithBackend pipeline forwards the context frame to the frontend.
        is_llm_input = isinstance(data.frame, LLMContextFrame) and data.destination is self._llm
        if (not data.first_push and not is_llm_input) or (
            data.direction == FrameDirection.UPSTREAM
            and data.frame.broadcast_sibling_id is not None
        ):
            return

        frame, now = data.frame, data.timestamp
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._local_stop = self._speech_end = None
            self._log("local_speech_start", now)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._local_stop = now
            # Subtract the silence VAD needed to confirm the end of speech.
            self._speech_end = now - round(frame.stop_secs * 1_000_000_000)
            self._log("local_speech_stop", now)
        elif isinstance(frame, TranscriptionFrame) and frame.finalized:
            self._log("asr_final", now, self._local_stop)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._log("turn_end", now, self._local_stop)
        elif is_llm_input:
            # A tool result may trigger another model request in the same reply.
            if self._speech_end is not None or self._reply_speech_end is None:
                self._llm_request = now
                self._reply_speech_end, self._speech_end = self._speech_end, None
                self._first_text = self._first_audio = self._tts_first_audio_ms = None
            self._log("llm_input", now, self._local_stop)
        elif isinstance(frame, LLMTextFrame) and frame.text.strip() and self._first_text is None:
            self._first_text = now
            self._log("llm_first_text", now, self._llm_request)
        elif isinstance(frame, TTSAudioRawFrame) and self._first_audio is None:
            self._first_audio = now
            self._tts_first_audio_ms = frame.metadata.get("volcengine_tts_first_audio_ms")
            self._log("tts_first_audio", now, self._first_text)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._log("playout_start", now, self._first_audio)
            speech_end, self._reply_speech_end = self._reply_speech_end, None
            if (
                speech_end is not None
                and self._llm_request is not None
                and self._first_text is not None
                and self._first_audio is not None
                and speech_end <= self._llm_request <= self._first_text <= now
            ):
                await self._publish_timing(
                    {
                        "total_ms": round((now - speech_end) / 1_000_000),
                        "before_llm_ms": round((self._llm_request - speech_end) / 1_000_000),
                        "llm_ms": round((self._first_text - self._llm_request) / 1_000_000),
                        "tts_ms": self._tts_first_audio_ms,
                        "after_text_ms": round((now - self._first_text) / 1_000_000),
                    }
                )
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._log("playout_stop", now)
        elif isinstance(frame, InterruptionFrame):
            self._reply_speech_end = None
            self._log("interruption", now)


async def run_bot(
    transport: BaseTransport,
    runner_args: RunnerArguments,
    tools: ToolsSchema,
    *,
    background_demo: bool = False,
    backend_tools: ToolsSchema | None = None,
):
    logger.info("Starting bot")
    commit_handler = next(
        (tool.handler for tool in tools.standard_tools if tool.name == "list_commits"), None
    )
    background_commit_instruction = ""
    if commit_handler is not None:
        background_commit_instruction = (
            "用 list_commits 查询最近提交。用户没有指定条数时，默认查最近三条。"
            "查询继续执行时可以先简短确认，用户接着提问时正常回答。"
            "收到最终结果后主动用中文简述实际提交标题。"
            "用户明确要求取消查询时，调用 cancel_list_commits。"
        )

    backend_instruction = ""
    if backend_tools is not None:
        backend_instruction = (
            "多步仓库调查、需要读改动给依据的问题交给后台 Agent。"
            "委派时写明 GitHub 仓库、目标和用户最新要求。"
            "如果用户纠正或取消后台调查，把这条指令交给后台。"
            "时间、网页搜索和单次 GitHub 查询直接使用前台已有工具。"
            "用户追问其他事情时，继续回答，后台结果回来后再简短汇报。"
        )

    voice_key = os.environ["VOLCENGINE_VOICE_API_KEY"]
    stt = VolcengineSTTService(api_key=voice_key)
    tts = VolcengineTTSService(api_key=voice_key, speaker=os.environ["VOLCENGINE_TTS_SPEAKER"])
    llm = OpenAILLMService(
        api_key=os.environ["ARK_API_KEY"],
        base_url=ARK_URL,
        settings=OpenAILLMService.Settings(
            model=ARK_MODEL,
            system_instruction=(
                "你是语音助手。请用简短自然的中文口语回答，不要使用 Markdown。"
                "用户问当前日期或时间时，先调用 get_current_time，再根据结果回答。"
                "把城市转换为 IANA 时区，未指定地点时用 Asia/Shanghai。"
                "如果已启用 brave_web_search，用户要求搜索网页或查询最新公开资料时使用它。"
                "搜索时只发送需要的公开关键词，每次最多请求三个结果，再用简短中文总结。"
                "已启用 GitHub 工具时，查询 GitHub 上的提交、Issue、PR 或文件要调用对应工具。"
                "用户说我的 Pipecat 仓库时使用 hahadashi/pipecat，上游使用 pipecat-ai/pipecat。"
                "查询列表时尽量只取用户需要的条数。工具或仓库不可访问时说明原因。"
                + background_commit_instruction
                + backend_instruction
                + (BACKGROUND_DEMO_INSTRUCTION if background_demo else "")
            ),
            extra={"extra_body": {"thinking": {"type": "disabled"}}},
        ),
    )

    if commit_handler is not None:
        llm.register_function(
            "list_commits",
            commit_handler,
            cancel_on_interruption=False,
            cancellable_by_llm=True,
            timeout_secs=30,
        )

    language_stage: FrameProcessor = llm
    if backend_tools is not None:
        backend = BackendLLMWorker(
            llm=OpenAILLMService(
                api_key=os.environ["ARK_API_KEY"],
                base_url=ARK_URL,
                function_call_timeout_secs=30,
                settings=OpenAILLMService.Settings(
                    model=ARK_MODEL,
                    system_instruction=(
                        "你是后台 GitHub 只读调查助手。默认仓库是 hahadashi/pipecat。"
                        "调查最近代码改动时，先列出最多六条提交，再使用返回的 SHA 读取相关提交的改动。"
                        "用实际读到的文件、改动或提交标题支持结论。"
                        "收到取消或更正时，以最新请求为准。"
                        "只有已查到的结论、查询失败的原因或取消确认需要对用户播报。"
                        "对用户的最终报告用简短中文。"
                    ),
                    extra={"extra_body": {"thinking": {"type": "disabled"}}},
                ),
            ),
            context=LLMContext(tools=backend_tools),
        )
        language_stage = LLMWithBackend(
            frontend=llm,
            backend=backend,
            connector=BackendConnector(request_strategy=ExplicitBackendRequestStrategy()),
        )

    context = LLMContext(tools=tools)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # Keep local VAD for speech-end timing; only Doubao opens user turns.
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=ExternalUserTurnStrategies(),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            stt,
            user_aggregator,  # User responses
            language_stage,  # LLM and optional backend worker
            tts,  # TTS
            transport.output(),  # Transport bot output
            assistant_aggregator,  # Assistant spoken responses
        ]
    )

    async def publish_timing(timing: dict[str, int | None]):
        await worker.rtvi.send_server_message({"type": "voice-turn-timing", **timing})

    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        observers=[VoiceTimingObserver(stt, llm, publish_timing)],
        rtvi_observer_params=RTVIObserverParams(
            function_call_report_level={
                "*": RTVIFunctionCallReportLevel.NAME,
                "get_current_time": RTVIFunctionCallReportLevel.ARGUMENTS,
                "brave_web_search": RTVIFunctionCallReportLevel.ARGUMENTS,
                "delegate": RTVIFunctionCallReportLevel.ARGUMENTS,
                "get_commit": RTVIFunctionCallReportLevel.ARGUMENTS,
                **dict.fromkeys(GITHUB_READ_TOOLS, RTVIFunctionCallReportLevel.ARGUMENTS),
            }
        ),
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        await worker.queue_frames([TTSSpeakFrame("你好，可以开始说了。")])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


def server_owned_tool(tool: FunctionSchema) -> FunctionSchema:
    """Expose a tool without transferring its MCP connection to a call's pipeline."""
    handler = tool.handler
    if handler is None:
        return tool

    async def call_tool(params: FunctionCallParams):
        await handler(params)

    # MCPClient's original handler closes the shared connection at LLM teardown.
    return FunctionSchema(tool.name, tool.description, tool.properties, tool.required, call_tool)


@asynccontextmanager
async def load_tools(*, server_owned: bool = False):
    clock = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("volcengine-time-mcp.py").resolve())],
    )
    async with AsyncExitStack() as stack:
        clock_client = await stack.enter_async_context(MCPClient(server_params=clock))
        tools = await clock_client.tools()
        brave_key = os.getenv("BRAVE_API_KEY")
        if brave_key:
            npx = shutil.which("npx")
            if npx is None:
                logger.warning("Brave Search MCP is unavailable because npx is missing.")
            else:
                brave = StdioServerParameters(
                    command=npx,
                    args=[
                        "-y",
                        "@brave/brave-search-mcp-server",
                        "--transport",
                        "stdio",
                        "--enabled-tools",
                        "brave_web_search",
                    ],
                    env={"BRAVE_API_KEY": brave_key},
                )
                brave_client = MCPClient(server_params=brave)
                stack.push_async_callback(brave_client.close)
                try:
                    brave_tools = await brave_client.tools()
                except Exception as exc:
                    logger.warning("Brave Search MCP startup failed ({})", type(exc).__name__)
                else:
                    tools = ToolsSchema(
                        standard_tools=tools.standard_tools + brave_tools.standard_tools
                    )
        enable_backend = os.getenv("VOLCENGINE_BACKEND_AGENT") == "1"
        backend_tools = None
        github_token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
        if github_token:
            github = MCPClient(
                server_params=StreamableHttpParameters(
                    url="https://api.githubcopilot.com/mcp/",
                    headers={
                        "Authorization": f"Bearer {github_token}",
                        "X-MCP-Readonly": "true",
                        "X-MCP-Tools": ",".join(
                            (*GITHUB_READ_TOOLS, "get_commit")
                            if enable_backend
                            else GITHUB_READ_TOOLS
                        ),
                    },
                )
            )
            stack.push_async_callback(github.close)
            try:
                github_tools = await github.tools()
            except Exception as exc:
                logger.warning("GitHub MCP startup failed ({})", type(exc).__name__)
            else:
                read_tools = [
                    tool for tool in github_tools.standard_tools if tool.name in GITHUB_READ_TOOLS
                ]
                tools = ToolsSchema(standard_tools=[*tools.standard_tools, *read_tools])
                if enable_backend:
                    research_tools = [
                        tool
                        for tool in github_tools.standard_tools
                        if tool.name in GITHUB_BACKEND_TOOLS
                    ]
                    if {tool.name for tool in research_tools} == set(GITHUB_BACKEND_TOOLS):
                        backend_tools = ToolsSchema(standard_tools=research_tools)
        if enable_backend and backend_tools is None:
            logger.warning("Backend Agent is unavailable because its GitHub tools did not load.")
        if server_owned:
            tools = ToolsSchema(standard_tools=[server_owned_tool(t) for t in tools.standard_tools])
            if backend_tools is not None:
                backend_tools = ToolsSchema(
                    standard_tools=[server_owned_tool(t) for t in backend_tools.standard_tools]
                )
        yield tools, backend_tools


_server_tools: tuple[ToolsSchema, ToolsSchema | None] | None = None


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)
    async with AsyncExitStack() as stack:
        tools, backend_tools = _server_tools or await stack.enter_async_context(load_tools())
        background_demo = os.getenv("VOLCENGINE_BACKGROUND_DEMO") == "1"
        if background_demo:
            tools = ToolsSchema(standard_tools=[*tools.standard_tools, run_background_demo])
        await run_bot(
            transport,
            runner_args,
            tools,
            background_demo=background_demo,
            backend_tools=backend_tools,
        )


if __name__ == "__main__":
    from fastapi.responses import FileResponse

    from pipecat.runner.run import _add_lifespan_to_app, app, main

    @asynccontextmanager
    async def studio_lifespan(_app):
        global _server_tools
        logger.info("Preparing voice studio MCP tools")
        async with load_tools(server_owned=True) as tools:
            _server_tools = tools
            logger.info("Voice studio MCP tools ready")
            try:
                yield
            finally:
                _server_tools = None

    _add_lifespan_to_app(app, studio_lifespan)

    @app.get("/studio", include_in_schema=False)
    async def studio():
        return FileResponse(Path(__file__).with_name("volcengine-studio.html"))

    main()
