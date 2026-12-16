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
For optional Brave Search, run the platform setup script in scripts/voice-studio
after setting BRAVE_API_KEY. See docs/voice-studio/README.md for proxy settings.
"""

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from time import monotonic

import volcengine_brave as brave
from dotenv import load_dotenv
from loguru import logger
from mcp import StdioServerParameters
from mcp.client.session_group import StreamableHttpParameters
from mcp.types import TextContent
from volcengine_investigation_harness import (
    InvestigationBudgetSettings,
    InvestigationHarness,
    InvestigationToolCache,
)
from volcengine_investigations import (
    INVESTIGATION_REPORT_TEXT_TYPE,
    InvestigationAggregator,
    InvestigationManager,
    InvestigationTTS,
    InvestigationUserAggregator,
)

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection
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
from pipecat.services.volcengine.tts import (
    LOCAL_PLAYOUT_INTERRUPTED,
    STARTUP_BUFFERED_AUDIO,
    VolcengineTTSService,
)
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.smallwebrtc.transport import SmallWebRTCOutputTransport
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
        elif (
            isinstance(frame, AggregatedTextFrame)
            and not isinstance(frame, TTSTextFrame)
            and frame.text_type == INVESTIGATION_REPORT_TEXT_TYPE
        ):
            self._llm_request = self._reply_speech_end = None
            self._first_text = now
            self._first_audio = self._tts_first_audio_ms = None
            self._log("report_text_to_tts", now)
        elif isinstance(frame, TTSAudioRawFrame) and self._first_audio is None:
            self._first_audio = now
            self._tts_first_audio_ms = frame.metadata.get("volcengine_tts_first_audio_ms")
            event = (
                "tts_buffered_audio_released"
                if frame.metadata.get(STARTUP_BUFFERED_AUDIO)
                else "tts_first_audio"
            )
            self._log(event, now, self._first_text)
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
            "调用 delegate 时，开始调查用 operation=start，改查目标用 replace，"
            "取消调查或用户不想听其结果时用 cancel。"
            "start 和 replace 的 request 都写明完整调查目标、GitHub 仓库和用户最新要求。"
            "先调用 delegate，工具调用前不要播报确认或进度。以工具返回状态为准。"
            "成功提交或改查时只说一句简短确认，例如「好，我去查一下」。"
            "无需复述任务或承诺汇报细节。收到调查结果时忠实汇报一次。"
            "时间、网页搜索和单次 GitHub 查询直接使用前台已有工具。"
            "用户问别的事情时正常回答，保留后台调查。"
        )

    voice_key = os.environ["VOLCENGINE_VOICE_API_KEY"]
    stt = VolcengineSTTService(api_key=voice_key)
    speaker = os.environ["VOLCENGINE_TTS_SPEAKER"]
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

    def create_backend(tool_cache: InvestigationToolCache) -> BackendLLMWorker:
        assert backend_tools is not None
        return BackendLLMWorker(
            llm=OpenAILLMService(
                api_key=os.environ["ARK_API_KEY"],
                base_url=ARK_URL,
                function_call_timeout_secs=30,
                settings=OpenAILLMService.Settings(
                    model=ARK_MODEL,
                    system_instruction=(
                        "你是后台 GitHub 只读调查助手。默认仓库是 hahadashi/pipecat。"
                        "调查一项代码改动时，读取候选提交要直接用 get_commit(detail=full_patch)，"
                        "首次不指定 perPage，避免先读统计或只取少量文件再查一次。"
                        "如果请求指定了提交 SHA，第一步只查这一条，等结果回来后再决定是否列提交历史。"
                        "若 SHA 是历史截止点，只有该提交与问题相关时才把它作为答案，否则沿它向前查。"
                        "没有明确 SHA 时，先列出最多六条提交，从最可能相关的一条开始读 diff。"
                        "每次拿到结果先判断能否回答原问题。对于一项代码改动，确认相关提交、读到对应 "
                        "diff、能说明关键改动如何产生用户问到的行为，就立即结束工具调用。"
                        "在最终结论中给出对应的 SHA、文件或函数，以及实际改动。"
                        "只有影响答案的关键证据缺失或相互矛盾时才继续查，且仅查询缺失的部分。"
                        "例如 diff 已说明行为时，不再读取整份文件、测试或另一条提交来重复确认。"
                        "用户明确要求比较多个提交或核实其他部分时，仍按要求覆盖这些范围。"
                        "补充查询超时或失败时，如果已有证据能回答一部分，直接总结该部分并指出未核实之处。"
                        "没有可靠证据时说明原因。进度只写内部备注。最终回复用 >> 开头，"
                        "直接写给语音用户听的中文口语，默认两到三句，保留关键依据。"
                        "第一句直接回答核心问题，包含已核实的提交 SHA，用中文句号结束。"
                        "后续句子再解释文件、函数和细节。"
                        "不用 Markdown 或代码块。写出结论后结束工具调用。"
                    ),
                    extra={"extra_body": {"thinking": {"type": "disabled"}}},
                ),
            ),
            context=LLMContext(tools=backend_tools),
            app_resources=tool_cache,
        )

    context = LLMContext(tools=tools)
    user_params = LLMUserAggregatorParams(
        # Keep local VAD for speech-end timing; only Doubao opens user turns.
        vad_analyzer=SileroVADAnalyzer(),
        user_turn_strategies=ExternalUserTurnStrategies(),
    )
    investigation = None
    if backend_tools is not None:

        def is_current(version: int) -> bool:
            return investigation is not None and investigation.is_current(version)

        async def queue_investigation_speech(frame: Frame):
            await tts.queue_frame(frame)

        assistant_aggregator = InvestigationAggregator(
            context, is_current, queue_investigation_speech
        )
        tts = InvestigationTTS(assistant_aggregator, api_key=voice_key, speaker=speaker)
        user_aggregator = InvestigationUserAggregator(context, user_params, assistant_aggregator)
        llm.add_event_handler("on_before_push_frame", assistant_aggregator.observe_llm_output)
        harness = InvestigationHarness(
            create_backend,
            stream_reports=os.getenv("VOLCENGINE_STREAM_INVESTIGATION_REPORT", "1") == "1",
            budget_settings=InvestigationBudgetSettings.model_validate(
                {
                    "mode": os.getenv("VOLCENGINE_INVESTIGATION_CLOSEOUT_MODE", "observe"),
                    "max_mcp_calls": os.getenv("VOLCENGINE_INVESTIGATION_MAX_MCP_CALLS", "6"),
                    "summary_reserve_secs": os.getenv(
                        "VOLCENGINE_INVESTIGATION_SUMMARY_RESERVE_SECS", "20"
                    ),
                }
            ),
        )
        investigation = InvestigationManager(llm, assistant_aggregator, harness)
        context.set_tools(ToolsSchema(standard_tools=[*tools.standard_tools, investigation.tool()]))
    else:
        tts = VolcengineTTSService(api_key=voice_key, speaker=speaker)
        user_aggregator = LLMUserAggregator(context, params=user_params)
        assistant_aggregator = LLMAssistantAggregator(context, _realtime_service_mode=False)

    output = transport.output()
    if isinstance(output, SmallWebRTCOutputTransport):

        @user_aggregator.event_handler("on_before_push_frame")
        async def stop_started_playback(_aggregator, frame):
            if isinstance(frame, InterruptionFrame) and output.interrupt_started_playback(frame):
                frame.metadata[LOCAL_PLAYOUT_INTERRUPTED] = True
                logger.info("voice_timing asr={} event=started_playout_discarded", stt.name)

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            stt,
            user_aggregator,  # User responses
            llm,
            tts,  # TTS
            output,  # Transport bot output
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
        if investigation is not None:
            investigation.invalidate("disconnected")
        await runner.cancel()

    await runner.run()


def managed_mcp_tool(tool: FunctionSchema) -> FunctionSchema:
    """Expose a tool without transferring its MCP connection to a call's pipeline."""
    handler = tool.handler
    if handler is None:
        return tool

    async def call_tool(params: FunctionCallParams):
        await handler(params)

    # MCPClient's original handler closes the shared connection at LLM teardown.
    return FunctionSchema(tool.name, tool.description, tool.properties, tool.required, call_tool)


class BraveMCPClient(MCPClient):
    """Bound each search independently of the shared stdio connection's lifetime."""

    def __init__(self, *, server_params: StdioServerParameters):
        """Limit the server to web search and validate the timeout before spawning Node."""
        super().__init__(server_params=server_params, tools_filter=[brave.TOOL])
        self._search_timeout = brave.timeout_seconds("BRAVE_MCP_CALL_TIMEOUT_SECS", 8)

    async def _call_tool_text(self, function_name, arguments):
        start = monotonic()
        try:
            async with asyncio.timeout(self._search_timeout):
                result, error = await self._run_tool(function_name, arguments)
        except TimeoutError:
            reason = "timeout"
        else:
            text = (
                "".join(item.text for item in result.content if isinstance(item, TextContent))
                if result
                else ""
            )
            if result and not result.is_error and not error and text.strip():
                logger.info(
                    "voice_studio_mcp tool=brave event=call_finished elapsed_ms={}",
                    round((monotonic() - start) * 1000),
                )
                return text
            reason = brave.failure_reason(error or text)

        logger.warning(
            "voice_studio_mcp tool=brave event=call_failed reason={} elapsed_ms={}",
            reason,
            round((monotonic() - start) * 1000),
        )
        return {
            "timeout": "网页搜索超时，请稍后再试。",
            "auth": "网页搜索服务鉴权失败。",
            "no_results": "没有找到相关网页。",
            "rate_limit": "网页搜索服务暂时限流。",
        }.get(reason, "网页搜索暂时不可用，未能核实搜索结果。")


async def load_brave_tools(stack: AsyncExitStack) -> list[FunctionSchema]:
    """Transfer only a fully initialized search connection to the server lifespan."""
    if not os.getenv("BRAVE_API_KEY", "").strip():
        return []

    start = monotonic()
    logger.info("voice_studio_mcp tool=brave event=startup_begin")
    stage = "config"
    try:
        node, entry = brave.node_entrypoint()
        timeout = brave.timeout_seconds("BRAVE_MCP_STARTUP_TIMEOUT_SECS", 10)
        # Brave's dotenv loader reads .env from cwd. Keep it away from the studio's secrets.
        params = StdioServerParameters(
            command=node,
            args=[str(entry), "--transport", "stdio", "--enabled-tools", brave.TOOL],
            cwd=brave.MCP_DIR,
            env=brave.node_environment(os.environ),
        )
        async with AsyncExitStack() as startup:
            client = BraveMCPClient(server_params=params)
            startup.push_async_callback(client.close)
            try:
                async with asyncio.timeout(timeout):
                    stage = "handshake"
                    await client.start()
                    stage = "list_tools"
                    tools = await client.tools()
            except TimeoutError:
                # The SDK grants a stuck server time to exit after stdin closes. Start
                # cleanup now, but only wait for it at shutdown, outside the ready path.
                cleanup = asyncio.create_task(startup.pop_all().aclose(), name="brave-mcp-close")
                stack.push_async_callback(asyncio.shield, cleanup)
                raise
            if not tools.standard_tools:
                raise brave.BraveConfigError("tool_missing")
            stack.push_async_callback(startup.pop_all().aclose)
    except Exception as exc:
        reason = str(exc) if isinstance(exc, brave.BraveConfigError) else type(exc).__name__
        logger.warning(
            "voice_studio_mcp tool=brave event=startup_failed stage={} reason={} elapsed_ms={}",
            stage,
            reason,
            round((monotonic() - start) * 1000),
        )
        return []

    logger.info(
        "voice_studio_mcp tool=brave event=startup_ready elapsed_ms={}",
        round((monotonic() - start) * 1000),
    )
    return tools.standard_tools


class InvestigationMCPClient(MCPClient):
    """Expose an investigation handler that can distinguish success from MCP errors."""

    async def call_for_investigation(self, params: FunctionCallParams) -> None:
        """Return the usual MCP text and reuse complete successful results within the worker."""
        name, arguments = params.function_name, params.arguments
        cache: InvestigationToolCache = params.app_resources

        async def fetch() -> tuple[str, bool]:
            results, error = await self._run_tool(name, arguments)
            text = self._results_text(name, results)
            response = self._tool_output(name, text, error)
            reusable = (
                error is None
                and results is not None
                and not getattr(results, "is_error", getattr(results, "isError", True))
                and bool(text.strip())
                # A text receipt can accompany an embedded file that the model cannot see.
                and all(isinstance(content, TextContent) for content in results.content)
            )
            return response, reusable

        await params.result_callback(await cache.call(name, arguments, fetch))


@asynccontextmanager
async def load_tools():
    clock = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("volcengine-time-mcp.py").resolve())],
    )
    async with AsyncExitStack() as stack:
        clock_client = await stack.enter_async_context(MCPClient(server_params=clock))
        tools = await clock_client.tools()
        search_tools = await load_brave_tools(stack)
        if search_tools:
            tools = ToolsSchema(standard_tools=[*tools.standard_tools, *search_tools])
        enable_backend = os.getenv("VOLCENGINE_BACKEND_AGENT") == "1"
        backend_tools = None
        github_token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
        if github_token:
            github = InvestigationMCPClient(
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
                        backend_tools = ToolsSchema(
                            standard_tools=[
                                FunctionSchema(
                                    tool.name,
                                    tool.description,
                                    tool.properties,
                                    tool.required,
                                    github.call_for_investigation,
                                )
                                for tool in research_tools
                            ]
                        )
        if enable_backend and backend_tools is None:
            logger.warning("Backend Agent is unavailable because its GitHub tools did not load.")
        tools = ToolsSchema(standard_tools=[managed_mcp_tool(t) for t in tools.standard_tools])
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
        async with load_tools() as tools:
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
