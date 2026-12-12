# Pipecat 火山语音工作台

本项目在 Apple Silicon Mac 上运行 Pipecat 和浏览器工作台，通过火山引擎 API 完成中文实时语音对话。第一版支持多轮对话、插话停播、实时转写、逐轮延迟展示，以及本地时间、Brave 网页搜索和 GitHub 只读查询。

## 总体架构

```mermaid
flowchart LR
    Mic["浏览器麦克风"] --> In["SmallWebRTC 输入"]
    In --> STT["豆包实时 ASR 2.0"]
    STT --> User["用户话轮与上下文"]
    User --> LLM["方舟 DeepSeek 文本模型"]
    LLM --> TTS["豆包双向流式 TTS 2.0"]
    TTS --> Out["SmallWebRTC 输出"]
    Out --> Speaker["浏览器播放"]
    Out --> History["助手上下文"]
    History --> User
    LLM --> MCP["Pipecat MCPClient"]
    MCP --> Tools["本地时钟、Brave、GitHub"]
    Tools --> MCP
    MCP --> LLM
```

Mac 上运行 SmallWebRTC、Python 管道、Silero VAD 和本地时钟工具。识别、文本推理和语音合成调用云 API。Pipecat 的 `PipelineWorker` 和 `WorkerRunner` 管理会话生命周期。用户与助手聚合器维护同一份 `LLMContext`。浏览器用 RTVI 数据通道接收转写、发言状态、工具事件与时序指标。

早期比较过 LiveKit Server、LiveKit Agents、AmphionLive 和 Realtime-Venus。当前选用 Pipecat 的显式帧管道，方便分别替换 ASR、LLM 和 TTS。SmallWebRTC 足以覆盖单机浏览器体验，LiveKit Server 可以等到需要房间或更多客户端时再评估。

| 阶段 | 服务和协议 | 当前配置 |
| --- | --- | --- |
| ASR | 豆包实时识别，JSON WebSocket | `seed-asr-realtime-2.0`，16 kHz PCM，`delay=low`，`server_vad`，静音阈值 800 ms。 |
| LLM | 火山方舟，北京区 OpenAI 兼容 Chat Completions | `deepseek-v4-1-flash-economy-261017`，流式输出，深度思考关闭。 |
| TTS | 豆包双向流式合成，二进制 WebSocket | `seed-tts-2.0` 资源，配置 2.0 音色，24 kHz PCM，每次助手回复一个合成会话。 |

接口参考：[豆包实时 ASR](https://docs.volcengine.com/docs/doubao-voice/real-time-speech-recognition?lang=zh) · [豆包双向 TTS](https://docs.volcengine.com/docs/doubao-voice/bidirectional-streaming-text-to-speech-websocket?lang=zh) · [方舟 OpenAI 兼容接入](https://docs.volcengine.com/docs/ark/compatible-with-openai-sdk?lang=zh) · [DeepSeek 模型说明](https://console.volcengine.com/ark/region%3Acn-beijing/docs/deepseek-v4-1-flash)

## 开口、打断和判停

| 事件 | 当前行为 |
| --- | --- |
| `input_audio_buffer.speech_started` | 豆包检测到语音段开始。ASR 适配器发出 `ProposedUserStartedSpeakingFrame`，Pipecat 开启用户话轮并广播 `InterruptionFrame`。云端开口事件可以早于任何文字。 |
| `conversation.item.input_audio_transcription.partial` | 变成 `InterimTranscriptionFrame`，用于实时字幕。 |
| `input_audio_buffer.speech_stopped` | 记录云端判停时间。 |
| `conversation.item.input_audio_transcription.completed` | 非空文字转成定稿帧，随后发出 `ProposedUserStoppedSpeakingFrame`。有定稿的话轮结束后，文本进入 LLM 上下文。 |

基线原先允许本地 Silero VAD 或豆包 VAD 任一路开启话轮。当前使用 `ExternalUserTurnStrategies`，由豆包的 `speech_started` 统一触发开口和打断。本地 Silero 继续运行，用于记录语音起止和估算接话延迟。当前开口策略没有文本门槛，因此咳嗽、回声或旁人讲话仍可能误触发。豆包的 800 ms 控制云端静音判停，收到判停后还要等待定稿。Pipecat 也保留默认 5 秒的兜底检查，满足话轮已开启、框架判断用户不再说话且没有等待中的判停决策时才结束话轮。

打断时，Pipecat 清理待播的可打断音频。合成会话还可取消时，适配器发送 `CancelSession`，并停止接收旧音频。当前 MCP 工具也沿用 Pipecat 默认的打断取消行为，远端请求是否及时停止取决于工具服务。

浏览器以 `echoCancellation: true` 和 `noiseSuppression: true` 请求麦克风轨道。回声消除的实际效果受浏览器、音量和设备影响，可用音轨的 `getSettings()` 核实生效配置。

## 文本与合成如何流动

方舟持续返回文本增量。Pipecat 当前使用默认的 `SENTENCE` 聚合策略，确认句子边界后用 TTS `TaskRequest` 送出文本。多句回复可以边生成边合成，短回复的剩余文字会在 LLM 回复结束时刷新。TTS 收到 PCM 就交给输出端，文本送完后发送 `FinishSession` 并收取尾部音频。这样保留了逐句合成的断句效果，也引入了等待首句和建立合成会话的时间。

## MCP 工具

| 工具 | 接入方式 | 示例问法 |
| --- | --- | --- |
| `get_current_time` | 每个会话启动本地 stdio MCP Server，使用 IANA 时区，默认 `Asia/Shanghai`。 | 上海现在几点？ |
| `brave_web_search` | 配置 Key 后，通过官方 Brave Search MCP 的 stdio 入口加载网页搜索。 | 帮我搜一下中国国家图书馆的官网。 |
| `list_commits`、`list_issues`、`issue_read`、`list_pull_requests`、`pull_request_read`、`get_file_contents` | 配置 Token 后，通过 GitHub 官方 Streamable HTTP MCP 连接，开启只读并限制工具名单。 | 我的 Pipecat 仓库最近三次提交改了什么？ |

同一次模型回复返回的工具调用默认并行，Pipecat 等同批调用结束后统一触发下一次推理。下一项调用依赖前一步结果时，由模型分批调用。工作台以调用 ID 关联状态，显示工具名和执行结果状态，并支持展开本次参数。GitHub 查询可见远端提交，本地未推送的提交可以用 Git 在本机查看。

## 本地运行

在 Pipecat 仓库根目录执行。开发和验证时使用 Python 3.12，浏览器页面由 Pipecat runner 提供。启用 Brave 时需要 Node.js 和 `npx`。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[runner,webrtc,mcp]'
mkdir -p log
```

在根目录的 `.env` 填写以下变量。已有 `.env` 时直接编辑其中的对应条目。变量名也可在 [env.example](../env.example) 查到。

| 变量 | 用途 |
| --- | --- |
| `ARK_API_KEY` | 火山方舟文本模型凭证。 |
| `VOLCENGINE_VOICE_API_KEY` | 已开通 ASR 和 TTS 的豆包语音凭证。 |
| `VOLCENGINE_TTS_SPEAKER` | 可用的豆包 TTS 2.0 音色 ID。 |
| `VOLCENGINE_VOICE_PROXY` | 可选。仅用于豆包 ASR 和 TTS 的显式代理，使用代理需要 `websockets` 15 或更新版本。本机出现豆包域名解析失败时，已验证可通过 Clash Verge 的 `http://127.0.0.1:7897` 连接。该端口来自本机配置。 |
| `BRAVE_API_KEY` | 可选。Brave 网页搜索凭证。 |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | 可选。GitHub 官方 MCP 的读取凭证。 |

```sh
.venv/bin/python examples/voice/volcengine-cascade.py -t webrtc --host 127.0.0.1 --port 7860 \
  >> log/pipecat-volc-timing.log 2>&1
```

打开 `http://127.0.0.1:7860/studio`，点「开始通话」并允许使用麦克风。Pipecat 自带调试页在 `/client/`。`.env` 和根目录 `log/` 已加入 Git 忽略规则。调试日志可能包含转写和工具调用上下文。

## 指标与排查

| 指标或事件 | 口径 |
| --- | --- |
| 工作台「接话」 | 本地 VAD 确认停顿，减去确认停顿所需的静音时间，到服务端开始送出回复音频。属于近似值，浏览器播放缓冲和实际扬声器出声时间在该测量范围之外。 |
| 「LLM 首文本」 | 从这轮的模型输入到首段可见文本。如果模型先调用工具再输出正文，这项也包含等待工具和再次推理的时间。 |
| 「TTS 首包」 | 从首段文字发往豆包 TTS，到第一包 PCM 返回。会话建立和等待首段可合成文本发生在计时开始前。 |
| `cloud_speech_stop` → `asr_final` | 通过日志时间戳比较收到云端判停和收到定稿的间隔。 |
| `llm_first_text` → `tts_first_audio` | 用来定位出字后到首包的开销，包括句子聚合、连接建立和合成。 |

```sh
rg 'voice_timing|Volcengine ASR send failed|MCP startup failed' log/pipecat-volc-timing.log
```

- 有本地停顿、迟迟没有 `cloud_speech_stop` 时，先检查输入里是否混进回声或旁人讲话。
- 有 `cloud_speech_stop`、迟迟没有 `asr_final` 时，重点查看云端收尾和定稿。没有定稿的空话轮也需要结合当时的输入判断。
- 有定稿但没有出字或音频时，依次检查 `llm_input`、`llm_first_text`、`tts_first_audio` 和 `playout_start`。
- 若豆包连接失败并报 `gaierror`，先验证 `openspeech.bytedance.com` 能否从服务进程所在环境解析，以及显式代理端口是否正在监听。

## 验证记录

- 单点验证通过了豆包临时和最终转写、方舟流式文本、豆包 24 kHz PCM 以及 TTS 取消确认。
- 用合成中文音频经本机 WebRTC 验证过多轮回复、播报中插话，以及切换到云端开口后触发停播和继续回复。
- 本地时间和 Brave 搜索通过了语音链路验证。GitHub 通过了真实 Token 的只读查询，并用 WebRTC 文本请求验证了工具状态、参数和语音回复。
- 初期合成语音测试在音频结束后约 8–10 秒收到回复。代理修复后的两轮约 3.6 秒。另一次服务端接话指标为 2.52 秒，其中 LLM 首文本 0.77 秒，TTS 首包 0.29 秒。各轮环境、文本和计时边界有差异，这些是单次观测，需用同条件样本比较。
- 听感反馈包括偶发回声、咳嗽可能被转写为「嗯」、播报被误打断。当前尚无成组样本或统计结果来比较两种开口策略。

## 后续优化

1. **打断效果**。保留云端开口基线，加入 ASR 临时转写确认作对照。孤立「嗯」「啊」先观察，保留「停」「等等」等短指令，最终转写作兜底。用安静播报、咳嗽、附和和真实插话对比误打断率与停播耗时。
2. **接话速度**。在同一批样本里拆出文本聚合、TTS 建连和合成首包，比较提前建连、首段小块和 `TOKEN` 模式。单独调节云端静音阈值，观察过早判停。
3. **工具体验**。给工具调用补独立耗时和超时状态。明确区分用户打断播报与用户取消任务，避免无效声音中止正在执行的查询。

## 本地代码入口

| 文件 | 职责 |
| --- | --- |
| [volcengine-cascade.py](../examples/voice/volcengine-cascade.py) | 服务组装、话轮策略、MCP 注册、时序事件上报。 |
| [volcengine-studio.html](../examples/voice/volcengine-studio.html) | WebRTC 通话、中文转写、逐轮指标和工具参数。 |
| [volcengine-time-mcp.py](../examples/voice/volcengine-time-mcp.py) | 本地只读时间查询。 |
| [stt.py](../src/pipecat/services/volcengine/stt.py) | ASR WebSocket 会话、音频上传、转写与话轮事件转换。 |
| [tts.py](../src/pipecat/services/volcengine/tts.py) | TTS 二进制协议、音频流、首包计时和取消。 |
| [_socket.py](../src/pipecat/services/volcengine/_socket.py) | 豆包语音 WS 连接和可选代理。 |
| [mcp_service.py](../src/pipecat/services/mcp_service.py) | Pipecat MCP 工具发现和调用。 |

初始级联基线是 `076795670`，MCP 集成是 `95289e8c9`，云端开口策略是 `59e951d36`。上述版本已随合并提交 `dc5e63508` 推送到 [hahadashi/pipecat](https://github.com/hahadashi/pipecat/tree/main)。
