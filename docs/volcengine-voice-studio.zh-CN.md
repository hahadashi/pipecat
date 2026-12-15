# Pipecat 火山语音工作台

本项目在 Apple Silicon Mac 上运行 Pipecat 和浏览器工作台，通过火山引擎 API 完成中文实时语音对话。工作台支持多轮对话、插话停播、实时转写、逐轮延迟展示，以及本地时间、Brave 网页搜索和 GitHub 只读查询。启用后台 Agent 后，可以在通话中委派一项多步 GitHub 调查，同时继续和助手对话。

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
    LLM -->|delegate| Worker["后台 Agent 与独立上下文"]
    Worker <-->|GitHub 只读| MCP
    Worker --> Gate["调查版本校验与交付控制"]
    Gate -->|写入前台上下文并触发汇报| User
```

Mac 上运行 SmallWebRTC、Python 管道、Silero VAD 和本地时钟工具。识别、文本推理和语音合成调用云 API。Pipecat 的 `PipelineWorker` 和 `WorkerRunner` 管理会话生命周期。前台用户与助手聚合器维护同一份 `LLMContext`，每次委派的后台 Agent 则有独立的上下文。浏览器用 RTVI 数据通道接收转写、发言状态、工具事件与时序指标。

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

**停播以服务端送出第一帧为界。** 如果 SmallWebRTC 的音轨已从 `RawAudioTrack.recv()` 送出本次回复的首帧语音，收到云端开口后立即清理本地可打断的旧音频队列，包括输出传输层和 WebRTC 音轨中仍未发出的帧。随后到达的同批旧音频也会被丢弃。仍可取消的 TTS 会话在后台发送 `CancelSession`，本地停播无需等待远端确认。如果首帧尚未送出，则沿用原有 Pipecat 打断流程，后台结论仍按下文规则决定是否交付。

普通回复和调查汇报使用同一套停播规则。已发出的音频可能在浏览器缓冲里留下一小段尾音。已开始播放并被打断的音频会清空，之后没有自动续播。停播和后台调查取消是两个动作，调查是否继续由前台后续是否执行 `delegate` 的 `replace` 或 `cancel` 决定。

工作台在用户开口后的下一次 `bot-llm-started` 切换助手气泡。同一轮工具调用后的补充推理沿用本轮气泡，打断前迟到的字幕仍归上一条回复。

浏览器以 `echoCancellation: true` 和 `noiseSuppression: true` 请求麦克风轨道。回声消除的实际效果受浏览器、音量和设备影响，可用音轨的 `getSettings()` 核实生效配置。

## 文本与合成如何流动

方舟持续返回文本增量。Pipecat 当前使用默认的 `SENTENCE` 聚合策略，确认句子边界后用 TTS `TaskRequest` 送出文本。多句回复可以边生成边合成，短回复的剩余文字会在 LLM 回复结束时刷新。TTS 收到 PCM 就交给输出端，文本送完后发送 `FinishSession` 并收取尾部音频。这样保留了逐句合成的断句效果，也引入了等待首句和建立合成会话的时间。

## MCP 工具

| 工具 | 接入方式 | 示例问法 |
| --- | --- | --- |
| `get_current_time` | 本地 stdio MCP Server，使用 IANA 时区，默认 `Asia/Shanghai`。 | 上海现在几点？ |
| `brave_web_search` | 配置 Key 后，通过官方 Brave Search MCP 的 stdio 入口加载网页搜索。 | 帮我搜一下中国国家图书馆的官网。 |
| `list_commits`、`list_issues`、`issue_read`、`list_pull_requests`、`pull_request_read`、`get_file_contents` | 配置 Token 后，通过 GitHub 官方 Streamable HTTP MCP 连接，开启只读并限制工具名单。 | 我的 Pipecat 仓库最近三次提交改了什么？ |

使用同步注册的工具时，同一次模型回复中的调用默认并行，Pipecat 等同批调用结束后再触发后续推理。需要依赖前一步结果时，由模型分批调用。默认工具在打断时取消本地调用，远端请求是否真正停止取决于工具服务。工作台以调用 ID 关联状态，显示工具名和执行状态，并支持展开本次参数。GitHub MCP 查询的是远端仓库。

前台 `list_commits` 用 Pipecat 原生异步工具机制注册，设置 `cancel_on_interruption=False`、`cancellable_by_llm=True`，单次超时 30 秒。用户插问其他问题时，查询可以继续，返回后由前台汇报。明确要求取消该查询时，前台模型可以调用 `cancel_list_commits`。可选的 `run_background_demo` 用同一套机制返回 20 秒后的测试口令。工具是否随打断取消由注册配置决定，使用哪个工具由前台模型根据提示词和对话决定。

## 后台调查与结果交付

时间、搜索和单步仓库查询通常交给前台工具。需要列提交、阅读相关改动、交叉核对并归纳证据时，前台模型可以调用 `delegate`。模型依据请求语义和上下文选择路径，「后台」一词只是语义线索。当前每通电话只保留一项当前调查，单项调查内部可以调用多个工具。

| 阶段 | 当前实现 |
| --- | --- |
| 1. 委派与版本 | `start` 和 `replace` 传入完整调查目标和仓库信息。`start` 遇到仍在运行的调查会返回 `investigation_in_progress`。`replace` 先让旧版本失效，再启动新版本。`cancel` 和通话断开会使当前版本失效，并请求取消仍在运行的任务。 |
| 2. 前台交付 | 从用户开口起，调查结论暂存于前台 `LLMContext` 之外。用户说完后的推理、工具链和回复输出期间继续暂存。回复完成后，仍在委派轮次的口语结论可直接进入 TTS。如果用户已进入新话轮，按现有逻辑写入前台上下文，结合新对话触发汇报。 |
| 3. 首帧后停播 | 如果调查汇报已送出第一帧，新开口会按普通回复规则清空该段剩余音频。用户继续问时间会得到新回复，已经被打断的调查音频不会自动接着播。阶段 2 管理仍待写入上下文的结论，阶段 3 管理已经开始输出的声音。 |

每次调查由服务进程内独立的 Pipecat `BackendLLMWorker` 执行。它通过原生后端事件通道接收本次调查请求和回传输出，使用独立 `LLMContext` 和只读的 `list_commits`、`get_commit`、`get_file_contents`，并复用服务端已准备的 MCP 连接。工具过程可以先显示在工作台。后台执行进入 `BackendIdle` 时，管理器取最后一条标记为可播报的结论，通过带调查版本的消息交给前台助手聚合器。待交付期间，用户取消或改查会丢弃旧结论。若用户只是插问时间，则等时间回复结束后汇报仍有效的结论。

后台单次工具调用超时为 30 秒，整个调查的执行窗口为 90 秒。单个补充查询超时后，已经取得的结果仍留在后台任务上下文，模型可以继续归纳已有证据并说明未核实的部分。整个调查超时或执行失败时，当前版本会返回未完成提示。

调查单项代码改动时，后台模型优先读取请求中明确指定的提交。若该 SHA 是历史截止点且对应改动与问题无关，会沿历史继续筛选。没有指定 SHA 时，先列出候选提交并读取最相关的 diff。模型能引用提交和关键改动、解释它怎样回答原问题时，就直接总结。只有关键证据缺失或互相矛盾时，才追加查询。用户明确要求比较多项改动时，按要求覆盖调查范围。

每次后台调查单独缓存只读 GitHub 工具的成功文本结果。工具名和完整参数相同的调用可以复用，参数对象的字段顺序不影响匹配。并发请求同一个结果时，后到的调用先等前一个结束。失败、取消或仅返回下载回执的结果可以再次查询。每次开始或改查都创建独立缓存。

后台的口语稿可以与前台确认语同时生成。模型以 `>>` 开始最终回复，首句有完整的中文句末标点，并且其中的提交 SHA 能匹配实际收到的 diff 时，就可以提前交付这一句。TTS 接收前再次校验任务版本、话轮和前台状态。后续完整句子继续写入同一个火山 TTS 会话，后台结束时提交最后剩余的文字并结束文本输入。

首句提前交付的条件未满足时，等待完整结论并使用原有的交付路径。若用户已开启新话轮，尚未进入 TTS 的首句候选让位给完整结论，按前台上下文路径交付。直接汇报在收到至少 500 ms 的 PCM 后开始输出，合成正常结束时会立即放行不足 500 ms 的短音频。汇报显示在一个助手气泡中，已开始播报的音频沿用首帧后的打断规则。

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
| `VOLCENGINE_BACKEND_AGENT` | 默认关闭。设为 `1`，并且 GitHub MCP 成功加载全部后台工具时，前台才会注册 `delegate`。 |
| `VOLCENGINE_BACKGROUND_DEMO` | 默认关闭。设为 `1` 后可以单独测试原生异步工具。 |

```sh
.venv/bin/python examples/voice/volcengine-cascade.py -t webrtc --host 127.0.0.1 --port 7860 \
  >> log/pipecat-volc-timing.log 2>&1
```

打开 `http://127.0.0.1:7860/studio`，点「开始通话」并允许使用麦克风。Pipecat 自带调试页在 `/client/`。`.env` 和根目录 `log/` 已加入 Git 忽略规则。调试日志可能包含转写和工具调用上下文。

使用上述命令启动时，服务启动阶段会发现并加载 MCP 工具。后续通话共用连接。按启动日志中的 `Preparing voice studio MCP tools` 和 `Voice studio MCP tools ready` 可以确认预加载进度。每通电话在客户端连接后直接合成「你好，可以开始说了」，开场白跳过前台 LLM。

## 指标与排查

| 指标或事件 | 口径 |
| --- | --- |
| 工作台「接话」 | 本地 VAD 确认停顿，减去确认停顿所需的静音时间，到服务端开始送出回复音频。属于近似值，浏览器播放缓冲和实际扬声器出声时间在该测量范围之外。 |
| 「LLM 首文本」 | 从这轮的模型输入到首段可见文本。如果模型先调用工具再输出正文，这项也包含等待工具和再次推理的时间。 |
| 「TTS 首包」 | 从首段文字发往豆包 TTS，到第一包 PCM 返回。会话建立和等待首段可合成文本发生在计时开始前。 |
| `cloud_speech_stop` → `asr_final` | 通过日志时间戳比较收到云端判停和收到定稿的间隔。 |
| `llm_first_text` → `tts_first_audio` | 用来定位出字后到首包的开销，包括句子聚合、连接建立和合成。 |
| `volcengine_tts ... event=startup_buffer_release` | 记录开播前实际攒到的 PCM 时长，以及从收到首包到缓冲放行的额外等待。 |
| `smallwebrtc_audio ... event=tts_playout_underrun` | 服务端音轨已经开始发送语音，队列见底至少 50 ms 后恢复供给。 |
| `volcengine_tts ... event=synthesis_end` | `completed` 表示是否收到豆包合成完成事件。`last_audio_age_ms` 是结束时距离最后一包音频的时间，`audio_ms` 是累计收到的音频时长，`max_packet_gap_ms` 是本次 PCM 包的最大到达间隔。断连时记录本地与对端的关闭码、原因和关闭发起方。 |
| `started_playout_discarded` | 服务端已送出首帧，随后因打断清理本地旧音频。结合 `playout_start`、`playout_stop` 排查，实际扬声器停声时间需要在浏览器侧测量。 |
| `accepted`、`invalidated` | 后台调查的接收和失效事件。同一通话里按 `version` 追踪改查和取消。 |
| `result_held`、`result_dropped`、`result_delivered` | 结论暂存、丢弃或放行。放行日志的 `mode` 区分直接送 TTS 和触发前台模型汇报。实际出声还要看 TTS 和播放日志。 |

```sh
rg 'voice_timing|investigation version=|Volcengine ASR send failed|MCP startup failed|MCP tools ready' \
  log/pipecat-volc-timing.log
```

- 有本地停顿、迟迟没有 `cloud_speech_stop` 时，先检查输入里是否混进回声或旁人讲话。
- 有 `cloud_speech_stop`、迟迟没有 `asr_final` 时，重点查看云端收尾和定稿。没有定稿的空话轮也需要结合当时的输入判断。
- 有定稿但没有出字或音频时，依次检查 `llm_input`、`llm_first_text`、`tts_first_audio` 和 `playout_start`。
- 豆包 TTS 连接继续发送 WebSocket 心跳，并以 15 秒的消息接收超时判断连接是否还能输送数据。
- 若豆包连接失败并报 `gaierror`，先验证 `openspeech.bytedance.com` 能否从服务进程所在环境解析，以及显式代理端口是否正在监听。

### 采集后台调查基线

单独启动一个启用了 `VOLCENGINE_BACKEND_AGENT=1` 的服务实例。测试期间这个实例只接收基线脚本发起的会话。将服务输出重定向到单独的日志文件，再在另一个终端运行脚本。下面示例使用端口 `7876`。

```sh
VOLCENGINE_BACKEND_AGENT=1 .venv/bin/python examples/voice/volcengine-cascade.py \
  -t webrtc --host 127.0.0.1 --port 7876 > log/pipecat-investigation-benchmark.log 2>&1
```

```sh
.venv/bin/python scripts/volcengine-investigation-benchmark.py \
  --offer-url http://127.0.0.1:7876/api/offer --log log/pipecat-investigation-benchmark.log --runs 3
```

脚本通过 RTVI 发送固定文本，调用真实方舟和 GitHub MCP。每批输出 `log/investigation-benchmarks/<批次>/runs.jsonl`，包括目标提交的 diff 到达时间、工具调用次数、后台结论就绪时间和前台交付等待。`tool_calls_after_expected_patch` 统计目标 diff 到达后的追加调用，`expected_patch_cited` 检查后台结论是否引用了实际取回 diff 的目标提交。`first_report_sentence_ms` 记录通过证据匹配的首句何时生成，`first_candidate_output_ms` 记录完整口语稿的首次回传。`delivery_mode` 区分首句流式交付 `prepared_stream`、全文直接交付 `prepared_text` 和写入前台上下文 `foreground_llm`。

对照时可在启动命令中设置 `VOLCENGINE_STREAM_INVESTIGATION_REPORT=0`，用相同提示词、模型和开播缓冲等待全文。脚本以 `confirmation_to_report_ms` 记录确认语结束到服务端开始汇报的延时，同时记录汇报期间 ≥50 ms 的播放队列空档次数、累计时长和 TTS 是否正常结束。`ready_to_delivery_ms` 为负时，表示交付已在完整口语稿就绪前启动。

`tool_calls` 统计模型发起的调用，`mcp_calls` 统计执行器实际发起的 MCP 调用尝试，`tool_reuses` 统计成功结果的复用次数。

## 验证记录

- 单点验证通过了豆包临时和最终转写、方舟流式文本、豆包 24 kHz PCM 以及 TTS 取消确认。
- 用合成中文音频经本机 WebRTC 验证过多轮回复、播报中插话，以及切换到云端开口后触发停播和继续回复。
- 本地时间和 Brave 搜索通过了语音链路验证。GitHub 通过了真实 Token 的只读查询，并用 WebRTC 文本请求验证了工具状态、参数和语音回复。
- 后台调查期间插问时间，验证过先回答时间、再交付仍有效的调查结论。已开始播报时插话，验证过普通回复和后台汇报均可停播，旧音频不会自动接播。
- 已预加载 MCP 的本机合成语音测试中，从 WebRTC offer 请求到收到开场白音频约 0.9 秒。该计时从开始建立连接算起，浏览器麦克风授权耗时另计。
- 初期合成语音测试在音频结束后约 8–10 秒收到回复。代理修复后的两轮约 3.6 秒。另一次服务端接话指标为 2.52 秒，其中 LLM 首文本 0.77 秒，TTS 首包 0.29 秒。各轮环境、文本和计时边界有差异，这些是单次观测，需用同条件样本比较。
- 听感反馈包括偶发回声、咳嗽可能被转写为「嗯」、播报被误打断。当前尚无成组样本或统计结果来比较两种开口策略。

## 后续优化

### 后台调查待优化项

一次早期实测调查耗时约 81 秒，期间发起 21 次 GitHub 工具调用，相关提交 `59e951d` 的改动在较早阶段已经拿到。当前先通过后台模型提示词执行收尾条件，后续继续观察补查频率。

继续用相同问题记录工具调用、结果复用、结论就绪和前台交付等待，并核对汇报是否能讲清楚实际改动。根据复测结果评估是否需要给最终总结单独留出时间。

### 其他待优化项

- **开口误触发**。以现有云端开口为基线，后续可对照 ASR 临时转写确认。用安静播报、咳嗽、附和、「停」「等等」和真实插话，比较误打断率与停播耗时。长句被云端切成多段的情况单独验证，当前不调整用户轮次合并逻辑。
- **接话速度**。在同一批样本里拆出文本聚合、TTS 建连和合成首包，比较提前建连、首段小块和 `TOKEN` 模式。单独调节云端静音阈值，观察过早判停。
- **工具可观测性**。给每次工具调用补独立耗时，在界面上区分显式取消和超时。

## 本地代码入口

| 文件 | 职责 |
| --- | --- |
| [volcengine-cascade.py](../examples/voice/volcengine-cascade.py) | 服务组装、话轮策略、MCP 注册、时序事件上报。 |
| [volcengine_investigations.py](../examples/voice/volcengine_investigations.py) | 调查委派、版本失效、后台结果回传和前台交付。 |
| [volcengine-studio.html](../examples/voice/volcengine-studio.html) | WebRTC 通话、中文转写、逐轮指标和工具参数。 |
| [volcengine-time-mcp.py](../examples/voice/volcengine-time-mcp.py) | 本地只读时间查询。 |
| [stt.py](../src/pipecat/services/volcengine/stt.py) | ASR WebSocket 会话、音频上传、转写与话轮事件转换。 |
| [tts.py](../src/pipecat/services/volcengine/tts.py) | TTS 二进制协议、音频流、首包计时和取消。 |
| [_socket.py](../src/pipecat/services/volcengine/_socket.py) | 豆包语音 WS 连接和可选代理。 |
| [mcp_service.py](../src/pipecat/services/mcp_service.py) | Pipecat MCP 工具发现和调用。 |
| [SmallWebRTC transport.py](../src/pipecat/transports/smallwebrtc/transport.py) | 服务端音轨首帧状态与待发送语音清理。 |

初始级联基线是 `076795670`，MCP 集成是 `95289e8c9`，云端开口策略是 `59e951d36`。后台 Agent 和 MCP 预加载见 `6daaf01b0`，调查版本与前台交付见 `21929786e`，首帧后停播与气泡归属见 `29b8c7e7d`。
