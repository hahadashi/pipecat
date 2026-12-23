# 火山语音工作台 · 技术方案与架构决策

[运行指南](README.md) · [开发约束](AGENTS.md) · [Harness 专项设计](HARNESS.md) · [验证与待办](PROGRESS.md)

工作台选择三阶段级联。ASR 负责听写和提供开口信号，文本模型负责对话和选择工具，TTS 负责合成。用户说话时，前台优先响应新话轮，后台调查可以继续。调查能否继续执行、结论能否交给前台、音频能否继续播放分别判断。

部署时以[新电脑的调查配置](README.md#新电脑的调查配置)为准。架构图和下文中的默认值指环境变量缺失时的代码回退值。模板会显式指定网页调查、预算收尾和 GitHub 委派协调模式。

## 总体架构

用浏览器打开[五层架构与业务场景执行路径](architecture.html)。点选图一的模块可查看输入、职责和输出，[讲解提纲](architecture.html#guide)用三轮对话串起这些模块。五层按职责划分，同一个类可以承担多个职责。下图进一步展示实际管道中的上下文、结果回传和播放控制。

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":32,"rankSpacing":44,"padding":14}}}%%
flowchart TD
    Mic("浏览器麦克风 · SmallWebRTC 输入") --> STT("豆包实时 ASR")
    STT --> User("用户聚合器")
    User --> Context("前台 LLMContext")
    Context --> LLM("方舟 DeepSeek")
    LLM <-->|前台查询| MCP("时间 · Brave · GitHub MCP")
    LLM -->|直接回复| TTS("豆包双向流式 TTS")
    LLM -->|委派与任务引用| Manager("InvestigationManager")
    User -.->|插话且有 GitHub 候选| Coordinator("独立仲裁与委派协调")
    LLM -.->|前台处理状态| Coordinator
    Coordinator -->|可选补派| Manager
    Manager <-->|登记 · 校验 · 归档| Registry("通话内任务注册表")
    Manager --> Harness("InvestigationHarness")
    Harness <-->|工具事件与汇报| Worker("后台 Worker · 独立上下文")
    Worker <-->|代码调查| Git("GitHub 只读工具")
    Worker <-->|网页调查| Web("Brave MCP 或 HTTP API")
    Web -.->|仅后台新回包| Evidence("本次调查的证据统计")
    Harness -->|管理器绑定任务 ID、版本与话轮| Gate("助手聚合器选稿并预留通道")
    Gate <-->|读写本次调查的交付记录| Registry
    Gate -->|同轮口语稿或首帧前保留的完整稿| TTS
    Gate -->|前台重述| History
    TTS --> Out("SmallWebRTC 输出")
    Out --> Speaker("浏览器播放")
    Out -.->|首帧确认 · 播放结束后复查| Gate
    Out --> Assistant("助手聚合器")
    Assistant --> History("写回前台 LLMContext")
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef front fill:#E8F1FF,stroke:#759EE3,color:#163E78,stroke-width:1.4px,rx:12,ry:12
    class STT,LLM,TTS,History,Context front
    classDef task fill:#E0F6EE,stroke:#59B399,color:#115344,stroke-width:1.4px,rx:12,ry:12
    class Manager,Registry,Harness,Worker,Evidence task
    classDef decision fill:#FFF3D7,stroke:#DFA849,color:#774407,stroke-width:1.4px,rx:12,ry:12
    class Gate decision
    linkStyle default stroke:#8195AE,stroke-width:1.6px
```

本机运行 SmallWebRTC、Python 管道、Silero VAD 和本地时钟工具。识别、文本推理和语音合成调用云 API。Pipecat 的 `PipelineWorker` 和 `WorkerRunner` 管理会话生命周期。前台用户与助手聚合器维护同一份 `LLMContext`，每次委派的后台 Agent 则有独立的上下文。浏览器用 RTVI 数据通道接收转写、发言状态、工具事件与时序指标。

图中箭头同时表示音频、文本和控制事件。实际帧管道按输入、ASR、用户聚合器、前台 LLM、TTS、输出和助手聚合器的顺序连接。助手聚合器更新上下文后，只有需要新回复时才触发下一次推理。调查交付检查也在这个聚合器内执行。

早期比较过 LiveKit Server、LiveKit Agents、AmphionLive 和 Realtime-Venus。当前选用 Pipecat 的显式帧管道，方便分别替换 ASR、LLM 和 TTS。SmallWebRTC 足以覆盖单机浏览器体验，LiveKit Server 可以等到需要房间或更多客户端时再评估。

| 阶段 | 服务和协议 | 当前配置 |
| --- | --- | --- |
| ASR | 豆包实时识别，JSON WebSocket | `seed-asr-realtime-2.0`，16 kHz PCM，`delay=low`，`server_vad`，静音阈值 800 ms。 |
| LLM | 火山方舟，北京区 OpenAI 兼容 Chat Completions | `deepseek-v4-1-flash-economy-261017`，流式输出，深度思考关闭。 |
| TTS | 豆包双向流式合成，二进制 WebSocket | `seed-tts-2.0` 资源，配置 2.0 音色，24 kHz PCM，每次助手回复一个合成会话。 |

接口参考　[豆包实时 ASR](https://docs.volcengine.com/docs/doubao-voice/real-time-speech-recognition?lang=zh) · [豆包双向 TTS](https://docs.volcengine.com/docs/doubao-voice/bidirectional-streaming-text-to-speech-websocket?lang=zh) · [方舟 OpenAI 兼容接入](https://docs.volcengine.com/docs/ark/compatible-with-openai-sdk?lang=zh) · [DeepSeek 模型说明](https://console.volcengine.com/ark/region%3Acn-beijing/docs/deepseek-v4-1-flash)

## 前台决策与任务执行架构

### 四条执行路径

**阶段 3.2.2.4.3。** 前台 LLM 根据对话和可用工具选择下一步。直接生成答案、调用同步工具、调用异步工具、委派后台调查这四条路径可以在一次交互中先后出现。下图展示常见的成功路径。普通工具的结果经聚合器回到同一个前台模型，委派分支的取消、拒绝和澄清见[委派请求有效性校验](#委派请求有效性校验)。

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":32,"rankSpacing":44,"padding":14}}}%%
flowchart TD
    U("用户请求与对话上下文") --> F("前台 LLM")
    F -->|直接回答| T("生成口语回复")
    F -->|同步工具| S("查时间 · 搜网页")
    F -->|异步工具| A("查询提交列表")
    F -->|任务委派| D("delegate")
    S --> R("工具结果回到前台")
    A --> R
    R -->|按需再次推理| P("前台生成回复")
    D -->|操作、请求与任务引用| M("调查管理器校验")
    R -.->|GitHub 插话且漏派| C("协调器复核原请求")
    C -->|resume 或 revise 且符合条件| M
    M -->|受理新版本| H("Harness")
    M -->|满额或需澄清| P
    M -->|重试暂停的汇报| B
    H --> W("后台 Agent")
    W <-->|按任务取证| G("GitHub MCP 或 Brave 搜索")
    G -.->|仅后台 Brave 新回包| E("证据索引与统计")
    W --> B("选取可播结果 · 预留唯一通道")
    B -->|结合当前对话重述结论| P
    T --> O("TTS 播报")
    P --> O
    B -->|同轮口语稿或保留的完整稿| O
    O --> V("SmallWebRTC 音轨")
    V -.->|仅本次汇报首帧确认交付| B
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef front fill:#E8F1FF,stroke:#759EE3,color:#163E78,stroke-width:1.4px,rx:12,ry:12
    class F,S,A,R front
    classDef task fill:#E0F6EE,stroke:#59B399,color:#115344,stroke-width:1.4px,rx:12,ry:12
    class D,M,H,W,G,E task
    classDef decision fill:#FFF3D7,stroke:#DFA849,color:#774407,stroke-width:1.4px,rx:12,ry:12
    class B decision
    linkStyle default stroke:#8195AE,stroke-width:1.6px
```

### 工具调用与任务委派的区别

| 执行路径 | 例子 | 谁负责下一步 | 用户开口时 | 取消与改查 |
| --- | --- | --- | --- | --- |
| 直接回答 | “背一首唐诗。” | 前台模型生成回复 | 打断当前生成和播报 | 新话轮提出新要求 |
| 同步工具 | “上海几点了？” | 前台调用 `get_current_time` 并回答 | 默认取消本地调用 | 需要时发起新查询 |
| 异步工具 | “列出最近两笔提交。” | 前台调用 `list_commits`，结果回到前台 | 已启动的查询可继续 | 可调用 `cancel_list_commits`，换目标需另发查询 |
| 后台委派 | “核对第二笔的代码，分析性能风险。” | Harness 管理执行，后台 Agent 按目标选择工具并总结 | 已受理的调查可继续，旧轮次尚未受理的委派会失效 | `delegate` 的 `replace` 替换调查，`cancel` 取消调查 |

**同步和异步描述工具如何响应打断。** 工具注册时决定是否随打断取消。同一批工具默认可以并行执行。停止本地调用后，远端是否继续取决于服务端。详见 [MCP 工具](#mcp-工具)。

**委派的标志是调查被正式受理。** 查询官网和后台网页调查都会显示 `brave_web_search`。区分两者要看 `delegate` 回执、调查类型和任务 ID。 同样调用 `list_commits`，列出标题后就可以回答用户；若用户还要求分析代码，列表只是定位目标的前置结果。前台通过 `delegate(start)` 或 `delegate(replace)` 发起调查。可选的补派路径通过调查管理器的同一受理入口启动后台执行。`delegate(cancel)` 管理已有调查。

### 委派请求有效性校验

这组校验由 `InvestigationManager` 和各任务的目标上下文执行，适用于 `delegate`。普通 MCP 调用走各自的工具处理路径。

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":32,"rankSpacing":44,"padding":14}}}%%
flowchart TD
    D("delegate 请求") --> M{"来源有效？"}
    M -->|否| X("拒绝过期请求")
    M -->|是| K("核对操作、通话内固定编号与引用")
    K -->|编号冲突或过期| X
    K -->|cancel| C("取消指定调查")
    K -->|retry_delivery| T("仅重试同版本暂停的汇报")
    K -->|start| P{"允许新建调查？"}
    P -->|名额已满| Y("保留原调查，不排队")
    P -->|允许| V{"目标与候选依据一致？"}
    K -->|明确 replace| V
    V -->|否| Q("前台澄清")
    V -->|是| H("受理新版本")
    R("协调器建议补派") --> Z{"请求与目标有效且允许新建？"}
    Z -->|否| S("保留前台处理结果")
    Z -->|是| H
    H --> J("登记新版本，仅归档被替换项")
    J --> W("Harness 启动后台调查")
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef front fill:#E8F1FF,stroke:#759EE3,color:#163E78,stroke-width:1.4px,rx:12,ry:12
    class D,K,Q front
    classDef task fill:#E0F6EE,stroke:#59B399,color:#115344,stroke-width:1.4px,rx:12,ry:12
    class H,J,W task
    classDef decision fill:#FFF3D7,stroke:#DFA849,color:#774407,stroke-width:1.4px,rx:12,ry:12
    class M,V,P,Z decision
    classDef stop fill:#FFECEE,stroke:#DE8B96,color:#902D41,stroke-width:1.4px,rx:12,ry:12
    class X,C stop
    linkStyle default stroke:#8195AE,stroke-width:1.6px
```

1. **确认请求来源。** 推理开始时检查当前开口轮次是否已有对应转写。工具执行前再比对轮次、状态代次与快照。来源缺失或已过期则返回 `stale_request`，迟到的取消也不能影响新任务。
2. **核对操作和目标。** 有效的取消直接处理已有调查。开始和替换还要校验任务类型、请求内容和目标。GitHub 按待澄清快照、明确展示的列表或调查受理时绑定的顺序解析序号。首次委派前也可用本轮前台查询的可靠顺序。确认语中提到的提交不改变列表。程序核对原话、提交 ID 和仓库。前台没有候选依据的新调查仍可由后台定位。详见[候选顺序与普通提及](HARNESS.md#候选顺序与普通提及)。
3. **保护上一项调查。** 普通 `start` 在核对基本参数后、进入目标澄清前检查占用。这样，被拦截的 B 不会引入新的澄清，阻碍 A 汇报。有效的 `replace` 可以替换 A，目标校验未通过时仍保留 A。协调器补派未受理的请求时也要检查占用，即使补派建议是改查。

### 阶段 4.0 单任务受理规则

默认单任务模式下，GitHub 和网页调查共用一个名额。下表只讨论独立新请求 B。前台仍可回答插问、调用普通工具，也可按用户明确要求取消或改查。

| 已受理的 A | A 的汇报首帧 | 普通新建 B | 协调器补派 B |
| --- | --- | --- | --- |
| 仍在执行或收尾 | 未发或已发 | `investigation_in_progress` | `occupied` |
| 已结束，有待汇报内容 | 未发 | `investigation_delivery_pending` | `occupied` |
| 已结束 | 已发 | 继续校验目标 | 继续复核补派条件 |
| 无当前任务，或明确异常退出且没有提交汇报 | 无需等待 | 继续校验目标 | 继续复核补派条件 |

两条路径共用 `InvestigationManager._admission_blocker()`。程序核对执行任务是否已结束，以及 A 自己的 `delivery.delivered_attempt` 是否已记录首帧。从选中到 TTS 接收期间，结论仍留在任务记录中。预留通道时还没有交付。只有该版本汇报的服务端首帧能确认交付，受理确认语、合成首包、其他版本的音频都不算。首帧发出且执行结束后，无须等整段播完。

被拦截的 B 不分配任务 ID 和版本，不排队。A 仍按原规则等待前台空闲。若 A 提交了失败说明后才在清理资源时异常退出，这段说明也受保护。明确取消或挂断会使 A 失效。

阶段 4.1 由[任务注册表](#任务注册表与交付状态)分别记录每项调查的执行与交付情况，工作台默认继续遵循上表。[双任务模式](#423-前台委派与任务引用)允许分轮委派两项独立调查。

### 插话发生在受理前还是受理后

以“分析第二笔提交”后插问“上海几点了”为例。若前台刚拿到列表，历史里有原问题和工具结果，仍可能只回答时间。若调查已经受理，后台可继续取证，结果经过[交付检查](#后台调查与结果交付)后汇报。若汇报音频已经开播，打断会清空剩余音频，不自动续播。

[阶段 2.3 的请求隔离](HARNESS.md#阶段-23-的请求隔离)保护已创建的请求快照。开启 `resume` 或 `revise` 后，管理器可用原始意图和已验证的提交重新受理调查，旧推理中已过期的工具调用仍会被拒绝。见[补派规则](HARNESS.md#自动恢复遗漏的调查)。

### 委派前请求观察

仅 GitHub 配置了委派前观察策略。GitHub 与 Brave 同时启用时，普通网页搜索和网页委派均不会单独产生仲裁候选。下图虚线表示观察事件。前台处理每个有效输入时，沿用上面的四条路径，无需等待观察结果。

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":32,"rankSpacing":44,"padding":14}}}%%
flowchart TD
    U("非空输入") --> L("前台推理")
    L --> T("工具调用或委派")
    T --> R("工具回包或委派受理")
    U -.-> O("RequestTracker · 会话内记录")
    T -.-> O
    X("原生取消工具执行与回执") -.-> O
    R -.-> O
    N("下一轮开口") -.-> O
    O --> C("开口时有候选，提交时仍有效")
    C -->|新输入非空| W("记录 would_arbitrate")
    W -.->|开启仲裁观察| A("独立方舟请求 · 判断新旧关系")
    A --> V("校验原话、候选范围和轮次")
    V -.->|建议或异常| J("B.3.1 委派协调器")
    W -.->|原请求和新输入| J
    R -.->|调用归属和受理版本| J
    L -.->|前台回复状态| J
    J --> P("记录建议动作与原因")
    P -->|模式允许本次补派| B("管理器复核目标、轮次与任务冲突")
    B -->|通过| H("受理并启动 Harness")
    B -->|不通过| S("记录放弃原因")
    O --> E("结束、失效或到期后清理")
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef observe fill:#E8F1FF,stroke:#759EE3,color:#163E78,stroke-width:1.4px,rx:12,ry:12
    class O,W,A,V,J,P observe
```

例如第一轮正在查提交列表，第二轮插问时间。列表晚到时仍记在第一轮，时间回答结束只清理第二轮。B.2 独立模型建议继续时，B.3.1 再核对列表与前台的实际受理情况。目标唯一且漏派则记录 `RESUME`，已经正确受理则记 `KEEP`。前台不等待协调器。`observe` 仅记录建议，`resume` 只复核 `RESUME`，`revise` 还可复核 `UPDATE` 和 `REPLACE`。新旧目标必须能按同一份候选依据独立核实，详见[委派前改查](HARNESS.md#委派前改查目标)。前台已受理时，协调器不会另启调查。见[观察规则](HARNESS.md#委派前请求观察)和[日志读法](README.md#委派前请求观察)。

## 开口、打断和判停

| 事件 | 当前行为 |
| --- | --- |
| `input_audio_buffer.speech_started` | 豆包检测到语音段开始。ASR 适配器发出 `ProposedUserStartedSpeakingFrame`，Pipecat 开启用户话轮并广播 `InterruptionFrame`。云端开口事件可以早于任何文字。 |
| `conversation.item.input_audio_transcription.partial` | 变成 `InterimTranscriptionFrame`，用于实时字幕。 |
| `input_audio_buffer.speech_stopped` | 记录云端判停时间。 |
| `conversation.item.input_audio_transcription.completed` | 有文字时先发送定稿帧。即使转写为空也会发出 `ProposedUserStoppedSpeakingFrame`。只有有效定稿才作为用户文本进入 LLM 上下文。 |

工作台使用 `ExternalUserTurnStrategies`，由豆包的 `speech_started` 统一触发开口和打断。本地 Silero 继续运行，用于记录语音起止和估算接话延迟。它的停说事件也会影响框架的超时判断。当前开口策略没有文本门槛，因此咳嗽、回声或旁人讲话仍可能误触发。豆包的 800 ms 控制云端静音判停，收到判停后还要等待定稿。Pipecat 也保留默认 5 秒的兜底检查，满足话轮已开启、框架判断用户不再说话且没有等待中的判停决策时才结束话轮。

**停播以服务端送出第一帧为界。** 如果 SmallWebRTC 的音轨已从 `RawAudioTrack.recv()` 送出本次回复的首帧语音，收到云端开口后立即清理本地可打断的旧音频队列，包括输出传输层和 WebRTC 音轨中仍未发出的帧。随后到达的同批旧音频也会被丢弃。仍可取消的 TTS 会话在后台发送 `CancelSession`，本地停播无需等待远端确认。调查汇报首帧前的插话会撤销本次播放，保留仍有效的结论。普通回复沿用原打断流程，详见[首帧前后的处理](#首帧前后的处理)。

普通回复和调查汇报使用同一套停播规则。已发出的音频可能在浏览器缓冲里留下一小段尾音。已开始播放并被打断的音频会清空，之后没有自动续播。停播和后台调查取消是两个动作，调查是否继续由前台后续是否执行 `delegate` 的 `replace` 或 `cancel` 决定。

工作台在用户开口后的下一次 `bot-llm-started` 切换助手气泡。同一轮工具调用后的补充推理沿用本轮气泡，打断前迟到的字幕仍归上一条回复。

浏览器以 `echoCancellation: true` 和 `noiseSuppression: true` 请求麦克风轨道。回声消除的实际效果受浏览器、音量和设备影响，可用音轨的 `getSettings()` 核实生效配置。

## 文本与合成如何流动

方舟持续返回文本增量。Pipecat 当前使用默认的 `SENTENCE` 聚合策略，确认句子边界后用 TTS `TaskRequest` 送出文本。多句回复可以边生成边合成，短回复的剩余文字会在 LLM 回复结束时刷新。普通回复收到 PCM 即交给输出端，文本送完后发送 `FinishSession` 并收取尾部音频。这样保留了逐句合成的断句效果，也引入了等待首句和建立合成会话的时间。

## MCP 工具

| 工具 | 接入方式 | 示例问法 |
| --- | --- | --- |
| `get_current_time` | 本地 stdio MCP Server，使用 IANA 时区，默认 `Asia/Shanghai`。 | 上海现在几点？ |
| `brave_web_search` | 配置 Key 后，通过官方 Brave Search MCP 的 stdio 入口加载网页搜索。 | 帮我搜一下中国国家图书馆的官网。 |
| `list_commits`、`list_issues`、`issue_read`、`list_pull_requests`、`pull_request_read`、`get_file_contents` | 配置 Token 后，通过 GitHub 官方 Streamable HTTP MCP 连接，开启只读并限制工具名单。 | 我的 Pipecat 仓库最近三次提交改了什么？ |

使用同步注册的工具时，同一次模型回复中的调用默认并行，Pipecat 等同批调用结束后再触发后续推理。需要依赖前一步结果时，由模型分批调用。默认工具在打断时取消本地调用，远端请求是否真正停止取决于工具服务。工作台以调用 ID 关联状态，显示工具名和执行状态，并支持展开本次参数。GitHub MCP 查询的是远端仓库。

前台 `list_commits` 用 Pipecat 原生异步工具机制注册，设置 `cancel_on_interruption=False`、`cancellable_by_llm=True`，单次超时 30 秒。用户插问其他问题时，查询可以继续，返回后由前台汇报。明确要求取消该查询时，前台模型可以调用 `cancel_list_commits`。可选的 `run_background_demo` 用同一套机制返回 20 秒后的测试口令。工具是否随打断取消由注册配置决定，使用哪个工具由前台模型根据提示词和对话决定。

### Brave 的安装、启动和降级

- [安装脚本](../../scripts/voice-studio/check-env.py) 在独立的 [mcp 目录](../../scripts/voice-studio/mcp/package.json) 执行 `npm ci`。提交依赖清单和锁文件，忽略 `node_modules`。npm 进程只需要系统路径、代理和证书配置，无需 API Key。
- [配置模块](../../examples/voice/volcengine_brave.py) 校验本地版本，读取已安装包的 `bin` 入口。服务直接以参数数组运行 Node.js，固定 stdio 和 `brave_web_search` 白名单。Brave 2.2.0 会从当前目录读 `.env`，因此将子进程工作目录设为独立的 mcp 目录。不要将根目录的凭证文件复制到该目录。
- 服务启动依次加载时间、Brave 和 GitHub。Brave 的握手与工具发现共用一个超时。初始化期间由临时退出栈管理连接，成功后将关闭回调交给服务生命周期。失败时只释放搜索连接。超时后立即发起清理，SDK 等待子进程退出的时间不阻塞其他工具加载。服务退出时等待已登记的清理任务。
- 通话共用服务已预加载的连接。单次搜索超时只停止等待本次调用，保留连接。错误返回给模型时使用简短提示，原始搜索结果、代理地址和凭证不写入新增的计时日志。只有上游提供明确的认证、TLS 或限流信息才能细分原因，单独的 `fetch failed` 归为网络错误。
- [后台网页调查](HARNESS.md#brave-数据源边界)按配置只注册一种实现。选择 `mcp` 时随前台 MCP 发现结果一起启用。`api` 单独注册 HTTP 客户端，复用 Brave 专用代理、证书、凭证和调用超时。即使 Node.js 不可用，配置有效时仍可委派。注册成功仅说明本地就绪，鉴权和联网由实际请求验证。关闭服务时回收客户端。
- 工作台就绪等待上限仍为 90 秒。Brave 的启动超时只覆盖搜索，其他服务的预加载时间需要另行计算。

## 后台调查与结果交付

时间、单次网页搜索和单步仓库查询通常交给前台工具。需要分析代码改动或检索并比较多方公开资料时，前台模型可以直接调用 `delegate`。模型依据请求语义和上下文选择路径，「后台」一词只是语义线索。每通电话同时只保留一项调查，一项调查内部可以调用多个工具。

| 阶段 | 当前实现 |
| --- | --- |
| 委派与版本 | `start` 和 `replace` 传入任务类型和完整要求。网页调查给出主题与范围，代码调查还要给出仓库。`start` 按[单任务受理规则](#阶段-40-单任务受理规则)检查执行和首帧。`replace` 校验通过后才替换旧版本。`cancel` 和通话断开会使当前版本失效，并请求取消仍在运行的任务。 |
| 区域一 · 放行前 | 用户说话、前台推理、工具调用、澄清或回复占用期间，结论留在前台上下文之外。前台空闲时复核版本，同轮可直接合成，已换轮通常先由前台重述。 |
| 区域二 · 放行后、首帧前 | 插话立即撤销当次合成与排队音频。只保留仍有效的调查结果。若完整稿尚在生成，等后台收尾，前台空闲后重新检查版本，再从头汇报。 |
| 区域三 · 已开播 | 如果调查汇报已送出第一帧，新开口会按普通回复规则清空该段剩余音频。用户继续问时间会得到新回复，已经被打断的调查音频不会自动接着播。 |

三个区域按**调查汇报**的放行与首帧划分。确认语正在播时，调查即使已有完整结论，也可能仍在区域一。若流式首句先开播，全文还在生成，也已进入区域三。按[日志判定插话时机](README.md#判定调查汇报的插话时机)核对。

### 上下文和回传通道

| 组件 | 拥有的状态 | 决策与输出 |
| --- | --- | --- |
| 前台 LLM 和用户聚合器 | 通话上下文、当前用户话轮 | 选择直接回答、前台工具或 `delegate`。委派时写清任务类型、调查目标和用户要求。 |
| `InvestigationManager` | 请求代次、目标上下文、委派策略 | 决定受理、取消和替换。调度 Worker，转发工具事件和汇报。 |
| `InvestigationRegistry` | 有效调查、任务标识、版本、执行句柄和只读历史 | 管理一次通话的登记和退出，校验任务 ID 与版本。历史记录不参与受理和交付。 |
| `InvestigationHarness` | 每次调查的预算、缓存、在途工具和候选汇报 | 管理 Worker 生命周期、限制取证、观察流式文本并在结束时回收资源。 |
| `BackendLLMWorker` | 本次调查的独立 `LLMContext` | 根据调查请求及实际返回的工具结果决定下一步，生成可播报的结论。 |
| `InvestigationAggregator` 和 `InvestigationTTS` | 当前话轮、前台回复、待交付结论、合成上下文 | 在前台空闲时重新校验版本，选择直接合成或交给前台模型重述。 |
| `_ReportAttempt` 和 `AudioPlayback` | 本次合成的编号、撤销与首帧状态 | 按合成上下文关联音频，经输出分块传到音轨。仅当前版本和当前尝试的首帧能确认交付。 |

后台 Worker 在服务进程内运行。每次委派创建独立上下文和缓存，共用服务端预加载的 MCP 连接。GitHub 调查只可用 `list_commits`、`get_commit`、`get_file_contents`。网页调查只可用 `brave_web_search`，可复用前台 MCP，新模板为后台单独启用 HTTP API。Harness 通过 Pipecat 后端会话发送请求，接收 `BackendToolCall`、`BackendOutput` 和 `BackendIdle` 等事件。工具进度可以先显示，完整汇报取最后一条可播报且非思考内容的输出。原始工具历史留在后台。

同一通电话里，`version` 判断调查是否有效，`origin_turn` 判断是否仍处于发起调查的话轮。插问时间只改变话轮，改查会使旧版本失效。`task_id` 用于跨日志关联一次调查，`tool_call_id` 标识单个工具调用。语音管道各模块没有共用一个全局轮次 ID。

**受理后补充要求。** 保留前台利用当前调查结论回答追问的路径。走 `foreground_llm` 时，前台能同时看到用户的补充问题和后台结论，但新问题不会自动写入运行中的 Worker。答复是否有依据、后台是否实际更新，分别验收。见[受理后补答原则](HARNESS.md#受理后补答原则)和[两组实测对照](PROGRESS.md#受理后补答实测对照)。

### 交付时序

```mermaid
%%{init: {"theme":"base","themeVariables":{"actorBkg":"#EAF1FF","actorBorder":"#789BDF","actorTextColor":"#183B70","actorLineColor":"#A2B4CC","signalColor":"#527498","labelBoxBkgColor":"#DDF6EC","labelBoxBorderColor":"#72B69F","labelTextColor":"#144F43"},"sequence":{"mirrorActors":false,"actorMargin":35,"messageMargin":28,"height":46}}}%%
sequenceDiagram
    participant U as 用户
    participant F as 前台对话
    participant B as 后台调查
    participant G as 助手聚合器
    participant T as TTS 与输出
    U->>F: 调查最近一次打断改动
    F->>B: delegate 提交调查目标
    B-->>F: 返回受理状态和版本
    par 前台确认
        F->>T: 好，我去查一下
        T-->>G: 确认结束或被打断
    and 后台取证
        B->>B: 按任务查询 GitHub 或 Brave 并生成口语稿
        B-->>G: 首句候选或完整结论
    and 监听用户
        opt 汇报放行前用户插话
            U->>F: 开口
            F->>G: 暂停交付，等待新话轮处理
        end
    end
    alt 确认播完且仍是原话轮
        G->>T: 有效口语稿直接合成
    else 插问时间
        F->>T: 先播报时间
        T-->>G: 前台回复结束
        G->>F: 将有效的完整结论写入上下文
        F->>T: 结合新对话汇报
    else 只有临时转写
        F->>G: 话轮结束且助手侧处理停说
        G->>F: 重新检查并交付有效的完整结论
        F->>T: 汇报一次
    else 用户取消或改查
        F->>B: 使旧版本失效，取消旧执行
        G->>G: 丢弃旧结论
    end
    opt 有效汇报已放行
        alt 汇报首帧前用户开口
            U->>G: 例如请背一首唐诗
            G->>T: 撤销当前尝试及待发音频
            F->>T: 优先答复插问
            T-->>G: 前台回复结束
            G->>G: 等完整稿，复核版本与话轮
            opt 仍有效且有口语稿
                G->>T: 用新编号重新合成完整稿
                T-->>G: 该汇报的首帧确认交付
            end
        else 音轨先送出汇报首帧
            T-->>G: 确认交付
            U->>G: 开口
            G->>T: 清空剩余音频，不自动续播
        end
    end
```

图中展示汇报候选先于插话处理结束到达的情况。前台可以立即处理新问题或执行取消。如果后台稍后才产生结果，仍按到达时的版本和话轮检查。

- **确认语**　成功委派时，如果同一回复已经输出可播文字且只有这一项调用，受理回执使用 `run_llm=False`。等回执和前台回复均处理完再放行，避免重复确认。其他工具还需要模型处理时保留后续推理。
- **暂存**　用户开口立即暂停交付。等待 ASR 定稿、前台推理、工具返回和前台播报期间，结论暂存在对应调查的 `DeliveryState` 中，避免取消意图尚未处理就触发旧汇报。后台取证和撰稿仍可继续。
- **空话轮**　用户侧结束话轮和助手侧收到 `UserStoppedSpeakingFrame` 可能先后到达。跨话轮的结论需等助手侧也不再认为用户正在讲话。两个时点都重新检查待交付项，取出后先清空暂存位再重新排队，防止重复交付。此检查仅覆盖调查结果，普通异步工具走原生聚合器。
- **版本失效**　先清除当前版本及暂存结果，再请求取消执行。已排队的结论在处理和进入 TTS 时重新核验。任务已执行完仍可能有待交付结论，不能靠后台任务是否结束判断能否播报。

## 调查取证

后台单次工具调用超时为 30 秒，整个调查的执行窗口为 90 秒。单个补充查询超时后，已经取得的结果仍留在后台任务上下文，模型可以继续归纳已有证据并说明未核实的部分。整个调查超时或执行失败时，当前版本会返回未完成提示。若流式汇报已被 TTS 接收，则尽量在同一次汇报中说明剩余细节未完成。

后台模型根据提示词决定取证顺序和证据是否充分。调查单项代码改动时，后台模型优先读取请求中明确指定的提交。若该 SHA 是历史截止点且对应改动与问题无关，会沿历史继续筛选。没有指定 SHA 时，先列出候选提交并读取最相关的 diff。模型能引用提交和关键改动、解释它怎样回答原问题时，就直接总结。只有关键证据缺失或互相矛盾时，才追加查询。用户明确要求比较多项改动时，按要求覆盖调查范围。

每次后台调查单独缓存只读 GitHub 工具的成功文本结果。工具名和完整参数相同的调用可以复用，参数对象的字段顺序不影响匹配。并发请求同一个结果时，后到的调用先等前一个结束。失败、取消或带有嵌入资源的下载回执没有进入缓存，后续调用可再查。每次开始或改查都创建独立缓存。

### 取证预算与收尾

Harness 在每次工具请求时记录查询目标、已拿到的 diff、剩余调用次数和剩余取证时间。缺省的 `observe` 模式只记录触发预算的时点。新模板启用 `enforce` 后，每次获准发起的远端工具查询占用一个名额，任务内缓存命中直接复用。正在执行的查询达到取证截止时间时，会以未核实结束。到达次数或时间上限后，下一次模型推理使用已有工具结果。Harness 将 `tool_choice` 设为 `none`，提示模型区分已核实内容和证据缺口。

| 环境变量 | 代码回退值 | 用途 |
| --- | --- | --- |
| `VOLCENGINE_INVESTIGATION_CLOSEOUT_MODE` | `observe` | `observe` 记录预算决策，`enforce` 执行预算和收尾。 |
| `VOLCENGINE_INVESTIGATION_MAX_MCP_CALLS` | `6` | 每项调查可发起的远端工具查询次数，包括直接 HTTP 搜索。 |
| `VOLCENGINE_INVESTIGATION_SUMMARY_RESERVE_SECS` | `20` | 默认取证窗口为 90 − 20 = 70 秒。取值大于 0 且小于 90。 |

预算约束与回答质量分开判断。`observe` 仍受总执行窗口和单次工具超时约束。`enforce` 可限制外发请求并给下一次推理安排收尾，已经开始的模型推理仍可能占用预留时间。一次 `get_commit` 中至少有一个文件带非空 patch，程序就可以记录该提交。SHA 匹配能说明引用了哪个提交，无法证明每个文件的正文都已读取。证据缺口见[待办与验收标准](PROGRESS.md#待办与验收标准)。

## 首句流式汇报

确认语播放期间，后台可以提前准备汇报文本。网页调查等待完整稿。GitHub 模型以 `>>` 开始最终回复且没有未完成的工具调用时，Harness 尝试提取首句。句子需以中文句末标点 `。`、`！` 或 `？` 结束，且包含能唯一匹配已收到补丁的 7 至 40 位提交 SHA。开启流式汇报后，满足条件的首句可以在 `BackendIdle` 之前进入交付检查。关闭此开关仍记录首句就绪时间，便于做对照。TTS 接收前再次校验任务版本、话轮和前台状态。后续完整句子继续写入同一个火山 TTS 会话，后台结束时提交最后剩余的文字并结束文本输入。

首句提前交付的条件未满足时，等待完整结论并使用原有的交付路径。若用户已开启新话轮，尚未进入 TTS 的首句候选让位给完整结论，按前台上下文路径交付。直接汇报在收到至少 500 ms 的 PCM 后开始输出，合成正常结束时会立即放行不足 500 ms 的短音频。汇报显示在一个助手气泡中，已开始播报的音频沿用首帧后的打断规则。

### 首帧前后的处理

| 交付方式 | 触发点 | 下一步 |
| --- | --- | --- |
| `prepared_stream` | 同一话轮的首句候选在流式汇报结束前获准合成 | 首句进入 TTS，后续句子在同一会话追加。 |
| `prepared_text` | 同轮完整口语稿，或首帧前中断后保留的有效完整稿 | 新建一次合成，全文按句送入同一会话，不复用旧音频。 |
| `foreground_llm` | 首次放行时已经换轮，或没有可直接播报的口语稿 | 写入完整结论并请求前台重述。首帧前撤销时仅移除这次未播的临时指令。 |

**执行与交付分开记录。** `ready` 描述后台收尾结果。流式首句可早于全文生成。`result_released` 只表示允许合成或重述，此后仍可能等待建连、合成、缓冲和音轨取帧。500 ms 指缓冲的音频时长。

- **首帧前**　云端开口即撤销旧尝试，记录 `result_deferred`。若是流式稿，等待通过证据检查的 `final_text`，不重用已消费的句子队列。换轮后优先使用这份完整口语稿，缺少口语稿时再由前台重述。保留原 `task_id` 和 `version`，新建 `attempt`，无需重新调查。空话轮等停说，正常插问等前台答完。取消、改查或断开使旧版本失效。
- **首帧确认**　`RawAudioTrack.recv()` 取出带有本次标识的音频时记录 `result_delivered`。静音填充、确认语、插问答复和撤销后的迟到帧都不能触发确认。其他输出传输使用成功写出音频作为近似边界。服务端事件无法证明浏览器已经发声。
- **首帧后**　开口立即清空剩余音频并记录 `result_interrupted`，不从断点续播。按序收到对应合成结束帧时记录 `result_playout_ended`。
- **合成结束但未开播**　匹配本次尝试的 `TTSStoppedFrame` 到达时若首帧仍未发出，记录 `result_no_audio`。下一话轮结束后可自动再试一次。两次独立尝试都未开播则暂停，保留原稿。重复结束通知和单纯插话不增加次数。若原尝试尚未撤销，迟到的真实首帧仍能确认交付。暂停后可按用户明确要求调用 `delegate(retry_delivery)`，只重试一次汇报，不重新调查。也可取消或改查。

首帧前保留的是已受理调查的结果。[自动补派](HARNESS.md#自动恢复遗漏的调查)仅处理尚未受理的请求，开关独立。

### 录音回放的判定边界

[自动录音回放](README.md#自动录音回放)位于通话链路之外。独立客户端持续发送麦克风音频，观察服务日志决定何时送入第二段录音。它以同机时间对齐 ASR 开口、服务端事件、RTVI 工具通知和接收音频。每通使用独立服务实例，按调查 ID 区分任务，按版本核对失效，按播放尝试编号核对放行、首帧和播完。连接关闭后的清理事件不参与判定。单独记录触发与实际开口的时差，使错过插话窗口的样本可以与交付错误分开排查。

## 任务注册表与交付状态

**4.1.3 已通过离线回归。** 本节描述工作台默认单任务模式。双任务的差异见 [4.2.1 多任务受理与生命周期](#421-多任务受理与生命周期)。单任务行为以 `974a96c1b` 为基线。注册表保存每项调查的执行与交付记录。聚合器管理通话内唯一的汇报播放尝试。每通电话仍只受理一项有效调查，工作台、`delegate` 回执、前台提示词和部署配置保持不变。4.1 不排队、不开放并发，不新增模型推理和工具调用。

### 状态归谁管理

[通话组装入口](../../examples/voice/volcengine-cascade.py)为启用后台调查的每通电话创建一个 `InvestigationRegistry`，调查管理器与交付聚合器共用这一实例。注册表只同步管理记录，不启动 Worker、不操作 TTS，也不做语义判断。

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":24,"rankSpacing":44,"padding":14}}}%%
flowchart LR
    F("前台委派") --> M("调查管理器")
    C("协调器补派") --> M
    X("通话断开或管线退出") -.->|撤销调查并清理| M
    M -->|登记与失效| R("通话内任务注册表")
    M -->|每次受理独立运行| H("Harness")
    H -->|管理器按原任务回传| G("交付聚合器")
    R --> E("执行记录<br/>任务句柄 · 汇报提交状态")
    R --> D("每项调查的 DeliveryState<br/>待播稿 · 首帧 · 重试")
    G <-->|按任务读写| D
    R -.->|退出当前调查时归档| S("本通电话只读历史<br/>最近 10 项")
    G -.->|按 ID 和版本核验| R
    G -->|前台空闲后放行| P("本通电话唯一播放尝试")
    P -->|绑定本次标识| T("TTS 与输出音轨")
    T -.->|首帧确认与结束通知| G
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef front fill:#E8F1FF,stroke:#759EE3,color:#163E78,rx:12,ry:12
    classDef task fill:#FFF3D7,stroke:#DFA849,color:#774407,rx:12,ry:12
    classDef voice fill:#E0F6EE,stroke:#59B399,color:#115344,rx:12,ry:12
    class F,C front
    class M,R,E,D task
    class G,P,T voice
    linkStyle default stroke:#8195AE,stroke-width:1.6px
```

| 范围 | 4.0 基线 | 4.1.3 现状 |
| --- | --- | --- |
| 通话内有效调查 | 管理器的 `_current` | 注册表按 `task_id` 保存 `Investigation`。单任务策略只允许零项或一项有效记录。按任务类型查找会混淆两次 GitHub 调查。 |
| 会话内历史 | 被移除的调查无法再通过管理器查询 | 注册表单独保存[只读快照](#会话内轻量历史归档)。占用、回调有效性和播报判断只查当前记录。 |
| 执行记录 | `Investigation.task`、`report_state` | 继续使用原任务句柄判断是否仍在执行。单独记录汇报是否已提交，保留 `failed_without_report`。避免再维护一个可能与句柄不一致的完成标志。 |
| 交付记录 | 聚合器的 `_pending_result`、`_awaiting_final`、`delivered_version`、`_playback_state` 和帧中的无音频次数 | 每个 `Investigation.delivery` 独立保存待交付帧、等待定稿的流式帧、首次交付的尝试号、播放状态、无音频次数与明确重试授权。确认首帧后，即使停播或播完，已交付事实也保留。 |
| 通话与播放 | `_turn`、`_reply_id`、`_attempt`、`_attempt_number` | 继续由聚合器管理话轮、前台占用和唯一正在播放的尝试。一次尝试绑定一个任务和一个 `AudioPlayback` 对象。 |
| 用户请求 | `_generation`、目标快照、`RequestTracker` | 管理器校验话轮、请求代次和目标快照。聚合器用 `track_inference` 跟踪前台回复，用 `can_resume_turn` 核对补派话轮已结束输入且有对应转写。开口可使旧推理过期，不能据此删除已经受理的调查。 |
| 通话退出 | 依靠客户端断开事件撤销调查 | 管理器单独跟踪仍在取消的本地任务。管线结束时等待清理，运行器异常退出时执行同一清理。 |

### 交付与播放通道如何配合

**首帧确认交付，结束或撤销才释放播放通道。** 以任务 A 为例，哪怕 A 的后台执行已结束，且服务端已送出汇报首帧，聚合器仍会保留 A 的播放尝试，直至这次播放结束或被打断。受理新调查和允许下一段汇报开播分别判断。

| 事件 | A 的交付记录 | 通话内的汇报播放通道 |
| --- | --- | --- |
| 前台仍在回复，结论到达 | `pending_result` 暂存结论 | 不提前合成 |
| 选中 A，准备进入聚合器或 TTS 队列 | 保留 `pending_result` 和就绪序号 | 用 `_ReportReservation` 预留唯一通道，防止重复入队和另一份汇报抢先进入上下文 |
| 允许前台转述或 TTS 接收汇报 | `released`，尚无交付尝试号 | 同步登记唯一尝试，绑定任务引用和播放对象 |
| 首帧前插话 | `pending`，保留完整稿。流式稿未结束时用 `awaiting_final` 等原稿复核 | 撤销旧尝试，前台优先 |
| 音轨送出汇报首帧 | `playing`，写入 `delivered_attempt` | 仍由 A 占用 |
| 首帧后打断或正常结束 | `interrupted` 或 `ended`，保留交付尝试号 | 释放，不自动续播 |
| 匹配的结束通知先到且没有首帧 | `unplayed`，累计一次无音频，保留有效文本 | 释放并撤销旧播放对象，等下一话轮复查 |

一次未出声的尝试只计一次。连续两次无音频后暂停，明确要求重播才授予一次重试机会。重试使用新播放对象，保留累计失败次数，不重复取证。用户开口本身不计合成失败。如果流式草稿被后续工具调用撤销，则丢弃它，允许复核后的正式结论进入交付流程。

### 如何确认回调属于哪项调查

- **一次受理**生成一个新的 `task_id` 和一个通话内递增的 `version`，两者组成不可变的 `InvestigationRef`。明确替换也创建新 ID 和版本，沿用 4.0 日志与回放语义。按 ID 查找后必须核对版本。不同通话都可能从版本 1 开始。
- **一次汇报尝试**沿用相同的任务标识，分配新的 `attempt` 和播放对象。延迟到达的首帧、合成结束和流式更新只能作用于仍有效的任务及匹配的尝试或原稿对象。旧尝试与新尝试即便属于同一任务也不能混用。
- **一次前台推理**继续绑定话轮、请求代次和候选快照。工具调用 ID 只关联这次工具回执。任务标识由程序生成并传递，无需前台模型猜测或填写。

### 受理、回传与释放

1. **受理。** 保留普通新建和补派各自的来源、目标、时限检查，共用[占用判断](#阶段-40-单任务受理规则)。普通新建先判断占用，再进入目标澄清。`prepare` 生成候选记录，调度成功后 `register` 在同一事件循环内同步完成旧记录归档和版本切换。Worker 等待登记完成通知后再核验任务引用，避免启用立即调度时在登记前进入 Harness。调度失败则关闭未启动的协程，原记录、版本、目标和待播稿全部保留。被拒的 B 不进入注册表。
2. **回传。** Worker 持有受理时的引用。收到结论、流式定稿、放行至 TTS、确认首帧前分别核对归属。帧可能正在队列间移动，待播字段为空不能证明交付。只有服务端输出该次汇报的首帧才写入交付记录。确认语和插问答复不计入。
3. **插话。** 开口先撤销该次播放。首帧前保留有效文字稿，流式稿尚未定稿时等待同一稿件完成。首帧后清除剩余音频，不自动续播。若 A 的首句已播但后台仍在生成，独立 B 仍被拦截。若 B 正式委派前 A 已退出，按委派当时的状态重新判断。
4. **异常。** 只有明确异常退出且未提交汇报才免除首帧等待。任务若已提交失败说明，仍保护该说明。两次合成结束都没有首帧时暂停，明确重播沿用原调查并只增加一次尝试。重复结束通知只计一次，单纯插话不计失败。
5. **释放。** 执行已结束且已确认首帧后即可受理 B，无须等 A 播完。暂留 A 供进度询问和播放结束回调使用。下次成功受理或明确取消时，将 A 从当前记录转为只读快照。替换时先校验并保证新任务调度成功，再撤销 A 的交付资格、归档、清理旧稿并请求取消旧 Worker。改查和取消的回执无需等待旧 Worker 退出。

### 通话如何结束调查

1. 浏览器断开时，`on_client_disconnected` 先关闭注册表、清空当前记录和历史、撤销播放资格，再通知运行器停止。迟到的委派、定稿和首帧不能恢复任务。
2. 即使没有断开事件，管线也可能因空闲超时结束。`on_pipeline_finished` 调用 `InvestigationManager.close()`，在运行器检查残留任务前，等待本次通话里尚未结束的取消操作，包括之前改查时已退出注册表的任务。
3. 运行器抛错时可能跳过上述事件。`run_bot` 的 `finally` 再调用同一关闭方法，然后关闭仲裁观察器。多条路径同时命中时，同一任务只撤销一次。清理沿用 Pipecat 的本地取消机制，无法由此确认远端服务已停止计算。

### 会话内轻量历史归档

**4.1.1 已实施。** 归档发生在一项调查退出当前记录时。执行结束、汇报首帧、整段播完都不单独触发归档。这样既能保留最后一次调查的进度信息，又能防止尚未开播的结论提前失去交付资格。

| 事件 | 当前记录 | 历史记录 |
| --- | --- | --- |
| A 已结束，结论待播或暂停重试 | 保留 A，阻止独立新建 | 不变 |
| A 已开播，执行仍在收尾 | 保留 A，阻止独立新建 | 不变 |
| A 已结束且已开播，或异常退出且没有汇报 | 暂留 A，允许受理 B | B 成功受理时才归档 A |
| 明确取消 A 或成功改查 B | 撤销 A，有新任务则登记 B | 归档 A 一次，记录退出原因 |
| B 被拒、校验失败或调度失败 | A 不变 | 不新增 A 或 B 的快照 |
| 通话断开、管线结束或运行器异常退出 | 清空并拒绝迟到的委派 | 清空，不跨通话恢复 |

- **快照内容。** 保存任务 ID、版本、类型、受理轮次、补派来源轮次、交给 Harness 的调查要求、经校验的目标来源和 ID、创建与退出时间、退出时执行句柄是否结束、汇报提交状态及退出原因。普通委派可保存多个目标，补派保留已核验的候选，未确定目标时留空。普通结论取 `InvestigationConclusion.result`，流式汇报只取通过复核的 `final_text`。未定稿时留空。失败说明也可能已提交，缺少明确状态时不推断调查成功。另存退出那一刻的 `delivered_attempt`、`playback_state` 和 `no_audio_attempts`。快照中 `playing` 表示退出时正在播报，首帧不能证明整段已播完。快照不保留待播帧、音频或播放对象。
- **隔离和容量。** 通过 `registry.history` 读取本通电话最近 10 项只读快照，按退出先后排列，超限时淘汰最早一项。只复制必要数据，不持有 Worker、异步句柄、音频、帧对象、工具原始回包或完整模型上下文。历史查询和有效性校验使用不同接口。归档后同一引用的迟到事件不得改写快照、恢复任务或触发播报。
- **使用范围。** 仅允许程序内部读取快照，不自动注入前台提示词，不增加模型调用，不写入数据库。可通过自然语言指定某次历史调查并追问的能力留待 4.4 设计。

### 迁移与验收

| 步骤 | 变更范围 | 通过条件 |
| --- | --- | --- |
| 4.1.1 执行与归档（离线通过） | 在[调查管理器](../../examples/voice/volcengine_investigations.py)引入引用、注册表和历史快照，迁移 `_accept`、`invalidate`、`resume`、`routing_state`。保留现有首帧判断。 | 同轮竞争最多受理一次。启动失败不消耗版本，改查失败不归档，补派不覆盖已受理任务。重复取消只归档一次。第 11 项归档时淘汰最早一项，迟到回调不污染快照，不同通话相互隔离。 |
| 4.1.2 交付记录（离线通过） | 在[通话组装入口](../../examples/voice/volcengine-cascade.py)注入同一注册表。聚合器按任务迁移待播、定稿、首帧及重试状态，播放出口仍然唯一。 | 即使人为交错 A 的迟到定稿、旧尝试首帧和 B 的结束事件，也不能错播、重复交付或误放行。暂停重试次数不能带入下一项。 |
| 4.1.3 清理与回归（离线通过） | 统一执行结束和汇报放行判断，测试通过实际回复和停说帧触发检查。保留日志、工具回执和[回放分析](../../scripts/volcengine_replay/checks.py)的字段含义。 | 两类调查的四种组合及普通委派与补派延续 4.0 的受理规则。关闭后台时仍可走普通对话。连续改查后最多一项有效调查、10 项历史。[通话退出](#通话如何结束调查)后两者均为空。 |

每步单独运行[注册表测试](../../tests/test_volcengine_registry.py)、[受理测试](../../tests/test_volcengine_admission.py)、[补派测试](../../tests/test_volcengine_resume.py)和[播放测试](../../tests/test_volcengine_playback.py)，最后执行[完整回归](AGENTS.md#离线回归)。用相同的模拟模型输出和工具回执对比任务数、推理次数、实际外发查询及交付事件。真人验收分别说“另外查一项”和“改查第一笔”，核对模型选择与最终播报。任一步偏离 4.0 就在该步修正或回退。

## 阶段 4.2 多任务并发执行

### 4.2.1 多任务受理与生命周期

**开放范围。** [工作台入口](../../examples/voice/volcengine-cascade.py)从 `VOLCENGINE_INVESTIGATION_MAX_CONCURRENT` 读取每通电话的调查名额。默认 `1` 保留 [4.0 的受理规则](#阶段-40-单任务受理规则)，显式设为 `2` 开启[双任务前台](#423-前台委派与任务引用)。修改后重启，通话中不能切换。底层管理器只接受整数 1 和 2。

例如，第一轮让后台分析一笔 GitHub 提交，第二轮要求另外做一项网页调研。双任务模式下，两次独立的 `start` 可以分别启动 A、B。两项都查 GitHub 或都查网页也适用。若 B 先查完，A 仍能继续运行，两个版本的结论各自保存。

```mermaid
flowchart LR
    S(独立新建) --> M{有空位吗}
    M -->|无| R(拒绝且不排队)
    M -->|有| V(校验目标并登记)
    V -->|第一次受理| A(调查 A · 独立 Worker)
    V -->|第二次受理| B(调查 B · 独立 Worker)
    A --> RA(交付记录 A)
    B --> RB(交付记录 B)
    RA --> O(共享一个播报通道)
    RB --> O
    classDef job fill:#ecfdf5,stroke:#34d399,color:#065f46
    classDef result fill:#eff6ff,stroke:#60a5fa,color:#1e40af
    class A,B job
    class RA,RB,O result
```

**一个名额对应一项尚在执行或仍欠用户汇报的调查。** [注册表](../../examples/voice/volcengine_investigation_registry.py)按 `task_id` 和 `version` 校验身份。更大的版本号只代表较晚受理。每个 Worker 拥有自己的上下文、缓存、证据和预算。通话共享的播放尝试继续按播放对象确认首帧。

| 双任务模式下 A 的状态 | A 占用调查名额 | A 的记录如何处理 |
| --- | --- | --- |
| Worker 尚未退出，包括已开播但仍在生成或清理 | 是 | 等待 Worker 结束，保留已确认的首帧 |
| 执行结束，结论在途、暂存、合成中或因无声暂停 | 是 | 保留待交付结果。指定重试仅重新交付原稿 |
| 执行结束，已发出服务端首帧，正在播报 | 否 | 允许新建，保留 A 的播放记录，继续独占播报通道 |
| 执行结束，首帧后播完或被打断 | 否 | 归档一次，迟到的首帧和结束回调失效 |
| 退出时没有提交任何汇报 | 否 | 归档为失败。若已提交失败说明，仍按待交付结果处理 |
| 明确取消或成功替换 | 否 | 撤销指定版本，归档并异步清理。其他任务继续 |

例如 A 已结束执行、正在播报，B 仍在查，此时 C 可以受理。注册表会暂时同时保留 A、B、C，只有 B 和 C 占用调查名额。因此用 `occupies_slot` 统计占用，不能用注册表长度。通话内最多保留 10 项只读历史，退出时撤销所有活动引用、清空历史并等待本地取消完成。

**请求如何生效**

- **新建。** 同一次前台推理的旧请求仍须通过话轮和请求快照检查。两个名额均占用时返回 `investigation_limit_reached`，不触发澄清、不消耗版本，也不排队。
- **修改。** 内部调用 `delegate(params, target_ref=ref)` 时由程序传入已解析的引用。双任务模式下，取消、改查和重试都要求指定引用。有任务但缺少引用时返回 `investigation_target_required`，无任务时返回 `no_investigation`，过期引用返回 `stale_request`。不能仅凭任务类型、序号或最新版本修改记录。
- **替换。** 可复用被替换任务占用的名额。若该任务已释放名额，必须重新检查容量。目标校验和新 Worker 调度都成功后才切换记录。失败时保留原调查。取消 A 时保留 B 仍绑定的已验证目标。
- **自动补派。** 双任务模式下只要还有登记中的调查，协调器就返回 `occupied`。即使有空位也不把同一意图自动当成第二项调查。

### 4.2.2 多结果交付调度

**两项调查可以并行，汇报逐份播出，用户和前台回复优先。** 调度由[助手聚合器](../../examples/voice/volcengine_investigations.py)负责。沿用每项调查自己的 `DeliveryState`，整通电话共用一个汇报通道。两个名额共享这一通道，不为每项任务单独创建语音播放链路。

假设先受理 GitHub 调查 A，再受理网页调查 B。助手还在回答时间，B 的结论先到，A 的结论后到。前台空闲后先播 B，再播 A。即使两份结论几乎同时到达，也能用聚合器接收有效结果时分配的 `ready_sequence` 确定顺序。`version` 仍表示受理顺序。

```mermaid
sequenceDiagram
    participant F as 前台对话
    participant H as 后台调查
    participant D as 交付调度
    participant T as 合成与输出
    F->>D: 正在回答用户
    H->>D: B 就绪，序号 1
    H->>D: A 就绪，序号 2
    Note over D: 各自暂存，暂不合成
    F->>D: 回复已结束，前台空闲
    D->>T: 预留通道，送入 B
    T-->>D: B 首帧，确认交付
    Note over D,T: B 仍占用通道
    T-->>D: B 播放结束，助手已停说
    D->>D: 再次检查前台和 A 的有效性
    D->>T: 预留通道，送入 A
    T-->>D: A 首帧，确认交付
    T-->>D: A 播放结束
```

1. **选稿。** 在可播结果中选择就绪序号最小的一份。跳过等流式定稿、无音频后等待下一轮、暂停重试或已经交付的结果。首帧前保留的同一结论重试时沿用原顺序。未接收就失效的草稿不能让替代稿插队。
2. **预留。** 在第一次等待异步入队前预留通道，进入合成或前台重述前再次检查任务引用、话轮和前台状态。预留期间重复通知不能再选一份。有效的同轮口语稿直接送 TTS，需要重述时才写入前台上下文。调度本身不调用模型或工具。
3. **接续。** 只有匹配本次播放的结束通知才能结束这次尝试。若助手仍在说话，则等停说通知再查。若停说先到，则等播放结束再查。前台仍在处理新请求时，继续等本轮回复结束。两份普通汇报之间无需用户再开口。

| 边界事件 | 当前汇报 | 其他结果 |
| --- | --- | --- |
| 用户插话 | 首帧前撤销本次尝试，保留有效结论或等原流式稿定稿。首帧后清空余音，不自动续播 | 前台优先，空闲后复核仍有效的结果 |
| TTS 无首帧就结束 | 记一次无音频，按原规则等下一话轮。连续两次后需明确重试 | 立即复查，无须等可能永远不会出现的助手停说事件 |
| 前台重述没有文本也没有工具 | 仅当回复与播放对象匹配且未出首帧时，按无音频处理 | 其他回复的结束标记无法释放本次通道 |
| 取消、改查或异常退出 | 仅撤销对应任务的预留或播放尝试。迟到帧不能影响新版本 | 释放通道后主动复查。取消待播项不影响正在播的另一项 |
| 挂断 | 关闭注册表，撤销预留和播放资格，等待本地清理 | 不再唤醒待播结果 |

[调度回归](../../tests/test_volcengine_delivery.py)覆盖模拟帧和原生队列。[单任务语音回归](PROGRESS.md#422-单任务语音回归)覆盖前台忙时暂存、首帧前撤回后取消、首帧后打断。双任务接续已通过离线验证，仍待真人语音验收。跨任务优先级、自然语言指代和通话总预算分别留给 4.3、4.4、4.5。

### 4.2.3 前台委派与任务引用

**一个入口，分轮受理。** [前台模型](../../examples/voice/volcengine-cascade.py)结合原对话、工具回执和当前任务表决定是否调用 `delegate`。[调查管理器](../../examples/voice/volcengine_investigations.py)决定这次操作能否生效。开启双任务后，模型每次推理都能看到可用名额，以及各活动任务的编号、业务、发起话轮、执行和播报状态。原始请求留在对话和工具调用中，不复制到系统指令。

#### 通话内固定编号

**第一版按本通电话内的受理顺序编号。** 只有成功受理才分配下一个编号。说“第一项”指 `T1`，“第二项”指 `T2`。编号跨话轮保留，与当前活动列表的位置、完成顺序和播报顺序无关。并发上限为两项时，编号仍可累加到 `T3`、`T4` 及以后。挂断后新通话从 `T1` 开始。

| 通话内事件 | 当前可操作的调查 | 用户说“取消第一项” |
| --- | --- | --- |
| 依次受理代码调查 T1、网页调查 T2 | T1、T2 | 只允许取消 T1 |
| T1 已汇报完并退出 | T2 | 告知 T1 已退出，保留 T2 |
| T2 改查成功，新调查编号为 T3 | T3 | 仍然保留 T3。要取消它可以说“取消第三项” |

[程序](../../examples/voice/volcengine_investigation_routing.py)从原话独立提取任务编号，再核对模型给出的引用。取消、改查、重播时，明确说出的编号优先于“只剩一项”的推断。单任务模式也会拒绝与当前编号不符的操作，工具参数保持原样。双任务下，若用户点名的旧任务仍在最近十条归档中，前台可以看到它的编号和退出状态。历史出队后仍不复用编号，也不推测退出原因。此校验不增加模型调用。

任务序号与 GitHub 提交序号独立。“把第二项调查改查第一笔提交”中，`T2` 决定替换哪个调查，“第一笔提交”由提交候选列表和 SHA 校验。单纯在提交列表后说“深入分析第一项”仍按提交候选处理。

#### 委派校验流程

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":26,"rankSpacing":35,"padding":12}}}%%
flowchart TD
    U("用户开口 · 保存当时的任务引用") --> F("前台模型读取转写和最新任务表")
    F -->|插问或指代不清| Q("正常答复或询问编号")
    F -->|delegate| V{"话轮和推理快照仍有效？"}
    V -->|否| X("拒绝旧请求，保留其他任务")
    V -->|是| O{"操作"}
    O -->|独立新建| A{"有空位？"}
    A -->|否| N("未启动，不排队")
    A -->|是| G("校验新目标并受理新版本")
    O -->|改查、取消或重播| R{"原话中的编号或业务与活动任务一致？"}
    R -.->|新鲜引用的校验结果| L("4.2.4.1 · 只记录主题线索")
    R -->|歧义| Q
    R -->|过期| X
    R -->|改查| G
    R -->|取消或重播| C("只操作指定版本")
    G --> P("前台生成确认语")
    C --> P
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef good fill:#D1FAE5,stroke:#34D399,color:#065F46
    classDef check fill:#FEF3C7,stroke:#FBBF24,color:#92400E
    class G,C,P good
    class V,O,A,R check
```

| 操作 | 双任务下的输入 | 生效条件与结果 |
| --- | --- | --- |
| `start` | 新业务和完整请求，省略 `investigation_ref` | 只在有空位时受理，返回 `delegated`、业务和新编号。满额返回 `investigation_limit_reached`，不排队、不覆盖。 |
| `replace` | 旧 `investigation_ref`、新业务和完整请求 | 旧引用仍有效，且满足[替换规则](#421-多任务受理与生命周期)。成功回执同时给出 `replaced_ref` 和新编号。 |
| `cancel` | 旧 `investigation_ref` | 只撤销指定调查。只有 `cancelled` 回执能确认取消。 |
| `retry_delivery` | 旧 `investigation_ref` | 仅对有完整稿且因无音频而暂停的汇报安排重播，不重做调查。 |

[引用校验](../../examples/voice/volcengine_investigation_routing.py)分两步。用户开口时保存可选项，工具执行时再以 `task_id + version` 核对注册表。某项在用户说话时退出，也不会让原来含糊的“别查了”自动指向剩下那项。程序检查本轮原话里的操作和编号，或任务定义提供的唯一业务称呼。两项同类时请用户明确说出编号和操作。“保留 T1，取消 T2”只在两句分别指向不同的有效编号时才允许取消 T2。`target_ids` 仍只用于核对新调查的提交目标。

范围不清返回 `investigation_target_required`，过期返回 `stale_request`，没有活动调查返回 `no_investigation`。每轮只处理一次委派尝试，回执后的推理和汇报重述均关闭工具选择。用户一句话提出两项独立调查时，提示词要求先问顺序。当前不支持批量受理、批量取消或只凭“刚才那个”选择多个候选中的一项。模型仍可能误判，验收需对照[回执与任务事件](PROGRESS.md#423-前台双任务验证)。

**校验边界。** “按回执确认”是提示词要求。前台可以在工具执行前输出文字，回执后的 `tool_choice=none` 也只限制工具调用。[输出过滤](../../examples/voice/volcengine_output_guard.py)会处理工具协议泄漏和目标澄清，普通回复进入 TTS 前没有逐句核对任务状态。编号命中也不足以判断用户是否要求取消。单任务主要校验序号，双任务还会匹配操作词，部分询问状态的说法仍可能通过。见[通话复测与回归](PROGRESS.md#423-通话复测与回归)。

#### 后续演进 · 按展示列表解析序号（未实施）

固定编号有一个使用限制。当助手刚依次介绍了 T3、T4，用户可能想用“第一项”指刚听到的 T3。第一版仍指 T1。助手介绍调查时应直接说出实际编号，避免给剩余任务重新排名。

后续可在助手明确、完整地列出一组任务后，保存一份通话内的展示列表快照，例如 `1 → T3`、`2 → T4`。实际保存每个位置对应的 `InvestigationRef(task_id, version)`，跨话轮保留。普通提及某个任务、未播完的列表、任务退出或改查都不应重排快照。只有下一次完整列举才替换，挂断清空。

届时显式说“T3”仍直接指向原编号。说“第一项”可按最近展示顺序解释，执行前仍要核验任务是否有效。若引用已过期、列表不完整或编号与序号冲突，先澄清，不自动转向剩余任务。

### 4.2.4.1 任务描述与语义基线

**当前通话只增加观察。** 双任务下，前台提出取消、改查或重播时，管理器沿用话轮、任务引用和原话校验。对进入原话校验的操作，[观察函数](../../examples/voice/volcengine_task_topics.py)用开口时的引用逐项查询仍有效的登记，生成临时只读描述。它只记录[字面线索及校验结果](README.md#双任务主题观察与对照)，无法改变回执。失效引用不从历史补齐。没有调用工具的轮次不会产生这条事件。

- 描述保留 `task_id + version`、业务、执行是否结束、汇报是否已提交、播放状态、首帧和暂停标志。委派请求来自前台模型，可能省略、改写或误解用户意图。Python 规范化空白、全角字符和常见的委派开头，最多截取 64 个字符，超长时保留首尾。另取最多三个合规的仓库和短提交号。截断、同名和短号碰撞都可能丢失区分信息。
- 对话和工具回执中的原有请求保持原样。线上系统提示词、`LLMContext`、注册表历史和工具定义不附加主题。前台和后台都不为观察增加推理或取数。主题只用于诊断，不能证明取消意图、用户授权或执行成功。
- **独立模型实验。** [合成场景](../../scripts/voice-studio/task-routing.json)固定历史、任务状态和工具定义。对照组使用现行指代规则。增强组单独替换规则，在末条用户消息内分行提供活动编号对应的主题数据与本轮原话。系统指令不拼入任务描述。评测同时改变了信息和指代规则，不能把差异单独归因于其中一项。

例如 T1 调查深圳，T2 调查上海。用户要求取消深圳时，模型可能正确选中 T1，现行校验仍可能拒绝同类任务的主题指代。反过来，如果用户说“取消第二项，就是深圳那个”，模型按编号选 T2 可能通过校验，尽管编号和城市互相矛盾。两种情况都要对照[实测与反例](PROGRESS.md#4241-任务描述与语义基线)。

### 4.2.4.2 待确认操作状态机

**仅独立验证，通话流程尚未接入。** [PendingActionManager](../../examples/voice/volcengine_pending_action.py) 在一通电话内最多保存一项取消或改查提议。它只读任务注册表，接收调用方已经分类的答复。现有 `delegate`、后台执行和播报路径保持不变。

```mermaid
flowchart TD
    A("提议取消或改查") --> B("固定操作、候选版本与发起轮次")
    B -->|目标未定| S("询问要操作哪一项")
    B -->|已有建议| Y("询问是否操作指定任务")
    S --> W("问题播完，等待下一轮答复")
    Y --> W
    W -->|明确选择或确认已指定目标| C("已确认，等待领取")
    W -->|纠正目标| Y
    W -->|未选目标只说对| S
    W -->|拒绝或转题| X("清除提议，保留原任务")
    C -->|同轮、未超时、版本仍有效| D("交给调用方一次")
    C -->|复核失败| X

    classDef question fill:#eff6ff,stroke:#93c5fd,color:#1e40af
    classDef accepted fill:#ecfdf5,stroke:#6ee7b7,color:#065f46
    classDef dropped fill:#fff7ed,stroke:#fdba74,color:#9a3412
    class S,Y,W question
    class C,D accepted
    class X dropped
```

例如 T1 查深圳，T2 查上海。提议取消 T2 后，若用户回答“不是，是深圳那个”，程序保留取消操作，改为询问是否取消 T1。上次提问的回调和迟到的“对”不能确认新版。若原问题已经明确问“要取消深圳还是上海的调查”，下一轮明确选择“深圳”即可，无需再问一次。

| 时机 | 独立模块的规则 |
| --- | --- |
| 开口与提议 | `begin_turn` 记录当时可操作的 `task_id + version`。`prepare` 重查并保存只读主题、操作和改查参数。晚加入的任务不进候选，旧任务退出也不会把请求转给剩下的一项。 |
| 提问与答复 | 每次提问默认给 12 秒等待播放完成。`question_finished(played=True)` 后重新计 12 秒，只有紧接的下一轮可以作答。未播完就插话、播放失败或跳轮会作废。空转写不确认也不续期。 |
| 纠正与拒绝 | `respond` 接收答复类别、最终转写和必要的候选引用。纠正、含糊答复会更新提问版本，重新等待播完。拒绝或转题清除提议。调用方须核实答复语义，模块只校验事件和引用。 |
| 领取与清理 | `consume` 在同一事件循环内同步复核当前快照、确认轮次、期限和目标，只允许成功领取一次。任务执行结束但未发汇报首帧仍可确认。目标退出、替换、无结论失败或首帧已发时失效。超时自动清除，挂断时调用 `close`。 |

**后续接入。** `holds(ref)` 只指出建议暂存哪些结论。尚未选定时覆盖原候选，已选定时仅覆盖目标。后续接入交付调度时，后台继续按原预算执行，解除暂存后重新检查交付条件。领取后仍须由业务层验证改查参数、执行操作并核对真实回执。详见[离线回归](PROGRESS.md#4242-待确认操作回归)。

## Harness 通用化方向

**已实现。** 按来源绑定已发现的处理函数，工具齐全的任务独立注册。前台看到一个带类型的 `delegate`，每种类型对应一个 Harness，每次运行创建单独的 Worker、证据策略与缓存。切换目标前先验证类型和请求，校验失败时原任务继续。

阶段 3.1 根据 `TaskDefinition` 组合各自的工具、路由指引和证据策略。两个 Worker 类型复用相同的执行、缓存、预算与交付逻辑。网页调查按[搜索摘要规则](HARNESS.md#网页调查与前台搜索)检查可用证据，当前不抓取网页全文。

Brave 查询在发送前分别校验检索语言和界面语言，后台使用[规范化后的参数](HARNESS.md#brave-数据源边界)计算任务内缓存键。网页调查按任务建立[独立证据索引](HARNESS.md#网页证据观察)。仅在后台取得新结果时记录来源，缓存命中和 Worker 回传不会增加证据数。默认 `observe` 在每条记录上保留[来源类型与独立日期线索](HARNESS.md#来源与日期观察)，`off` 跳过分析。两者都保持原始工具消息。可选 `enhance` 复用本次分析，将[筛选后的线索](HARNESS.md#网页证据增强输入)附在对应摘要内。模型无法访问任务索引或原始元数据。

后台网页调查可独立选择[提示词与日历](HARNESS.md#网页调查提示词与日历)。默认沿用原版，`guided` 加强对时间和来源的说明，`dated` 再由程序在每次调查启动时提供上海日历。`parallel` 在此基础上引导同轮提交独立搜索，依赖候选结果的查询继续分轮执行。模型决定每轮提交几项查询，Harness 按批统计实际并发，详见[并行检索与批次观测](HARNESS.md#并行检索与批次观测)。前台单次查询、GitHub 调查、预算与语音交付规则保持原样。

后台日历只能辅助解读收到的委派。如果前台已把相对时间改写为错误的明确日期，后台可能优先采信这个日期。排查时从 ASR 定稿和 `delegate` 参数开始核对，见[时间与候选正确性](PROGRESS.md#网页调查后续优化专项)。

阶段 2.3.B.3.3.2 在[自动恢复遗漏的调查](HARNESS.md#自动恢复遗漏的调查)基础上支持委派前补充要求和改查目标，模板设为 `revise`，未配置协调器时仅记录建议。如果只启用网页调查，系统不启动 GitHub 仲裁器。两种来源同时可用时，GitHub 仍可补派，网页调查只接受前台显式委派。每通电话同时保留一项调查。

跨来源证据结构和预算尚未确定。详见 [目标架构](HARNESS.md#3-规划中的职责划分) 与 [实施计划](PROGRESS.md#通用化实施计划)。

### 阶段 2 的前台决策流程

前台系统提示词、工具说明和当前任务状态共同引导模型选择路径，不额外增加一次推理。用户需求决定回答深度，工具注册参数决定插话时是否取消。下图描述预期选择，模型仍可能误判。

```mermaid
%%{init: {"flowchart":{"curve":"basis","nodeSpacing":32,"rankSpacing":44,"padding":14}}}%%
flowchart TD
    Q(用户请求与会话上下文) --> F{前台模型判断需求}
    F -->|已有依据足够| A(直接简答)
    F -->|单步查询| T(调用可用的前台工具)
    T --> B(根据结果概述)
    B -->|补查有价值且需等待| P(可选地询问是否深入)
    P -->|用户明确要求继续| C{目标是否明确}
    F -->|要求深入或追问细节| C
    C -->|有歧义| D(简短澄清目标)
    C -->|明确| V{程序校验任务及工具}
    V -->|可用| H(按类型委派代码或网页调查)
    V -->|不可用| N(说明能力限制和已知范围)
    H --> R(检查证据和版本后交付)
    classDef default fill:#F4F7FB,stroke:#A3B4CB,color:#243A55,stroke-width:1.4px,rx:12,ry:12
    classDef front fill:#E8F1FF,stroke:#759EE3,color:#163E78,stroke-width:1.4px,rx:12,ry:12
    class Q,A,T,B front
    classDef task fill:#E0F6EE,stroke:#59B399,color:#115344,stroke-width:1.4px,rx:12,ry:12
    class H,R task
    classDef decision fill:#FFF3D7,stroke:#DFA849,color:#774407,stroke-width:1.4px,rx:12,ry:12
    class F,C,V decision
    classDef stop fill:#FFECEE,stroke:#DE8B96,color:#902D41,stroke-width:1.4px,rx:12,ry:12
    class N stop
    linkStyle default stroke:#8195AE,stroke-width:1.6px
```

前台模型决定何时深入并提取目标。程序根据可用工具限定任务范围，任务管理器校验版本和操作。Harness 管理后台执行、预算和证据，前台交付逻辑决定何时开口。详细场景见[路由与渐进式交互](HARNESS.md#阶段-2-的路由与渐进式交互)。

## 本地代码入口

| 文件 | 职责 |
| --- | --- |
| [volcengine-cascade.py](../../examples/voice/volcengine-cascade.py) | 服务组装、话轮策略、MCP 注册、时序事件上报。 |
| [volcengine_delegation_coordinator.py](../../examples/voice/volcengine_delegation_coordinator.py) | 汇合语义仲裁、前台处理和候选证据，按模式记录建议或提交恢复请求。 |
| [volcengine_intent_arbitration.py](../../examples/voice/volcengine_intent_arbitration.py) | 独立请求、结构化分类、结果校验、超时和过期丢弃。 |
| [volcengine_request_tracker.py](../../examples/voice/volcengine_request_tracker.py) | 会话内跟踪前台请求、工具归属和可能需要仲裁的轮次。 |
| [volcengine_investigation_routing.py](../../examples/voice/volcengine_investigation_routing.py) | 前台双任务提示词、容量校验和任务引用与原话的核对。 |
| [volcengine_pending_action.py](../../examples/voice/volcengine_pending_action.py) | 独立管理取消与改查提议、用户确认和一次性领取，尚未接入通话。 |
| [volcengine_task_topics.py](../../examples/voice/volcengine_task_topics.py) | 只读任务描述和字面线索观察。增强规则只供[对照脚本](../../scripts/volcengine-task-benchmark.py)使用。 |
| [volcengine_investigation_registry.py](../../examples/voice/volcengine_investigation_registry.py) | 通话内任务引用、执行与交付记录、有效性校验和历史快照。 |
| [volcengine_investigations.py](../../examples/voice/volcengine_investigations.py) | 调查委派、版本与话轮校验、前台结果交付与唯一汇报播放通道。 |
| [volcengine_output_guard.py](../../examples/voice/volcengine_output_guard.py) | 前台和后台的流式 DSML 拦截、澄清问句检查和兜底。 |
| [volcengine_target_context.py](../../examples/voice/volcengine_target_context.py) | 展示顺序、已受理调查的候选快照、选中项、提及项、澄清状态与[请求快照](HARNESS.md#阶段-23-的请求隔离)。详见[委派前目标校验](HARNESS.md#阶段-21-的目标校验)。 |
| [volcengine_task_definition.py](../../examples/voice/volcengine_task_definition.py) | 任务注册、委派参数、按任务构建提示词与默认策略。 |
| [volcengine_github_files.py](../../examples/voice/volcengine_github_files.py) | GitHub 文件回执、资源身份、正文和完整性校验。 |
| [volcengine_web_research.py](../../examples/voice/volcengine_web_research.py) | 网页调查任务定义、提示词和日历、摘要解析、证据检查与汇报约束。 |
| [volcengine_search_provider.py](../../examples/voice/volcengine_search_provider.py) | 统一搜索接口、字段校验、可选元数据和模型输入白名单。 |
| [volcengine_brave_api.py](../../examples/voice/volcengine_brave_api.py) | 仅后台可选的 HTTP 搜索、缓存前参数规范化、网络错误分类与脱敏状态码。 |
| [volcengine_web_evidence.py](../../examples/voice/volcengine_web_evidence.py) | 在写入缓存前逐条分析，组装模型输入与任务内观察记录，维护网页证据 ID、查询关联、URL 规范化和摘要指纹。 |
| [volcengine-web-benchmark.py](../../scripts/volcengine-web-benchmark.py) | [独立基准](HARNESS.md#网页调查回答基线)复用后台提示词和工具结果格式，对比首次检索、固定证据下的补查建议与受控收尾。运行服务不调用此脚本。 |
| [volcengine_web_analysis.py](../../examples/voice/volcengine_web_analysis.py) | 来源分类、日期和相对时间解析、日历日差异、模型字段筛选与任务级统计。 |
| [volcengine_github_research.py](../../examples/voice/volcengine_github_research.py) | GitHub 调查提示词、工具名单、补丁识别与 SHA 引用判断。 |
| [volcengine_investigation_harness.py](../../examples/voice/volcengine_investigation_harness.py) | 调查执行、后台 Worker 生命周期、任务内工具缓存和回传事件。 |
| [volcengine-studio.html](../../examples/voice/volcengine-studio.html) | WebRTC 通话、中文转写、逐轮指标和工具参数。 |
| [volcengine-time-mcp.py](../../examples/voice/volcengine-time-mcp.py) | 本地只读时间查询。 |
| [volcengine_brave.py](../../examples/voice/volcengine_brave.py) | 搜索入口解析、[检索语言与界面语言校验](HARNESS.md#brave-数据源边界)、代理和证书隔离、超时配置。 |
| [stt.py](../../src/pipecat/services/volcengine/stt.py) | ASR WebSocket 会话、音频上传、转写与话轮事件转换。 |
| [tts.py](../../src/pipecat/services/volcengine/tts.py) | TTS 二进制协议、音频流、首包计时和取消。 |
| [_socket.py](../../src/pipecat/services/volcengine/_socket.py) | 豆包语音 WS 连接和可选代理。 |
| [mcp_service.py](../../src/pipecat/services/mcp_service.py) | Pipecat MCP 工具发现和调用。 |
| [base_output.py](../../src/pipecat/transports/base_output.py) | 在重采样、分块及尾块刷新时保留本次播放标识。 |
| [SmallWebRTC transport.py](../../src/pipecat/transports/smallwebrtc/transport.py) | 服务端音轨首帧状态与待发送语音清理。 |
| [llm_response_universal.py](../../src/pipecat/processors/aggregators/llm_response_universal.py) | 原生用户与助手聚合器、工具结果和推理触发。 |
| [user_turn_controller.py](../../src/pipecat/turns/user_turn_controller.py) | 话轮状态和判停兜底条件。 |
| [backend_llm_worker.py](../../src/pipecat/workers/llm/backend_llm_worker.py) | Pipecat 后台会话与 Worker 事件。 |
| [回放入口](../../scripts/volcengine_replay/__main__.py) · [场景](../../scripts/volcengine_replay/__init__.py) | 选择录音、隔离服务进程、保存报告和离线复核。 |
| [回放客户端](../../scripts/volcengine_replay/client.py) · [判定规则](../../scripts/volcengine_replay/checks.py) | 发送音频、触发插话、对齐事件并按场景判定。 |
| [volcengine-investigation-benchmark.py](../../scripts/volcengine-investigation-benchmark.py) | 固定问题、事件对齐和指标汇总。 |
