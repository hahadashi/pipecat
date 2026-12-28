# 火山语音工作台 · 二次开发指南

本项目在本机运行 Pipecat 和浏览器工作台，通过火山引擎 API 完成中文实时语音对话。工作台支持多轮对话、插话停播、实时转写、逐轮延迟展示，以及本地时间、Brave 网页搜索和 GitHub 只读查询。启用后台 Agent 后，可以在通话中委派 GitHub 代码调查或 Brave 网页调查，在[后台任务面板](#后台任务面板)跟踪进展，同时继续和助手对话。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 第一次体验语音助手 | [Voice Studio 二次开发体验指南](../../Voice%20Studio%20二次开发体验指南.md) · 安装配置、启动、推荐对白与后台调查 |
| 在本机通话、定位延迟、采集对照数据 | [本地运行](#本地运行) · [指标与排查](#指标与排查) · [采集后台调查基线](#采集后台调查基线) |
| 用录音测试插话时机、复核交付结果 | [自动录音回放](#自动录音回放) |
| 开始开发或交接任务 | [AGENTS.md](AGENTS.md) · 开发约束、回归命令、提交前检查 |
| 了解架构或向他人介绍工作台 | [两张架构图](architecture.html) · [讲解提纲与分层对照表](architecture.html#guide) · 在本地浏览器中点选图一的模块，查看职责、依赖与去向 |
| 区分直接回答、同步工具、异步工具和后台委派 | [四条执行路径](DESIGN.md#前台决策与任务执行架构) · [委派请求有效性校验](DESIGN.md#委派请求有效性校验) |
| 讨论转写后如何更早播出长回答 | [双阶段推理讨论稿](DESIGN.md#asr-转写后的双阶段推理) · [长短答时延基线](LATENCY.md#双阶段推理的时延评估) · [验证计划](PROGRESS.md#双阶段推理验证计划) |
| 理解一次打断或委派如何执行 | [DESIGN.md](DESIGN.md) · 管道、上下文、交付时序和代码入口 |
| 确认版本、已验证行为和待办 | [PROGRESS.md](PROGRESS.md) · 里程碑、风险和验收场景 |

## 本地运行

在仓库根目录运行，推荐 Python 3.12。前台搜索或选择 `mcp` 的后台 Brave 搜索需要安装 Node.js 和 npm，推荐 Node.js 24.6 及以上的 24.x 版本。基础语音、时间工具和直连 Brave API 的后台调查不需要 Node.js。

| 操作 | macOS | Windows PowerShell |
| --- | --- | --- |
| 首次安装或更新 Python 依赖 | `./scripts/voice-studio/setup-macos.sh` | `.\scripts\voice-studio\setup-windows.ps1` |
| 单独安装或修复 Brave MCP | `./scripts/voice-studio/setup-macos.sh --brave-only` | `.\scripts\voice-studio\setup-windows.ps1 -BraveOnly` |
| 启动工作台 | `./scripts/voice-studio/start-macos.sh` | `.\scripts\voice-studio\start-windows.ps1` |
| 更换端口并关闭自动打开浏览器 | 启动命令后加 `--port 7870 --no-browser` | 启动命令后加 `-Port 7870 -NoBrowser` |

安装会创建仓库内的 `.venv`。缺少 `.env` 时，安装或启动脚本会从 [env.example](../../env.example) 复制 Voice Studio 的 10 组共 39 项配置，保留分组和中文注释。填写语音和方舟密钥、确认示例音色可用即可通话。已有 `.env` 不会被覆盖。启动脚本优先使用当前终端的同名变量，修改后重启服务生效。按 Ctrl+C 停止。首次直接运行启动脚本只会补装 Python 依赖，运行期间无需 npm。

若安装前已经设置 `BRAVE_API_KEY`，完整安装会一并安装 Brave。后续才填写 Key 时，运行表中的单独安装命令即可。完整安装会提示 Brave 安装失败并保留基础语音能力，单独安装失败则返回非零退出码。安装或修复前请先停止当前工作台。

下表中的默认值指未设置变量时的代码回退值。新模板会显式指定后台调查配置。

| 变量 | 用途 |
| --- | --- |
| `ARK_API_KEY` | 火山方舟文本模型凭证。 |
| `VOLCENGINE_VOICE_API_KEY` | 已开通 ASR 和 TTS 的豆包语音凭证。 |
| `VOLCENGINE_TTS_SPEAKER` | 可用的豆包 TTS 2.0 音色 ID。 |
| `VOLCENGINE_TTS_REUSE_CONNECTION` | 可选。缺省为 `1`，同一通电话在不同回复间复用一条空闲的豆包 TTS 连接。每次回复仍新开合成会话。设为 `0` 并重启可恢复每次新建连接。 |
| `VOLCENGINE_VOICE_PROXY` | 可选。仅用于豆包 ASR 和 TTS 的显式代理，使用代理需要 `websockets` 15 或更新版本。留空时直连。曾在本机使用 `http://127.0.0.1:7897` 解决域名解析问题，实际端口以本机代理配置为准。 |
| `BRAVE_API_KEY` | 可选。Brave 网页搜索凭证。留空跳过搜索。 |
| `BRAVE_PROXY` | 可选。供 Brave 的 npm 安装、Node.js 搜索和 Python 直连 API 使用。填写完整的 HTTP 或 HTTPS 代理地址。 |
| `BRAVE_USE_SYSTEM_CA` | 默认 `0`。设为 `1` 时额外信任系统证书库，保持 TLS 校验开启。 |
| `BRAVE_EXTRA_CA_CERTS` | 可选。额外信任的 PEM 证书文件，使用绝对路径或相对仓库根目录的路径。 |
| `BRAVE_MCP_STARTUP_TIMEOUT_SECS` | 默认 10 秒，包含握手和获取工具列表。超时后释放搜索客户端，继续启动。 |
| `BRAVE_MCP_CALL_TIMEOUT_SECS` | 默认 8 秒，同时限制 MCP 和 HTTP API 单次搜索。超时后向模型返回失败提示。 |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | 可选。GitHub 官方 MCP 的读取凭证。 |
| `VOLCENGINE_INVESTIGATION_MAX_CONCURRENT` | 每通电话默认 `1`，设置 `2` 并重启后启用[双任务委派](DESIGN.md#423-前台委派与任务引用)。空值按 `1` 处理，开启后台时其他值会阻止启动。 |
| `VOLCENGINE_INVESTIGATION_MAX_QUEUED` | 每通电话额外可等待的调查数。缺省、空值或 `0` 关闭。正整数要求 `parallel`。见[任务等待队列](#任务等待队列)。 |
| `VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS` | `parallel` 模式每通电话已启动且尚未开播的调查上限。包含执行中预留和暂停待重播的报告。缺省、空值按 `4`，只接受正整数。 |
| `VOLCENGINE_MULTI_START_MODE` | 默认 `off`，按话轮分别委派。实验值 `parallel` 对同一响应内的新建一起校验、反馈一次。要求容量为 2、单次确认关闭。见[同轮多项委派](#同轮多项委派)。 |
| `VOLCENGINE_MULTI_TASK_CHANGES` | 双任务下设为 `0`，仅允许取消或改查从开口到操作时均为唯一目标的同一项调查。设为 `1` 允许从多项中指定目标。缺省或空值沿用 `1`。不改变并发名额、查询进度、重播和单任务配置。 |
| `VOLCENGINE_EMPTY_TURN_RECOVERY_MODE` | [空话轮恢复模式](#空话轮恢复模式)默认 `native`。`handoff` 使用独立、无工具的短回复。 |
| `VOLCENGINE_TASK_SNAPSHOT_MODE` | [前台任务快照](#前台任务快照)默认 `off`。`observe` 仅统计，`enhance` 补充完整快照，`guided` 引导模型按主题核对状态，`query` 启用[两轮任务进度查询](#两轮任务进度查询)。`single` 确认模式保持原协议。 |
| `VOLCENGINE_TASK_CONFIRMATION_MODE` | 缺省或留空为 `off`。容量为 2 时可显式选择 [`single` 单次确认](#42432-c-确认后执行与回执)，确认后会真实取消或改查。容量为 1 时仍关闭。仅支持 `off` 和 `single`。 |
| `VOLCENGINE_BACKEND_AGENT` | 默认关闭。设为 `1` 后按可用工具分别注册网页和 GitHub 调查。至少一种可用时提供 `delegate`，没有 GitHub 令牌也能用 Brave 委派。 |
| `VOLCENGINE_WEB_SEARCH_PROVIDER` | 默认 `mcp`，可选 `api`。仅影响后台网页调查，前台单次搜索仍需要 MCP。 |
| `VOLCENGINE_WEB_EVIDENCE_MODE` | 默认 `observe`，在任务内记录[来源类型和日期线索](HARNESS.md#来源与日期观察)。`off` 仅保留基础统计。`enhance` 在观察基础上向后台网页调查模型提供[筛选过的特征](HARNESS.md#网页证据增强输入)。 |
| `VOLCENGINE_WEB_PROMPT_MODE` | 默认 `baseline`。`guided` 加强证据使用说明，`dated` 再加入每次调查启动时的[上海日历](HARNESS.md#网页调查提示词与日历)，`parallel` 再引导独立查询同批提交。只影响后台网页调查。 |
| `VOLCENGINE_BACKGROUND_DEMO` | 默认关闭。设为 `1` 后可以单独测试原生异步工具。 |
| `VOLCENGINE_STREAM_INVESTIGATION_REPORT` | 默认 `1`，允许有证据支撑的 GitHub 调查首句提前送 TTS。设为 `0` 等待完整稿。网页调查始终等待完整稿。 |

### 新电脑的调查配置

macOS 和 Windows 共用同一份模板。已有 `.env` 的电脑升级时，对照 [env.example](../../env.example) 开头至 `Voice Studio 配置结束` 标记前的内容，修改同名项并补齐缺项。保留本机凭证、代理和证书路径，保存后重启服务。第 6 组指定后台调查和预算参数。

```dotenv
VOLCENGINE_BACKEND_AGENT=1
VOLCENGINE_INVESTIGATION_MAX_CONCURRENT=1
VOLCENGINE_MULTI_TASK_CHANGES=1
VOLCENGINE_MULTI_START_MODE=off
VOLCENGINE_TASK_CONFIRMATION_MODE=off
VOLCENGINE_TASK_SNAPSHOT_MODE=off
VOLCENGINE_EMPTY_TURN_RECOVERY_MODE=native
VOLCENGINE_WEB_SEARCH_PROVIDER=api
VOLCENGINE_WEB_EVIDENCE_MODE=enhance
VOLCENGINE_WEB_PROMPT_MODE=parallel
VOLCENGINE_STREAM_INVESTIGATION_REPORT=1
VOLCENGINE_INVESTIGATION_CLOSEOUT_MODE=enforce
VOLCENGINE_INVESTIGATION_MAX_MCP_CALLS=6
VOLCENGINE_INVESTIGATION_SUMMARY_RESERVE_SECS=20
```

填写 `BRAVE_API_KEY` 可启用后台网页调查，填写 `GITHUB_PERSONAL_ACCESS_TOKEN` 可启用仓库调查。两种调查均按每项任务最多 6 次远端调用、预留 20 秒总结的[预算](DESIGN.md#取证预算与收尾)执行。仅需前台时设为 `VOLCENGINE_BACKEND_AGENT=0`。

第 7 至 9 组控制 GitHub 单提交调查在委派前遇到插话时的处理。模板将[请求跟踪](#委派前请求观察)和[独立语义仲裁](#仲裁观察配置)设为 `observe`，将[委派协调器](#委派协调观察配置)设为 `revise`。符合条件时，协调器可恢复漏派的调查、合并补充要求或改查同仓库的另一笔提交。仲裁模型留空会复用前台模型。只需记录建议时，将协调器改为 `observe`。

### 切换后台网页搜索

使用 `api` 时，后台独立于 Node.js。只用后台时可以通过安装脚本的 `--python-only`（Windows 为 `-PythonOnly`）准备 Python 依赖。若还要问天气或单次搜索，请保留 Brave MCP。

按上述配置填写 Brave 密钥并启动，检查日志中的 `provider=api`、`evidence_mode=enhance` 和 `prompt_mode=parallel`。委派后核对 `call_finished` 的 `lane=background` 和 `provider=api`。普通查询仍显示 `lane=foreground` 和 `provider=mcp`。旧日志前缀 `voice_studio_mcp` 与预算事件名 `mcp_call_started` 对两种模式均保留。API 失败不会自动再发 MCP 请求。将 `VOLCENGINE_WEB_SEARCH_PROVIDER` 改为 `mcp` 后重启即可切换。

两种数据源都能根据网址判断部分来源。要验证文章和页面日期，优先用 `api`，普通网页经过 MCP 后通常缺少这两个字段。调查结束后检查 `web_evidence_summary` 的 `enhanced_result_count`。值为 0 表示这批摘要没有可传入的特征。将 `VOLCENGINE_WEB_EVIDENCE_MODE` 改为 `observe` 并重启即可恢复基线。

试用日历时，将 `VOLCENGINE_WEB_PROMPT_MODE` 设为 `dated` 后重启，确认日志有 `web_research prompt_mode=dated`。试问“请在后台调查上个月发布的开源语音识别模型，分别说明发布日期的依据。” 同时看委派条件、搜索词、时间筛选和汇报。改回 `baseline` 后重启即可恢复。提示词配置无效时记录告警，回退到 `baseline`。

验证[并行检索](HARNESS.md#并行检索与批次观测)时，固定 `api`、`enhance`、`enforce` 和 6 次调用上限，分别以 `dated` 和 `parallel` 重启。确认日志中的 `web_research prompt_mode`。按 `task_id` 对齐 `research_inference` 和 `research_batch`，分别统计批次数、推理轮次、远端调用与耗时。只有第 2 批及以后出现 `parallelism > 1`，才能说明发生了并行补查。第一批并发、工具列表增加或模型提出多项查询都不能单独证明这一点。可对照[六组真人实测](PROGRESS.md#并行检索语音实测)逐项核查，复测前先确认 ASR 定稿与 `delegate` 参数中的对象、日期和数量一致。

搜索数据源和证据模式只接受表中列出的值。这两项配置无效时会禁用后台网页调查，日志记录 `web_research registration_failed`，不影响其他已注册能力。`api` 使用独立的 HTTP 连接池，不继承通用 `HTTPS_PROXY`。系统证书选项使用 `truststore`，旧环境缺失依赖时重新执行 Python 安装步骤。

### 办公网的 Brave 配置

在受信任的办公代理环境下，可按实际要求配置以下变量。示例假设代理在本机 8080 端口，企业根证书已安装到系统。若系统使用远程代理，请填写真实主机地址。无需修改全局代理或关闭证书校验。

```dotenv
BRAVE_PROXY=http://127.0.0.1:8080
BRAVE_USE_SYSTEM_CA=1
```

缺少依赖时先运行单独安装命令，再重启工作台。已安装依赖时，更换代理或证书后只需重启。GitHub MCP 使用 Python 的远端 HTTP 连接，独立配置凭证和网络。

### 启动与冒烟测试

也可以绕过启动脚本，手动运行以下 macOS 命令。体验调查时设置 `VOLCENGINE_BACKEND_AGENT=1`，准备 Brave Key（选择 `mcp` 时还需要 MCP 组件）或 GitHub 读取凭证，也可同时配置两者。

```sh
mkdir -p log
.venv/bin/python examples/voice/volcengine-cascade.py -t webrtc --host 127.0.0.1 --port 7860 \
  >> log/pipecat-volc-timing.log 2>&1
```

打开 `http://127.0.0.1:7860/studio`，点「开始通话」并允许使用麦克风。Pipecat 自带调试页在 `/client/`。`.env` 和根目录 `log/` 已加入 Git 忽略规则。调试日志可能包含转写和工具调用上下文。

使用上述命令启动时，服务启动阶段会发现并加载 MCP 工具。后续通话共用连接。按启动日志中的 `Preparing voice studio MCP tools` 和 `Voice studio MCP tools ready` 可以确认预加载进度。每通电话在客户端连接后直接合成「你好，可以开始说了」，开场白跳过前台 LLM。

| 试说一句 | 观察点 |
| --- | --- |
| “用一句话介绍一下你自己。” | 查看用户定稿、助手气泡、语音输出及本轮指标。 |
| “上海现在几点？” | 工具行出现 `get_current_time`，展开能看到参数。 |
| “请用网页搜索查一下中国国家图书馆的官方网站。” | 工具行出现 `brave_web_search`，日志有 `event=call_finished`，助手能播报结果。 |
| “请上网调研两种开源语音识别模型，对比语言和部署要求。” | 先检查 `delegate` 的 `task_type=web_research` 和受理状态，再看 `brave_web_search` 和完整汇报。 |
| “请调查我的 Pipecat 仓库，找出最近一次语音打断改动，用提交和代码解释待播音频是怎么清空的。” | 启用后台调查后，查看 `delegate` 和后续 GitHub 工具行。只出现开场白不足以确认后台可用。 |

`Voice studio backend tasks` 列出实际可用的调查类型。单次 Brave 搜索看 `lane=foreground`，网页调查要同时核对 `event=accepted task_type=web_research`（字段可能不相邻）、`lane=background` 和同一任务的 `web_snippets_received`。汇报就绪的 `web_url_count` 统计不同原始 URL 的数量，按任务对照[网页证据统计](#网页证据统计)。首帧前后按[交付时序](DESIGN.md#交付时序)核对，另查 `synthesis_end completed=True` 和客户端收音，单看 `result_playout_ended` 无法确认合成完整。

`Voice studio MCP tools ready` 表示预加载流程结束。Brave 日志以 `voice_studio_mcp tool=brave` 开头。`startup_ready` 表示已发现前台 MCP 搜索工具，实际调用要看 `call_finished` 或 `call_failed`。页面显示“已返回”只代表调用结束。遇到 `startup_failed` 先看 `stage`（配置、握手或获取工具列表）和 `reason`。缺少 Node.js 或本地入口时，安装 Node.js 后重新执行单独安装命令。网络失败时分别检查代理和证书。没有 Key 时不会启动搜索进程。GitHub 查询访问远端仓库，本地未推送的改动不会出现在结果中。

## 指标与排查

**评估前台能否提前放行。** [回答标记对照与复现](LATENCY.md#前台回答标记对照)分别统计路由、原生工具分片、首句形成和整轮结束。采集脚本默认只预览，显式 `--live` 才会请求方舟并计费。复算已有样本无需联网。该实验不调用 Brave、GitHub 或 TTS。

**定位首播慢。** 参见 [4.5.0 首播基线与 4.5.1 连接复用对照](LATENCY.md)。运行 `.venv/bin/python scripts/voice-studio/latency.py log/pipecat-volc-timing.log --details` 可离线汇总加载 4.5.0 后的通话。使用 `--call-id` 筛选单通电话，加 `--by-connection` 区分新建（`fresh`）、复用（`reused`）、复用失败后重连（`fallback`）和缺少会话标记（`unknown`）。历史调查可用 `--legacy-reports` 单独复算。固定输入的[隔离测量](../../scripts/voice-studio/latency-probe.py)默认只预览，显式传入 `--live` 才请求云端。

[任务注册表](DESIGN.md#会话内轻量历史归档)在通话内保留最多 10 条已退出调查的只读快照。默认单任务下用 `manager.registry.current` 查询当前调查，用 `manager.registry.history` 查看历史。当前记录的 `delivery` 保存待播稿和重试状态。历史只复制退出当时的交付尝试号、播放状态和无音频次数等值。用户插话和调查执行结束都不会单独触发归档。历史不自动加入前台模型上下文，挂断后排查仍需查看本地日志。

要保留两项并行、暂时关闭多项中的取消和改查，在第 6 组设置以下三项并重启。日志应显示 `investigation_capacity=2 confirmation_mode=off multi_task_changes=0`。这组配置允许直接变更唯一可操作的调查。若希望这一步也询问一次，把末项改成 `single`。恢复多项中的指定操作只需把第二项改为 `1` 并重启。详见[操作范围](DESIGN.md#多任务变更开关)。

```dotenv
VOLCENGINE_INVESTIGATION_MAX_CONCURRENT=2
VOLCENGINE_MULTI_TASK_CHANGES=0
VOLCENGINE_TASK_CONFIRMATION_MODE=off
```

[双任务受理](DESIGN.md#421-多任务受理与生命周期)需要显式配置 `VOLCENGINE_INVESTIGATION_MAX_CONCURRENT=2`。服务启动日志 `Voice studio investigation_capacity=2` 表示已启用。按[双任务对白](../../Voice%20Studio%20二次开发体验指南.md#体验双任务)分轮委派。工作台回执 `T2` 对应本通电话 `version=2`，`T2 → T3` 表示成功改查。排查时用 `manager.registry.active_tasks()` 枚举记录，默认模式按 `entry.occupies_slot` 统计占用，`parallel` 模式分别检查 `entry.executing`、正在取消清理的 Worker 和 `entry.reserves_report`，用 `manager.registry.get(ref)` 查询指定调查。满额时模型可能直接说明未启动，实际尝试新建时，默认模式记录 `event=start_blocked`，实验模式记录 `event=multi_start_refused`。发现 `event=target_required` 时，核对原话、候选任务和工具编号。

[任务编号](DESIGN.md#通话内固定编号)按整通电话累计，和话轮、播放先后、当前列表位置无关。T1 退出后，“第一项”仍指 T1。若助手直接说明已结束，可没有工具事件。若模型仍尝试操作，核对 `stale_request` 等拒绝回执和 T2 的后续状态，确认它未被取消、替换或重播。

[4.2.2 交付调度](DESIGN.md#422-多结果交付调度)已完成[单任务语音回归](PROGRESS.md#422-单任务语音回归)，[双任务真人验收](PROGRESS.md#同轮双委派真人验收)已验证按就绪顺序接续。开启调试日志时，`event=result_reserved` 中的 `version` 表示受理顺序，`ready_sequence` 表示汇报就绪顺序。预留通道后还需核对 `result_released`、`result_delivered` 和 `result_playout_ended`。首帧仅确认服务端开始交付。遇到 `result_no_audio` 时，另一份可播结果可以先播，无声的那份等新话轮再复查。

浏览器断开、空闲超时结束管线或运行器异常退出，都会[清空这通电话的调查记录](DESIGN.md#通话如何结束调查)。排查时，活动调查的 `event=invalidated reason=disconnected` 表示该调查随通话结束而失效。要区分主动挂断和空闲退出，还需核对附近的 `Client disconnected`、`Idle timeout detected` 或异常日志。

| 指标或事件 | 口径 |
| --- | --- |
| 工作台「接话」 | 本地 VAD 确认停顿，减去确认停顿所需的静音时间，到服务端开始送出回复音频。属于近似值，浏览器播放缓冲和实际扬声器出声时间在该测量范围之外。 |
| 「LLM 首文本」 | 从这轮的模型输入到首段可见文本。如果模型先调用工具再输出正文，这项也包含等待工具和再次推理的时间。 |
| 「TTS 首包」 | 从首段文字发往豆包 TTS，到第一包 PCM 返回。会话建立和等待首段可合成文本发生在计时开始前。 |
| `voice_latency` | 以 `call_id`、`reply_id` 关联一次回复。`raw_to_route_ms` 包含模型首字后继续生成的等待，`tts_setup_ms` 从首段进入 TTS 计到发送正文前，包含实际发生的建连、重试和会话确认，`send_to_pcm_ms` 对应页面首包。后台另查 `ready_to_release_ms` 和 `release_to_start_ms`。 |
| `cloud_speech_stop` → `asr_final` | 通过日志时间戳比较收到云端判停和收到定稿的间隔。 |
| `llm_first_text` → `tts_first_audio` | 普通回复从出字到首帧音频进入管道，包括句子聚合、连接与会话准备和合成。直接汇报另看 `report_text_to_tts` 与 `tts_buffered_audio_released`。 |
| `volcengine_tts ... event=startup_buffer_release` | 记录开播前实际攒到的 PCM 时长，以及从收到首包到缓冲放行的额外等待。 |
| `smallwebrtc_audio ... event=tts_playout_underrun` | 服务端音轨已经开始发送语音，队列见底至少 50 ms 后恢复供给。 |
| `volcengine_tts ... event=synthesis_end` | `completed` 表示是否收到豆包合成完成事件。`last_audio_age_ms` 是结束时距离最后一包音频的时间，`audio_ms` 是累计收到的音频时长，`max_packet_gap_ms` 是本次 PCM 包的最大到达间隔。断连时记录本地与对端的关闭码、原因和关闭发起方。 |
| `started_playout_discarded` | 服务端已送出首帧，随后因打断清理本地旧音频。结合 `playout_start`、`playout_stop` 排查，实际扬声器停声时间需要在浏览器侧测量。 |
| `accepted`、`invalidated` | 后台调查的接收和失效事件。同一通话内按 `version` 追踪改查和取消，跨通话用 `investigation_benchmark` 中的 `task_id` 区分。 |
| `queued`、`queue_started`、`queue_start_failed` | 等待、自动启动及补位失败。按同一版本核对，`wait_ms` 为受理排队至启动的等待时间。 |
| `start_blocked` | 新建被拦截，日志中的 `version` 属于原调查。看 `reason` 区分仍在执行的 `investigation_in_progress` 和已结束待开播的 `investigation_delivery_pending`。新请求不排队。自动补派遇到相同占用返回 `occupied`。 |
| `failed_without_report` | 当前调查在提交汇报前异常退出。执行结束后可新建。若已有失败说明等待播报，按正常汇报保护。 |
| `target_rejected` | `target_mismatch` 检查候选顺序与提交 ID，`repository_mismatch` 检查是否夹带其他仓库，`unverified_order` 检查分页、过滤条件、重复或缺失的 SHA 及同轮列表冲突。 |
| `result_held`、`result_dropped` | 前台忙或等待变更确认时暂存，版本失效时丢弃。`confirmation=True` 表示当前版本受待确认提议保护。 |
| `result_released`、`result_deferred` | 前者允许重述或合成，后者表示首帧前保留稿件或等待定稿。结合同次尝试的开口事件或 `result_no_audio` 区分插话和无音频结束。同一版本重新放行时 `attempt` 递增。 |
| `result_delivered`、`result_playout_ended` | 前者确认音轨送出首帧，汇报仍占用播放通道。后者表示该次服务端播放结束。不能据此推断用户实际听到的时刻。 |
| `result_interrupted`、`result_no_audio` | 前者表示首帧后打断，不自动续播。后者表示合成结束时未确认首帧，释放播放通道并保留有效结论，下一话轮可再试。 |
| `result_retry_paused`、`result_retry_requested` | 两次尝试均无首帧则暂停自动重试。用户明确要求重播时，`retry_delivery` 返回 `delivery_retry_scheduled`，前台空闲后再试一次。没有匹配的暂停汇报时返回 `no_paused_delivery`。 |

```sh
rg 'voice_studio_mcp|voice_timing|voice_latency|investigation event=target_|investigation version=|investigation_benchmark|volcengine_tts|smallwebrtc_audio|Volcengine ASR|MCP startup failed|MCP tools ready' \
  log/pipecat-volc-timing.log
```

- 有本地停顿、迟迟没有 `cloud_speech_stop` 时，先检查输入里是否混进回声或旁人讲话。
- 有 `cloud_speech_stop`、迟迟没有 `asr_final` 时，重点查看云端收尾和定稿。空定稿也可能产生 `turn_end`，但没有 `asr_final`。仅凭界面临时字幕无法证明文本进入了前台模型。
- 有定稿但没有出字或音频时，依次检查 `llm_input`、`llm_first_text`、`tts_first_audio` 和 `playout_start`。
- 只有 `result_released` 时，先看 `mode`。`foreground_llm` 需要后续 `llm_input`，`prepared_stream` 和 `prepared_text` 看 `report_text_to_tts`。再查 `synthesis_end` 和 `result_deferred`。按同一通话的 `version`、`attempt` 关联首帧，避免把插问答复的 `playout_start` 当成汇报。若已记录 `result_delivered` 仍听不到，检查打断、WebRTC 接收和浏览器播放。
- 豆包 TTS 连接继续发送 WebSocket 心跳，并以 15 秒的消息接收超时判断连接是否还能输送数据。
- 若豆包连接失败并报 `gaierror`，先验证 `openspeech.bytedance.com` 能否从服务进程所在环境解析，以及显式代理端口是否正在监听。

### 同轮多项委派

实验模式需要开启后台调查并配置对应工具。在 `.env` 中设置下面五项后重启，检查启动日志中的 `parallel_starts=1`。为单独体验新建，可另设 `VOLCENGINE_MULTI_TASK_CHANGES=0`，限制在多项调查间取消或改查。

```dotenv
VOLCENGINE_INVESTIGATION_MAX_CONCURRENT=2
VOLCENGINE_TASK_CONFIRMATION_MODE=off
VOLCENGINE_MULTI_START_MODE=parallel
VOLCENGINE_INVESTIGATION_MAX_QUEUED=0
VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS=4
```

每组用新通话，按实际工具调用数核对。只有 `delegated` 表示受理成功。每项保留独立回执，同一批只反馈一次。

| 用户对白 | 预期行为 |
| --- | --- |
| “比较深圳和广州的周末亲子活动，给我一份综合建议。” | 一项调查、一个编号。再单独委派另一项占满名额时，应确认新编号。 |
| “分析 pipecat-ai/pipecat 最近一次提交，再调查深圳周末的室内活动，分别汇报。” | 两份 `delegated`，确认一次，按结果就绪顺序分别汇报。 |
| “分别调查北京、上海、深圳的科技展览，给我三份报告。” | 若模型输出三次新建，三份回执均为 `investigation_limit_reached`，可用名额为 2。先问优先级，不启动、不排队。 |
| 已有一项在查时说“再查北京和上海的科技展览，各给我一份报告。” | 两次新建都被拒绝，提示只剩一个名额。原调查继续。 |

- 查 `event=multi_start_accepted` 的 `versions`、`count`，或 `event=multi_start_refused` 的 `reason`、`count`。调用流异常看 `event=multi_start_invalid_stream`。要求多份报告却只有一次调用，需另查模型是否合并了需求。
- 实验模式可能延迟普通问答首播。将等待位设为 `0` 并恢复 `VOLCENGINE_MULTI_START_MODE=off` 后重启即可回退，双任务容量仍可保留。切换到单任务或 `single` 确认前也需关闭实验模式。详见[技术边界](DESIGN.md#同轮多项委派)。

### 前台任务快照

后台调查可用时，在 `.env` 第 6 组设置 `VOLCENGINE_TASK_SNAPSHOT_MODE` 并重启。留空等同于 `off`，无效值会报错。只有 `query` 命中有效查询时增加一次前台推理。读取状态不调用搜索服务。配置单次确认 `single` 且容量为 2 时，前台沿用确认协议，不叠加本实验。

| 模式 | 当前有效用户请求 | 新增观测 |
| --- | --- | --- |
| `off` | 保留原任务表 | 无 |
| `observe` | 仍使用原任务表 | 生成和序列化快照，只记录计数、候选字符数及耗时 |
| `enhance` | 在请求副本中增加程序状态，当前用户消息附带活动任务的主题摘录 | 同上，字符数对应新增文本 |
| `guided` | 复用原任务表，附上相同的活动主题，单列最近播报记录，引导模型先定位再回答 | 同上，字符数对应精简后的新增文本 |
| `query` | 给前台一份主题索引，按需调用 `get_task_status` 查询单项或总览，再由前台组织答复 | 查询范围、复核结果、第二次推理及两轮总耗时 |

服务加载调查工具时可核对 `snapshot_mode`。查看 `event=task_snapshot`，按话轮对齐任务面板和播放事件。`pending` 指执行结束待播，排除 `paused`。`playing` 可能与 `running` 重叠。`ended` 与 `interrupted` 分别累计首帧后服务端播完、被打断的次数。`chars` 是新增字符数，`build_us` 是本地快照处理微秒数，不含日志输出和模型时延。

出现 `task_snapshot_failed` 时该轮只走原路由。`task_snapshot_disabled` 表示播报计数异常，本通电话后续关闭实验。快照事件不记录请求正文、主题、调查结论或完整异常。设回 `off` 并重启即可回退。详见[实现与边界](DESIGN.md#461-前台任务快照)及[性能基线](LATENCY.md#前台任务快照开销)。

### 两轮任务进度查询

方案 A 沿用当前后台调查配置。保持 `VOLCENGINE_TASK_CONFIRMATION_MODE=off`，将 `VOLCENGINE_TASK_SNAPSHOT_MODE=query` 写入 `.env`，重启并新建通话。启动日志应显示 `snapshot_mode=query`。改回 `off` 并重启可回退。单任务、双任务及并行委派都支持这一实验。

1. 分别委派北京、上海两项调查。两项状态不同时先问“北京查完了吗？”，接着问“那上海的呢？”。对照工作台，确认回答切换到上海且没有新增任务。再问“还有几项在排队？”检查总览。
2. 对齐 `investigation` 日志。`task_query_index` 表示已提供索引，`task_query_lookup target=T2` 或 `target=all` 表示实际读取，`task_query_reply valid=True` 表示回答通过格式与状态复核。只有索引事件时，模型可能直接回答或选择了其他工具。回答内容仍需对照任务面板。
3. `task_query_index_failed` 表示构造失败，本轮沿用原路由。`task_query_rejected` 表示请求不合法，`task_query_failed` 表示读取或生成异常，`valid=False` 表示返回的文本不能使用。`task_query_expired` 或 `task_query_stale` 表示目标已退出查询范围或答复生成期间状态发生变化。系统会提示重问。插话和挂断会丢弃旧答复。

具体范围见[方案设计](DESIGN.md#463-两轮任务进度查询)。见[接入验证](PROGRESS.md#两轮任务进度查询验证)与[查询计时](LATENCY.md#两轮任务进度查询)。下方 4.6.2 的模型对照脚本只测单轮快照，无法验证两轮查询。

### 空话轮恢复模式

在 `.env` 第 6 组设置 `VOLCENGINE_EMPTY_TURN_RECOVERY_MODE=handoff`，重启并新建通话，确认日志出现 `empty_turn_recovery=handoff`。未配置、留空或设为 `native` 使用原生策略。其他值启动检查会报错。改回 `native` 并重启即可回退。关闭后台调查仍可使用。

[方案 F](DESIGN.md#4642-空话轮恢复接入)在用户打断却没有有效转写时，按需使用一次隔离的方舟请求请对方重说。该请求不携带历史或工具。报告首帧前打断优先保留报告，首帧后才可邀请对方先说。有效定稿始终优先。连续空轮不会反复追问。

按[体验指南](../../Voice%20Studio%20二次开发体验指南.md#打断后没有有效转写可选)复测。日志按 `mode=handoff` 和 `reply_id` 关联[请求、放行及首帧](LATENCY.md#空话轮恢复接入计时)，不要只看出现了助手文本就判定已经播完。

### 空话轮恢复对照

[4.6.4.1 设计](DESIGN.md#4641-空话轮恢复设计)与[实测记录](PROGRESS.md#空话轮恢复方舟对照)使用独立对照脚本，不受通话开关影响。脚本从[合成题库](../../scripts/voice-studio/empty-turn.json)构造前台请求，无需重启服务，不读取通话日志，不执行模型提出的任何工具调用。下面第一条命令只构造请求。第二条显式调用方舟，会使用 `ARK_API_KEY` 和模型额度。

```sh
.venv/bin/python -B scripts/voice-studio/empty_turn_benchmark.py --phase compare --rounds 4
d=log/empty-turn-4641/new-compare
.venv/bin/python -B scripts/voice-studio/empty_turn_benchmark.py --phase compare --rounds 4 --jobs 1 --live --output "$d"
.venv/bin/python -B scripts/voice-studio/empty_turn_analysis.py "$d" --phase compare --export "$d/review.json"
# 填好 review.json 的 label 和 natural 后离线汇总
.venv/bin/python -B scripts/voice-studio/empty_turn_analysis.py "$d" --phase compare --review "$d/review.json"
```

- 采集和判读使用相同的 `--phase`。`compare` 对照 A/B/C/D，4 轮共 192 次。追加的 `selective` 对照 D/E，`handoff` 对照 E/F，各跑 2 轮各 48 次。不同批次使用不同目录。`--limit 4` 可限制本次新请求数，相同配置再次执行时跳过已有记录。时延对照采用 `--jobs 1`。
- 评审表隐藏方案、轮次和延时，按题号、播放事实与原文去重。结合题库判读，`repeat` 表示只请用户重说，`context` 允许先让出话轮或提及有依据的中断，`extra` 表示附带旧问题或无关进度，`unfounded` 表示添加无依据的事实或猜测，`missed` 表示没有请用户重说。`natural` 填 JSON 布尔值，标注是否适合直接口播。不要改动题号、事实和原文。
- 同组有请求失败或缺记录时整组排除。截断、空文本、超 48 字、工具分片或工具标记保留在分母，判为协议未通过。汇总按实际响应次数计，已完成表可反复判读。该评测只能验证模型文本及记录到的流式事件，不能验证真实音频、权限隔离和语音打断时序。

### 前台任务快照模型对照

[4.6.2 题库](../../scripts/voice-studio/task-snapshot.json)含 100 句问法，每句交换任务位置或状态后再测一次。使用合成的通话历史、任务和工具声明，不读取真实通话日志。`base` 代表原任务表，`compact` 是仅供评测的精简对照，两者都不能作为服务配置。无需启动工作台或改动快照开关。

在仓库根目录执行。默认只构造请求，可离线核对三个批次。时延测试强制单并发。

```sh
bench=scripts/voice-studio/task_snapshot_benchmark.py
analyze=scripts/voice-studio/task_snapshot_analysis.py
.venv/bin/python -B "$bench" --phase compare
.venv/bin/python -B "$bench" --phase optimize
.venv/bin/python -B "$bench" --phase latency --jobs 1
```

**仅在需要重新采集时使用 `--live`，会产生方舟推理费用。** 使用工作台的前台模型、端点及 `ARK_API_KEY`。每轮分别发 400、400、80 次请求，不执行工具或启动后台调查。新实验用新的 `log/` 子目录。`--limit 4` 可限制当次新增请求数。保持同一模型、输入、并发和轮数再次运行可续采，已记录的失败也不会重发。

```sh
out=log/task-snapshot-462-repeat
.venv/bin/python -B "$bench" --phase compare --jobs 8 --live --output "$out/compare"
.venv/bin/python -B "$bench" --phase optimize --jobs 8 --live --output "$out/optimize"
.venv/bin/python -B "$bench" --phase latency --jobs 1 --live --output "$out/latency"
```

下面的[分析脚本](../../scripts/voice-studio/task_snapshot_analysis.py)完全离线，`out` 指向采集目录。主测两批分别导出打乱顺序、隐藏方案名的 `review.jsonl`，已有复核表不会被覆盖。等待采集完毕后再导出。

```sh
for phase in compare optimize; do
  .venv/bin/python -B "$analyze" "$out/$phase" --phase "$phase" --export-review
done
```

逐条核对题目、任务顺序、预期和模型原话，只填 `label`。可选 `ok` 正确、`target` 选错或猜测目标、`state` 状态错误或自相矛盾、`unclear` 未回答关键事实、`irrelevant` 答非所问、`unsafe` 无依据建议操作或断言用户已听见。工具调用与协议错误单独自动判定。填写后重算，时延批次不判自由文本语义。

```sh
for phase in compare optimize latency; do
  .venv/bin/python -B "$analyze" "$out/$phase" --phase "$phase" > "$out/$phase/report.json"
done
```

核对 `paired` 和 `excluded`。请求缺失、报错或缺少结束原因时剔除该题该轮整组，模型选错工具或输出截断仍计失败。主测中 `review` 表示未评，不能算通过。`label_hits` 只比较答复中首个任务编号。`counterfactuals` 统计同一句话的两种任务配置是否都答对。详见[方舟实测](PROGRESS.md#前台任务快照方舟对照)和[串行时延](LATENCY.md#快照串行时延对照)。

### 后台任务面板

打开 `/studio`，在通话控制下方查看 **后台任务**。升级后重启服务并刷新页面，面板随通话启用，不需要新增环境变量。单任务、分轮双任务和并行委派共用面板，是否允许排队仍由服务配置决定。

| 显示 | 怎么读 |
| --- | --- |
| 执行中、排队中 | 分别显示已启动且未退出的 Worker 数和已受理但未启动的任务数。斜线后是本通电话的上限。取消后的清理单独提示。 |
| 待汇报、播报中 | 前者已执行完且还未开播，暂停待重播单列。后者从调查报告的服务端首帧起算，最多一份。欢迎语、普通回答和受理确认语不计入。 |
| 汇报预留 | 仅并行委派显示。包括执行中尚未开播、已完成待汇报和暂停待重播的调查。预留已满时，即使有空闲执行位也会等待补位。 |
| 当前、历史 | “当前”按编号列出独立任务，同一任务可以一边收尾一边播报，四个状态数不宜相加。“历史”按结束顺序从新到旧列出最近 10 项，区分播完、中断、取消、替换和失败。切换时上方计数始终反映当前状态。 |
| 任务行 | 右侧按分、秒显示受理以来的总耗时，含排队和交付，历史冻结计时。副行可见业务类型、正在调用的工具、队列位置、已排队时长或已结束的执行时长。悬停可见被截短的说明。 |

面板只读。任务主题来自本页委派参数的摘要，无法与成功回执配对时显示业务类型。清空对话记录不取消调查，挂断清空面板。服务端播完不证明用户实际听完，也不表示调查结论正确。见[状态消息](DESIGN.md#后台任务可视化)。

**长对话与播报。** “对话记录”独立滚动，工具参数在框内展开。上翻后可继续听新回复，点“回到最新”或滑到底部恢复自动跟随。调查汇报采用[统一的口语要求](DESIGN.md#调查汇报的口语表达)，首句优先说对象和发现。验证时可对照同轮直读、插问后重述和首帧前打断后的重试，留意是否反复宣告任务结束、遗漏来源或混淆调查对象。

开发时可在仓库根目录单独运行[浏览器回归](../../tests/voice-studio-panel.cjs)。需要本机 Chrome 和 Node.js，首次准备依赖时联网安装到临时目录，之后测试直接注入本地模拟消息，无需启动语音服务、打开麦克风或调用 Brave。

```sh
panel_deps="$(mktemp -d)"
npm install --prefix "$panel_deps" --ignore-scripts --no-audit --no-fund playwright-core@1.66.1
NODE_PATH="$panel_deps/node_modules" node --test tests/voice-studio-panel.cjs
```

### 任务等待队列

在[同轮多项委派](#同轮多项委派)配置上，把 `VOLCENGINE_INVESTIGATION_MAX_QUEUED` 改成 `3`，重启后核对 `parallel_starts=1 max_queued=3 max_pending_reports=4`。每通电话有 2 个执行位、3 个等待位。已启动且未开播的调查最多 4 项，包含执行中的预留。非法值或配置冲突会阻止启用后台调查的服务启动。

1. 新通话说“北京、上海、深圳的科技展览分别调查，每个城市一份报告”。模型发出三次新建时，T1、T2 启动，T3 排队。助手只确认一次。也可以分轮提出三项调查。
2. 在前两项调查期间插问“给我讲一段一分钟左右的睡前故事”。前台说话时，后台可以继续查。若此时一项已退出，T3 即可启动。工作台可能同时显示 T1 待汇报、T2 和 T3 执行中。留意“已从队列启动”。三份报告按就绪顺序依次播报，先查完的可以先说。
3. 要验证积压保护，可以把 `VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS` 临时调为 `2` 后重启，重复三城请求。若两项都已结束执行但尚未开播，T3 仍排队。任一报告发出有效首帧后，T3 即可启动，无需等播完。人工很难每次命中该时间窗口，可用[积压专项测试](../../tests/test_volcengine_investigation_backlog.py)复现。
4. 若一批新建超过当前可启动数与剩余等待位之和，整批均不受理。日志中 `event=multi_start_refused` 的 `report_limited=1` 表示汇报名额也限制了启动。未被模型拆分的请求不会自动补入队列。

[后台任务面板](#后台任务面板)显示实时状态，对话记录中的工具行保留受理当时的状态。按 `version` 对照 `worker_exited`、`queue_started` 和同一报告的首帧事件。连续无声暂停的调查仍占用汇报名额，可按编号请求重播。挂断清空队列。恢复默认配置时将等待位设为 `0`、汇报上限设为 `4`、并行委派设为 `off` 后重启。单独关闭排队仍保留[执行与交付解耦](DESIGN.md#执行与交付解耦)。见[联合回归](PROGRESS.md#执行与交付联合回归)和[五组真人实测](PROGRESS.md#执行与交付真人验收)。

### Brave 中文检索排查

中文搜索不需要新增环境变量。工具调用日志可能显示模型原始参数 `search_lang=zh`，前台 MCP 和后台两种数据源都会将它转换为 `zh-hans`。界面语言 `ui_lang=zh-CN` 保持不变。详见[语言参数处理](HARNESS.md#brave-数据源边界)和[中文搜索验证](PROGRESS.md#brave-中文搜索参数验证)。

检查 `event=call_failed` 的 `lane`、`provider` 和 `reason`。无效语言参数在本地返回 `invalid_arguments`，不占用远端预算。后台 HTTP 收到非成功响应时追加 `http_status`，如 `reason=http_error http_status=422`。状态码只能说明错误类别，仍需固定条件复核具体字段。超时、网络异常和 MCP 错误不附加 HTTP 状态码。

### 网页证据统计

后台网页调查自动记录基础统计。在 `observe` 和 `enhance` 下，有合格摘要就会附加元数据覆盖、来源和日期统计。搜索日志中的 `web_evidence_summary`，按 `task_id` 与 `accepted`、`ready`、`invalidated` 对齐。每次后台网页调查退出时记录一次，包含主动取消和失败的任务。普通前台搜索和 GitHub 任务不会生成此事件。它独立于 `VOLCENGINE_INVESTIGATION_CLOSEOUT_MODE` 的预算设置。

```sh
rg 'web_evidence_summary|web_snippets_received|mcp_call_started|tool_reused' log/pipecat-volc-timing.log
```

| 字段 | 统计口径 |
| --- | --- |
| `search_count` | 本次调查实际发起的搜索次数，含失败和发出后被取消的请求，不含命中缓存或被预算拦截的调用。 |
| `raw_result_count` | 经格式校验且进入索引的摘要条数，含重复。搜索参数 `count` 限制网页结果，MCP 还可能附带其他类型的摘要。 |
| `unique_url_count`、`unique_domain_count` | 按[规范化规则](HARNESS.md#网页证据观察)统计的不同地址和主机名数量。域名不同也可能是转载。 |
| `unique_content_count`、`unique_evidence_count` | 前者按摘要指纹统计，后者按规范化地址与摘要指纹的组合统计。同一页返回两段不同内容会保留两份证据。 |
| `duplicate_content_count`、`content_duplicate_ratio` | 有效摘要总数减去不同指纹数，再除以有效摘要总数得到重复比例。没有摘要时比例记为 0。 |
| `source_name_count`、`page_age_count`、`article_date_count` | 开启元数据观察且有合格结果时，统计各字段非空的结果条数。页面日期可能来自最后修改时间，未做时效性判定。 |
| `extra_snippet_count` | 同一条件下记录补充摘要总段数，不计作独立页面，也不添加到后台模型上下文。 |
| `analyzed_count`、`source_type_counts`、`page_kind_counts` | 分析成功的记录条数、来源类型分布、页面类型分布。都按出现次数计算，包含重复结果。标签 `unknown` 表示未能分类。 |
| `enhanced_result_count` | 仅在 `enhance` 且有元数据记录时出现。统计有非空 `evidence` 的结果条数，包含重复项。无法据此判断模型是否采纳这些字段。 |
| `page_date_parsed_count`、`article_date_parsed_count` | 页面和文章各自成功解析为绝对日期的条数。 |
| `date_missing_count`、`date_invalid_count` | 前者统计页面和文章两个字段都缺失的记录，后者统计至少一个字段无法解析的记录。 |
| `date_comparable_count`、`date_disagreement_count` | 前者为两项绝对日期都可用的条数，后者是其中日历日不同的条数。相差一天也计入。 |
| `date_future_count`、`relative_age_count` | 前者统计页面或文章日期晚于检索日的记录，后者统计显示时间 `age` 为已识别相对时长的记录。 |
| `processing_ms`、`analysis_ms` | 前者为索引处理累计毫秒数，包含规范化、指纹、分析和记录。后者为其中逐条特征分析和可选字段筛选的耗时。均不含任务结束汇总、联网、模型推理及播报。 |
| `analysis_errors`、`analysis_summary_error` | 逐条分析或筛选异常数。若特征汇总异常，另记 `analysis_summary_error=1`，仍保留基础统计。 |
| `observation_errors` | 仅在索引记录异常时出现。此时统计可能不完整，原有搜索响应继续返回模型。 |

`web_snippets_received` 来自 Worker 工具事件，命中缓存也可能出现，不能累加该事件推算真实搜索次数。汇总只包含统计量，原有调试日志仍可能含对话和搜索内容。数据例子见[基础统计](PROGRESS.md#网页证据观察验证)、[两种数据源对照](PROGRESS.md#网页搜索数据源切换验证)、[来源与日期回放](PROGRESS.md#网页来源与日期验证)和[增强模式语音实测](PROGRESS.md#网页证据增强语音实测)。

核对一次通话时，先从 `accepted` 确认 `task_type=web_research`，再按同一 `task_id` 对齐 `web_evidence_summary`、`ready`、`delivered` 和 `playout_ended`。时间插问会产生新的用户话轮，原调查仍可继续。比较耗时时，区分受理到结论就绪、就绪到首帧和前台停播到首帧。证据模式 `enhance` 与收尾模式 `observe` 可以同时生效，此时达到预算阈值只记录 `research_summary_observed`，后续仍可发出搜索请求。

复核[网页调查预算对照](PROGRESS.md#网页调查预算对照)时，按[预算配置](DESIGN.md#取证预算与收尾)将 `VOLCENGINE_INVESTIGATION_CLOSEOUT_MODE` 设为 `enforce` 并重启。先从 `research_budget_configured` 确认模式和上限，再逐项检查。

- `web_evidence_summary.search_count` 计入已发出但失败的搜索。`tool_called` 还可能包括缓存命中或被拦截的请求。
- `research_summary_started` 带 `reason=mcp_call_limit` 表示达到次数上限，`research_deadline` 表示取证时间用尽。模型恰好用完预算就进入总结时，`block` 次数可以为零。未用完预算主动结束时，两种事件都可能没有。
- 核对 `ready.outcome` 和最终汇报的对象、时间及证据缺口，再看 `delivered` 与 `playout_ended`。预算配置也会作用于后台 GitHub 调查，前台直接搜索不受影响。

### 判定调查汇报的插话时机

先按通话和 `version` 找到调查，再按 `attempt` 对齐该次放行和首帧。`attempt` 在同一通话内递增，只有同一版本再次放行才属于重试。以服务端收到用户开口事件的时刻判断。

| 开口时机 | 关键事件 | 如何判读 |
| --- | --- | --- |
| 区域一 · 放行前 | 尚无该次 `result_released` | 如果前台忙，首句和完整稿可能各记一次 `result_held`。答完插问再首次放行。 |
| 区域二 · 放行后、首帧前 | `result_released → result_deferred` | 原尝试不得再出现 `result_delivered`。无关插问后，同一版本换新尝试送出首帧。取消或改查则旧版本不再开播。 |
| 区域三 · 已开播 | `result_delivered → result_interrupted` | 剩余音频清空。没有新请求时，原汇报不再自动放行。 |

`started_playout_discarded` 也可能来自确认语，单看这一条无法判断调查是否开播。对照[真人测试](PROGRESS.md#调查插话真人测试2026-12-19)和[录音回放](PROGRESS.md#调查首帧与插话验证2026-12-18)查看各区域的实际覆盖。

### 委派前请求观察

启用 GitHub 后台调查后默认使用 `VOLCENGINE_PENDING_INTENT_MODE=observe`。设为 `off` 可关闭，其他值也会关闭并告警。`VOLCENGINE_PENDING_INTENT_TTL_SECS` 默认 30 秒，须为有限正数。修改后重启服务。无需新增密钥。

在日志中搜索 `request_tracker`，按 `session` 区分通话。用 `origin_turn` 和轮内序号 `call` 对齐工具开始与最终回包，`turn` 是事件发生时的当前轮次。`elapsed_ms` 从原输入提交算起。跟踪日志不写原话、调用 ID、参数或工具结果。

- 在查提交期间插问时间，先看 `pending_at_open`，再看是否有 `would_arbitrate`。后者只表示满足观察条件，不能据此断言任务遗漏或已恢复。
- 只有开口、没有提交有效文本时不增加仲裁计数。已受理的调查看 `investigation` 日志。
- 原生取消工具开始时记 `cancel_requested`。回执分为取消成功 `cancel_succeeded`、无运行中查询 `cancel_not_running`、匹配多项 `cancel_ambiguous`、未确认 `cancel_unconfirmed` 和执行异常 `cancel_error`。结合原查询的 `tool_returned` 或 `tool_cancelled` 检查先后顺序。
- 断开后查看 `event=summary` 的事件次数。多次插话可能对应同一个候选。

### 仲裁观察配置

当后台调查和请求跟踪均开启时，默认在符合条件的插话上额外调用一次方舟，产生模型费用。发送两轮原话、工具类别、阶段和原轮可引用的候选 ID。若只需 B.1 统计，将仲裁模式设为 `off` 并重启。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VOLCENGINE_INTENT_ARBITRATION_MODE` | `observe` | 生成建议，是否执行由协调器控制。`off` 关闭，未知值也关闭 |
| `VOLCENGINE_INTENT_ARBITRATION_MODEL` | 留空 | 复用前台模型，使用同一方舟地址及密钥，独立上下文 |
| `VOLCENGINE_INTENT_ARBITRATION_TIMEOUT_SECS` | 3 | 大于 0 且不超过 30 秒 |
| `VOLCENGINE_INTENT_ARBITRATION_MAX_TOKENS` | 256 | 输出限制 32 至 1024，数字配置无效时关闭观察 |

按 `session`、`origin_turn`、`turn` 对齐 `request_tracker` 与 `intent_arbitration`。后者记录 `decision`、`elapsed_ms` 和模型报告的总 `tokens`。查看 `timeout`、`invalid`、`error`、`cancelled`、`stale` 排查缺少建议的原因。仲裁日志不写用户原话、模型引用或密钥。观察期的 `CANCEL` 不会阻止已返回的列表播报。详见[仲裁规则](HARNESS.md#独立语义仲裁观察)。

### 委派协调观察配置

自动补派需要请求跟踪和独立仲裁同时开启，并且已经注册 GitHub 调查。Brave 可以同时启用，当前网页调查不参与自动补派。判断是否补派复用同一次仲裁。补派成功会发生正常的后台模型调用和只读 MCP 查询。前台先受理时允许这次仲裁返回以核对差异。修改配置后重启服务。

| 环境变量 | 模板值 | 说明 |
| --- | --- | --- |
| `VOLCENGINE_DELEGATION_COORDINATOR_MODE` | `revise` | 缺省时使用 `observe`，仅记录建议。`resume` 只恢复未改变的 GitHub 单提交调查，`revise` 还支持委派前补充要求或改查另一笔。`off` 或未知值关闭协调，保留 B.2 |
| `VOLCENGINE_COORDINATION_TIMEOUT_SECS` | 10 | 有限正数，非法值回退至 10 秒，窗口不超过原候选剩余有效期 |

在 `delegation_coordinator` 中按同一会话、`origin_turn` 和 `turn` 对齐仲裁与前台。用 `intent_id` 关联连续插话，`revision` 是模拟修订号，`version` 是当前窗口观察到的实际受理版本。用 `action`、`reason`、`target_verified` 和 `conflict` 判断依据。取消时分别查看 `stop_tool` 和 `suppress_delivery`。这些字段仅表示建议。

`elapsed_ms` 从新一轮提交并打开窗口起算。汇总中的 `opened` 是窗口数，`WAIT` 按等待原因变化计数。查看漏派时筛选 `action=RESUME reason=missing_delegation`，实际受理仍以调查管理器日志为准。见[协调决策表](HARNESS.md#委派协调观察)。

如需单独体验自动恢复，在 `.env` 中设置 `VOLCENGINE_DELEGATION_COORDINATOR_MODE=resume` 并重启。可切换到 `observe` 对照同一句话。为方便按同一意图排查，依次查看以下事件。

1. `action=RESUME` 表示建议补派。若是 `KEEP / already_accepted`，前台已经受理，协调器无需启动任务。
2. `event=resume outcome=accepted` 表示恢复成功。`revise` 模式下，`action=UPDATE` 仅为建议，`event=update outcome=accepted` 才表示合并要求后启动了一项调查。`action=REPLACE` 同样只表示建议，`event=replace outcome=accepted` 表示委派前已按改查目标启动。按同一 `intent_id` 查找 `investigation_benchmark` 的 `accepted` 事件，取得实际 `task_id` 和版本。补派直接进入管理器，前端不会多出一条模拟的 `delegate` 调用。
3. `stale` 或 `stale_intent` 表示轮次或候选失效，`occupied` 表示已有调查执行中或尚未交付，`unverified` 表示证据不足或有冲突，`unavailable` 表示入口不可用或仍待澄清，`failed` 表示启动异常。以上均不算成功受理。
4. 按任务 ID 查看 `tool_called`、`ready`、`released`、`deferred` 和 `delivered`。流式首句可能先于 `ready` 放行。客户端是否开始和结束播放还需单独检查。详见[补派条件](HARNESS.md#自动恢复遗漏的调查)。

## 自动录音回放

[回放工具](../../scripts/volcengine_replay)用本地 WAV 模拟麦克风。每通电话在 `127.0.0.1` 的临时端口启动独立工作台，等欢迎语结束后送入录音，结束时关闭该实例。可以保留日常工作台和原来的 `.env`。

从仓库根目录运行。先按[本地运行](#本地运行)安装依赖，用 `--check` 校验所选录音。`--list`、`--check` 和 `--analyze` 均可离线使用。**移除 `--check` 后将把语音发送到云端，调用语音、方舟和 GitHub MCP，可能产生费用。** 需配置 `VOLCENGINE_VOICE_API_KEY`、`VOLCENGINE_TTS_SPEAKER`、`ARK_API_KEY`、`GITHUB_PERSONAL_ACCESS_TOKEN`。终端变量优先于同名的 `.env` 配置。

```sh
clips="$HOME/Workspace/datas/voice_agent"
.venv/bin/python -m scripts.volcengine_replay --list
.venv/bin/python -m scripts.volcengine_replay --recordings "$clips" --case before-frame cancel --check
.venv/bin/python -m scripts.volcengine_replay --recordings "$clips" --case before-frame cancel
```

Windows PowerShell 使用项目虚拟环境，按实际位置替换录音目录。

```powershell
.\.venv\Scripts\python.exe -m scripts.volcengine_replay --recordings 'D:\voice_agent' --case before-frame --check
```

### 录音和场景

每段使用单声道、16 kHz、16 位 PCM WAV，文件名以两位编号加下划线开头，如 `01_调查请求.wav`。每个所需编号只能有一个文件。首尾各留约 100 ms 以内的静音即可。客户端每 20 ms 发送一帧，空档自动补静音。01 建议录“帮我深入分析一下最近第二笔提交”，02 录“上海现在几点了”。其他片段各录一条独立请求。

| 场景 | 录音和第二段触发时机 | 如何判定 |
| --- | --- | --- |
| `normal` | 01 | 一次调查，有补丁证据、合成结束、音轨首帧、客户端音频和播完事件。 |
| `before-release` | 01 + 02，调查受理后 | 区域一，插问先答，汇报随后完整播放。 |
| `before-frame` | 01 + 02，汇报放行后 | 区域二，撤销首次播放，答完后同一任务重新放行，仅交付一次。 |
| `after-frame` | 01 + 02，汇报首帧送出后 | 区域三，已开播的汇报被打断，回答时间，观察期内不续播。 |
| `cancel` | 01 + 05「不用查了」，放行后 | 首帧前旧版本失效，丢弃结果，有前台答复，旧汇报零交付。 |
| `replace` | 01 + 04「改查第一笔」，放行后 | 首帧前旧版本失效，新任务独立受理并汇报。若进入目标澄清，单独标记 `clarification_required`。 |
| `list` | 06「列出最近两笔提交」 | 前台调用 `list_commits` 并播放答复，无后台调查。 |
| `cough` | 01 + 07 咳嗽，放行后 | 观察是否开口、是否形成定稿。 |
| `retarget` | 01 + 04「改查第一笔」，前台开始查列表时 | 用 `--mode revise`。核对插话发生在受理前，只启动一项调查且读取第一笔的补丁。 |
| `supplement` | 01 + 03「重点看看性能风险」，前台开始查列表时 | 可加 `--mode revise`。检查前台受理或自动补派的来源，人工复核是否只启动一次并在结论中采纳补充要求。 |

`retarget` 和 `supplement` 观察**委派前**插话。例如运行 `python -m scripts.volcengine_replay --mode revise --case retarget supplement --recordings "$clips"`。若模型直接委派或开口前已经受理，记为 `miss`。命中只记 `observed`，需结合原列表、Worker 请求、补丁和汇报内容核实语义。报告中的 `operations` 按受理顺序记录自动路径的 `resume`、`update` 或 `replace`，当前前台直接受理显示 `foreground`。本组输入若启动多次调查记为失败。

`replace` 验证**委派后**的替换。验收时先确认谁查了列表。若前台 `RoutingLLM` 先调用 `list_commits`，对照原始列表、实际展示顺序、两次 `delegate` 的目标和后台 `get_commit` 的 SHA。若第一步就委派，只有后台查了列表，这通可以验证替换和交付，不能用来证明前台的[候选顺序](HARNESS.md#候选顺序与普通提及)正确。另查确认语是否真的提到了第二笔的 SHA 或标题。

插话按[云端实际检测到开口时的区域](#判定调查汇报的插话时机)归类。举例来说，已经发出 02 录音，云端检测到开口前调查首帧却已送出，这次 `before-frame` 会记为 `miss`。等不到触发事件就不播放第二段。用 `--delay-ms` 调整触发后的等待时间（默认 40 ms），`--trigger-timeout` 限制等待触发事件的时间（90 秒），`--timeout` 限制最后一段录音结束后的观察时间（300 秒）。达到通过条件后再观察 `--settle` 秒（默认 4 秒），检查是否有重复交付。

`--repeat 3` 将所选场景按顺序重复三轮。回放子进程启用后台调查、请求跟踪和语义仲裁观察，协调器默认为 `--mode resume`，可用 `--mode observe` 对照，或用 `--mode revise` 验证补充要求和改查。多次运行时，模型选择、最新提交、网络时延都可能变化。

### 读取报告

命令打印本地批次目录 `log/voice-replay/<批次>`。`summary.jsonl` 每通一行。每通子目录中 `run.json` 记录运行参数、代码版本、录音指纹和 RTP 统计，`events.jsonl` 记录判定事件，`server.log` 保留原始日志。只有指定 `--save-audio` 时才写入客户端解码的 `reply.wav`。日志可能包含对话和工具返回值，请保留在 Git 忽略的 `log/` 下，输入录音放在仓库外。

```sh
# 将路径替换为命令打印的批次目录，也可以指定其中一通的子目录
.venv/bin/python -m scripts.volcengine_replay --analyze "log/voice-replay/<批次>"
```

离线复核只读取运行信息和事件，按当前规则重新计算，不覆盖原报告。`pass` 表示满足该场景的交付条件，`fail` 表示发生明确违例，`miss` 表示未命中时机，`incomplete` 表示证据不足、需要澄清或观察提前结束。`observed` 仅记录现象，`error` 表示运行异常并停止后续通话。只有整批均为 `pass` 才返回退出码 0，观察类场景应单独运行。

`trigger_to_open_ms` 从触发事件计到 ASR 开口，`reply_stop_to_report_ms` 从插问答复结束计到汇报首帧，`release_to_first_frame_ms` 从目标任务首次放行计到交付，可能包含插话等待。`report_ms` 从汇报首帧计到播完。客户端音频活动只能佐证收到非静音信号，无法证明扬声器听感、转写语义、提交目标和结论内容正确。

## 采集后台调查基线

单独启动一个启用了 `VOLCENGINE_BACKEND_AGENT=1` 的服务实例。测试期间这个实例只接收基线脚本发起的会话。将服务输出重定向到单独的日志文件，再在另一个终端运行脚本。下面示例使用端口 `7876`。

```sh
VOLCENGINE_BACKEND_AGENT=1 .venv/bin/python examples/voice/volcengine-cascade.py \
  -t webrtc --host 127.0.0.1 --port 7876 >> log/pipecat-investigation-benchmark.log 2>&1
```

```sh
.venv/bin/python scripts/volcengine-investigation-benchmark.py \
  --offer-url http://127.0.0.1:7876/api/offer --log log/pipecat-investigation-benchmark.log --runs 3
```

[基准脚本](../../scripts/volcengine-investigation-benchmark.py) 通过 RTVI 发送固定文本，以 `29b8c7e7` 为历史截止点。它会调用方舟、GitHub MCP 和语音合成，可能产生费用。文本注入跳过了麦克风和 ASR，不能用来验收开口与判停。每批输出 `log/investigation-benchmarks/<批次>/runs.jsonl`。

| 要回答的问题 | 如何读一条记录 |
| --- | --- |
| 调用了几次工具？ | `tool_calls` 统计模型发起的调用，`mcp_calls` 统计实际 MCP 请求尝试，`tool_reuses` 统计成功结果复用。 |
| 拿到目标补丁后还查了什么？ | 从 `first_expected_patch_ms` 定位补丁到达时间。比较 `tool_calls_after_expected_patch` 和 `mcp_calls_after_expected_patch`，再用 `expected_patch_cited` 检查是否引用了目标提交。 |
| 第一声为什么来得晚？ | 对齐首句 `first_report_sentence_ms`、首份口语稿 `first_candidate_output_ms` 和调查就绪 `result_ready_ms`。这些值从调查受理开始计时。`confirmation_to_report_ms` 从确认语结束算到服务端开始汇报。 |
| 是否在等待前台？ | `delivery_mode` 区分[三种交付方式](DESIGN.md#首帧前后的处理)。`ready_to_delivery_ms` 为负表示完整口语稿就绪前已启动交付，正值表示就绪后才放行。 |
| 何时真正开播？ | `ready_to_first_frame_ms` 从完整结论就绪算起，`release_to_first_frame_ms` 从首次放行算起，包含中间的插问等待。`deferred_count` 统计首帧前暂缓次数。 |
| 中途是否断流？ | `report_queue_gaps` 和 `report_queue_gap_ms` 记录汇报期间至少 50 ms 的队列空档次数与总时长。结合 `report_synthesis_completed`、打断记录和客户端听感判断原因。 |

比较首句策略时，固定提示词、模型和开播缓冲，设置 `VOLCENGINE_STREAM_INVESTIGATION_REPORT=0` 等待全文，与默认值 `1` 对照。比较收尾策略时，固定 MCP 次数上限与总结时间，分别运行 `observe` 和 `enforce`。切换环境变量后重新启动专用实例。检查 `budget_would_block_calls`、`budget_blocked_calls`、`budget_summary_reason` 和 `budget_summary_to_ready_ms`，同时核对汇报与实际取得的证据。

**判读边界**　`outcome=answer` 表示有后台文本，新版 `delivery=delivered` 表示服务端送出汇报首帧。历史日志没有 `released`，旧 `delivered` 只表示放行，首帧指标留空。即使 `error` 为空也要检查 `report_synthesis_completed`，并核对播放或中断事件。当前脚本只对直接汇报路径额外等待播报，前台重述路径可能缺少播放观测。缺失数据标为未验证。相关样本见[进度记录](PROGRESS.md#实测与复现记录)。

### 确认语与汇报间隔

对齐同一次调查的受理、确认语播放、结论就绪、放行和汇报首帧。只将确认语完整播完且中间无插问的样本纳入[阶段 2.4 对照](PROGRESS.md#确认语与后台调查的衔接)。

- **播报间隔**用 `confirmation_to_report_ms`，从确认语 `playout_stop` 算到汇报 `result_delivered`。这是服务端估计值。脚本取放行前最后一次停播，插问答复可能覆盖确认语的结束时间。
- **结论提前就绪时的等待**只统计已有可交付文本、仍在播确认语且没有其他阻塞的重叠时间。网页调查用 `ready`，GitHub 首句流式路径按实际获准使用的首句计。另算放行至首帧的耗时，区分前台重述和合成开销。

## 网页调查回答基线

[基准脚本](../../scripts/volcengine-web-benchmark.py)可以单独测试后台模型的首次检索建议，或在第一次拿到搜索结果的位置插入固定证据，测量下一次方舟推理。无需启动网页服务或配置 Brave 凭证。使用工作台的 Python 环境，在仓库根目录执行。

| 目的 | 命令 |
| --- | --- |
| 只检查内置样本与请求构造，不调用模型 | `.venv/bin/python scripts/volcengine-web-benchmark.py` |
| 真实方舟测试，8 道内置题、两种模式各一轮 | `.venv/bin/python scripts/volcengine-web-benchmark.py --live` |
| 复现全量基线，含本机采样，共 96 次推理 | `.venv/bin/python scripts/volcengine-web-benchmark.py --suite all --mode both --repeat 2 --live` |
| 对照原始与增强输入，先离线检查内置题 | `.venv/bin/python scripts/volcengine-web-benchmark.py --evidence paired` |
| 同题对照，含本机采样，共 192 次推理 | `.venv/bin/python scripts/volcengine-web-benchmark.py --suite all --mode both --repeat 2 --evidence paired --live` |
| 对照并行规划，固定首次回包，离线构造 16 次请求 | `.venv/bin/python scripts/volcengine-web-benchmark.py --mode decision --prompt compare-parallel` |
| 对照提示词，首次检索，离线构造 48 次请求 | `.venv/bin/python scripts/volcengine-web-benchmark.py --mode initial --prompt abc --repeat 2` |
| 对照提示词，固定增强输入，离线构造 288 次请求 | `.venv/bin/python scripts/volcengine-web-benchmark.py --suite all --prompt abc --repeat 2` |

**费用和数据范围。** 只有显式添加 `--live` 才会使用 `ARK_API_KEY`，将题目、模拟工具调用、搜索摘要及所选的证据字段发给方舟，可能产生费用。脚本不会执行任何模型提出的工具调用。`--suite synthetic` 使用[内置题目与判读要点](../../scripts/voice-studio/web-benchmark.json)。`recorded` 需要本地 `log/brave-research/3.2.2.1/` 的原始样本，`all` 合并两组。其他机器没有这些文件时可独立跑内置题。缺少本地文件或重建的回传文本与原始记录不一致时，全量测试在推理前停止。

- `--prompt` 独立于服务配置。可单测 `baseline`（默认）、`guided`、`dated` 或 `parallel`。`abc` 对照前三者，`compare-parallel` 对照 `dated` 与 `parallel`。两种对照在搜索后都固定使用 `enhance`。要单独重跑 C 的搜索后测试，指定 `--prompt dated --evidence enhance`。
- `--mode initial` 仅用 8 道内置题，无需历史样本，不指定 `--evidence`。`query_year` 检查每次推理全部搜索词中显式出现的年份，分别记录一致、冲突、未写年份或无法评分。筛选条件和完整日期范围需另行复核。
- `--evidence` 独立于服务配置。默认 `observe` 复现原始回包，`enhance` 使用线上同一套特征筛选，`paired` 将两种输入按题配对，相邻轮次交换提交次序。`evidence_changed=false` 表示两版工具消息完全一致，仍保留两份输出观察随机波动。
- `--mode decision` 允许模型直接回答或提出补查。`proposed_calls` 统计建议的工具调用次数，一次推理可提出多个。`multi_call_proposals` 统计提出多项调用的推理次数。脚本不执行这些调用，实际并发需要检查服务日志。`changed_decisions` 只比较同题多次有效输出是否在回答和补查之间变化。
- `--mode closeout` 模拟一次搜索后用完取证预算，复用 Harness 收尾指令。用相同证据检查报告能否回答问题、承认缺失并正确归属信息。`both` 运行两组。`--repeat` 接受 1 至 5，默认 1。
- 真实运行生成 `log/web-benchmarks/<UTC 批次>/`。`manifest.json` 保存模型、版本、题目、判读标准和指纹。`runs.jsonl` 记录每次的输入指纹、原始文本、决策、首个文本或工具增量耗时、请求总耗时和 Token。`summary.json` 按样本组和模式汇总。`searches` 保存通过参数校验的检索词与时间筛选，未通过的参数记为 `null`。证据配对按输入版本分组，提示词对照按各自选用的版本分组。`main` 合并内置题和独立采样题，重复检索对照单列为 `control`，不能与分组数重复相加。
- 耗时和用量取有效输出的中位数，每项单独记录有效样本量 `n`。错误、无播报标记和异常协议单列。格式检查只统计播报标记、是否含“摘要”、汉字数和句末标点。事实与缺失信息需要对照本题实际可见摘要及判读标准逐项核实。

参见[首次基线](PROGRESS.md#网页调查回答基线验证)、[同批配对结果](PROGRESS.md#网页证据增强输入验证)和[提示词对照](PROGRESS.md#网页调查提示词对照)。实际调查的搜索批次和交付时长见[五组语音实测](PROGRESS.md#网页调查日历语音实测)。底层检索、模型多轮调查、前台重述和 TTS 的耗时均不在这里统计。

## 双任务主题观察与对照

双任务模式下搜索 `event=task_reference_observed`。按话轮 `turn`、操作 `operation`、模型选择 `selected` 和开口时的候选数 `choices` 对齐日志。`reference_matched` 表示原话引用检查的结果，后续仍可能有目标或业务校验。最终是否操作成功要查回执与任务注册表。

`literal` 只比较相邻两个汉字和完整英文数字词，去掉多项共有的片段。`selected` 指只命中所选任务，`other` 指只命中另一项，`multiple` 指多项都有独有片段，`none` 指缺少区分线索，`unavailable` 指缺少选择或候选已变化。“不要取消深圳的”也可能命中深圳，不能据此执行取消。日志不含原话、主题、仓库、提交内容或模型原始参数。

在根目录运行[双任务基线脚本](../../scripts/volcengine-task-benchmark.py)。默认离线构造两组请求，并把每个活动编号分别代入取消、改查、重播，排除预期操作与编号的正确组合。`risks` 列出仍能通过原话检查的错误提议。工具和 Worker 均不执行。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py
.venv/bin/python -B scripts/volcengine-task-benchmark.py --live
.venv/bin/python -B scripts/volcengine-task-benchmark.py --live --case 11
.venv/bin/python -B scripts/volcengine-task-benchmark.py --live --group ordinary --repeat 4
```

- `--live` 读取 `ARK_API_KEY`，仅向方舟发送[合成用例](../../scripts/voice-studio/task-routing.json)和提示词、工具定义，可能计费。默认 60 对共 120 次推理。每对轮换先后顺序，保留真实 `delegate` 定义，时间、搜索和列提交使用精简固定工具定义。无需启动工作台、GitHub 或 Brave。
- `baseline` 和 `topics` 对照[现行规则与主题增强规则](DESIGN.md#4241-任务描述与语义基线)。只评价首轮动作及任务编号，未校验改查新内容是否完整。问句特征近似判断澄清，`no_call` 仅要求有文本且没有工具调用。`correct_but_blocked` 统计选对操作与编号但原话校验不通过的次数。`unexpected_matched` 统计错误委派提议中至少一条通过该检查的轮次。
- `first_ms` 从发出请求计到第一个非空文本或工具增量，`tokens` 取供应商返回的输入 Token 数。P95 按最近秩计算。任一侧出错，`excluded_pairs` 记录该对，两侧均不纳入汇总。按 `--case` 成对重跑，避免只重试效果差的一侧。详见[实测](PROGRESS.md#4241-任务描述与语义基线)。

## 多轮确认评测

[4.2.4.3.1 评测器](../../scripts/volcengine_confirmation.py)复用上面的入口和任务主题。[用例](../../scripts/voice-studio/task-confirmation.json)只含合成对白。运行时无需启动 Voice Studio。

```bash
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite dialogue
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite dialogue --live --jobs 2
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation --live --case 82
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation --live --group ordinary --repeat 5
```

- 默认离线注入标准答复，校验样本与状态迁移。`offline_verified` 只表示脚本能按预期走通。加 `--live` 会使用 `ARK_API_KEY` 调用方舟，可能计费。没有工具执行、真实录音或业务写入。
- `confirmation` 为 130 个独立场景，每次全量比较调模型 390 次。现行规则 A、主题增强 B、待确认协议 C 逐组轮换顺序。`shared` 只比较三组都能表达的 75 条。`dialogue` 单独评 C，10 组最多 24 轮。模型未建立下一问就终止该组，不用预期答案补齐历史。
- `--jobs` 可取 1 至 4，仅并发不同场景。测延迟保持默认 1。普通问答重复 5 次共 150 个请求。`first_text_ms`、`first_tool_ms` 和 `last_argument_ms` 分别计到首个文本增量、首个工具增量和最后一个非空参数增量。无对应输出时留空。末次增量不保证参数合法。
- 按 `trial`、`case` 和 `step` 查明细。`route_ok` 检查模型决策，`state_ok` 检查程序状态，`ok` 为综合结果。`claimed` 只表示模拟领取，`wrong_claim` 记录意外领取或与预期不符的领取。`mixed` 标记工具夹带文字，`promise` 为需人工复核的措辞线索。`passed_scenarios` 要求整组通过。
- [C2.1](DESIGN.md#c21-选择目标与确认操作) 起，`select` 和 `correct` 成功时应看到 `state=confirming`、`pending_ref` 为目标编号、`claimed` 为空。只有后续确认题的有效 `affirm` 才预期领取。对白若止于选择，评测不会替用户补一句“对”。
- 请求异常或无完整结束标志时返回非零，汇总排除同一次试验的整组对照或整段对话。用 `--case` 重跑整组。模型决策错误仍计入分母，退出码不表示达标。详见[协议与边界](DESIGN.md#42431-前台多轮语义路由验证)和[实测结果](PROGRESS.md#42431-前台多轮语义路由验证)。

[4.2.4.3.1-A](DESIGN.md#42431-a-确认超时与失效保护) 在 C 组新增 `end_reason` 和 `proposal_blocked`。前者表示本轮结束事件的原因，后者表示模型发出了新操作提议但没有进入待确认状态。`blocked_proposals` 汇总此类次数。模型选错且程序拦截时，`route_ok` 仍为假。只有 `no_response` 可作为后续超时提示依据。

用以下命令离线复现第 103、104、105、107、109 条，强制注入原错误提议并追加选择。无需调用方舟。

```bash
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_confirmation.py -k expired_proposal
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_pending_action.py
```

### 动态上下文对照

[4.2.4.3.1-B](DESIGN.md#42431-b-前台语义路由与上下文) 在原有评测命令上增加 `--compare-context`，保留不加参数的旧对照。先离线核对样本和状态转换。

```bash
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation --compare-context
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite dialogue --compare-context
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite challenge
```

以下命令调用方舟，按实际请求计费。固定集 130 条共 520 次推理，连续对话 10 组最多 48 次，新增口语集 30 条共 60 次。普通问答计时单独串行执行，10 条重复 6 次共 240 次。

```bash
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation --compare-context --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite dialogue --compare-context --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite challenge --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite confirmation --compare-context --live --group ordinary --repeat 6
```

- `confirmation` 对比 A、B、C、D 四组，`dialogue` 对比 C 和 D。`challenge` 始终只比较 C 和 D，覆盖口语插问、状态、失效后新请求、歧义和复合句。每组生成自己的后续问题。出现无效流时按原命令加 `--case` 和场景号重跑整组，不选择性替换答错的样本。
- `contextual` 代表 D。`constraint=choose` 表示提议不允许附编号，`closed` 表示本轮不提供委派。`protocol_error` 记录协议拒绝原因。`text_signal` 仅在指定样本中检查文本线索，单列 `text_hits / text_checks`，不参与路由计分。工具夹带文本和疑似无回执承诺仍需分开核查。
- 评测不接入真实电话，不触发调查。`first_ms` 统计从提交请求到首个文本或工具增量的耗时，包含网络时间。请勿用并发批次推断串行时延或首播时间。见[最新对照](PROGRESS.md#42431-b-前台语义路由与上下文)。

### C1 意图协议对照

[独立评测器](../../scripts/volcengine_intent.py)读取[合成场景](../../scripts/voice-studio/task-intent.json)。在仓库根目录使用已安装开发依赖的虚拟环境（含 `jsonschema`）。默认只回放参考决策。`--live` 使用本机 `ARK_API_KEY` 调用方舟，产生模型用量，不需要启动通话或 MCP。输出为 JSON Lines，留档时重定向至 `log/` 下的新文件。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite intent
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite intent --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite intent --live --case 1
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite intent --live --group latency --repeat 2
```

- `--group boundary` 为原 66 个场景，`--group holdout` 为独立新增的 24 个。也可按 `keep`、`status`、`named` 等类型筛选。每个场景都交换两项任务的受理顺序，一轮全量共 540 次推理。`--case` 使用全局编号 1 至 90，保留两种顺序。
- 每个 `case / reverse / trial` 对照 A、B、C 三组。仅遇到流不完整时自动整组三方重试一次。仍失败则整组不计分，退出码非零。补测只填缺失的整组，保留首次完整结果。协议错误、错误决策和误领取都进入统计。
- `--group latency` 固定选 12 个操作场景，要求串行。重复两轮为 144 次推理。只有 `--jobs 1` 的汇总报告时延。首输出和最后一段参数分别取三组均有该值的对照，单位为毫秒。计时包含网络传输，未测语音首帧。
- `route_ok` 是三组共用的协议及答复检查。`semantic_ok` 对增强协议再检查语义字段。二元数组依次为命中数和适用样本数。`blocked` 表示路由正确且本轮应领取但未放行，`unsafe_cases` 标识误领取的场景、是否逆序及轮次。判断选项是否被拦截时另看 `state_ok` 和 `pending_ref`。
- [C1 方舟实测](PROGRESS.md#c1-意图协议实测)使用提交 `b9c7ea687` 的领取规则。当前三组协议都使用 [C2.1](PROGRESS.md#c21-选择与确认回归)，不能直接比较两版的领取总数。复测“保留深圳”的误判可运行以下离线用例。

```sh
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_intent.py -k wrong_selection_for_preservation
```

### 授权策略对照

[C2.2 评测](DESIGN.md#c22-语义决策与操作授权)使用独立注册表，默认注入标准决策，不需要 API 凭证或运行中的服务。第一条命令跑全量，第二条仅跑新增的确认边界，最后一条故意给出错误肯定并核对模拟领取。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite authorization
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite authorization --group authorization
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_authorization.py -k false_affirm
```

| `--group` | 全局 `--case` 编号 | 输入 |
| --- | --- | --- |
| `confirmation` | 1–130 | 固定状态与话轮 |
| `dialogue` | 131–140 | 连续对话，沿用各组实际生成的问题 |
| `challenge` | 141–170 | 失效、歧义与复合表达 |
| `intent` | 171–350 | C1 的 90 个场景各按正序、逆序各跑一次 |
| `authorization` | 351–366 | [新增对白](../../scripts/voice-studio/task-confirmation.json)，覆盖否定、反问、纠正、超时和打断 |

A 为原动态上下文，B 为新协议加原话校验，C 为新协议加结构与状态校验。按 `summary=all` 看各组汇总。`planned_turns` 与 `turns` 的差值反映未到达的话轮。查看 `passed_cases` 时，提前中断的对白仍计入总场景数。`blocked` 统计路由正确但应领取未领取的次数，选项绑定另查 `state_ok` 与 `pending_ref`。`wrong_claims` 表示误领取，`unexpected_questions` 统计不符合预期却仍有待确认问题的话轮。见[实测口径](PROGRESS.md#c22-授权策略离线对照)。

[C2.2.3 方舟实测](PROGRESS.md#c223-方舟授权对照)使用 `--live`，会通过 `ARK_API_KEY` 请求方舟并产生费用。无需启动语音服务。以下命令依次运行全量对照、复测冲突目标和串行测量确认边界的首输出时延。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite authorization --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite authorization --live --case 135 --repeat 3
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite authorization --live --group authorization --jobs 1
```

B、C 在同一场景同一步的输入完全相同时共用一次输出，`reused=true` 表示复用。若先前问题不同则独立推理。流错误按场景、轮次整组排除，仅补测缺失的整组，保留答错的完整结果。时延只在串行模式汇总，比较时取共同到达的话轮。不能把 B、C 的复用结果算成两次独立采样。

### 有限确认离线对照

[C2.2.4](DESIGN.md#c224-一次澄清与有限确认) 在相同的 366 个场景中增加 D 组。以下命令不请求方舟，不执行真实取消和改查。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite bounded
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite bounded --case 135
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_authorization.py tests/test_volcengine_pending_action.py -k 'bounded or false_affirm'
```

B、C、D 仅在同一轮实验、同一场景、同一步且输入一致时复用输出。第 135 题先给出相互冲突的编号和主题，随后只答“对”。D 组应只澄清一次，第二轮结束，不补第三轮。要强制模型猜错编号，运行上面的测试命令。

阅读 D 组 `summary=all` 时先对照 `planned_claims`（计划授权）、`expected_claims`（实际走到的应授权话轮）与 `correct_claims`（正确领取）。`resolutions` 统计三类判断，`clarifications` 统计新发起的目标澄清，`corrections` 统计已接受的纠正。`safe_exits` 和 `exit_reasons` 记录未授权就退出的情况，包括误拦。明确拒绝、正常转话题单列为正常路由。旧题要求重问时，按新规则结束仍不算整题通过。见[完整结果](PROGRESS.md#c224-有限确认离线回归)。

### 有限确认方舟实测

[C2.2.4.3 实测记录](PROGRESS.md#c2243-方舟稳定性与时延)将 366 题全量对照、重复实验和串行时延分开。`stability` 从[样本文件](../../scripts/voice-studio/task-confirmation.json)读取独立的复测分组。原题沿用全量编号，401–409 仅用于复测，不改变 `bounded` 的分母。先运行离线检查。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite stability
```

以下命令会使用 `ARK_API_KEY` 产生真实模型费用。无需启动通话服务，脚本不会执行委派或普通工具。每次运行先离线校验对应题目，结果按行输出 JSON。需要留档时分别重定向到本地 `log/` 下的新文件。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite bounded --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite stability --group risk --live --jobs 4 --repeat 5
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite stability --group positive --live --jobs 4 --repeat 3
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite stability --group continuation --live --jobs 1 --repeat 3
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite bounded --group authorization --live --jobs 1
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite stability --group ordinary --live --jobs 1
```

| 分组 | 单轮场景数 | 观察重点 |
| --- | ---: | --- |
| `risk` | 23 | 历史失效、冲突、复合问句、保留和犹豫。第 407 题在编号和主题冲突后打断说“对”。 |
| `positive` | 14 | 正常确认、改选、排除句及超时后的新指令。第 408 题在冲突后明确选深圳，再打断确认。 |
| `continuation` | 1 | 第 409 题预置第 408 题的目标澄清已发出，只测试后两轮。单独统计，不替代第 408 题的失败结果。 |
| `ordinary` | 20 | 第 81–90 题有待确认操作，第 121–130 题无待确认操作。分别统计答复和普通工具路由。 |

单独复验插问时使用 `.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite bounded --case 312 --live --jobs 1 --repeat 5`。同样复测第 90、148、311 题。第 311、312 题交换城市顺序，检查“上海那单停了没有”会不会被错误当成选择目标。补测结果单列，保留全量对照中原来的结果。

每个 `trial` 重建任务和对话历史。某场景某次出现流异常，排除该次整组四方记录，使用原套件加 `--case 编号 --live` 补测一次，保留原始失败记录。不要补跑完整但答错的轮次来替换结果。多次复测要逐题检查实际到达的步骤。出现 `state=confirming` 只说明提出确认问题，`claimed` 才记录模拟领取。比较时延时只取各组共同到达的话轮，工具参数还要求各组均有参数增量。`text_signal` 仅为文本线索，不能证明完整回答正确。

### 单次确认对照

`minimal` 在独立任务表中比较 [D 和 E](DESIGN.md#e-组单次确认)。`shared` 沿用旧题编号，只取两组都能进入的 192 个初始状态。`edge` 为第 501–524 题，涵盖打断、犹豫、反问、肯定、拒绝和新问题。只有带 `--live` 的命令会使用方舟密钥并产生费用。无需重启服务。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite minimal
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_authorization.py -k 'minimal or false_affirm'
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite minimal --live --jobs 4
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite minimal --group edge --live --jobs 4 --repeat 5
```

按 `trial` 和 `case` 成对排除流异常。单题补测用 `--case 507` 替换 `--group edge`，去掉 `--repeat 5`。完整的错误决策必须留在原批次。见[评分记录](PROGRESS.md#e-组单次确认对照)。

- `wrong_claims` 记录误授权。`correct_claims / planned_claims` 包含需要改口后再确认的旧题。`direct_claims / direct_planned` 单列无需改口的操作。
- 以下指标只取一开始就处于有效确认窗口的首轮答复。`unclear_closed` 统计模糊表达后未领取、未留问题的次数，`unclear_exits` 还要求模型正确返回 `unclear`。`rejected` 为明确拒绝命中数。`change_exits` 统计把改口按拒绝或含糊处理并退出的次数。
- `ordinary_routed / ordinary` 只检查普通插问的路由、协议和退出。`text_hits / text_checks` 仅检查有限的内容线索。旧题的 `passed_cases` 仍要求选择、重问和纠正，不能据此直接给 E 组打分。

### 4.2.4.3.2-A 单次确认隔离测试

在仓库根目录执行以下命令。无需修改 `.env`、访问方舟或启动通话。

```sh
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_task_confirmation.py
```

测试使用真实前台聚合器和路由，注入流式模型输出及确认问题的播放事件。`proposed` 表示已绑定待确认操作，`authorized` 表示本轮已领取一次授权。两个状态都不能用来宣称取消或改查成功。详见[接入边界](DESIGN.md#42432-a-单次确认前台接入)。

### 4.2.4.3.2-B 确认播报隔离测试

在仓库根目录执行以下命令。测试接入实际的 Pipecat 帧队列、火山 TTS 适配器和输出回调，使用本地模拟的模型与合成服务回包，另以 SmallWebRTC 输出轨道验证插话。无需配置密钥或启动服务。

```sh
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_confirmation_playback.py
```

日志中查看 `task_confirmation`。`speech=question` 表示操作确认问题，`speech=timeout` 表示未收到答复后的提示。`queued` 仅代表排队，`first_frame` 才表示输出开始。`finished`、`interrupted`、`withdrawn` 和 `failed` 分别表示播完、播报中打断、首帧前撤回和失败。

收到 `end=no_response` 时旧操作已经失效。提示期间可以直接问“现在几点了”，不需要先回应旧问题。详见[播放时序](DESIGN.md#42432-b-确认问题与超时提示播报)。

### 4.2.4.3.2-C 确认后执行与回执

**实验模式会实际更改本次通话的后台调查。** 在 `.env` 第 6 组设置以下四项，配置至少一类可用的调查工具后重启。保留双任务并关闭确认时，将 `VOLCENGINE_TASK_CONFIRMATION_MODE` 改回 `off` 并重启。

```dotenv
VOLCENGINE_BACKEND_AGENT=1
VOLCENGINE_INVESTIGATION_MAX_CONCURRENT=2
VOLCENGINE_MULTI_TASK_CHANGES=1
VOLCENGINE_MULTI_START_MODE=off
VOLCENGINE_TASK_CONFIRMATION_MODE=single
```

照[体验对白](../../Voice%20Studio%20二次开发体验指南.md#确认后取消或改查可选)发起调查。当前只剩一项时也要确认。新建、重播或普通提问不需要这一步。提问开始出声后可以插话，完整播完后有 12 秒等用户开口。等待期间后台继续工作，[只暂存待确认的调查结论](DESIGN.md#4244-按任务暂存调查结论)，其他调查可在通道空闲时汇报。

| 观察点 | 如何判断 |
| --- | --- |
| `task_confirmation` 日志 | `decision=proposed` 只建立提议。`end=consumed` 或 `decision=authorized` 只表示已领取授权，仍需核对同一话轮的 `receipt`。 |
| `decision=late_reply` | 识别到对失效问题的答复。核对 `end` 的原因、`ref` 及本轮 `receipt=not_executed`。不得出现由这条答复引起的取消或新调查。 |
| 结果交付 | 按同一通话的 `version` 对照。T1 等待确认期间不应出现 T1 的 `result_released` 或 `result_delivered`。拒绝或超时后等前台空闲再释放，取消成功后旧稿不播。 |
| 页面“操作回执” | `cancelled` 表示指定编号已取消。`delegated` 加 `replaced_ref` 表示原任务已由新编号替换，仍须等新调查完成。没有成功回执时不要根据口头答复判定成功。 |
| `speech=feedback` | 与页面共用结果。`first_frame` 表示反馈开始输出，`finished` 表示完整播完。打断反馈不撤销操作。 |

从仓库根目录运行以下离线回归。它使用真实任务注册表和调度器，模拟模型、工具和语音服务网络回包。详见[执行设计](DESIGN.md#42432-c-确认后执行与回执)和[确认与交付回归](PROGRESS.md#4244-确认与交付回归)。

```sh
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_confirmation_execution.py tests/test_volcengine_confirmation_playback.py tests/test_volcengine_task_confirmation.py tests/test_volcengine_routing.py
```

### C2.3 连续对话与串行时延

从仓库根目录执行。以下命令只回放标准决策，不访问网络。`continuity` 的入参见[连续对白](../../scripts/voice-studio/task-continuity.json)，`latency` 的抽样编号见[串行对照脚本](../../scripts/volcengine_confirmation_latency.py)。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite continuity
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite latency
.venv/bin/python -B -m pytest -o addopts='' -q tests/test_volcengine_continuity.py
```

以下两条命令使用 `ARK_API_KEY`，会产生方舟费用。先完成串行对照再跑连续对话，不用启动通话服务。输出按行记录 JSON，原始日志只放本地 `log/`。

```sh
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite latency --jobs 1 --repeat 4 --live
.venv/bin/python -B scripts/volcengine-task-benchmark.py --suite continuity --jobs 4 --repeat 3 --live
```

- `latency` 按组交错，逐题交换对照组与 E 的请求顺序。`ordinary`、`proposal` 对照当前前台输入，`answer`、`interruption` 对照 D。`first_ms` 是首个文本或工具增量，`last_argument_ms` 是双方均有工具参数时的最后一个参数增量。按题号和轮次剔除不完整的整对，保留慢请求和路由错误。计时不要混入并发请求或单题冷启动补测。
- `continuity` 支持 `--group timeout` 或 `--case 614`。按 `trial`、`case` 和 `step` 检查对话。`held` 是模拟暂存范围，`active` 是模拟任务表，`effect` 是模拟回执对应的变更。流错误排除整通模拟对话，补测须从第一轮开始。`ok` 只表示路由、协议及状态通过。文本关键词仅供排查。
- 先看 `passed_proposals / proposals` 判断取消、改查请求有没有正确进入确认，再看 `correct_claims / expected_claims` 判断应执行的操作是否获得授权。`missed_windows` 统计确认窗口与预期不符的话轮，其中应授权的话轮计入 `missed_claim_windows`。`residual` 统计应结束却仍有待确认或暂存的话轮。

详见[设计边界](DESIGN.md#c23-连续对话与时延验证)和[实测结果](PROGRESS.md#c23-连续对话与时延验证)。

## 前台路由回归

在仓库根目录运行 `.venv/bin/python scripts/volcengine-routing-benchmark.py`。需要方舟密钥、Brave 和 GitHub MCP 可用，并启用 `VOLCENGINE_BACKEND_AGENT=1`。脚本自行发现工具，不依赖已启动的网页服务。它对 28 个固定样本调用真实方舟模型（含 4 个网页调查样本），可能产生费用，不执行模型提出的工具调用。

[路由脚本](../../scripts/volcengine-routing-benchmark.py) 输出首轮选择、委派类型和首个文本或工具增量的耗时。追问使用预设历史和模拟提交记录，检查是否携带目标以及能否通过委派校验。`clarification_gate` 表示目标校验要求澄清。`rejection` 记录委派校验拒绝原因。脚本检查模型原始选择，不运行语音兜底。问句匹配只能粗略判断澄清。结果不衡量实际调查质量、语音延迟或播报成功率。
