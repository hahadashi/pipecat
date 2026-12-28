# 火山语音工作台 · 二次开发约定

本文件面向维护火山语音工作台的开发者和编码助手。Pipecat 通用开发规范见[仓库根目录 AGENTS.md](../../AGENTS.md)。本文件放在 `docs/voice-studio/`，编辑 `examples/`、`src/` 或 `tests/` 时，目录级指令发现机制可能不会自动加载它。交接相关任务时可直接引用本文件。

## 接手任务

1. 阅读 [PROGRESS.md](PROGRESS.md) 了解哪些行为已验证，哪些是待办。用 `git status --short` 和 `git log -1 --oneline` 区分当前工作区与已提交版本。分析实测日志时另查服务启动时间和对应代码版本。
2. 从 [DESIGN.md 的代码索引](DESIGN.md#本地代码入口) 找到负责该行为的组件。核对启动时的开关、模型、工具注册和本次通话实际路径。
3. 运行、日志和基准命令见 [README.md](README.md)。排查通话问题先对齐时间、会话和调查 ID，保留既有日志及本地未提交改动。

## 修改边界

| 涉及的行为 | 首选修改位置 | 需要保持的约定 |
| --- | --- | --- |
| 提示词、工具名单、服务组装、页面 | [examples/voice](../../examples/voice) 中的 `volcengine-*` 和 `volcengine_*` 文件 | 可选工具缺失时保留基本语音对话。GitHub 维持只读和前后台独立工具名单。 |
| 任务身份、执行、交付记录与历史 | [volcengine_investigation_registry.py](../../examples/voice/volcengine_investigation_registry.py) | 回调联合校验 ID 和版本。历史只存值，不得参与占用判断、授权播放或进入前台提示词。挂断清空。 |
| 通话容量与任务选择 | [volcengine_investigation_routing.py](../../examples/voice/volcengine_investigation_routing.py) | 启动脚本和服务共用校验。业务称呼由任务定义提供，任务编号与提交目标分别核对。 |
| 调查受理、取消、改查、交付 | [volcengine_investigations.py](../../examples/voice/volcengine_investigations.py) | 服务默认一项调查，[双任务模式](DESIGN.md#421-多任务受理与生命周期)按引用修改。旧版本先失效再取消。按任务保存交付记录，通话内只保留一个汇报播放尝试。 |
| 取证、缓存、预算、Worker 回收 | [volcengine_investigation_harness.py](../../examples/voice/volcengine_investigation_harness.py) | 每次调查使用独立上下文和缓存。只复用同一调查里工具名和参数都相同的成功结果。 |
| 云端协议、音频与中断 | [火山语音适配器](../../src/pipecat/services/volcengine) | 保留云端开口、临时转写、最终转写和话轮结束之间的区别。 |
| 原生聚合器、MCP、WebRTC | [Pipecat 核心](../../src/pipecat) | 涉及通用行为时，同时验证未开启后台调查的路径和对应原生测试，避免把工作台的业务判断写入通用框架。 |

## Harness 扩展约定

开始修改委派、工具或收尾策略前，阅读 [Harness 设计](HARNESS.md)。任务按来源和工具动态注册，生产配置支持 GitHub 与 Brave 独立注册或同时启用。保持单一 `delegate` 入口，新增类型同时测试多类型选择、旧调用兼容和缺失能力时的降级。

- 将工具清单、业务提示词、结果解析和首句证据条件放在对应任务的实现中。通用执行逻辑管理生命周期、预算、去重和事件。证据记录应能重复处理缓存与 Worker 回传的同一结果。
- 新增任务时声明允许使用的只读工具，按实际发现结果注册。保留前台直接调用和原生异步工具路径。关闭某个来源后，分别检查其他来源及基础语音。
- 任务 ID、版本、上下文、证据和缓存随新调查重建。改查先校验新目标是否可用，再作废旧版本。验证同一工具名来自不同来源时不会误用结果。
- 将证据检查覆盖到首句、完整稿和前台重述。用固定工具响应检查模型实际收到的内容，保留仅有回执的反例。运行 [Harness 验收用例](HARNESS.md#8-迁移与验证) 时注明哪些场景仍处于规划阶段。
- 网页调查通过 [Brave 证据策略](../../examples/voice/volcengine_web_research.py) 只提取有效搜索摘要。只读 Worker 通过自己的 `InvestigationToolCache` 访问[选定的数据源](HARNESS.md#brave-数据源边界)。前台固定走 MCP。验证 Node.js 不可用时 API 的独立注册、超时、取消、重复调用和连接池释放。失败不自动切换数据源。
- 变更 Brave 语言参数时，对照 [Web Search GET](https://api-dashboard.search.brave.com/api-reference/web/search/get) 与锁定的 MCP 工具定义。分别测试前台 MCP、后台 MCP 和 HTTP。等价参数在同一任务内只查一次，本地校验失败不占预算。失败事件不得包含查询、凭证或远端响应体。
- [网页证据索引](HARNESS.md#网页证据观察)只记录真实查询返回的合格摘要。Worker 回传、工具缓存和两个不同查询返回相同内容要分别测试。固定检索时间对照模型收到的完整内容、顺序和调用次数。分别验证 `off`、`observe` 和 `enhance`。前两者工具文本逐字相同。增强模式只允许在对应条目上添加[四种证据字段](HARNESS.md#网页证据增强输入)，不得透传原始元数据或补充摘要。验证重复地址各自的日期、单条失败回退、前台隔离与缓存复用。汇总日志不得包含原始 URL、检索词或摘要。
- [来源与日期观察](HARNESS.md#来源与日期观察)按每次出现分析。统计标签使用固定集合，禁止直接输出供应商原始标签。修改规则时回归未知和相似域名、时区跨日、相对时间、日期缺失、重复结果与单条异常。分类不代表权威性，日期差异不证明内容冲突。
- 委派前恢复由任务定义显式提供 `create_coordinator`。目前只有 GitHub 提供策略。新增任务时验证普通搜索不会成为 GitHub 候选，双业务模式下运行 [自动补派测试](../../tests/test_volcengine_resume.py)。
- 修改网页调查输入或提示词前，保留[固定证据基线](README.md#网页调查回答基线)。先运行[离线测试](../../tests/test_volcengine_web_benchmark.py)与默认的请求构造检查。对照实验固定题目、任务基准日、检索时间、回包和工具定义。比较证据时固定提示词，比较提示词时固定证据。真实模型实测按输入版本、模式、样本组和轮次单独报告，不能把拟议补查计作实际搜索。判读规则不得进入模型请求。
- 修改[网页调查提示词与日历](HARNESS.md#网页调查提示词与日历)时，验证 `baseline` 兼容性、未知值回退、跨年和用户指定日期。按任务取时间，避免在进程启动时固定当天日期。把首次检索年份、实际时间范围、文章日期和事件日期分别判读。记录重跑批次，报告未通过的反例。

## 交互约定

- **前台优先。** 保持帧处理快速。耗时工作使用 Pipecat 管理的任务和 Worker。确认语与后台调查可以并行，前台占用期间只准备汇报文本，不抢先合成汇报音频。
- **区分停播和取消。** 云端开口触发话轮和打断。调查汇报首帧前撤销本次播放并保留有效结论，前台空闲后复核。送出首帧后清空该段剩余音频，不自动续播。插问时间可以保留仍在执行的调查。取消和改查要求作废旧版本。
- **区分调查和原生工具。** `delegate` 与前台异步 `list_commits` 各有回传路径。改动停说或推理触发逻辑时，两条路径分别测试，检查遗漏及重复汇报。
- **保护待交付结果。** 双任务模式只允许前台显式发起第二项，已有活动任务时不补派。默认模式的新建和自动补派共用[单任务受理规则](DESIGN.md#阶段-40-单任务受理规则)。分别核对后台执行和同版本汇报的服务端首帧。测试同类与跨类请求，保留显式改查、取消和无结果异常退出路径。
- **隔离交付状态。** 流式定稿匹配原稿，首帧与结束通知匹配同一个播放对象。首帧确认不释放通道。覆盖旧任务与重试事件交错、无音频结束、重复通知、通话隔离、历史快照和挂断清理。任务重试不得重新运行 Harness。
- **验证退出顺序。** 改查和取消立即撤销旧任务，通话退出才等待清理。用[原生运行器测试](../../tests/test_volcengine_routing.py)覆盖空闲结束，另测断开、异常和后台关闭。播放测试用[下行帧](../../tests/volcengine_frames.py)触发待播检查，避免直接改聚合器的私有状态或手动放行结果。
- **保留证据边界。** 区分下载回执、文件正文、提交补丁和实际测试结果。工具返回成功或 SHA 命中只能说明部分事实。报告缺失项目，避免把未核实内容写成结论。
- **分开记录状态。** 结论就绪、交付放行、收到合成首包、服务端发送首帧、正常播完分别取证。离线测试记录帧或事件，真实通话补充听感和页面表现。

### 阶段 2 的交互约束

- 用同一目标覆盖“只问是哪笔”“先概述再追问”“首轮明确要求深入”三种输入。前台利用已有推理决定回答深度，避免固定追问或额外模型调用。
- 只有进一步调查能明显补足答案且需要额外等待时，才考虑询问用户是否继续。明确要求深入时直接委派。空话轮不能作为同意继续的依据。
- 追问时传入已确定的目标和最新要求。目标唯一时避免重复定位，存在多个候选时再澄清。用户要求刷新或切换范围时重新核对。复用目标不等于复用上一任务的证据状态。
- 改动[候选顺序](HARNESS.md#候选顺序与普通提及)时，分别覆盖前台先查列表和直接交给后台定位两条路径。验证确认第二笔后改查第一笔能受理正确 SHA，也能拒绝错误 SHA。明确重排、普通比较、迟到回执和补派后的改查分别验证。
- 调整协调器时，用[补派测试](../../tests/test_volcengine_resume.py)和[修订测试](../../tests/test_volcengine_revise.py)分别核对模式、仲裁引用、实际受理版本和 Worker 请求。保留前台优先和已有任务待交付时的保护，不能只凭建议动作判断执行成功。
- 对照[路由验收场景](HARNESS.md#阶段-2-的路由与渐进式交互)检查实际工具路径、调用次数、证据范围与最终口语内容。分开验证任务不可用、改查失败和主动取消。

## 离线回归

在仓库根目录执行。沿用[本地运行环境](README.md#本地运行)即可。测试环境还需要 `pytest` 和 `pytest-asyncio`，已有仓库开发依赖时可跳过安装。

```sh
.venv/bin/python -m pip install pytest pytest-asyncio
```

下列命令清空仓库默认的并行参数，单进程运行，不依赖真实 API 凭证。

```sh
.venv/bin/python -B -m pytest -o addopts='' -p no:cacheprovider -q \
  tests/test_volcengine_brave.py tests/test_volcengine_brave_api.py tests/test_volcengine_web_evidence.py tests/test_volcengine_web_analysis.py \
  tests/test_volcengine_web_benchmark.py tests/test_volcengine_resume.py tests/test_volcengine_revise.py \
  tests/test_volcengine_output_guard.py tests/test_volcengine_routing.py tests/test_volcengine_targets.py \
  tests/test_volcengine_investigations.py tests/test_volcengine_playback.py tests/test_volcengine_tts.py tests/test_volcengine_tts_reuse.py tests/test_volcengine_latency.py \
  tests/test_volcengine_response_benchmark.py tests/test_volcengine_replay.py tests/test_volcengine_admission.py tests/test_volcengine_registry.py \
  tests/test_volcengine_request_tracker.py tests/test_volcengine_intent_arbitration.py \
  tests/test_volcengine_delegation_coordinator.py tests/test_volcengine_concurrency.py tests/test_volcengine_delivery.py \
  tests/test_volcengine_task_snapshot.py tests/test_volcengine_task_query.py tests/test_volcengine_snapshot_benchmark.py \
  tests/test_volcengine_empty_turn_benchmark.py tests/test_volcengine_empty_turn.py tests/test_empty_user_turn.py \
  tests/test_volcengine_task_topics.py tests/test_volcengine_task_benchmark.py tests/test_volcengine_confirmation.py tests/test_volcengine_intent.py tests/test_volcengine_pending_action.py tests/test_volcengine_authorization.py \
  tests/test_volcengine_continuity.py tests/test_volcengine_task_confirmation.py tests/test_volcengine_confirmation_playback.py \
  tests/test_volcengine_confirmation_execution.py tests/test_volcengine_multi_start.py tests/test_volcengine_investigation_queue.py tests/test_volcengine_investigation_backlog.py tests/test_volcengine_multi_task_routing.py tests/test_volcengine_delegation_feedback.py \
  tests/test_smallwebrtc_transport.py::TestStartedTTSInterruption \
  tests/test_context_aggregators_universal.py
```

- [TTS 连接复用回归](../../tests/test_volcengine_tts_reuse.py)核对同通话跨回复重新建会话、跨通话和重叠上下文隔离、旧音频丢弃、打断与挂断清理。模拟旧连接失效，验证只在正文发送前重连一次。对照 `--connection fresh` 与 `--connection reuse` 时，两组首条冷启动单列。
- [首播计时回归](../../tests/test_volcengine_latency.py)模拟模型增量、云端握手和音频，核对路由前后、缺失阶段、首帧前重试和跨通话隔离。日常回归只用离线数据。需要真实云端测量时另按[复现说明](LATENCY.md#复现与核对)执行。
- [前台协议回归](../../tests/test_volcengine_response_benchmark.py)离线验证题库、配对顺序、分片标记、迟到工具、漏派与目标。重测模型时按[前台回答标记对照](LATENCY.md#前台回答标记对照)单独采集，日常回归不需要 `--live`。
- [等待队列回归](../../tests/test_volcengine_investigation_queue.py)检查同轮与跨轮顺序、容量、异常回滚、首帧和 Worker 退出的先后顺序、取消清理与挂断。排队期间保留受理编号和目标，不得提前运行 Harness。用[积压回归](../../tests/test_volcengine_investigation_backlog.py)分别核对执行退出、报告预留、暂停重播、工作台快照和首帧后的通道互斥。
- [委派反馈回归](../../tests/test_volcengine_delegation_feedback.py)使用固定的模型流式输出，经过原生工具调度和前台聚合器，对照模型输入、真实回执、任务表和 TTS 合成请求。搭配[取消问句和挂断测试](PROGRESS.md#423-通话复测与回归)执行。默认命令中已知失败按具体异常标记 `xfail(strict=True)`。用 `--runxfail` 直接检查失败，修复后移除相应标记，保留断言。
- [交付调度回归](../../tests/test_volcengine_delivery.py)分别在入队前后、首帧前后、TTS 结束和助手停说两种先后顺序下检查唯一通道。覆盖空重述、无声合成、作废草稿、撤销与迟到帧。用原生帧队列验证第二份结论能自动接续。
- [前台快照回归](../../tests/test_volcengine_task_snapshot.py)分别断言注册表事实、每次实际发出的模型请求副本和播报终态。`observe` 不改请求，`enhance` 与 `guided` 不改共享历史、操作权限或执行回执。仅以合成输入测量[本地开销](LATENCY.md#前台任务快照开销)。
- [两轮状态查询回归](../../tests/test_volcengine_task_query.py)使用模拟方舟分片，分别验证选中编号、实际读取、续答和放行。覆盖混合工具拒绝、排队补位、播报变化、用户打断、挂断、超时和共享上下文隔离。工具只在当前请求临时提供，不注册到后台。
- [快照评测回归](../../tests/test_volcengine_snapshot_benchmark.py)默认离线，检查题库配对、判分数据隔离、工具分片、异常排除及复核表。运行[模型对照](README.md#前台任务快照模型对照)时固定历史、任务、问句和工具，串行计时单列。编号命中不等于语义正确。
- [任务描述回归](../../tests/test_volcengine_task_topics.py)对比观察开启与禁用时的回执和活动任务。主题是非可信数据，禁止写入系统提示词、诊断日志或用作授权。修改[固定样本](../../scripts/voice-studio/task-routing.json)时运行[评测回归](../../tests/test_volcengine_task_benchmark.py)，单独核对错误操作枚举、模型提议、程序放行和实际受理。普通插问单独统计，网络失败整对剔除。
- [多轮路由回归](../../tests/test_volcengine_confirmation.py)同时覆盖固定状态、连续对话和强制注入错误决策。模型输入不得带评分答案。分别检查原始意图、程序状态和领取，单独统计误领取。对照组请求异常应整组排除，保留所有有效但答错的样本。禁止将评测工具注册到实际通话。见[评测命令](README.md#多轮确认评测)。
- [意图协议回归](../../tests/test_volcengine_intent.py)按同一句话交换任务编号。基线沿用动态上下文，增强协议先校验字段再用同一状态机模拟领取。缺少任一组响应时整组三方结果不计入比较。串行时延与并发正确率分开统计。
- [授权回归](../../tests/test_volcengine_authorization.py)保持 A 组基线，B、C 和可选的 D 组在同次实验、同一场景、同一步且模型输入完全一致时共享决策，各自推进独立状态机。C 组仅按协议、引用与生命周期决定能否领取，原话匹配只用于观察。禁止用样本答案修正模型决策。分别回放标准决策及故意错误的肯定答复，不能用前者的通过率推断模型准确率。见[复测命令](README.md#授权策略对照)。
- [有限确认回归](README.md#有限确认离线对照)只在 D 组启用。覆盖编号与主题冲突后抢答、一次澄清、纠正后独立确认、第二次纠正退出、失效后短答和真正的新指令。分别检查原任务、暂存释放、旧回调和领取次数。沿用原题评分，按计划总数统计未到达的确认，不把安全退出计为成功执行。
- [稳定性对照](README.md#有限确认方舟实测)保持全量、重复抽测和串行时延独立统计。调整原题顺序时同步核对 `stability` 的引用、预置状态和新增编号。异常按实验轮次和题号整组排除。不同提问产生的回复不得复用。分别记录模型路由、程序是否建立确认问题、是否误领取、新问题是否得到响应。
- [单次确认对照](README.md#单次确认对照)保留 D 组。E 组只接受已绑定操作的答复，不预置选择或纠正状态。独立统计未授权退出、正确分类、普通插问路由和因放弃纠正而损失的操作。向非肯定答复注入格式正确的 `affirm` 时，必须使用不带编号的 E 组协议。
- [C2.3 连续回归](README.md#c23-连续对话与串行时延)在确认结束后保留本通模拟电话的实际任务状态和对话历史，脚本答案只用于离线注入或判分。异常时按整通对话排除。独立计时必须串行，逐轮轮换先后顺序，禁用输出复用，双方均返回完整才计入时延。
- [单次确认隔离测试](../../tests/test_volcengine_task_confirmation.py)从前台流式接口注入分片，复测混合输出、重复字段、过期回调及绕过路由的原生调用。实验与 E 组共用授权检查。分别断言提议、一次性领取和真实执行次数，严禁将领取当作执行回执。默认 `off`，容量为 2 且显式设置 `single` 时才开启。
- [确认执行回归](../../tests/test_volcengine_confirmation_execution.py)须同时检查活动任务、历史、实际启动次数、页面回执与播报。改查只用原指令的候选证据，调度或注册失败时不得改变原目标。覆盖领取后失效、重复答复、拒绝后新增再取消、反馈中断与页面发送失败。真实通话另做验收。
- [确认播报回归](../../tests/test_volcengine_confirmation_playback.py)覆盖原生管线、合成上下文、输出轨道和超时提示。提问首帧只认本次播放，正常播完只认输出侧对应的停止帧。开口先取快照再撤回音频。验证超时后即使提示仍在播，有效转写也能走普通请求，空转写不触发推理或续播。
- [选择与确认](DESIGN.md#c21-选择目标与确认操作)须分开断言。`select`、`correct` 只能绑定候选并重问，不能在同轮领取。测试必须提供独立的下一轮 `affirm`，同时验证拒绝、再次纠正和新问题首帧前抢答。注入把“保留”错判为选择的决策时，分别检查路由错误、待确认目标和零领取。
- [动态确认上下文](DESIGN.md#42431-b-前台语义路由与上下文)按组隔离任务表和历史，保留原始对照。覆盖超时后的首个有效话轮、同类业务通用称呼、复合插问、历史工具误调用和新增参数。路由、协议、文本线索与误领取分别记录。计时用串行，模型请求不含判分规则。
- [确认超时与失效保护](DESIGN.md#42431-a-确认超时与失效保护)使用单调时钟和每次转换返回的新快照。覆盖到期前开口、判停和定稿乱序、空转写、超时回调迟到或重复、目标已交付、同主题任务退出后错误改派。失效后既要注入错误提议再尝试领取，也要验证有效新请求可以正常推理，明确操作可重新提议。
- [待确认操作回归](../../tests/test_volcengine_pending_action.py)分别模拟确认问题的首帧、用户开口、播完和调查结论的首帧。交换开口与首帧的顺序，复测空转写、旧版回调、超时和并发领取。独立测试只注入已分类答复，不触发委派。接入时先记录开口，再处理音频撤回，另测语义识别、实际播放、任务变更和回执。
- [同轮双委派回归](../../tests/test_volcengine_multi_start.py)须覆盖分片交错、名额不足、第二项失败回滚和插话。用原生聚合器核对两份回执、一次反馈及两个方向的汇报接续。默认关闭时保持原有分轮行为。
- [双任务委派回归](../../tests/test_volcengine_multi_task_routing.py)必须经过前台工具处理函数和独立用户话轮。检查指代歧义、错误或过期编号、重复委派、执行期任务数变化、满额拒绝和单任务兼容。固定编号要覆盖 T1 退出后只剩 T2、替换为 T3、历史淘汰和重拨。模拟模型把“第一项”误填为 T2，逐项验证取消、改查、重播均无副作用。另测“第二项调查改查第一笔提交”，分开验证任务编号和提交序号。模型单点测试另外记录，不能当作真人交付验收。
- [并发回归](../../tests/test_volcengine_concurrency.py)分别检查名额、任务引用、交付记录和播放通道。覆盖同类、跨类、反序完成、取消一项、无声重试与挂断。保留默认单任务的对照用例。
- 调查交付回归重点看 [TestInvestigationForegroundHandoff 和 TestInvestigationEmptyTurnPipeline](../../tests/test_volcengine_investigations.py)。用 `run_test()` 构造先后顺序，断言写入内容、推理帧次数和失效版本行为。
- 修改判停、MCP 或传输层时，按影响范围补跑 [test_user_turn_controller.py](../../tests/test_user_turn_controller.py)、[test_mcp_service.py](../../tests/test_mcp_service.py) 或 [test_smallwebrtc_transport.py](../../tests/test_smallwebrtc_transport.py)。记录跳过和失败的测试。
- 调整回放时同步维护[场景定义](../../scripts/volcengine_replay/__init__.py)、[判定规则](../../scripts/volcengine_replay/checks.py)、[离线用例](../../tests/test_volcengine_replay.py)和[回放指南](README.md#自动录音回放)。至少覆盖命中、错过窗口、证据缺失及迟到事件。分别验证列表查询中的 `retarget` 和首帧前的 `replace`，前者应该只受理新目标，后者需要看到旧版本失效。真实录音和原始回放报告不进入仓库。
- 涉及实际语音、代理、模型或远端 MCP 时，参考[语音验收场景](PROGRESS.md#语音验收场景)和[真实服务基准](README.md#采集后台调查基线)。记录测试输入、运行版本、模式、样本量和计时起止点。脚本发送文本时无法验证 ASR。

- [空话轮恢复对照](README.md#空话轮恢复对照)使用合成历史。日常回归使用离线流验证请求构造、对照顺序和异常流判读。[通话接入测试](../../tests/test_volcengine_empty_turn.py)核对首帧、晚到定稿、确认隔离、多结果释放与下一轮查询。上次回复全文不能证明已播完。实测区分模型提出工具调用、程序执行工具和实际出声。不要将录音、原始通话或语义判读答案放入模型请求。

## 方案变更与文档同步

每次确定或调整方案、修改实现或完成验收时，在同一次变更中更新所有受影响的文档。纯设计阶段标明“规划”或“预研”，实施后再更新现状图和行为说明，单独记录离线验证和真实体验的覆盖范围。

1. 先检查 [总体架构](DESIGN.md#总体架构)、[四条执行路径](DESIGN.md#前台决策与任务执行架构)和相关时序图。同步调整图中分支、箭头、校验条件、对比表、示例与代码入口。模块职责或依赖变化时，同步核对[离线架构图与讲解](architecture.html#guide)。图一的小框链接到对应表格行，详情直接读取该行。
2. 涉及任务、工具或交付时，同步核对 [Harness 专项设计](HARNESS.md) 和 [进度与验收](PROGRESS.md)。保持当前行为、未实施方案、阶段编号和优先级一致。
3. 涉及配置、启动或用户可见行为时，同步核对[运行指南](README.md)、[体验指南](../../Voice%20Studio%20二次开发体验指南.md)及 [env.example](../../env.example)。体验指南只写可体验的功能，实测问题写入进度文档。
4. 提交前搜索旧术语和旧结论，检查相对链接、章节锚点及 Mermaid 图与正文是否一致。在交付说明中列出同步更新的文档和仍待验证的部分。

## 文档与提交

- 配置、启动和排查变更写入 [README.md](README.md)，架构和行为决策写入 [DESIGN.md](DESIGN.md)，验证证据、风险、验收条件和下一步写入 [PROGRESS.md](PROGRESS.md)。Harness 的职责、方案和未决问题写入 [HARNESS.md](HARNESS.md)。长期开发约定维护在本文件。
- 密钥放在根目录 `.env`，原始日志和基准数据放在 `log/`。两者均由 [Git 忽略规则](../../.gitignore) 排除。文档只保留脱敏摘要，不提交凭证、私人录音和完整对话。
- 提交说明使用中文，写清改动范围和行为。提交前检查 `git status --short` 和 `git diff --check`，同时留意新增文件。推送前核对远端，个人 fork 为 `origin`，原生仓库为 `upstream`。
