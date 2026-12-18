# Pipecat Voice Studio 二次开发体验指南

用电脑的麦克风和浏览器，试试跟语音助手交谈、随时插话，还可以让它在后台查资料。

- **本机已启动工作台**，直接打开 [Voice Studio](http://127.0.0.1:7860/studio)，从[第一次通话](#第一次通话)开始。
- **第一次在自己的电脑上运行**，按下面三步安装、配置和启动。基础通话和查时间只需两个 API Key 和一个音色 ID。
- **想试边聊边查**，可选[本地计时演示](#本地计时演示)或 [GitHub 后台调查](#github-后台调查)。

## 1. 安装

准备一台能联网的 Mac 或 Windows PC、麦克风和耳机。安装 Python 3.12，Windows 选择 64 位版本。建议用 Chrome 或 Edge 打开工作台。

解压或打开收到的项目，在包含 `env.example` 和 `scripts` 的 **pipecat 根目录**打开终端。按系统选择一条命令即可。

**macOS 终端**

```bash
./scripts/voice-studio/setup-macos.sh
```

**Windows PowerShell**

```powershell
.\scripts\voice-studio\setup-windows.ps1
```

安装脚本会创建独立的 Python 环境 `.venv`。如果根目录还没有 `.env`，脚本会创建它。

## 2. 配置语音和模型

用文本编辑器打开根目录的 `.env`，填写以下三项。已有同名配置时，修改原来的行即可。

```dotenv
VOLCENGINE_VOICE_API_KEY=
VOLCENGINE_TTS_SPEAKER=zh_female_vv_uranus_bigtts
ARK_API_KEY=
```

| 配置项 | 填写内容 |
| --- | --- |
| `VOLCENGINE_VOICE_API_KEY` | 已开通豆包实时语音识别和语音合成的语音服务密钥 |
| `VOLCENGINE_TTS_SPEAKER` | 账号可用的豆包 TTS 2.0 音色 ID。上面给出了一种示例音色 |
| `ARK_API_KEY` | 可调用 `deepseek-v4-1-flash-economy-261017` 的火山方舟密钥 |

**使用自己的凭证**，只写入本机 `.env`。工作台在本机运行，语音和对话会发送至相应云服务处理，调用可能产生费用。建议用公开信息体验，分享项目时请排除 `.env` 和 `log/`。

网络需要代理时，见[代理和可选配置](docs/voice-studio/README.md#本地运行)。完整配置示例在 [env.example](env.example) 开头。

## 3. 启动

在项目根目录运行对应命令。以后再次使用，直接从这一步开始。

**macOS 终端**

```bash
./scripts/voice-studio/start-macos.sh
```

**Windows PowerShell**

```powershell
.\scripts\voice-studio\start-windows.ps1
```

保留终端窗口。浏览器会自动打开 [http://127.0.0.1:7860/studio](http://127.0.0.1:7860/studio)，这个地址指向运行服务的电脑。修改 `.env` 后，在终端按 `Ctrl+C` 停止服务，再运行启动命令。

## 第一次通话

点击 **开始通话**，允许浏览器访问麦克风。听到“你好，可以开始说了”后，直接说话。每句话说完自然停顿即可。

| 想体验什么 | 可以这样说 | 留意什么 |
| --- | --- | --- |
| 实时对话 | “用三句话介绍一下杭州西湖。” | 看自己的语音转写、助手的文字回复，听它开始播报 |
| 随时打断 | 趁助手还在介绍时说“等一下，只推荐一个适合看日落的地方。” | 助手停下原来的介绍，回答新问题 |
| 连续追问 | “刚才那个地方适合带小朋友去吗？” | 助手能否接着刚才的话题回答 |
| 调用时间工具 | “现在上海几点了？” | 对话中出现 `get_current_time`，展开工具记录可查看时区参数 |

**怎么看延迟**　每轮对话中的“接话”近似反映从你停说到服务端开始发送回复音频的时间。浏览器还有播放缓冲，实际听感以耳机里的第一声为准。想进一步了解模型和语音合成耗时，可看[指标说明](docs/voice-studio/README.md#指标与排查)。

## 进阶体验

下面三项可以分别开启。先停止服务，按需更新 `.env`，再重新启动。每组建议新开一通电话，同组对白放在同一通电话中。

### 本地计时演示

想快速体验“交代一件事，接着聊别的”，可以先开这个选项。无需 GitHub 或 Brave 凭证。

```dotenv
VOLCENGINE_BACKGROUND_DEMO=1
```

1. 说“帮我启动一次后台任务测试，完成后告诉我结果码。”
2. 听到启动确认后，马上问“现在东京几点了？”
3. 保持通话。计时任务运行约 20 秒，完成后听助手主动报出 **琥珀七号**。

### GitHub 后台调查

准备一个有目标仓库读取权限的 GitHub 个人访问令牌，填入第一行，并开启后台调查。若开关所在行以 `#` 开头，删除行首的 `#` 和空格。查询对象是 GitHub 远端仓库。

```dotenv
GITHUB_PERSONAL_ACCESS_TOKEN=
VOLCENGINE_BACKEND_AGENT=1
```

| 顺序 | 说什么或做什么 |
| --- | --- |
| ① 获取候选 | “帮我列出我的 Pipecat 仓库最近两笔提交，每笔只说一句话。” 等它列完，记住第二笔的主题。 |
| ② 委派调查 | “请在后台深入分析第二笔提交，核对代码，最后用两句话告诉我改了什么、有什么影响。” |
| ③ 插问时间 | **等助手确认已经开始调查**，或看到 `delegate` 成功受理的回执，再问“对了，上海现在几点？” |
| ④ 听取结果 | 保持通话，听完时间答复和调查汇报，核对汇报内容是否对应第二笔提交。 |

想试取消，可以再发起一次调查，听到确认后说“取消刚才的后台调查，不用汇报了。”

### 插话后自动补派调查（可选）

完成上面的 GitHub 配置，在 `.env` 设置 `VOLCENGINE_DELEGATION_COORDINATOR_MODE=resume` 后重启。请求跟踪和语义仲裁保持默认开启。自动补派会使用正常的后台模型和只读 GitHub 工具。

1. 说“帮我深入分析一下最近第二笔提交。”
2. 若先看到 `list_commits`，在出现 `delegate` 受理回执前插问“对了，现在上海几点了？”
3. 保持通话。助手先回答时间。若前台没有启动调查，且程序能确认第二笔的完整提交号，就会自动补派，随后汇报结果。补派不额外播报确认语。

如果第一步已经直接委派，原调查会沿用正常交付流程。恢复默认观察模式可将开关改回 `observe`。区分正常委派与自动补派的方法见[协调日志](docs/voice-studio/README.md#委派协调观察配置)。

### Brave 网页搜索

安装 Node.js 和 npm，推荐 Node.js 24.6 或更高的 24.x 版本。在 `.env` 填写 `BRAVE_API_KEY`，再按系统运行一次搜索组件安装命令。

| macOS 终端 | Windows PowerShell |
| --- | --- |
| `./scripts/voice-studio/setup-macos.sh --brave-only` | `.\scripts\voice-studio\setup-windows.ps1 -BraveOnly` |

启动服务后试说“请用网页搜索查一下中国国家图书馆的官方网站。”查看 `brave_web_search` 工具记录，听助手介绍搜索结果。

## 结束体验

点击 **结束通话** 关闭这次语音连接。需要再聊时，重新点击 **开始通话** 即可。全部体验结束后，在启动服务的终端按 `Ctrl+C` 退出。
