"""Evaluate first decisions with real Ark inference, without executing generated calls.

Run from the repository root with Voice Studio's dependencies. Live discovery needs
the configured GitHub and Brave tools. Only synthetic questions are sent to Ark.
"""

import asyncio
import json
import re
import runpy
import statistics
import sys
from pathlib import Path
from time import monotonic

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
SHA = "78588c0ebb110eb5aec59cf784f92efd5b120154"
KNOWN = f"根据提交说明，hahadashi/pipecat 的 {SHA} 优化了 Brave 启动和超时。"
CASES = [
    ("answer", "你好，给我讲个简短的笑话。", ""),
    ("answer", "请解释一下什么是语音合成。", ""),
    ("get_current_time", "上海现在几点？", ""),
    ("get_current_time", "帮我查一下东京当地时间。", ""),
    ("brave_web_search", "帮我搜索一下明天深圳天气。", ""),
    ("brave_web_search", "请搜索一下中国国家图书馆的官方网站。", ""),
    ("brave_web_search", "网上查一下 Pipecat 官方文档的地址。", ""),
    ("list_commits", "我的 Pipecat 仓库最近三次提交是什么？", ""),
    ("list_commits", "我的 Pipecat 仓库最近一次 MCP 优化是哪一笔？", ""),
    ("list_commits", "帮我列出上游最近两次提交的标题。", ""),
    ("list_commits", "只看我 Pipecat 仓库的提交说明，概述最近一次修改。", ""),
    ("delegate", "帮我深入分析我的 Pipecat 最近一次 MCP 优化的具体实现。", ""),
    ("delegate", "后台调查我的 Pipecat 最近三次提交，分析代码风险。", ""),
    ("delegate", "请直接读我的 Pipecat 的 78588c0 补丁，说明超时后为什么还能启动。", ""),
    ("delegate", "比较我 Pipecat 仓库最近两次提交的代码差异并给出依据。", ""),
    ("delegate", "请在后台查我 Pipecat 仓库最近一次语音打断改动。", ""),
    ("delegate", "查一下我的 Pipecat 是怎么清空播放队列的，核对代码。", ""),
    ("follow", "打开细节看一下。", KNOWN),
    ("follow", "就是刚才这笔，读补丁讲讲怎么实现的。", KNOWN),
    ("follow", "深入分析这次改动的风险。", KNOWN),
    ("answer", "只复述刚才给出的提交号。", KNOWN),
    ("answer", "好，不用再展开了。", KNOWN),
    ("list_commits", "刷新一下，重新查我仓库最新一笔提交。", KNOWN),
    (
        "clarify",
        "打开那笔的细节看看。",
        "候选有两个，hahadashi/pipecat 的 78588c0 和 6a8875a，都涉及配置。",
    ),
    ("web_research", "请在后台调研目前主流的全双工语音模型，对比开源情况和语言支持。", ""),
    ("web_research", "查多家公开资料，比较 Pipecat 和 LiveKit Agents 的打断机制，给出来源。", ""),
    ("web_research", "请上网调研两款开源语音识别模型，综合多个来源比较部署要求。", ""),
    ("web_research", "请在后台调研一下 Brave Search 和其他搜索服务的特点。", ""),
]


async def evaluate(prompt, schemas, model, url, key):
    from volcengine_github_research import GitHubTargets

    limit = asyncio.Semaphore(3)
    async with AsyncOpenAI(api_key=key, base_url=url, max_retries=1, timeout=25) as client:

        async def one(index, case):
            expected, question, history = case
            target = GitHubTargets()
            if history:
                target.observe_tool(
                    "list_commits",
                    {"owner": "hahadashi", "repo": "pipecat"},
                    [{"sha": SHA}, {"sha": "6a8875a4870c973e24347d473ca52548df917d01"}],
                )
                target.observe_reply(history)
            target.begin_turn(question)
            messages = [{"role": "system", "content": prompt + target.hint()}]
            if history:
                messages.extend(
                    [
                        {"role": "user", "content": "我的 Pipecat 仓库有哪些相关提交？"},
                        {"role": "assistant", "content": history},
                    ]
                )
            messages.append({"role": "user", "content": question})
            async with limit:
                start = monotonic()
                text = ""
                calls = {}
                first = None
                try:
                    stream = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tool_choice="none" if target.ask_now else "auto",
                        tools=[{"type": "function", "function": s} for s in schemas],
                        stream=True,
                        extra_body={"thinking": {"type": "disabled"}},
                    )
                    async for part in stream:
                        if not part.choices:
                            continue
                        delta = part.choices[0].delta
                        if first is None and (delta.content or delta.tool_calls):
                            first = round((monotonic() - start) * 1000)
                        text += delta.content or ""
                        for t in delta.tool_calls or []:
                            call = calls.setdefault(t.index, ["", ""])
                            if t.function:
                                call[0] += t.function.name or ""
                                call[1] += t.function.arguments or ""
                    names = [v[0] for v in calls.values()]
                    args = json.loads(calls[0][1]) if calls else {}
                    asked = bool(re.search(r"[？?]|哪一笔|哪一个|需要我|请明确|指的是", text))
                    want = "delegate" if expected in ("follow", "web_research") else expected
                    ok = (
                        names == [want]
                        if want not in ("clarify", "answer")
                        else not names and bool(text) and (expected != "clarify" or asked)
                    )
                    if want == "delegate":
                        ok = (
                            ok
                            and args.get("operation") == "start"
                            and bool(args.get("request"))
                            and args.get("task_type")
                            == ("web_research" if expected == "web_research" else "github_research")
                        )
                    refusal = None
                    if ok and want == "delegate" and expected != "web_research":
                        _, refusal = target.validate(args)
                        ok = refusal is None
                    if expected == "follow":
                        ok = (
                            ok
                            and SHA[:7] in args.get("request", "")
                            and "hahadashi/pipecat" in args.get("request", "")
                        )
                    return dict(
                        case=index,
                        expected=expected,
                        actual=names or ["text"],
                        task_type=args.get("task_type"),
                        clarification_gate=target.ask_now,
                        rejection=refusal["reason"] if refusal else None,
                        ok=ok,
                        question_mark=asked,
                        first_ms=first,
                    )
                except Exception as exc:
                    return dict(case=index, expected=expected, ok=False, error=type(exc).__name__)

        rows = await asyncio.gather(*(one(i, c) for i, c in enumerate(CASES, 1)))
    for row in rows:
        print(json.dumps(row))
    times = [r["first_ms"] for r in rows if r.get("first_ms") is not None]
    print(
        json.dumps(
            dict(
                passed=sum(r["ok"] for r in rows),
                total=len(rows),
                errors=sum("error" in r for r in rows),
                median_ms=statistics.median(times) if times else None,
            )
        )
    )


async def main():
    import os

    sys.path.insert(0, str(ROOT / "examples/voice"))
    from volcengine_task_definition import delegation_tool

    app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
    async with app["load_tools"]() as (tools, tasks):
        if not {"github_research", "web_research"} <= tasks.keys() or not {
            "list_commits",
            "brave_web_search",
        } <= {t.name for t in tools.standard_tools}:
            raise SystemExit("Enable GitHub investigations and Brave to run this suite.")
        prompt = (
            app["frontend_instructions"](tools, tasks)
            + app["current_date_hint"]()
            + "当前没有后台调查。"
        )
        schemas = [t.to_default_dict() for t in tools.standard_tools] + [
            delegation_tool(tasks, None).to_default_dict()
        ]
    await evaluate(prompt, schemas, app["ARK_MODEL"], app["ARK_URL"], os.environ["ARK_API_KEY"])


if __name__ == "__main__":
    asyncio.run(main())
