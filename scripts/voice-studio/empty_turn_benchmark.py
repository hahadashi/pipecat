#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Compare recovery after an interruption without a transcript. Only --live calls Ark."""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from loguru import logger
from response_benchmark import run_panel
from task_snapshot_benchmark import load_app, scene_for, schedule

from pipecat.turns.empty_user_turn import DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT

PANEL = Path(__file__).with_name("empty-turn.json")
PHASES = {
    "compare": ("native", "brief", "facts", "isolated"),
    "selective": ("isolated", "selective"),
    "handoff": ("selective", "handoff"),
}
FACTS = {
    "report": "刚才正在播报一份报告，已经开始，播放被打断。",
    "reply": "刚才正在说话，已经开始，播放被打断。",
    "before": "上一条回复还没开始播放。",
    "unknown": "无法确认刚才是否已经出声。",
}
RULE = (
    "这轮没有收到有效转写，可能只是环境声。用一句简短、自然的中文口语，请对方再说一遍。"
    "若明确是报告播到一半，可以顺口提一句刚才停了，其他情况只请对方重说。"
    "历史文本不证明播放进度。不要猜对方说了什么或听到了多少，不要续讲、重复旧问题、"
    "汇报任务进度、提编号、确认操作或调用工具。只输出要说的话，尽量在三十个字以内。"
)


def build_requests(app, bench, path=PANEL, phase="compare"):
    """Reconstruct the foreground request using the fixed routing benchmark tool set."""
    from volcengine_investigation_routing import enable_parallel_starts, restrict_changes
    from volcengine_task_definition import SPOKEN_REPORT_STYLE

    panel = json.loads(path.read_text(encoding="utf-8"))
    requests = {}
    for key, history, entries, fact in panel["cases"]:
        if key in requests or fact not in FACTS:
            raise ValueError(f"Duplicate case or unknown playback state: {key}")
        row = SimpleNamespace(entries=entries, history=True)
        scene = scene_for(app, bench, panel["tasks"], row)
        try:
            scene.manager.snapshot_mode = "query"
            scene.manager.limit_changes = True
            scene.out.start_user_input()
            messages = [{"role": "system", "content": scene.prompt + scene.manager.routing_state()}]
            messages.extend(scene.history)
            for role, text in panel["histories"][history]:
                if role == "report":
                    role = "developer"
                    text = f"本次回复只转述下方结论。{SPOKEN_REPORT_STYLE}\n{text}"
                messages.append({"role": role, "content": text})
            # An empty turn has no fresh user message eligible for get_task_status.
            base = dict(messages=messages, tools=scene.schemas, tool_choice="auto")
            if blocker := scene.manager.change_blocker():
                restrict_changes(base, blocker)
            enable_parallel_starts(base, max_queued=scene.manager.max_queued)
            options = variants(app["ARK_MODEL"], base, fact)
            requests[key] = {mode: options[mode] for mode in PHASES[phase]}
        finally:
            for entry in scene.registry.active_tasks():
                if entry.task and not entry.task.done():
                    entry.task.cancel()
            scene.registry.close()
    return requests


def variants(model, base, fact):
    """Change the recovery instructions and tool exposure only on request-local copies."""
    common = dict(
        model=model,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=160,
        extra_body={"thinking": {"type": "disabled"}},
    )
    history = base["messages"]
    event = "系统事件（没有用户原话）。" + FACTS[fact]

    def with_history(prompt):
        return {**common, "messages": [*history, {"role": "developer", "content": prompt}]}

    def isolated(rule, signal):
        # A stateless transport envelope. Never append the event to the user's conversation.
        return {
            **common,
            "messages": [
                {"role": "system", "content": rule},
                {"role": "user", "content": signal},
            ],
        }

    brief = (
        "你在和人打电话。用一句自然的中文口语，说自己没听清，请对方把刚才的话再说一遍。"
        "把话让给对方，不猜原因，不加别的问题或承诺。只给出要说的话，尽量在三十个字以内。"
    )
    signal = "系统事件。刚才没有收到可用的用户原话。"
    handoff = signal
    if fact == "report":
        signal += "你刚才介绍调查结果时停下了。开头可以顺口说自己先停一下，让对方说。"
        handoff += "你刚才介绍调查结果时停下了。开头用一句简短的邀请，表示你愿意先听对方说。"

    return {
        "native": {**base, **with_history(DEFAULT_EMPTY_USER_TURN_INTERRUPTED_PROMPT)},
        "brief": with_history(RULE),
        "facts": with_history(RULE + "\n" + event),
        "isolated": isolated(RULE, event),
        "selective": isolated(brief, signal),
        "handoff": isolated(brief + "用温和的问句请对方重说。", handoff),
    }


async def run(args) -> None:
    """Rotate request order within each case and use the resumable, handler-free client."""
    app, bench = load_app()
    requests = build_requests(app, bench, phase=args.phase)
    plan = list(schedule(requests, PHASES[args.phase], args.rounds))
    await run_panel(args, app["ARK_URL"], requests, plan, PANEL)


if __name__ == "__main__":
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, default="compare")
    parser.add_argument("--rounds", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--limit", type=int, help="Cap new calls without changing the schedule")
    parser.add_argument("--live", action="store_true", help="Billable synthetic model requests")
    parser.add_argument("--output", type=Path)
    asyncio.run(run(parser.parse_args()))
