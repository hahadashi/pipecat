#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Compare current foreground prompts on synthetic task states. Only --live contacts Ark."""

import argparse
import asyncio
import functools
import json
import random
import runpy
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from loguru import logger
from response_benchmark import ROOT, run_panel

PANEL = Path(__file__).with_name("task-snapshot.json")
PHASES = {
    "compare": ("base", "enhance"),
    "optimize": ("compact", "guided"),
    "latency": ("base", "enhance", "compact", "guided"),
}
STATES = {"ready", "running", "queued", "closing", "paused", "ended", "interrupted"}


@dataclass(frozen=True)
class Case:
    """One synthetic utterance. Expectations are for offline review only."""

    key: str
    entries: list
    question: str
    history: bool
    kind: str
    expected: str
    identify: bool

    @property
    def group(self):
        return self.key[:-2]


def panel(path=PANEL):
    """Require counterfactual pairs and validate the target independently of prompt rendering."""
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    rows = [Case(*row) for row in data["cases"]]
    counts = Counter(row.group for row in rows)
    if len(counts) != 10 or set(counts.values()) != {20} or len({r.key for r in rows}) != 200:
        raise ValueError("Unbalanced or duplicate case IDs")
    if len({row.question for row in rows}) != 100:
        raise ValueError("Expected 100 distinct utterances")
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        if (
            left.question != right.question
            or left.entries == right.entries
            or left.group != right.group
            or left.kind != right.kind
            or left.history != right.history
            or left.identify != right.identify
            or left.key[-2:] != f"{int(right.key[-2:]) - 1:02d}"
            or sorted(t[0] for t in left.entries) != sorted(t[0] for t in right.entries)
        ):
            raise ValueError("Expected paired input with different task assignments")
    for row in rows:
        if any(name not in tasks or state not in STATES for name, state in row.entries):
            raise ValueError(row.key)
        if row.kind == "status":
            expected = [f"T{i}:{state}" for i, (_, state) in enumerate(row.entries, 1)]
            if row.expected not in expected:
                raise ValueError("Invalid expected state")
    return tasks, {row.key: row for row in rows}


def select_cases(cases, phase, jobs):
    """Keep the separate serial panel identical during collection and analysis."""
    if phase != "latency":
        return cases
    if jobs != 1:
        raise ValueError("Latency runs require --jobs 1")
    return {k: c for k, c in cases.items() if k.endswith(("03", "12"))}


def schedule(cases, modes, rounds):
    """Keep variants adjacent per worker, changing the first variant across cases and trials."""
    rng = random.Random(462)
    offsets = {key: i for i, key in enumerate(sorted(cases))}
    for trial in range(1, rounds + 1):
        keys = list(cases)
        rng.shuffle(keys)
        for key in keys:
            start = (offsets[key] + trial - 1) % len(modes)
            yield [(key, trial, m) for m in modes[start:] + modes[:start]]


def load_app():
    """Use the same synthetic schemas and foreground policy as the routing benchmark."""
    sys.path[:0] = [str(ROOT / "examples/voice"), str(ROOT / "scripts")]
    bench = runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
    app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
    app["InvestigationManager"] = functools.partial(
        app["InvestigationManager"],
        parallel_starts=True,
        max_queued=3,
        max_pending_reports=4,
        snapshot_mode="enhance",
    )
    # Pin only the synthetic calendar, keeping the production date-hint wording.
    app["current_date_hint"] = lambda: (
        "中国当前日期为2026年12月28日，查询国内明天天气直接按日期搜索。"
    )
    return app, bench


def scene_for(app, bench, tasks, row):
    """Construct real registry and delivery facts without launching a worker, search or TTS."""
    from volcengine_investigation_registry import MAX_NO_AUDIO_ATTEMPTS, QueuedStart

    group = {"tasks": [name for name, _ in row.entries], "history": row.history}
    scene = bench["build_scene"](app, group, tasks)
    for i, (entry, (_, state)) in enumerate(
        zip(scene.registry.active_tasks(), row.entries, strict=True)
    ):
        if state == "queued":
            entry.waiting = QueuedStart(None)
            if row.history:
                receipt = scene.history[i * 4 + 2]
                receipt["content"] = json.dumps(
                    {**json.loads(receipt["content"]), "status": "queued"}
                )
                scene.history[i * 4 + 3]["content"] = f"{entry.ref.label}已排队。"
            continue
        entry.task = asyncio.get_running_loop().create_future()
        if state == "running":
            continue
        scene.registry.mark_submitted(entry.ref, "仅供测试的私有报告正文")
        if state != "closing":
            entry.task.set_result(None)
        if state in ("ended", "interrupted"):
            entry.delivery.playback_state = state
            entry.delivery.delivered_attempt = 1
            scene.manager._playback_finished(entry.ref)
        else:
            entry.delivery.pending_result = SimpleNamespace(speech=None)
            if state == "paused":
                entry.delivery.no_audio_attempts = MAX_NO_AUDIO_ATTEMPTS
                entry.delivery.playback_state = "unplayed"
    scene.out._turn = len(row.entries) + 1
    scene.out.transcript_turn = scene.out.current_turn
    return scene


def variants(app, bench, tasks, row, modes):
    """Produce the exact common routing table before applying the production enhancement."""
    from volcengine_investigation_routing import enable_parallel_starts
    from volcengine_task_snapshot import TaskSnapshot

    scene = scene_for(app, bench, tasks, row)
    base = bench["paired_inputs"](scene, row.question)[0]["baseline"]
    enable_parallel_starts(base, max_queued=3)
    base.update(
        model=app["ARK_MODEL"],
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=384,
        extra_body={"thinking": {"type": "disabled"}},
    )
    options = {"base": base}
    with scene.manager.inference_scope():
        for mode in modes:
            if mode == "base":
                continue
            params = deepcopy(base)
            if mode == "compact":
                # Ablation only. Strip guidance, but retain the same user data.
                snapshot = TaskSnapshot.capture(scene.registry, scene.manager._playback_summary)
                params["messages"][0]["content"] += snapshot.brief_rules(guided=False)
                params["messages"][-1]["content"] = snapshot.prompt_parts()[1] + row.question
            else:
                scene.manager.snapshot_mode = mode
                scene.manager.apply_task_snapshot(params)
            if params["messages"][0] == base["messages"][0]:
                raise ValueError(f"Skipped {mode} for {row.key}")
            options[mode] = params
    return {mode: options[mode] for mode in modes}


async def run(args):
    tasks, cases = panel()
    cases = select_cases(cases, args.phase, args.jobs)
    app, bench = load_app()
    modes = PHASES[args.phase]
    requests = {k: variants(app, bench, tasks, row, modes) for k, row in cases.items()}
    plan = list(schedule(cases, modes, args.rounds))
    await run_panel(args, app["ARK_URL"], requests, plan, PANEL)


if __name__ == "__main__":
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, default="compare")
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--live", action="store_true", help="Billable synthetic Ark requests")
    parser.add_argument("--output", type=Path)
    asyncio.run(run(parser.parse_args()))
