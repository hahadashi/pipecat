#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Compare Ark streaming protocols using synthetic inputs. Only --live calls the model."""

import argparse
import asyncio
import collections
import copy
import functools
import hashlib
import json
import os
import random
import runpy
import sys
import time
from pathlib import Path

from loguru import logger
from openai import AsyncOpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "response-routing.json"
MODES = ("base", "answer")
RULE = (
    "\n本轮输出协议：只有直接回答或澄清时，正文必须以[A]开头，再输出口语正文，之后不得调用任何工具。"
    "如果调用普通工具或 delegate，直接输出原生 tool_calls，不得输出任何正文、标记或承诺。"
)
SCENES = {
    "-": {"tasks": []},
    "one": {"tasks": ["深圳"]},
    "pair": {"tasks": ["深圳", "上海"]},
    "paused": {"tasks": ["深圳"], "paused": "T1"},
}


def cases():
    """Load the fixed panel, keeping scoring data separate from model messages."""
    items = json.loads(DATA.read_text(encoding="utf-8"))
    if len({row[2] for row in items}) != 240 or len({row[0] for row in items}) != len(items):
        raise ValueError("Expected 240 distinct questions with unique IDs")
    counts = collections.Counter(key[:-2] for key, *_ in items)
    if len(counts) != 8 or set(counts.values()) != {30}:
        raise ValueError("Unbalanced test panel")
    return {key: (scene, question, expected) for key, scene, question, expected in items}


def build():
    """Reuse the dual-task fixtures and apply the same parallel policy as RoutingLLM."""
    sys.path[:0] = [str(ROOT / "examples/voice"), str(ROOT / "scripts")]
    benchmark = runpy.run_path(str(ROOT / "scripts/volcengine-task-benchmark.py"))
    app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
    from volcengine_investigation_routing import enable_parallel_starts

    app["InvestigationManager"] = functools.partial(
        app["InvestigationManager"], parallel_starts=True, max_queued=3, max_pending_reports=4
    )
    tasks = json.loads(benchmark["FIXTURES"].read_text(encoding="utf-8"))["tasks"]
    requests = {}
    for key, (scene, question, _) in cases().items():
        base = benchmark["inputs"](app, question, SCENES[scene], tasks)[0]["baseline"]
        enable_parallel_starts(base, max_queued=3)
        if "每项独立新调查" not in base["messages"][0]["content"]:
            raise ValueError("Parallel instructions missing")
        base.update(
            model=app["ARK_MODEL"],
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=768,
            extra_body={"thinking": {"type": "disabled"}},
        )
        answer = copy.deepcopy(base)
        answer["messages"][0]["content"] += RULE
        requests[key] = {"base": base, "answer": answer}
    return app["ARK_URL"], requests


def schedule(rounds):
    """Counterbalance first protocol within each group. Pair runs are consecutive per worker."""
    rng = random.Random(4521)
    for trial in range(1, rounds + 1):
        keys = list(cases())
        rng.shuffle(keys)
        for key in keys:
            order = MODES if (int(key[-2:]) + trial) % 2 else MODES[::-1]
            yield [(key, trial, mode) for mode in order]


async def sample(client, request):
    """Capture original delta boundaries and arrival times without invoking any handlers."""
    start = time.perf_counter_ns()

    def elapsed():
        return round((time.perf_counter_ns() - start) / 1e6, 2)

    events = []
    row = {"events": events, "finish": None}
    try:
        async with asyncio.timeout(60):
            stream = await client.chat.completions.create(**request)
            async with stream:
                async for chunk in stream:
                    at = elapsed()
                    if chunk.usage:
                        row["usage"] = [chunk.usage.prompt_tokens, chunk.usage.completion_tokens]
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    row["finish"] = choice.finish_reason or row["finish"]
                    delta = choice.delta
                    if delta and (delta.content or delta.tool_calls):
                        calls = []
                        for call in delta.tool_calls or ():
                            fn = call.function
                            calls.append(
                                [
                                    call.index,
                                    call.id or "",
                                    (fn.name or "") if fn else "",
                                    (fn.arguments or "") if fn else "",
                                ]
                            )
                        events.append([at, delta.content or "", calls])
    except Exception as exc:
        row["error"] = type(exc).__name__
        row["status"] = getattr(exc, "status_code", None)
    row["end_ms"] = elapsed()
    return row


def prepare_output(path, config, plan, panel_data=DATA):
    """Validate the previous batch before resuming. Recorded attempts are never billed twice."""
    path = path.resolve()
    if not path.is_relative_to((ROOT / "log").resolve()):
        raise SystemExit("Use a local directory under log/")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    samples = path / "samples.jsonl"
    manifest = path / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise SystemExit("Configuration changed. Use a separate directory.")
    elif samples.exists():
        raise SystemExit("Refusing to mix samples without a manifest.")
    else:
        manifest.write_text(json.dumps(config))
    panel = path / "panel.json"
    if panel.exists() and panel.read_bytes() != panel_data.read_bytes():
        raise SystemExit("Test panel changed. Use a separate directory.")
    if not panel.exists():
        panel.write_bytes(panel_data.read_bytes())
    remaining = {item for pair in plan for item in pair}
    if samples.exists():
        with samples.open(encoding="utf-8") as source:
            for line in source:
                r = json.loads(line)
                key = (r["case"], r["trial"], r["mode"])
                if key not in remaining:
                    raise ValueError(f"Unexpected or duplicate observation: {key}")
                remaining.remove(key)
    return samples, remaining


async def run(args):
    """Send pairs in sequence within each worker. Stop starting calls on quota failures."""
    url, requests = build()
    plan = list(schedule(args.rounds))
    await run_panel(args, url, requests, plan, DATA)


async def run_panel(args, url, requests, plan, panel_data):
    """Send a fixed, resumable schedule of streaming requests without tool handlers."""
    first_case = next(iter(requests.values()))
    model = next(iter(first_case.values()))["model"]
    print(
        f"{model}, {len(requests)} cases, {sum(map(len, plan))} requests, tool execution disabled",
        flush=True,
    )
    if not args.live:
        print("Dry run only.")
        return
    if not args.output or not os.environ.get("ARK_API_KEY"):
        raise SystemExit("Live mode needs --output and ARK_API_KEY")
    fingerprint = hashlib.sha256(json.dumps(requests, sort_keys=True).encode()).hexdigest()
    config = dict(model=model, rounds=args.rounds, request_digest=fingerprint, jobs=args.jobs)
    samples, remaining = prepare_output(args.output, config, plan, panel_data)
    queue = iter(plan)
    errors = 0
    initial = len(remaining)
    limit = args.limit if args.limit is not None else initial
    if limit <= 0 or not remaining:
        print("No new calls requested.")
        return
    async with AsyncOpenAI(
        base_url=url, api_key=os.environ["ARK_API_KEY"], max_retries=0, timeout=40
    ) as client:
        with samples.open("a", encoding="utf-8") as out:

            async def worker():
                nonlocal errors, limit
                for pair in queue:
                    for item in pair:
                        if item not in remaining:
                            continue
                        if limit <= 0:
                            return
                        limit -= 1
                        key, trial, mode = item
                        row = await sample(client, requests[key][mode])
                        out.write(
                            json.dumps(
                                dict(case=key, trial=trial, mode=mode, **row), ensure_ascii=False
                            )
                            + "\n"
                        )
                        out.flush()
                        remaining.remove(item)
                        if row.get("error"):
                            errors += 1
                            print(row["error"], row["status"], flush=True)
                            if row["status"] in (400, 401, 403, 404, 429) or errors >= 5:
                                limit = 0
                        if len(remaining) % 60 == 0:
                            print(f"Remaining {len(remaining)}. Errors {errors}", flush=True)

            await asyncio.gather(*(worker() for _ in range(args.jobs)))
    print(
        f"Recorded {initial - len(remaining)} new, {len(remaining)} remaining, {errors} new errors."
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Billable model requests only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--limit", type=int, help="Cap new calls while retaining the same schedule")
    asyncio.run(run(parser.parse_args()))
