#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Paired, serial Ark timings for the single-question confirmation experiment."""

import json
from dataclasses import replace

import volcengine_authorization as auth
import volcengine_confirmation as protocol

# Use the active frontend as the control before a question. It has no confirmation tool,
# so use the bounded D protocol for answers and barge-ins.
PANELS = {
    "ordinary": range(121, 131),
    "proposal": (*range(1, 6), *range(11, 16)),
    "answer": (*range(41, 47), *range(71, 75)),
    "interruption": (81, 82, 84, 86, 87, 89, 90, 98, 99, 141),
}


def scenarios():
    """Interleave the four panels. Interrupt during speech for every ordinary aside."""
    by_id = {item[0]: item for item in auth.minimal_scenarios()}
    for ids in zip(*PANELS.values(), strict=True):
        for group, number in zip(PANELS, ids, strict=True):
            _, _, setup, (step,) = by_id[number]
            if group == "interruption":
                step = replace(step, event="interrupt")
            yield number, group, setup, [step]


async def pair(item, trial, make_scene, paired_inputs, infer=None):
    """Alternate the first model, always making two independent requests."""
    number, _, setup, (step,) = item
    control = "D" if "proposal" in setup else "baseline"
    order = (control, "E") if (number + trial) % 2 == 0 else ("E", control)

    async def reference(request):
        return protocol.reference_decision(step)

    rows = []
    for mode in order:
        async for row in protocol.run_case(
            item,
            trial,
            make_scene(),
            paired_inputs,
            infer or reference,
            mode="baseline" if mode == "baseline" else "contextual",
            conversation_type=auth.MINIMAL_ARMS.get(mode, protocol.Conversation),
        ):
            if infer is None and not row["ok"]:
                raise ValueError(f"Invalid latency fixture {number} in {mode}")
            rows.append({**row, "mode": mode})
    return rows


def summaries(rows):
    """Keep slow or misrouted completions. Drop both arms on an incomplete stream."""
    pairs = {}
    for row in rows:
        pairs.setdefault((row["group"], row["case"], row["trial"]), []).append(row)
    for group in PANELS:
        control = "D" if group in ("answer", "interruption") else "baseline"
        samples = [v for k, v in pairs.items() if k[0] == group]
        if not samples:
            continue
        valid = [
            p
            for p in samples
            if len(p) == 2
            and {r["mode"] for r in p} == {control, "E"}
            and all("error" not in r for r in p)
        ]
        for mode in (control, "E"):
            batch = [r for p in valid for r in p if r["mode"] == mode]
            tools = [
                r["last_argument_ms"]
                for p in valid
                if all(x.get("last_argument_ms") is not None for x in p)
                for r in p
                if r["mode"] == mode
            ]
            yield dict(
                summary=group,
                mode=mode,
                excluded_pairs=len(samples) - len(valid),
                passed=sum(r["ok"] and not r["mixed"] for r in batch),
                wrong_claims=sum(r["wrong_claim"] for r in batch),
                first_ms=protocol.timing(r["first_ms"] for r in batch),
                last_argument_ms=protocol.timing(tools),
            )


async def run_suite(args, app, build_scene, paired_inputs, stream_decision):
    if args.jobs != 1:
        raise SystemExit("Latency comparisons require --jobs 1")
    tasks = json.loads((protocol.DATA / "task-routing.json").read_text(encoding="utf-8"))["tasks"]
    batch = [
        s
        for s in scenarios()
        if (args.case is None or s[0] == args.case) and (not args.group or s[1] == args.group)
    ]
    if not batch:
        raise SystemExit("No matching latency scenarios")
    print(
        json.dumps(
            dict(
                suite=args.suite,
                live=args.live,
                model=app["ARK_MODEL"],
                cases=len(batch),
                repeat=args.repeat,
                jobs=1,
            )
        ),
        flush=True,
    )

    async def run(item, trial, infer=None):
        return await pair(
            item, trial, lambda: build_scene(app, item[2], tasks), paired_inputs, infer
        )

    await protocol.run_batches(args, app, batch, run, stream_decision, summaries)
