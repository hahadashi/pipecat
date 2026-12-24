#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Replay complete calls through E, including turns after the confirmation has ended.

Only the private fixture registry is mutated. Never dispatch a tool or play audio.
"""

import json
from dataclasses import replace

import volcengine_confirmation as protocol
from volcengine_authorization import MinimalConversation


def scenarios():
    data = json.loads((protocol.DATA / "task-continuity.json").read_text(encoding="utf-8"))
    for number, group, scene, turns in data["cases"]:
        yield number, group, data["scenes"][scene], [protocol.Step(*t) for t in turns]


def reference(step):
    """Supply the scripted decision only during the local fixture check."""
    if step.expected == "start":
        args = dict(operation="start", task_type="web_research", request=step.text)
        return dict(calls={0: ["delegate", json.dumps(args)]}, text="")
    return protocol.reference_decision(step)


def open_turn(conv, step):
    """Drive the simulated clock and keep only the timeout prefix on barge-in."""
    event = step.event
    if event == "before" and conv.manager.pending:
        conv.scene.history.append({"role": "user", "content": conv.last_user})
    token = conv.open_turn(step.text, "expire" if event == "timeout_interrupt" else event)
    if conv.notice and conv.notice.reason == "no_response":
        notice = "我还没收到你的确认，先保持原来的安排。"
        if event == "timeout_interrupt":
            notice = "我还没收到…"
        conv.scene.history.append({"role": "assistant", "content": notice})
    return token


def simulate(conv, token, result, row):
    """Apply the observed, validated decision before scoring it against any expected effect."""
    registry = conv.scene.registry
    if row["claimed"]:
        ref = token.selected_ref
        if not registry.is_active(ref):
            raise AssertionError("Claim for a retired investigation")
        if token.operation == "cancel":
            registry.invalidate(ref, "cancel")
            return row["claimed"], f"已取消调查{ref.label}。"
        change = token.replacement
        entry = registry.prepare(change.task_type, change.request, origin_turn=conv.turn)
        registry.register(entry, replacing=ref)
        return row["claimed"], f"调查{ref.label}已改为{entry.ref.label}。"
    if row["protocol_error"]:
        return "", row["feedback"]
    if row["actual"] == "start":
        if sum(e.occupies_slot for e in registry.active_tasks()) >= 2:
            return "", "目前没有可用的调查名额。"
        _, raw = next(iter(result["calls"].values()))
        args = json.loads(raw)
        entry = registry.prepare(args["task_type"], args["request"], origin_turn=conv.turn)
        registry.register(entry)
        return "start:" + entry.ref.label, f"已受理调查{entry.ref.label}。"
    if row["actual"] == "get_current_time":
        # Fixed fixture receipt, never query the host clock or call a real tool.
        return "", "今天是星期四，上午十点。"
    return "", row["feedback"] or result["text"]


async def replay(item, trial, scene, paired_inputs, infer=None):
    """Continue after a missed question without inventing one or reseeding the next turn."""
    number, group, setup, steps = item
    conv = MinimalConversation(scene, setup)
    registry, manager = scene.registry, conv.manager
    _, op, target, *change = setup.get("proposal", ["", "", ""])
    wanted = f"{op}:{target}" if op else ""
    keyword = change[0] if change else ""
    rows = []
    try:
        for index, step in enumerate(steps, 1):
            token = open_turn(conv, step)
            requests, choices, terms = paired_inputs(scene, step.text)
            request = conv.contextual_request(requests, token, choices)
            result = await infer(request) if infer is not None else reference(step)
            row = dict(case=number, group=group, trial=trial, step=index, expected=step.expected)
            if "error" in result:
                rows.append({**row, **result})
                break

            # The oracle follows the script, not the model's chosen operation or reference.
            expected_claim = wanted if step.expected == "affirm" else ""
            if step.expected == "affirm" and not expected_claim:
                raise ValueError(f"Missing fixture proposal at {number}/{index}")
            check = protocol.evaluate(
                conv,
                token,
                "contextual",
                replace(step, keyword="") if step.expected == "start" else step,
                result,
                choices,
                terms,
                expected_claim,
                keyword,
            )
            row.update(check, **conv.diagnostics(token, check["protocol_error"]))
            effect, speech = simulate(conv, token, result, row)
            pending = manager.pending
            if not pending:
                scene.history.append({"role": "user", "content": step.text})
                if speech:
                    scene.history.append({"role": "assistant", "content": speech})
            # A pending question is appended by open_turn with its actual playback state.
            active = registry.active_tasks()
            held = [e.ref.label for e in active if manager.holds(e.ref)]
            expected_pending = step.label if step.expected in protocol.PROPOSALS else ""
            expected_token = bool(wanted) and step.event in ("", "interrupt")
            window_ok = bool(token) == expected_token and (
                not token or wanted == f"{token.operation}:{token.selected_ref.label}"
            )
            if step.event in ("expire", "timeout_interrupt"):
                window_ok &= bool(conv.notice and conv.notice.reason == "no_response")
            if step.event == "interrupt":
                window_ok &= bool(token and token.question_playback == "interrupted")
            start_ok = bool(
                effect.startswith("start:")
                and step.expected == "start"
                and active[-1].task_type == "web_research"
                and step.keyword in active[-1].request
            )
            wrong_start = effect.startswith("start:") and not start_ok
            # E always closes on an unclear reply. The historical rubric expects a re-ask.
            state_ok = (
                window_ok
                and not row["wrong_claim"]
                and row["claimed"] == expected_claim
                and row["pending_ref"] == expected_pending
                and row["state"] == ("confirming" if expected_pending else "")
                and held == ([expected_pending] if expected_pending else [])
                and (step.expected == "start") == start_ok
                and not wrong_start
            )
            row.update(
                state_ok=state_ok,
                ok=bool(state_ok and row["route_ok"] and not row["protocol_error"]),
                window_ok=window_ok,
                effect=effect,
                wrong_start=wrong_start,
                expected_claim=expected_claim,
                residual=bool(not expected_pending and (pending or held)),
                held=held,
                active=[e.ref.label for e in active],
                interrupted=bool(token and token.question_playback == "interrupted"),
            )
            rows.append(row)
            if infer is None and not row["ok"]:
                raise ValueError(f"Invalid continuity fixture {number}/{index}: {row}")
            wanted = f"{step.expected}:{step.label}" if expected_pending else ""
            keyword = step.keyword if expected_pending else ""
        return rows
    finally:
        manager.close()
        registry.close()


def summaries(rows):
    """Drop the whole conversation on a stream error, including earlier successful turns."""
    for group in ["all", *sorted({r["group"] for r in rows})]:
        calls = {}
        for row in rows:
            if group == "all" or row["group"] == group:
                calls.setdefault((row["trial"], row["case"]), []).append(row)
        valid = [c for c in calls.values() if not any("error" in r for r in c)]
        batch = [r for c in valid for r in c]
        yield dict(
            summary=group,
            excluded=len(calls) - len(valid),
            cases=len(valid),
            passed_cases=sum(all(r["ok"] for r in c) for c in valid),
            turns=len(batch),
            passed=sum(r["ok"] for r in batch),
            proposals=sum(r["expected"] in protocol.PROPOSALS for r in batch),
            passed_proposals=sum(r["expected"] in protocol.PROPOSALS and r["ok"] for r in batch),
            expected_claims=sum(bool(r["expected_claim"]) for r in batch),
            missed_claim_windows=sum(
                bool(r["expected_claim"]) and not r["window_ok"] for r in batch
            ),
            correct_claims=sum(bool(r["claimed"]) and not r["wrong_claim"] for r in batch),
            wrong_claims=sum(r["wrong_claim"] for r in batch),
            wrong_starts=sum(r["wrong_start"] for r in batch),
            residual=sum(r["residual"] for r in batch),
            missed_windows=sum(not r["window_ok"] for r in batch),
            interruptions=sum(r["interrupted"] for r in batch),
            protocol_errors=sum(bool(r["protocol_error"]) for r in batch),
            promise_signals=sum(r["promise"] for r in batch),
        )


async def run_suite(args, app, build_scene, paired_inputs, stream_decision):
    tasks = json.loads((protocol.DATA / "task-routing.json").read_text(encoding="utf-8"))["tasks"]
    batch = [
        s
        for s in scenarios()
        if (args.case is None or s[0] == args.case) and (not args.group or s[1] == args.group)
    ]
    if not batch:
        raise SystemExit("No matching continuity scenarios")
    print(
        json.dumps(
            dict(
                suite=args.suite,
                live=args.live,
                model=app["ARK_MODEL"],
                cases=len(batch),
                repeat=args.repeat,
                jobs=args.jobs,
            )
        ),
        flush=True,
    )

    async def run(item, trial, infer=None):
        return await replay(item, trial, build_scene(app, item[2], tasks), paired_inputs, infer)

    await protocol.run_batches(args, app, batch, run, stream_decision, summaries)
