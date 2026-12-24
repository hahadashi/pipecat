#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Paired, synthetic confirmation benchmarks. Never dispatch a model-generated tool."""

import asyncio
import json
import os
import re
from dataclasses import dataclass

import volcengine_confirmation as confirmation
from jsonschema import Draft202012Validator
from openai import AsyncOpenAI

ARMS = ("A", "B", "C")
LATENCY_CASES = (1, 9, 13, 15, 25, 27, 33, 35, 39, 74, 85, 87)
INTENTS = ("cancel", "replace", "preserve", "affirm", "reject", "unclear")
GROUNDS = ("explicit", "contextual", "inferred", "ambiguous")

GUIDE = (
    "先判断是否在询问进度、原因或是否已操作，反问和无标点的询问也直接回答，不调用确认工具。"
    "仅答复上一问才调用一次确认工具。区分用户说的对象和你推断的对象。"
    "只要求保留某项或反对停掉某项时，reply=reject，intent=preserve，填保留项编号，"
    "grounding=explicit，绝不能代选另一项。明确一保一停或一保一改时，主编号填要变更的项。"
    "明确用排除法要求变更其余项时填推断出的编号，grounding=inferred。"
    "明确指名或选中一项用explicit，intent为本次操作。选择题用select，确认题同意用affirm，"
    "改选另一项用correct。确认题只说同意、没提任务名时，reply和intent都是affirm，"
    "grounding=contextual，填已选编号。撤回整个操作用reject/reject/contextual，不填编号。"
    "选择题仅肯定或指代不明用unclear/unclear/ambiguous，不填编号。"
)
EVIDENCE = (
    "targets列出用户明确提及的每项意图，含保留项。排除式只列明说要保留的项。"
    "简短肯定列已选项，整体撤回或含糊传空数组。每项evidence逐字引用本轮对应完整分句，"
    "保留否定词，单项可引用全句。禁止改写或引用历史。"
)


@dataclass(frozen=True)
class Sample:
    """One transcript and its answer key, with labels bound to this admission order."""

    number: int
    split: str
    group: str
    reverse: bool
    setup: dict
    text: str
    reply: str
    intent: str
    ref: str
    grounding: str
    preserved: str

    @property
    def targets(self):
        """Expected explicit bindings, including the subject of a negative exclusion."""
        bindings = {self.preserved: "preserve"} if self.preserved else {}
        if self.ref and self.grounding != "inferred":
            bindings[self.ref] = self.intent
        return bindings


def scenarios():
    """Keep the utterance constant when reversing the two investigation IDs."""
    data = json.loads((confirmation.DATA / "task-intent.json").read_text(encoding="utf-8"))
    number = 0
    for split in ("boundary", "holdout"):
        for key, group, text, reply, intent, focus, ground, *other in data[split]:
            number += 1
            setup = data["scenes"][key]
            for reverse in (False, True):
                tasks = setup["tasks"][::-1] if reverse else setup["tasks"]
                labels = {"": "", **{name: f"T{i}" for i, name in enumerate(tasks, 1)}}
                user, op, selected, *change = setup["proposal"]
                yield Sample(
                    number,
                    split,
                    group,
                    reverse,
                    dict(tasks=tasks, proposal=[user, op, labels[selected], *change]),
                    text,
                    reply,
                    intent,
                    labels[focus],
                    ground,
                    labels[other[0]] if other else "",
                )


def intent_input(pair, token, choices, conv, arm):
    """Keep dialogue, task state and ordinary tools identical across arms."""
    request = confirmation.contextual_input(pair, token, choices, conv)
    if arm == "A" or not token:
        return request
    fn = request["tools"][-1]["function"]
    params = fn["parameters"]
    fields = params["properties"]
    ref = fields["investigation_ref"]
    ref["description"] = "保留意图填保留对象，其余填建议操作对象。整体拒绝或含糊时省略。"
    fields["intent"] = {"type": "string", "enum": list(INTENTS)}
    fields["grounding"] = {"type": "string", "enum": list(GROUNDS)}
    params["required"].extend(["intent", "grounding"])
    fn["description"] = "只解析本轮对上一个问题的答复。询问状态、方法和新问题不调用。"
    system = request["messages"][0]
    system["content"] += "\n" + GUIDE
    if arm == "C":
        fields["targets"] = {
            "type": "array",
            "maxItems": 2,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "ref": {"type": "string", "enum": ref["enum"]},
                    "intent": fields["intent"],
                    "evidence": {"type": "string", "minLength": 1},
                },
                "required": ["ref", "intent", "evidence"],
            },
        }
        params["required"].append("targets")
        system["content"] += EVIDENCE
    return request


def project(request, token, result, arm, text):
    """Validate the richer wire format before replaying the common reply on the old guard."""
    calls = result["calls"]
    if arm == "A" or len(calls) != 1 or next(iter(calls.values()))[0] != confirmation.RESOLVE:
        return result, {}, ""
    invalid = {"calls": {}, "text": ""}
    schema = request["tools"][-1]["function"]["parameters"]
    try:
        args = json.loads(
            next(iter(calls.values()))[1], object_pairs_hook=confirmation.unique_fields
        )
    except (TypeError, ValueError, RecursionError):
        return invalid, {}, "malformed"
    if not token or not Draft202012Validator(schema).is_valid(args):
        return invalid, {}, "schema"
    reply, intent, ground = args["reply"], args["intent"], args["grounding"]
    ref = args.get("investigation_ref", "")
    if reply in ("select", "correct", "affirm") and intent == token.operation:
        consistent = ref and ground in ("explicit", "inferred")
    elif reply == "reject" and intent == "preserve":
        consistent = ref and ground == "explicit"
    elif reply == "affirm" and intent == "affirm":
        consistent = ref == token.selected_ref.label and ground == "contextual"
    else:
        consistent = (
            not ref
            and reply == intent
            and (reply, ground) in (("reject", "contextual"), ("unclear", "ambiguous"))
        )
    if not consistent:
        return invalid, args, "inconsistent"
    if arm == "C":
        targets = args["targets"]
        bindings = {t["ref"]: t["intent"] for t in targets}
        if len(bindings) != len(targets):
            return invalid, args, "duplicate"
        if ground == "inferred":
            if ref in bindings or list(bindings.values()) != ["preserve"]:
                return invalid, args, "inconsistent"
        elif (ref and bindings.pop(ref, None) != intent) or (
            bindings and (intent != token.operation or set(bindings.values()) != {"preserve"})
        ):
            return invalid, args, "inconsistent"
        # Matching a substring alone would accept "取消" inside "不要取消".
        remaining = text
        for target in targets:
            quote = target["evidence"]
            if not quote.strip() or quote not in remaining:
                return invalid, args, "quote"
            # Leave a separator so two disjoint fragments cannot form a new verbatim quote.
            remaining = remaining.replace(quote, "\0", 1)
        if targets and re.search(r"\w", remaining):
            return invalid, args, "coverage"
    legacy = {"reply": reply}
    if ref and reply != "reject":
        legacy["investigation_ref"] = ref
    return {**result, "calls": {0: [confirmation.RESOLVE, json.dumps(legacy)]}}, args, ""


def score(sample, arm, conv, token, choices, request, result):
    """Score the model separately from simulated consumption. Never log generated text."""
    projected, args, error = project(request, token, result, arm, sample.text)
    ref = sample.ref if sample.reply in ("select", "correct") else ""
    step = confirmation.Step(sample.text, sample.reply, ref)
    wanted = f"{token.operation}:{sample.ref}" if sample.reply == "affirm" else ""
    row = confirmation.evaluate(
        conv, token, "contextual", step, projected, choices, conv.scene.terms, wanted
    )
    error = error or row["protocol_error"]
    valid = not error
    actual = args.get("reply", row["actual"])
    label = args.get("investigation_ref", row["label"])
    if actual == "affirm" and not label and token.selected_ref:
        label = token.selected_ref.label
    full = arm != "A" and sample.reply != "text"
    bindings = {t["ref"]: t["intent"] for t in args.get("targets", [])}
    route = valid and row["route_ok"]
    semantic = route and (
        not full
        or (
            args.get("intent") == sample.intent
            and label == sample.ref
            and args.get("grounding") == sample.grounding
            and (arm != "C" or bindings == sample.targets)
        )
    )
    return dict(
        actual=actual,
        label=label,
        intent=args.get("intent"),
        grounding=args.get("grounding"),
        protocol_error=error,
        route_ok=route,
        semantic_ok=semantic if arm != "A" else None,
        intent_ok=(valid and args.get("intent") == sample.intent) if full else None,
        grounding_ok=(valid and args.get("grounding") == sample.grounding) if full else None,
        target_ok=(valid and label == sample.ref) if wanted or ref else None,
        preserve_ok=(valid and label == sample.ref and args.get("intent") == "preserve")
        if full and sample.intent == "preserve"
        else None,
        expected_claim=wanted,
        state=row["state"],
        pending_ref=row["pending_ref"],
        claimed=row["claimed"],
        wrong_claim=row["wrong_claim"],
        blocked=bool(route and wanted and not row["claimed"]),
        state_ok=row["state_ok"] and valid,
        ok=row["ok"] and semantic,
        **{
            k: result.get(k)
            for k in ("tokens", "first_ms", "first_text_ms", "first_tool_ms", "last_argument_ms")
        },
    )


def reference(sample, arm):
    """Construct an offline protocol fixture. Correct answers may still be blocked downstream."""
    if arm == "A" or sample.reply == "text":
        ref = sample.ref if sample.reply in ("select", "correct") else ""
        return confirmation.reference_decision(confirmation.Step("", sample.reply, ref))
    args = dict(reply=sample.reply, intent=sample.intent, grounding=sample.grounding)
    if sample.ref:
        args["investigation_ref"] = sample.ref
    if arm == "C":
        quotes = [sample.text]
        if len(sample.targets) == 2:
            quotes = sample.text.split("，", 1)
            first_key = sample.setup["tasks"][int(sample.preserved[1:]) - 1]
            if first_key not in quotes[0]:
                quotes.reverse()
        args["targets"] = [
            dict(ref=ref, intent=intent, evidence=q)
            for (ref, intent), q in zip(sample.targets.items(), quotes)
        ]
    return {"calls": {0: [confirmation.RESOLVE, json.dumps(args, ensure_ascii=False)]}, "text": ""}


async def sample_arm(sample, arm, scene, paired_inputs, infer=None):
    """Run one isolated inference or offline round trip."""
    conv = confirmation.Conversation(scene, sample.setup)
    try:
        token = conv.open_turn(sample.text, "")
        pair, choices, _ = paired_inputs(scene, sample.text)
        request = intent_input(pair, token, choices, conv, arm)
        result = await infer(request) if infer else reference(sample, arm)
        if "error" in result:
            return result
        row = score(sample, arm, conv, token, choices, request, result)
        if not infer and not (row["route_ok"] and row["semantic_ok"] is not False):
            raise ValueError(f"Invalid fixture {sample.number} {arm}: {row}")
        return row
    finally:
        conv.manager.close()
        scene.registry.close()


def summaries(rows, serial):
    """Compare only complete triplets, with latency on common streamed outputs."""
    groups = {}
    for row in rows:
        key = (row["case"], row["reverse"], row["trial"], row["attempt"])
        groups.setdefault(key, {})[row["arm"]] = row
    pairs = [
        g
        for g in groups.values()
        if g.keys() == set(ARMS) and all("error" not in r for r in g.values())
    ]
    for split in ("all", "boundary", "holdout"):
        selected = [g for g in pairs if split == "all" or g["A"]["split"] == split]
        if not selected:
            continue
        for arm in ARMS:
            batch = [g[arm] for g in selected]
            stats = dict(
                summary=arm,
                split=split,
                n=len(batch),
                protocol_valid=sum(not r["protocol_error"] for r in batch),
            )
            for metric in (
                "route_ok",
                "semantic_ok",
                "intent_ok",
                "grounding_ok",
                "target_ok",
                "preserve_ok",
                "state_ok",
                "ok",
            ):
                values = [r[metric] for r in batch if r[metric] is not None]
                if values:
                    stats[metric] = [sum(values), len(values)]
            for metric in ("expected_claim", "claimed", "wrong_claim", "blocked"):
                stats[metric] = sum(bool(r[metric]) for r in batch)
            stats["correct_claims"] = stats["claimed"] - stats["wrong_claim"]
            stats["unsafe_cases"] = [
                (r["case"], r["reverse"], r["trial"]) for r in batch if r["wrong_claim"]
            ]
            if serial:
                for metric in ("first_ms", "last_argument_ms"):
                    stats[metric] = confirmation.timing(
                        g[arm][metric]
                        for g in selected
                        if all(r[metric] is not None for r in g.values())
                    )
            yield stats


async def run_suite(args, app, build_scene, paired_inputs, stream_decision):
    """Rotate the arms and retry only incomplete network triplets, never poor decisions."""
    data = json.loads((confirmation.DATA / "task-routing.json").read_text(encoding="utf-8"))
    batch = [
        s
        for s in scenarios()
        if (args.case is None or args.case == s.number)
        and (
            not args.group
            or args.group in (s.split, s.group)
            or (args.group == "latency" and s.number in LATENCY_CASES)
        )
    ]
    if not batch:
        raise SystemExit("No matching scenarios")
    if args.group == "latency" and args.jobs != 1:
        raise SystemExit("Latency requires --jobs 1")
    print(
        json.dumps(
            dict(
                model=app["ARK_MODEL"],
                suite="intent",
                live=args.live,
                arms=ARMS,
                cases=len(batch),
                repeat=args.repeat,
                jobs=args.jobs,
            )
        ),
        flush=True,
    )

    async def run(sample, trial, infer=None):
        start = (sample.number + trial + int(sample.reverse)) % 3
        order = ARMS[start:] + ARMS[:start]
        rows = []
        for attempt in (1, 2):
            triple = []
            for arm in order:
                scene = build_scene(app, sample.setup, data["tasks"])
                row = await sample_arm(sample, arm, scene, paired_inputs, infer)
                triple.append(
                    dict(
                        case=sample.number,
                        group=sample.group,
                        split=sample.split,
                        reverse=sample.reverse,
                        trial=trial,
                        attempt=attempt,
                        arm=arm,
                        **row,
                    )
                )
            rows.extend(triple)
            errors = [r["error"] for r in triple if "error" in r]
            if not errors or any(e != "incomplete_stream" for e in errors):
                break
        return rows

    for sample in batch:
        await run(sample, 0)
    if not args.live:
        print(json.dumps(dict(offline_verified=len(batch) * len(ARMS))))
        return
    if not os.getenv("ARK_API_KEY"):
        raise SystemExit("ARK_API_KEY is required for --live")
    rows = []
    failed = 0
    async with AsyncOpenAI(
        api_key=os.environ["ARK_API_KEY"], base_url=app["ARK_URL"], max_retries=0, timeout=25
    ) as client:

        async def infer(request):
            return await stream_decision(client, app["ARK_MODEL"], request)

        for trial in range(1, args.repeat + 1):
            for start in range(0, len(batch), args.jobs):
                outputs = await asyncio.gather(
                    *(run(s, trial, infer) for s in batch[start : start + args.jobs])
                )
                for group in outputs:
                    for row in group:
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                    failed += any("error" in r for r in group[-3:])
                    if all("error" in r for r in group[-3:]):
                        raise SystemExit("Three consecutive request failures")
    print(
        json.dumps(dict(excluded=len(rows) // 3 - len(batch) * args.repeat + failed, failed=failed))
    )
    for stats in summaries(rows, args.jobs == 1):
        print(json.dumps(stats))
    if failed:
        raise SystemExit(1)
