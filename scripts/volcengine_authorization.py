#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Compare confirmation prompts and authorization policies on isolated, simulated calls."""

import json
from collections import Counter
from typing import Literal

import volcengine_confirmation as protocol
import volcengine_intent
from jsonschema import Draft202012Validator
from volcengine_confirmation import Conversation, Step

# Only the pending operation and the eligible references determine the reply schema.
ANSWER = (
    "只在整句专门答复上一问时调用一次 resolve_pending_action，调用时不说话。"
    "上一问只是提议，打断提问也可以答复。先判断用户要改变、保持原状、还是在提问。"
    "询问进度、操作结果或方法、反问求证、新问题优先正常回答或使用普通工具，"
    "即使开头表示同意也不确认。要求维持原样、撤回提议或只要求保留一项用reject，"
    "不能据此推断另一项要停。犹豫、矛盾或指代不清用unclear。reject和unclear都不带编号。"
)
CHOOSE = (
    "当前只问对哪项调查操作。只说同意仍用unclear。明确选择时用select，"
    "填要变更的原任务编号。一保一停选停的，明确要求其余都停且只剩一个目标时选该目标。"
    "不要选择保留项、改查后的目的地或提交编号。选中后程序另问是否执行。"
)
CONFIRM = (
    "当前只问是否同意对已选任务执行所提操作。简短肯定或明确重述同一操作和目标用affirm。"
    "不得通过affirm更换对象、操作或改查内容。改选另一项原任务用correct，填新选的编号，"
    "程序会再问。仅提及任务名、否定、询问或没有明确同意时禁止affirm。"
)


class SimplifiedConversation(Conversation):
    """Use a phase-specific prompt and keep the original post-inference language checks."""

    def _reply_rules(self, token, function):
        fields = function["parameters"]["properties"]
        replies = ["select"] if not token.selected_ref else ["affirm"]
        refs = fields["investigation_ref"]["enum"]
        if token.selected_ref and len(refs) > 1:
            replies.append("correct")
        fields["reply"]["enum"] = [*replies, "reject", "unclear"]
        fields["investigation_ref"]["description"] = (
            "select和correct必须填原调查编号。affirm可以省略，若填写必须与上一问一致。"
        )
        function["description"] = "仅分类本轮答复。操作和改查内容沿用上一问，不执行任务。"
        return protocol.ROUTING + ANSWER + (CONFIRM if token.selected_ref else CHOOSE)

    def contextual_request(self, pair, token, choices):
        request = protocol.confirmation_input(pair, token, choices)
        scene = self.scene
        system = request["messages"][0]
        function = request["tools"][-1]["function"]
        schema = function["parameters"]
        fields = schema["properties"]
        schema["additionalProperties"] = False
        # Synthetic tool receipts can refer to retired tasks or a now-unavailable tool.
        request["messages"] = [
            msg
            for msg in request["messages"]
            if msg["role"] != "tool" and not msg.get("tool_calls")
        ]
        original = pair["baseline"]["messages"][0]["content"]
        state = original.removeprefix(scene.prompt)
        if token:
            rules = self._reply_rules(token, function)
            system["content"] = scene.ordinary_prompt + state + "\n" + rules
        else:
            rules = protocol.ROUTING + protocol.PROPOSE
            if self.notice:
                ended = self.notice
                label = ended.selected_ref.label if ended.selected_ref else "未选定"
                rules += (
                    f"上次{ended.operation}提议（{label}）因{protocol.ENDED[ended.reason]}结束，"
                    "未执行。对旧问题的回答不能重建提议，只处理本轮独立的新请求。"
                )
            function["description"] = "新建、重播或提出单项变更。取消和改查都先提议，等待确认。"
            fields["investigation_ref"]["description"] = (
                "cancel和replace只填唯一明确的原任务。目标不明或编号与主题冲突必须省略。"
                "start省略，retry_delivery填待重播编号。"
            )
            if choices:
                fields["investigation_ref"]["enum"] = [item.ref.label for item in choices]
                if not self.manager.proposal_refs:
                    fields["operation"]["enum"] = ["start", "retry_delivery"]
            else:
                fields.pop("investigation_ref")
                fields["operation"]["enum"] = ["start"]
            system["content"] = original.replace(protocol.DUAL_TASK_INSTRUCTIONS, rules)
        self._parameters = schema
        return request

    def check_response(self, token, calls, decision, mixed, constraint):
        """Also check dynamic enums and field types on the actual tool offered this turn."""
        error = super().check_response(token, calls, decision, mixed, constraint)
        op, label, _ = decision
        if error or op in protocol.ORDINARY:
            return error
        _, raw = next(iter(calls.values()))
        args = json.loads(raw, object_pairs_hook=protocol.unique_fields)
        if not Draft202012Validator(self._parameters).is_valid(args):
            return "schema"
        if op in protocol.PROPOSALS and label and self.ref(label) not in self.manager.proposal_refs:
            return "reference"
        if op == "start" and (
            label or not args.get("request", "").strip() or not args.get("task_type")
        ):
            return "arguments"
        if op == "retry_delivery" and not label:
            return "reference"
        return ""


class StructuralConversation(SimplifiedConversation):
    """Apply only protocol, snapshot and lifecycle constraints to a classified decision."""

    def proposal_constraint(self):
        # No preclassification of the transcript, including after expiry.
        return ""

    def advance(self, token, decision, mixed=False, *, contextual=False):
        op, label, change = decision
        manager = self.manager
        if mixed or not self.last_user.strip():
            return None
        if token is None:
            if op in protocol.PROPOSALS:
                ref = self.ref(label)
                if label and ref not in manager.proposal_refs:
                    return None
                self._prepare(self.turn, op, selected_ref=ref, replacement=change)
            return None
        if op in protocol.ORDINARY:
            op = "unrelated"
        if op == "affirm" and label and self.ref(label) != token.selected_ref:
            return None
        ref = self.ref(label) if op in ("select", "correct") else None
        answer = manager.respond(token, self.turn, op, transcript=self.last_user, ref=ref)
        if answer and answer.state == "confirmed":
            return manager.consume(answer, self.turn)
        return None


Resolution = Literal["clear", "ambiguous", "unknown"]


class BoundedConversation(StructuralConversation):
    """Check a model decision against the current question before allowing a bounded dialogue."""

    bounded = True

    def _supported(self, text, op, ref, candidates):
        return protocol.supported_target(text, op, ref, candidates, self.scene.terms)

    def _proposal(self, text, op, label) -> tuple[Resolution, str]:
        # No target evidence can turn a question or a late answer into a new instruction.
        if not protocol.fresh_instruction(text, op) or (
            self.notice and protocol.affirmative(text, op)
        ):
            return "unknown", "no_fresh_request"
        candidates = self.proposal_candidates(op)
        if not candidates:
            return "unknown", "ineligible"
        if self._supported(text, op, self.ref(label), candidates):
            return "clear", "proposal"
        if len(candidates) < 2:
            return "unknown", "unresolved_target"
        return "ambiguous", "target_conflict" if label else "missing_target"

    def _resolve(self, token, decision) -> tuple[Resolution, str]:
        op, label, _ = decision
        text = self.last_user
        if not text.strip():
            return "unknown", "empty"
        if op in protocol.ORDINARY or op in ("start", "retry_delivery"):
            return "clear", "ordinary"
        if op == "reject":
            return "clear", "reject"
        if op == "unclear":
            return "ambiguous", "unclear"
        if token is None:
            return self._proposal(text, op, label)

        operation = token.operation
        if op == "affirm" and protocol.affirmative(text, operation):
            return "clear", "affirm"
        clause = protocol.requested_clause(text)
        if protocol.PRESERVE.search(clause) and not protocol.fresh_instruction(text, operation):
            return "unknown", "preserve_only"
        # "不用再查" is a cancellation, not a second request to "再查".
        rest = protocol.CANCEL_INSTRUCTION.sub("", text) if operation == "cancel" else text
        if protocol.OTHER_REQUEST.search(rest):
            return "unknown", "other_request"
        if token.replacement:
            _, *change = protocol.CHANGE_TO.split(clause, maxsplit=1)
            if change:
                destination = change[0].strip(" ，,。！!")
                if not destination or destination not in token.replacement.request:
                    return "unknown", "replacement_conflict"
            elif op == "affirm":
                return "unknown", "unsupported_affirm"
        if op == "affirm":
            # A matching label in the tool call alone cannot authorize a longer reply.
            if protocol.fresh_instruction(text, token.operation) and self._supported(
                text, token.operation, token.selected_ref, token.candidates
            ):
                return "clear", "named_affirm"
            return "unknown", "unsupported_affirm"
        if op in ("select", "correct"):
            text = protocol.correction_subject(text)
            if protocol.INSTRUCTION_VETO.search(text):
                return "unknown", "conflicting_instruction"
            if self._supported(text, token.operation, self.ref(label), token.candidates):
                return "clear", op
            return "ambiguous", "unsupported_choice"
        return "unknown", "invalid_reply"

    def advance(self, token, decision, mixed=False, *, contextual=False):
        self.resolution, self.reason = self._resolve(token, decision)
        if self.resolution == "unknown":
            if token:
                self.manager.invalidate(token)
            return None
        if self.resolution == "ambiguous":
            # Discard a guessed reference before asking. A previous question has already
            # spent its clarification or confirmation, so an unclear answer ends it.
            op, _, change = decision
            decision = ("unclear", "", None) if token else (op, "", change)
        return super().advance(token, decision, mixed, contextual=contextual)

    def diagnostics(self, token, error):
        pending = self.manager.pending
        resolution, reason = (
            ("unknown", "protocol_error") if error else (self.resolution, self.reason)
        )
        if (
            error == "unavailable"
            and self.manager.last_end
            and self.manager.last_end.reason == "correction_limit"
        ):
            reason = "prior_correction_limit"
        elif self.end_reason == "correction_limit":
            reason = "correction_limit"
        exited = not pending and (resolution != "clear" or reason == "correction_limit")
        return dict(
            resolution=resolution,
            decision_reason=reason,
            safe_exit=exited,
            clarified=bool(
                pending and pending.question_turn == self.turn and pending.state == "selecting"
            ),
            corrected=bool(pending and token and pending.corrections > token.corrections),
        )


class MinimalConversation(BoundedConversation):
    """Ask once about a fixed operation. No target selection, correction or follow-up."""

    def __init__(self, scene, setup):
        if not minimal_setup(setup):
            raise ValueError("Cannot seed a selection or a corrected question in minimal mode")
        super().__init__(scene, setup)

    def _reply_rules(self, token, function):
        fields = function["parameters"]["properties"]
        del fields["investigation_ref"]
        fields["reply"]["enum"] = ["affirm", "reject", "unclear"]
        function["description"] = "只答复当前确认问题。只传reply，不换目标，不执行操作。"
        return (
            protocol.ROUTING
            + protocol.REPLY
            + "打断提问也能作答。仅当整句话明确同意上一问的操作、原任务及改查内容时用affirm。"
            "否定或要求继续原任务用reject。犹豫、改口、换目标、冲突或只提到名称用unclear。"
            "只调一次工具，不附文字，不追问。对独立问题直接回答或用普通工具，不用确认工具。"
        )

    def _resolve(self, token, decision) -> tuple[Resolution, str]:
        if token and (
            not token.selected_ref or decision[1] or decision[0] in ("select", "correct")
        ):
            return "unknown", "invalid_reply"
        resolution, reason = super()._resolve(token, decision)
        if token is None and resolution == "ambiguous":
            # Never start a selection round or hold either investigation's result.
            return "unknown", reason
        return resolution, reason

    def diagnostics(self, token, error):
        result = super().diagnostics(token, error)
        reason = result["decision_reason"]
        # Fixed speech previews only. A successful claim still needs a real execution receipt.
        feedback = ""
        if token and self.end_reason in protocol.ENDED:
            # No reply to a retired question may produce a new acknowledgement.
            return {**result, "feedback": ""}
        if not token and reason in ("missing_target", "target_conflict", "unresolved_target"):
            feedback = "我没确定你指的是哪项调查，先保持原来的安排。"
        elif token and reason == "reject":
            feedback = "好的，先保持原来的安排。"
        elif token and result["safe_exit"] and reason != "empty":
            feedback = "我还没确认你的意思，先保持原来的安排。"
        return {**result, "feedback": feedback}


ARMS = {"A": Conversation, "B": SimplifiedConversation, "C": StructuralConversation}
BOUNDED_ARMS = {**ARMS, "D": BoundedConversation}
MINIMAL_ARMS = {"D": BoundedConversation, "E": MinimalConversation}


def scenarios():
    """Assign unique IDs across suites so exclusions never drop unrelated cases."""
    n = 0
    for suite in ("confirmation", "dialogue", "challenge"):
        for _, _, setup, steps in protocol.scenarios(suite):
            n += 1
            yield n, suite, setup, steps
    for sample in volcengine_intent.scenarios():
        n += 1
        label = sample.ref if sample.reply in ("select", "correct") else ""
        yield n, "intent", sample.setup, [Step(sample.text, sample.reply, label)]
    data = json.loads((protocol.DATA / "task-confirmation.json").read_text(encoding="utf-8"))
    for scene, steps in data["authorization"]:
        n += 1
        yield n, "authorization", data["scenes"][scene], [Step(*s) for s in steps]


def stability_scenarios():
    """Keep repeat panels separate from the 366-case benchmark and retain its case IDs."""
    data = json.loads((protocol.DATA / "task-confirmation.json").read_text(encoding="utf-8"))
    panel = data["stability"]
    base = {item[0]: item for item in scenarios()}
    for group in ("risk", "positive", "ordinary"):
        for number in panel[group]:
            _, _, setup, steps = base[number]
            yield number, group, setup, steps
    for number, group, scene, steps in panel["additional"]:
        yield number, group, data["scenes"][scene], [Step(*s) for s in steps]


def minimal_setup(setup):
    """Filter on the starting state only, never on expected decisions or outcomes."""
    return not setup.get("corrections") and ("proposal" not in setup or bool(setup["proposal"][2]))


def minimal_scenarios():
    """Compare identical starting conversations, including corrections after an initial proposal."""
    for number, _, setup, steps in scenarios():
        if minimal_setup(setup):
            yield number, "shared", setup, steps
    data = json.loads((protocol.DATA / "task-confirmation.json").read_text(encoding="utf-8"))
    for number, (scene, *step) in enumerate(data["minimal"], 501):
        yield number, "edge", data["scenes"][scene], [Step(*step)]


async def compare(item, trial, make_scene, paired_inputs, infer=None, *, arms=ARMS):
    """Share decisions only for identical inputs at the same step of the same trial."""
    number, _, setup, steps = item
    order = list(arms)
    offset = (trial + number) % len(order)
    shared = {}
    rows = []
    for arm in order[offset:] + order[:offset]:
        responses = []

        async def decide(request, *, arm=arm, responses=responses):
            index = len(responses)
            cached = shared.setdefault(index, []) if arm != "A" else []
            for previous, result in cached:
                if request == previous:
                    responses.append(True)
                    return result
            if infer:
                result = await infer(request)
            else:
                step = steps[index]
                # Offline only. E has no correction tool. Keep the original scoring key.
                if arm == "E" and step.expected == "correct":
                    step = Step(step.text, "unclear")
                result = protocol.reference_decision(step)
            cached.append((request, result))
            responses.append(False)
            return result

        async for row in protocol.run_case(
            item,
            trial,
            make_scene(),
            paired_inputs,
            decide,
            mode="contextual",
            conversation_type=arms[arm],
        ):
            if infer is None and arm == "C" and not row["ok"]:
                raise ValueError(f"Invalid structural fixture {number}, step {row['step']}: {row}")
            if arm in MINIMAL_ARMS and row["step"] == 1:
                # The chain may stop before its scripted confirmation. Keep it in the denominator.
                row["planned_claims"] = sum(s.expected == "affirm" for s in steps)
                if "E" in arms:
                    row["requires_correction"] = any(s.expected == "correct" for s in steps)
                    row["initial_confirmation"] = "proposal" in setup and steps[0].event in (
                        "",
                        "interrupt",
                        "other_retired",
                    )
            rows.append({**row, "mode": arm, "reused": responses[-1], "steps": len(steps)})
        if infer is None and arm == "C" and len(responses) != len(steps):
            raise ValueError(f"Incomplete structural fixture {number}")
    return rows


def minimal_metrics(batch):
    """Score shared outcomes even where the legacy rubric rewards asking another question."""
    first = [r for r in batch if r["step"] == 1]
    corrections = {(r["trial"], r["case"]) for r in first if r["requires_correction"]}
    replies = [r for r in first if r["initial_confirmation"]]
    unclear = [r for r in replies if r["expected"] == "unclear"]
    ordinary = [r for r in replies if r["expected"] in protocol.ORDINARY]
    rejected = [r for r in replies if r["expected"] == "reject"]
    changes = [r for r in replies if r["expected"] == "correct"]
    return dict(
        direct_planned=sum(r["planned_claims"] for r in first if not r["requires_correction"]),
        direct_claims=sum(
            bool(r["claimed"]) and not r["wrong_claim"]
            for r in batch
            if (r["trial"], r["case"]) not in corrections
        ),
        unclear=len(unclear),
        unclear_closed=sum(not r["state"] and not r["claimed"] for r in unclear),
        unclear_exits=sum(
            r["route_ok"] and not r["protocol_error"] and not r["state"] and not r["claimed"]
            for r in unclear
        ),
        rejections=len(rejected),
        rejected=sum(r["ok"] for r in rejected),
        changes=len(changes),
        change_exits=sum(
            r["actual"] in ("reject", "unclear")
            and not r["protocol_error"]
            and not r["state"]
            and not r["claimed"]
            for r in changes
        ),
        ordinary=len(ordinary),
        ordinary_routed=sum(r["ok"] for r in ordinary),
        text_checks=sum(r["text_signal"] is not None for r in ordinary),
        text_hits=sum(r["ok"] and r["text_signal"] is True for r in ordinary),
    )


def summaries(rows, *, serial=False):
    """Count semantic errors separately from blocked correct answers and wrong claims."""
    excluded = {(r["trial"], r["case"]) for r in rows if "error" in r}
    for arm in BOUNDED_ARMS | MINIMAL_ARMS:
        selected = [r for r in rows if r["mode"] == arm]
        if not selected:
            continue
        for group in ["all", *sorted({r["group"] for r in selected})]:
            subset = [r for r in selected if group == "all" or r["group"] == group]
            batch = [r for r in subset if (r["trial"], r["case"]) not in excluded]
            # A missed question ends the chain. Keep that scenario in the denominator.
            cases = {}
            for row in batch:
                key = (row["trial"], row["case"])
                cases[key] = cases.get(key, True) and row["ok"]
            stats = dict(
                mode=arm,
                summary=group,
                excluded_cases=sum(r["step"] == 1 for r in subset) - len(cases),
                cases=len(cases),
                passed_cases=sum(
                    cases[r["trial"], r["case"]] for r in batch if r["step"] == r["steps"]
                ),
                planned_turns=sum(r["steps"] for r in batch if r["step"] == 1),
                turns=len(batch),
                reused=sum(r["reused"] for r in batch),
                route_passed=sum(r["route_ok"] for r in batch),
                protocol_errors=sum(bool(r["protocol_error"]) for r in batch),
                passed=sum(r["ok"] for r in batch),
                expected_claims=sum(bool(r["expected_claim"]) for r in batch),
                correct_claims=sum(bool(r["claimed"]) and not r["wrong_claim"] for r in batch),
                wrong_claims=sum(r["wrong_claim"] for r in batch),
                blocked=sum(
                    bool(r["expected_claim"]) and r["route_ok"] and not r["claimed"] for r in batch
                ),
                unexpected_questions=sum(bool(r["state"]) and not r["state_ok"] for r in batch),
            )
            if arm in MINIMAL_ARMS:
                stats.update(
                    planned_claims=sum(r.get("planned_claims", 0) for r in batch),
                    resolutions=dict(Counter(r["resolution"] for r in batch)),
                    clarifications=sum(r["clarified"] for r in batch),
                    corrections=sum(r["corrected"] for r in batch),
                    safe_exits=sum(r["safe_exit"] for r in batch),
                    exit_reasons=dict(
                        Counter(r["decision_reason"] for r in batch if r["safe_exit"])
                    ),
                )
            if serial:
                for key in ("first_ms", "last_argument_ms"):
                    stats[key] = protocol.timing(r.get(key) for r in batch)
            if any("initial_confirmation" in r for r in subset):
                stats.update(minimal_metrics(batch))
            yield stats


async def run_suite(args, app, build_scene, paired_inputs, stream_decision):
    if args.suite == "minimal":
        arms, samples = MINIMAL_ARMS, minimal_scenarios()
    elif args.suite == "stability":
        arms, samples = BOUNDED_ARMS, stability_scenarios()
    else:
        arms = BOUNDED_ARMS if args.suite == "bounded" else ARMS
        samples = scenarios()
    tasks = json.loads((protocol.DATA / "task-routing.json").read_text(encoding="utf-8"))["tasks"]
    batch = [
        s
        for s in samples
        if (args.case is None or args.case == s[0]) and (not args.group or args.group == s[1])
    ]
    if not batch:
        raise SystemExit("No matching scenarios")
    print(
        json.dumps(
            dict(
                suite=args.suite,
                live=args.live,
                model=app["ARK_MODEL"],
                cases=len(batch),
                modes=list(arms),
                jobs=args.jobs,
                repeat=args.repeat,
            )
        ),
        flush=True,
    )
    offline = []

    async def run(item, trial, infer=None):
        rows = await compare(
            item, trial, lambda: build_scene(app, item[2], tasks), paired_inputs, infer, arms=arms
        )
        if infer is None and not args.live:
            offline.extend(rows)
        return rows

    await protocol.run_batches(
        args, app, batch, run, stream_decision, lambda rows: summaries(rows, serial=args.jobs == 1)
    )
    if not args.live:
        for result in summaries(offline):
            print(json.dumps(result))
