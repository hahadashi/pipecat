#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voice Studio configuration and checks on references to in-call investigations."""

import re
import unicodedata
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .volcengine_investigation_registry import InvestigationRef

DEFAULT_MAX_PENDING_REPORTS = 4


def empty_turn_recovery_mode(env: Mapping[str, str]) -> Literal["native", "handoff"]:
    """Select an empty-turn policy independently of task availability."""
    key = "VOLCENGINE_EMPTY_TURN_RECOVERY_MODE"
    mode = env.get(key, "").strip().lower() or "native"
    if mode not in ("native", "handoff"):
        raise ValueError(f"{key} 仅支持 native 或 handoff")
    return mode


def investigation_capacity(env: Mapping[str, str]) -> int:
    """Validate the per-call limit shared by the launcher and the voice pipeline."""
    key = "VOLCENGINE_INVESTIGATION_MAX_CONCURRENT"
    raw = env.get(key, "").strip() or "1"
    if raw not in ("1", "2"):
        raise ValueError(f"{key} 仅支持 1 或 2")
    return int(raw)


def task_snapshot_mode(
    env: Mapping[str, str],
) -> Literal["off", "observe", "enhance", "guided", "query"]:
    """Select foreground snapshot instrumentation independently of admission policy."""
    key = "VOLCENGINE_TASK_SNAPSHOT_MODE"
    mode = env.get(key, "").strip().lower() or "off"
    if mode not in ("off", "observe", "enhance", "guided", "query"):
        raise ValueError(f"{key} 仅支持 off、observe、enhance、guided 或 query")
    return mode


def task_confirmation_mode(env: Mapping[str, str], *, capacity: int) -> Literal["off", "single"]:
    """Opt in to a single confirmation question only on dual-capacity calls."""
    key = "VOLCENGINE_TASK_CONFIRMATION_MODE"
    mode = env.get(key, "").strip().lower() or "off"
    if mode not in ("off", "single"):
        raise ValueError(f"{key} 仅支持 off 或 single")
    return "single" if mode == "single" and capacity == 2 else "off"


def multi_start_enabled(env: Mapping[str, str], *, capacity: int, confirmation: str) -> bool:
    """Enable batch admission only for dual capacity without the confirmation protocol."""
    key = "VOLCENGINE_MULTI_START_MODE"
    value = env.get(key, "").strip() or "off"
    if value not in ("off", "parallel"):
        raise ValueError(f"{key} 仅支持 off 或 parallel")
    if value == "parallel" and (capacity != 2 or confirmation != "off"):
        raise ValueError(f"{key}=parallel 要求双任务容量为 2，且确认模式为 off")
    return value == "parallel"


def investigation_queue_capacity(env: Mapping[str, str], *, parallel_starts: bool) -> int:
    """Validate the optional per-call waiting limit independently of execution capacity."""
    key = "VOLCENGINE_INVESTIGATION_MAX_QUEUED"
    raw = env.get(key, "").strip() or "0"
    if not raw.isascii() or not raw.isdecimal():
        raise ValueError(f"{key} 仅支持非负整数")
    limit = int(raw)
    if limit and not parallel_starts:
        raise ValueError(f"{key} 大于 0 时要求 VOLCENGINE_MULTI_START_MODE=parallel")
    return limit


def investigation_report_capacity(env: Mapping[str, str]) -> int:
    """Limit started investigations still owing a first frame in parallel mode."""
    key = "VOLCENGINE_INVESTIGATION_MAX_PENDING_REPORTS"
    raw = env.get(key, "").strip() or str(DEFAULT_MAX_PENDING_REPORTS)
    if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"{key} 仅支持正整数")
    return int(raw)


def multi_task_changes(env: Mapping[str, str]) -> bool:
    """Allow targeting one of several investigations unless the call opts out."""
    key = "VOLCENGINE_MULTI_TASK_CHANGES"
    raw = env.get(key, "").strip() or "1"
    if raw not in ("0", "1"):
        raise ValueError(f"{key} 仅支持 0 或 1")
    return raw == "1"


DUAL_REFERENCE_RULES = (
    "多项时只操作用户明确点名的编号或唯一业务。若两项同为代码调查或同为网页调查，"
    "仅说业务名无法定位，先问用户要操作哪个编号，禁止猜选。"
    "多项时用户只说算了、全部取消或对象不清时不调工具，"
    "简短列出编号和主题，让用户明确说出操作和编号。不可自行选择最新任务。"
)

_SINGLE_START_RULE = "每轮最多发起一个委派操作。同一句提出两项独立调查时先问先查哪项。"
_DUAL_START = (
    "本通电话最多同时受理两项调查，可以同类。每次推理以当前任务表的可用名额、编号和状态为准。"
    "用户分轮提出独立调查（如保留原调查、另外再查）且有空位时，立即调用 delegate 的 start，"
    "省略 investigation_ref，不要询问是否替换，不要等待前一项汇报。"
    "第二项调查也直接委派，定位最新提交、搜集资料均交给新调查完成，不先在前台查询。"
    f"{_SINGLE_START_RULE}普通插问不影响调查。"
)
_DUAL_CHANGE = (
    "start 和 replace 的 task_type 指新调查类型，request 写清目标和篇幅要求。"
    "操作已有调查必须传 investigation_ref，使用当前任务表中的 T 编号，不能用提交序号或 SHA 代替。"
    "整通电话按受理顺序固定编号，第一项或第一个调查永远指 T1，第二项指 T2，依此类推。"
    "只有当前任务表中的编号可操作。旧任务结束、取消或被替换后不重排，不把剩下的一项改称第一项。"
    "用户点名已退出的编号时说明它已不在进行中，不调用工具，也不改动其他任务。"
    "介绍或澄清时直接报表中的实际 T 编号和主题，历史受理回执不能证明任务仍在执行。"
    "明确改查用 replace，取消或不用汇报用 cancel，明确要求重播暂停的结论才用 retry_delivery。"
    "仅当目标仍在当前任务表且明确要求取消时，调用 delegate，只有收到 cancelled 回执才能说已取消。"
    "只有一项且未点名时，听到算了不用汇报了，应对该项调用 delegate 的 cancel。"
    f"{DUAL_REFERENCE_RULES}"
)
_START_RECEIPT_RULE = (
    "满额时说明未启动也未排队，不能擅自替换。先调用再确认，只按实际回执回答。"
    "仅 delegated 表示已受理，简短确认一次并说出编号和主题。"
)
_DUAL_RECEIPTS = _START_RECEIPT_RULE + (
    "investigation_limit_reached 表示满额，investigation_target_required 表示未执行，需询问具体编号，"
    "stale_request 或 no_investigation 表示原目标已失效。失败时不要重试或改动其他任务。"
    "delivery_retry_scheduled 后由程序重播。转述后台结论时仅汇报本次指定的结果，不重复其他任务。"
)
DUAL_TASK_INSTRUCTIONS = _DUAL_START + _DUAL_CHANGE + _DUAL_RECEIPTS


def enable_parallel_starts(params: dict, *, max_queued: int = 0, query: bool = False) -> None:
    """Apply after change restrictions, which may have rewritten the dual-task rules."""
    first, *rest = params["messages"]
    policy = (
        "名额不足也不要合并或截掉调查，程序按顺序安排启动和排队，合计容量不足时整批不受理。"
        "queued 表示已受理但尚未启动。"
        if max_queued
        else "名额不足也不要合并或截掉调查，程序统一受理或询问优先级，不排队。"
    )
    if max_queued and not query:
        policy += "查询进度以当前任务表为准。"
    capacity = "本通电话最多同时执行两项调查" + (
        f"，另可排队 {max_queued} 项" if max_queued else ""
    )
    rules = (
        capacity + "。以当前任务表为准，已完成待汇报不占执行位，启动还受未开播数量限制。"
        "独立调查直接委派，不必等待前一项汇报。定位提交、搜集资料交给后台。"
        "按用户要独立汇报的调查结果数决定新建数量。综合对比、多目标合成一份报告或同一项的多个分析维度，仅一次 delegate start。"
        "结合上文，只补全尚未受理的调查，已受理的不再新建。"
        "每项独立新调查各调用一次 delegate，在同一次模型响应中按用户顺序完整提交，"
        "每次 operation=start，各带一个 task_type 和独立完整的 request。"
        f"{policy}"
        "新建时只输出工具调用，受理反馈由程序播报。"
        "不得混合新建和其他操作，不把否定、询问或改查当成新增。其余情况每轮最多一个操作。普通插问不影响调查。"
    )
    if params.get("tool_choice") == "none":
        rules = "本次只根据工具回执或指定结果回答，不发起新调查。"
    content = (
        first["content"]
        .replace(_DUAL_START, rules)
        .replace(_START_RECEIPT_RULE, "不能擅自替换。只按实际回执回答。")
    )
    params["messages"] = [{**first, "content": content}, *rest]


def restrict_changes(params: dict, reason: str, *, query: bool = False) -> None:
    """Limit this inference only. Keep the shared tool schema intact for later turns."""
    tools = params.get("tools") or []
    for index, tool in enumerate(tools):
        if tool.get("function", {}).get("name") != "delegate":
            continue
        delegate = deepcopy(tool)
        operation = delegate["function"]["parameters"]["properties"]["operation"]
        operation["enum"] = ["start", "retry_delivery"]
        operation["description"] = "仅新建独立调查或重播已暂停的汇报。"
        params["tools"] = [*tools[:index], delegate, *tools[index + 1 :]]
        break
    messages = params.get("messages")
    if not messages or messages[0].get("role") not in ("system", "developer"):
        return
    first = messages[0]
    content = first.get("content")
    if not isinstance(content, str):
        return
    explanation = (
        "有多项调查时暂不支持取消或改查。"
        if reason == "multi_task_change_disabled"
        else "本轮没有可变更的原调查。"
    )
    explanation += "用户要求变更时说明限制，不能改用新建或承诺成功。"
    if not query:
        explanation += "可以按任务表回答进度。"
    rules = (
        explanation + "multi_task_change_disabled 表示多项调查期间未执行变更。"
        "仅重播已暂停的汇报时传入原调查编号。"
    )
    params["messages"] = [
        {
            **first,
            "content": content.replace(DUAL_TASK_INSTRUCTIONS, _DUAL_START + _DUAL_RECEIPTS)
            + rules,
        },
        *messages[1:],
    ]


@dataclass(frozen=True, slots=True)
class TaskChoice:
    """One task visible when the user made a request, without retaining its worker."""

    ref: "InvestigationRef"
    task_type: str


_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_NUMBER = r"[\d零〇一二两三四五六七八九十百千万]+"
_LABEL = re.compile(rf"(?<![a-z0-9])t\s*({_NUMBER})(?![a-z0-9])", re.I)
_NUMBERED_TASK = re.compile(
    rf"(?:任务(?:编号)?|调查编号)\s*({_NUMBER})(?!{_NUMBER}|\s*[笔个项起直])"
    rf"|({_NUMBER})\s*号\s*(?:任务|调查)"
)
_ORDINAL = re.compile(
    rf"第\s*({_NUMBER})\s*[项个](?!\s*(?:代码)?(?:提交|改动|变更(?!为)|修改(?!为|成)|版本|文件))"
)
_ORDINAL_RANGE = re.compile(rf"第\s*{_NUMBER}\s*[、和及或到至]\s*第?\s*{_NUMBER}\s*[项个]")
_NAMED_TASK = re.compile(rf"第\s*{_NUMBER}\s*[项个]\s*(?:后台)?(?:调查|任务)")
_ACTIONS = {
    "cancel": r"取消|算了|停掉|停止|终止|撤销|放弃|别查|不查|不用(?:再)?(?:查|调查|汇报|报告|了)|不需要(?:查|调查|汇报|了)|不要再查",
    "replace": r"改查|改为|改成|换成|换为|替换|改一下|改调查|改到|还是(?:查|分析|调查|看)",
    "retry_delivery": r"重播|重新播|再播|再放|再讲|重新汇报|再汇报|再说一遍",
}


def _task_label(number: str) -> str:
    """Keep invalid numbers distinct from an utterance with no number at all."""
    digits = number.translate(_DIGITS)
    if tens := re.fullmatch(r"([1-9]?)十([1-9]?)", digits):
        digits = (tens[1] or "1") + (tens[2] or "0")
    return f"T{digits}" if re.fullmatch(r"[1-9][0-9]*", digits) else "?"


def _uses_task_ordinals(text: str) -> bool:
    """Leave an unqualified selection such as '深入分析第一项' to the business context."""
    text = re.sub(r"\s+", "", text)
    return bool(_NAMED_TASK.search(text)) or any(
        re.search(pattern, text) for pattern in _ACTIONS.values()
    )


def task_labels(text: str, *, require_context: bool = False) -> set[str]:
    """Read absolute admission numbers without consulting the remaining task order."""
    text = unicodedata.normalize("NFKC", text)
    labels = {_task_label(n) for n in _LABEL.findall(text)}
    labels.update(_task_label(a or b) for a, b in _NUMBERED_TASK.findall(text))
    # Before the model chooses an operation, an ordinal could also refer to commits.
    # Once a control call is proposed, always check the number even for an unfamiliar verb.
    if not require_context or _uses_task_ordinals(text):
        labels.update(_task_label(n) for n in _ORDINAL.findall(text))
        if _ORDINAL_RANGE.search(text):
            labels.add("?")
    return labels


def without_task_ordinals(text: str) -> str:
    """Exclude the task in '把第二项改查第一笔提交' from commit selection."""
    return _ORDINAL.sub("", text) if _uses_task_ordinals(text) else text


def _cancel_clause(text: str, selected: TaskChoice, choices: tuple[TaskChoice, ...]) -> str:
    """Narrow 'keep T1, cancel T2' only when both clauses explicitly name different tasks."""
    clauses = [part.strip() for part in re.split(r"[,。;!?]", text) if part.strip()]
    if len(clauses) != 2:
        return ""
    keep, cancel = clauses
    if re.search(r"保留|继续", cancel):
        keep, cancel = cancel, keep
    if not re.search(_ACTIONS["cancel"], cancel) or re.search(r"保留|继续", cancel):
        return ""
    if not task_labels(cancel) or re.search(_ACTIONS["cancel"], keep):
        return ""
    kept = task_labels(keep)
    others = {c.ref.label for c in choices if c != selected}
    return cancel if len(kept) == 1 and kept <= others else ""


def matches_request(
    text: str,
    operation: str,
    selected: TaskChoice,
    choices: tuple[TaskChoice, ...],
    terms: Mapping[str, tuple[str, ...]],
) -> bool:
    """Require independent evidence in this utterance before acting on a model-selected ID."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\s+", "", normalized)
    if not re.search(_ACTIONS[operation], text):
        return False
    if re.search(
        r"全部|所有|都(?:别|不|停|取消)|两[个项](?:任务|调查)?(?:都|一起)|没说|没让|没有让|"
        r"(?:别|不|不要|不用|不需要)(?:再|去)?(?:取消|停|改|换|重播|重新播)",
        text,
    ):
        return False
    if operation == "cancel":
        if re.search(r"如何取消|怎么取消|取消了吗|是否取消|取消了没|取消过|改查|改成|换成", text):
            return False
        if re.search(r"保留|继续", text):
            normalized = _cancel_clause(normalized, selected, choices)
            if not normalized:
                return False
            text = re.sub(r"\s+", "", normalized)
    labels = task_labels(normalized)
    if operation == "replace":
        if re.search(r"另外|保留|新增|再开|不要改|别改", text):
            return False
        # A replacement may name a different business after the verb.
        before, *rest = re.split(r"改查|改为|改成|换成|换为|改到", text, maxsplit=1)
        if rest and before:
            text = before
    kinds = {name for name, words in terms.items() if any(w.lower() in text for w in words)}
    if kinds and kinds != {selected.task_type}:
        return False
    if labels:
        return labels == {selected.ref.label}
    if len(choices) == 1:
        return True
    return bool(kinds) and sum(item.task_type in kinds for item in choices) == 1
