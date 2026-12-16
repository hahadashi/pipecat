#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""GitHub-specific tools, prompts and commit evidence for the voice studio."""

import json
import re
from collections.abc import Mapping
from typing import Any

if __package__:
    from .volcengine_task_definition import EvidencePolicy, TaskDefinition
else:
    from volcengine_task_definition import EvidencePolicy, TaskDefinition


GITHUB_READ_TOOLS = (
    "get_file_contents",
    "issue_read",
    "list_commits",
    "list_issues",
    "list_pull_requests",
    "pull_request_read",
)


GITHUB_DELEGATION_INSTRUCTION = (
    "多步仓库调查、需要读改动给依据的问题交给后台 Agent。"
    "调用 delegate 时，开始调查用 operation=start，改查目标用 replace，"
    "取消调查或用户不想听其结果时用 cancel。"
    "start 和 replace 的 request 都写明完整调查目标、GitHub 仓库和用户最新要求。"
    "先调用 delegate，工具调用前不要播报确认或进度。以工具返回状态为准。"
    "成功提交或改查时只说一句简短确认，例如「好，我去查一下」。"
    "无需复述任务或承诺汇报细节。收到调查结果时忠实汇报一次。"
    "时间、网页搜索和单次 GitHub 查询直接使用前台已有工具。"
    "用户问别的事情时正常回答，保留后台调查。"
)


def _patch_sha(result: Any, arguments: Mapping[str, Any]) -> str | None:
    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except ValueError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        return None
    if any(isinstance(file, dict) and file.get("patch") for file in payload["files"]):
        sha = payload.get("sha") or arguments.get("sha")
        if (
            isinstance(sha, str)
            and 7 <= len(sha) <= 40
            and all(c in "0123456789abcdef" for c in sha)
        ):
            return sha
    return None


def _cited_patch_commits(result: str, patch_commits: set[str]) -> list[str]:
    """Identify full or unambiguous abbreviated SHAs backed by a received patch."""
    cited = set()
    for sha in re.findall(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])", result.lower()):
        matches = [commit for commit in patch_commits if commit.startswith(sha)]
        if len(matches) == 1:
            cited.add(matches[0])
    return sorted(cited)


class GitHubEvidencePolicy(EvidencePolicy):
    """Track only commits for which at least one file has a patch."""

    def __init__(self):
        """Start with no evidence from previous investigations."""
        self.patch_commits: set[str] = set()

    def observe_tool_result(
        self, name: str, arguments: Mapping[str, Any], result: Any
    ) -> tuple[str, dict[str, Any]] | None:
        """Record patches before generation and preserve the worker event timestamp."""
        if name == "get_commit" and (sha := _patch_sha(result, arguments)):
            self.patch_commits.add(sha)
            return "patch_received", {"commit": sha}
        return None

    def can_stream_first_sentence(self, sentence: str) -> bool:
        """Require a full or unambiguous abbreviated SHA from this investigation."""
        return bool(_cited_patch_commits(sentence, self.patch_commits))

    def tool_target(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Limit benchmark targets to repository coordinates."""
        return {
            key: arguments[key]
            for key in ("owner", "repo", "sha", "ref", "path")
            if key in arguments
        }

    def budget_metadata(self) -> dict[str, Any]:
        """Include the available commits in budget decisions."""
        return {"patch_commits": sorted(self.patch_commits)}

    def report_metadata(self, result: str) -> dict[str, Any]:
        """Identify cited commits for the investigation benchmark."""
        return {"cited_patch_commits": _cited_patch_commits(result, self.patch_commits)}


GITHUB_RESEARCH = TaskDefinition(
    name="github_research",
    description="开始、改查或取消一项后台 GitHub 调查。",
    request_description="开始或改查时给出完整调查目标和 GitHub owner/repo。取消时省略。",
    tool_names=("list_commits", "get_commit", "get_file_contents"),
    create_evidence_policy=GitHubEvidencePolicy,
    system_prompt=(
        "你是后台 GitHub 只读调查助手。默认仓库是 hahadashi/pipecat。"
        "调查一项代码改动时，读取候选提交要直接用 get_commit(detail=full_patch)，"
        "首次不指定 perPage，避免先读统计或只取少量文件再查一次。"
        "如果请求指定了提交 SHA，第一步只查这一条，等结果回来后再决定是否列提交历史。"
        "若 SHA 是历史截止点，只有该提交与问题相关时才把它作为答案，否则沿它向前查。"
        "没有明确 SHA 时，先列出最多六条提交，从最可能相关的一条开始读 diff。"
        "每次拿到结果先判断能否回答原问题。对于一项代码改动，确认相关提交、读到对应 "
        "diff、能说明关键改动如何产生用户问到的行为，就立即结束工具调用。"
        "在最终结论中给出对应的 SHA、文件或函数，以及实际改动。"
        "只有影响答案的关键证据缺失或相互矛盾时才继续查，且仅查询缺失的部分。"
        "例如 diff 已说明行为时，不再读取整份文件、测试或另一条提交来重复确认。"
        "用户明确要求比较多个提交或核实其他部分时，仍按要求覆盖这些范围。"
        "补充查询超时或失败时，如果已有证据能回答一部分，直接总结该部分并指出未核实之处。"
        "没有可靠证据时说明原因。进度只写内部备注。最终回复用 >> 开头，"
        "直接写给语音用户听的中文口语，默认两到三句，保留关键依据。"
        "第一句直接回答核心问题，包含已核实的提交 SHA，用中文句号结束。"
        "后续句子再解释文件、函数和细节。"
        "不用 Markdown 或代码块。写出结论后结束工具调用。"
    ),
)
