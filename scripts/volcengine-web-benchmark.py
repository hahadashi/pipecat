#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Probe first searches or replay a fixed Brave response. Never execute proposed tools."""

import argparse
import asyncio
import hashlib
import json
import os
import re
import runpy
import statistics
import subprocess
import sys
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

from openai import AsyncOpenAI

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.workers.llm.backend_llm_worker import BACKEND_PAIRING_INSTRUCTION, _split_spoken

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/voice-studio/web-benchmark.json"
ARCHIVE = ROOT / "log/brave-research/3.2.2.1"
FIXED_TIME = "2026-12-19T15:06:35+00:00"
OUTPUT = ROOT / "log/web-benchmarks"
PROMPTS = ("baseline", "guided", "dated")
PROMPT_COMPARISONS = {"abc": PROMPTS, "compare-parallel": ("dated", "parallel")}


def digest(data: Any) -> str:
    """Fingerprint the exact serialized input without copying search text into metrics."""
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Case:
    """A fixed tool exchange with a separate, evaluator-only review criterion.

    Parameters:
        name: Stable sample identifier.
        group: Synthetic probe, recorded question or repeated search control.
        question: Explicit request delegated to the worker.
        rubric: What a reviewer should check, never sent to the model.
        arguments: Original tool parameters.
        result: Serialized baseline response.
        enhanced: The same response with the optional production evidence projection.
        reference_time: Fixed task start independent of the search result and host clock.
        expected_year: Evaluator-only expected calendar year for the initial query probes.
    """

    name: str
    group: str
    question: str
    rubric: str
    arguments: dict
    result: str
    enhanced: str
    reference_time: str = FIXED_TIME
    expected_year: int | None = None


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cases(suite: str, archive: Path = ARCHIVE) -> list[Case]:
    """Fail closed on missing, incomplete or mismatched study data before any inference."""
    from volcengine_brave_api import _rows
    from volcengine_search_provider import SearchResponse
    from volcengine_web_evidence import prepare_search

    fixtures = _read(FIXTURES)
    cases = []
    if suite != "recorded":
        for item in fixtures["synthetic"]:
            rows = SearchResponse.from_rows(item["results"], observe=True).results
            if len(rows) != len(item["results"]):
                raise ValueError(f"Invalid synthetic result for {item['id']}")
            response = SearchResponse(rows, FIXED_TIME)
            cases.append(
                Case(
                    item["id"],
                    "synthetic",
                    item["question"],
                    item["rubric"],
                    {"query": item["query"], "count": 3},
                    response.model_text(),
                    prepare_search(response, enhance=True)[0],
                )
            )
    if suite != "synthetic":
        plan = _read(archive / "cases.json")
        if [c["id"] for c in plan] != [f"case-{i:02}" for i in range(1, 17)]:
            raise ValueError("Expected the original 16 Brave cases in order")
        for item in plan:
            name = item["id"]
            label = item.get("base", name)
            question, rubric = fixtures["recorded"][label]
            original = _read(archive / "pipecat-output" / f"{name}.json")["text"]
            raw = _read(archive / "raw-api" / f"{name}.json")
            rows = SearchResponse.from_rows(_rows(raw), observe=True).results
            response = SearchResponse(rows, json.loads(original)["retrieved_at"])
            text = response.model_text()
            if text != original:
                raise ValueError(f"Search response mismatch for {name}")
            group = "control" if label != name else "recorded"
            enhanced, _ = prepare_search(response, enhance=True)
            cases.append(Case(name, group, question, rubric, item["args"], text, enhanced))
    return cases


def initial_cases() -> list[Case]:
    """These questions have no tool history. Their rubrics stay in the manifest."""
    return [
        Case(
            item["id"],
            "initial",
            item["question"],
            item["rubric"],
            {},
            "",
            "",
            reference_time=item["start"],
            expected_year=item["expected_year"],
        )
        for item in _read(FIXTURES)["initial"]
    ]


async def schema(app: dict):
    """Discover the production API schema locally, without a real key or a search request."""
    env = {
        "BRAVE_API_KEY": "not-used",
        "VOLCENGINE_WEB_SEARCH_PROVIDER": "api",
        "VOLCENGINE_WEB_EVIDENCE_MODE": "observe",
    }
    with patch.dict(os.environ, env, clear=True):
        async with AsyncExitStack() as stack:
            (tool,) = app["_web_research_tools"](stack, [])
            return app["FunctionSchema"](
                tool.name, tool.description, tool.properties, tool.required
            )


async def build_request(
    app: dict, tool, case: Case, mode: str, evidence: str = "observe", prompt: str = "baseline"
) -> dict:
    """Match the worker prompt, synchronous tool serialization and optional budget closeout."""
    from volcengine_investigation_harness import InvestigationBudget

    definition = app["web_research_definition"](
        prompt, reference_time=datetime.fromisoformat(case.reference_time)
    )
    messages = [{"role": "user", "content": case.question}]
    if mode != "initial":
        result = case.enhanced if evidence == "enhance" else case.result
        call_id = "call_replay"
        function = {"name": tool.name, "arguments": json.dumps(case.arguments, ensure_ascii=False)}
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"type": "function", "id": call_id, "function": function}],
                },
                # Pipecat's aggregator JSON-encodes even a tool result that is already a string.
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(result, ensure_ascii=False),
                },
            ]
        )
    context = app["LLMContext"](messages=messages, tools=[tool])
    settings = app["InvestigationBudgetSettings"](
        mode="enforce" if mode == "closeout" else "observe", max_mcp_calls=1
    )
    budget = InvestigationBudget("", settings, definition.create_evidence_policy())
    budget.start()
    if mode != "initial":
        budget.tool_decision(tool.name, case.arguments, cached=False)
    budget.prepare_response(app["LLMContextFrame"](context))
    params = await OpenAILLMAdapter().get_llm_invocation_params(
        context,
        system_instruction=definition.prompt_for_run() + "\n\n" + BACKEND_PAIRING_INSTRUCTION,
        convert_developer_to_user=not app["GuardedLLM"].supports_developer_role,
    )
    if mode != "closeout":
        params.pop("tool_choice", None)
    return dict(
        model=app["ARK_MODEL"],
        **params,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"thinking": {"type": "disabled"}},
    )


def classify(text: str, tools: list[str], finish: str | None) -> dict:
    """Keep raw model output separate from subjective review and delivery behavior."""
    _, spoken = _split_spoken(text.strip())
    if finish not in ("stop", "tool_calls") or re.search(r"[|｜]DSML", text, re.I):
        outcome = "invalid"
    elif tools:
        outcome = "search" if all(t == "brave_web_search" for t in tools) else "invalid"
    else:
        outcome = "answer" if spoken and finish == "stop" else "unmarked"
    row = {"outcome": outcome, "finish": finish, "proposed_calls": len(tools), "text": text}
    if outcome == "answer":
        row.update(
            mentions_snippet="摘要" in spoken,
            starts_marked=text.strip().startswith(">>"),
            han_count=len(re.findall(r"[\u3400-\u9fff]", spoken)),
            sentence_count=len(re.findall(r"[。！？!?]+", spoken)),
        )
    return row


async def sample(client: AsyncOpenAI, request: dict) -> dict:
    """Measure one streamed decision or answer. Tool proposals are never executed."""
    start = perf_counter()
    first = None
    finish = None
    text = ""
    tools = {}
    arguments: dict[int, str] = {}
    usage = None
    try:
        async with asyncio.timeout(35):
            async with await client.chat.completions.create(**request) as stream:
                async for part in stream:
                    usage = part.usage or usage
                    if not part.choices:
                        continue
                    choice = part.choices[0]
                    finish = choice.finish_reason or finish
                    delta = choice.delta
                    if first is None and (delta.content or delta.tool_calls):
                        first = round((perf_counter() - start) * 1000)
                    text += delta.content or ""
                    for call in delta.tool_calls or ():
                        name = call.function.name if call.function else None
                        tools[call.index] = tools.get(call.index, "") + (name or "")
                        chunk = getattr(call.function, "arguments", None)
                        arguments[call.index] = arguments.get(call.index, "") + (chunk or "")
    except Exception as exc:
        return {"outcome": "error", "error": type(exc).__name__}
    outcome = classify(text, list(tools.values()), finish)
    if outcome["outcome"] == "search":
        # Retain only the public keywords and time filters for the fixed benchmark questions.
        from volcengine_brave_api import BraveSearchRequest

        searches = []
        for index in sorted(tools):
            try:
                call = BraveSearchRequest.model_validate_json(arguments[index])
            except ValueError:
                searches.append(None)
            else:
                searches.append({"query": call.query, "freshness": call.freshness})
        outcome["searches"] = searches
    return {
        "first_ms": first,
        "total_ms": round((perf_counter() - start) * 1000),
        "input_tokens": usage.prompt_tokens if usage else None,
        "output_tokens": usage.completion_tokens if usage else None,
        **outcome,
    }


def query_year_status(row: dict, expected_year: int) -> str:
    """Check only explicit keyword years, not the freshness filter or full date semantics."""
    if not row.get("searches") or None in row["searches"]:
        return "unscorable"
    years = {
        int(year)
        for search in row["searches"]
        for year in re.findall(r"(?<!\d)20\d{2}(?!\d)", search["query"])
    }
    if not years:
        return "unspecified"
    return "match" if years == {expected_year} else "conflict"


def summarize(rows: list[dict]) -> dict:
    """Separate decisions, controlled summaries, controls and missing measurements."""
    stats = {}
    groups = {(r["group"], r["mode"]) for r in rows}
    groups.update(("main", r["mode"]) for r in rows if r["group"] not in ("control", "initial"))
    for group, mode in sorted(groups):
        subset = [
            r
            for r in rows
            if r["mode"] == mode
            and (r["group"] == group or (group == "main" and r["group"] != "control"))
        ]
        answers = [r for r in subset if r["outcome"] == "answer"]
        measured = [r for r in subset if r["outcome"] in ("answer", "search")]
        decisions = {}
        for row in measured:
            decisions.setdefault(row["id"], []).append(row["outcome"])
        summary = {
            "outcomes": dict(Counter(r["outcome"] for r in subset)),
            "proposed_calls": sum(r.get("proposed_calls", 0) for r in subset),
            "multi_call_proposals": sum(r.get("proposed_calls", 0) > 1 for r in subset),
            "mentions_snippet": sum(r["mentions_snippet"] for r in answers),
            "starts_marked": sum(r["starts_marked"] for r in answers),
            "over_90_han": sum(r["han_count"] > 90 for r in answers),
            "two_sentence_marks": sum(r["sentence_count"] == 2 for r in answers),
        }
        summary["invalid_arguments"] = sum(r.get("searches", []).count(None) for r in subset)
        if mode == "initial":
            summary["query_year"] = dict(Counter(r["query_year"] for r in subset))
        if mode == "decision":
            summary["repeated_cases"] = sum(len(v) >= 2 for v in decisions.values())
            summary["changed_decisions"] = sum(len(set(v)) > 1 for v in decisions.values())
        for key in ("first_ms", "total_ms", "input_tokens", "output_tokens"):
            values = [r[key] for r in measured if r.get(key) is not None]
            summary[key] = {
                "n": len(values),
                "median": statistics.median(values) if values else None,
            }
        stats[f"{group}/{mode}"] = summary
    return stats


def write_json(path: Path, value: Any):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_revision() -> str:
    """Keep local exports usable on hosts without Git."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


async def main(args):
    sys.path.insert(0, str(ROOT / "examples/voice"))
    app = runpy.run_path(str(ROOT / "examples/voice/volcengine-cascade.py"))
    prompt = args.prompt
    if args.mode == "initial" and (args.suite != "synthetic" or args.evidence):
        raise SystemExit("首次检索仅使用内置题目，不指定 --suite all/recorded 或 --evidence。")
    comparison = PROMPT_COMPARISONS.get(prompt)
    if comparison and args.evidence not in (None, "enhance"):
        raise SystemExit("提示词对照固定使用增强证据，请移除 --evidence 或改为 enhance。")
    try:
        cases = initial_cases() if args.mode == "initial" else load_cases(args.suite)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"缺少本地样本 {exc.filename}，可用 --suite synthetic 运行内置用例。"
        ) from None
    modes = ("decision", "closeout") if args.mode == "both" else (args.mode,)
    tool = await schema(app)
    evidence = args.evidence or ("enhance" if comparison else "observe")
    if args.mode == "initial":
        evidence = "none"
    if comparison:
        variants = [(p, p, evidence) for p in comparison]
    elif evidence == "paired":
        variants = [(e, prompt, e) for e in ("observe", "enhance")]
    else:
        variants = [(evidence, prompt, evidence)]
    jobs = [
        (case, mode, p, e, await build_request(app, tool, case, mode, e, p))
        for case in cases
        for mode in modes
        for _, p, e in variants
    ]
    print(f"{len(cases)} cases, {len(jobs) * args.repeat} Ark requests planned. No Brave calls.")
    if not args.live:
        print("Dry run only. Add --live to send the fixed public or synthetic evidence to Ark.")
        return
    if not (key := os.getenv("ARK_API_KEY", "").strip()):
        raise SystemExit("请先配置 ARK_API_KEY。")
    directory = OUTPUT / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(mode=0o700, parents=True)
    revision = await asyncio.to_thread(check_revision)
    write_json(
        directory / "manifest.json",
        {
            "base_head": revision,
            "model": app["ARK_MODEL"],
            "options": vars(args),
            "runner_hash": digest(Path(__file__).read_text(encoding="utf-8")),
            "cases_hash": digest(_read(FIXTURES)),
            "cases": {
                case.name: {
                    "question": case.question,
                    "rubric": case.rubric,
                    "reference_time": case.reference_time,
                    "expected_year": case.expected_year,
                    "result_hash": digest(case.result),
                    "enhanced_hash": digest(case.enhanced),
                }
                for case in cases
            },
        },
    )
    print(directory, flush=True)
    rows = []
    limit = asyncio.Semaphore(2)
    async with AsyncOpenAI(
        api_key=key, base_url=app["ARK_URL"], timeout=30, max_retries=0
    ) as client:

        async def run(case, mode, prompt_mode, evidence_mode, params, trial):
            async with limit:
                row = {
                    "id": case.name,
                    "group": case.group,
                    "mode": mode,
                    "prompt": prompt_mode,
                    "evidence": evidence_mode,
                    "evidence_changed": case.enhanced != case.result,
                    "trial": trial,
                    "input_hash": digest(params),
                    **await sample(client, params),
                }
                if case.expected_year is not None:
                    row["query_year"] = query_year_status(row, case.expected_year)
                rows.append(row)
                with (directory / "runs.jsonl").open("a", encoding="utf-8") as out:
                    print(json.dumps(row, ensure_ascii=False), file=out)
                print(
                    case.name,
                    mode,
                    prompt_mode,
                    evidence_mode,
                    trial,
                    row["outcome"],
                    row.get("error", ""),
                    flush=True,
                )

        for trial in range(1, args.repeat + 1):
            # Counterbalance the order within a case across trials.
            ordered = jobs if trial % 2 or len(variants) == 1 else reversed(jobs)
            await asyncio.gather(*(run(*job, trial) for job in ordered))
    stats = {
        label: summarize([r for r in rows if r["prompt"] == p and r["evidence"] == e])
        for label, p, e in variants
    }
    write_json(directory / "summary.json", stats if len(stats) > 1 else next(iter(stats.values())))
    if any(r["outcome"] == "error" for r in rows):
        raise SystemExit("部分请求失败，详见本机 runs.jsonl。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("synthetic", "recorded", "all"), default="synthetic")
    parser.add_argument(
        "--mode", choices=("decision", "closeout", "both", "initial"), default="both"
    )
    parser.add_argument("--evidence", choices=("observe", "enhance", "paired"))
    parser.add_argument(
        "--prompt", choices=(*PROMPTS, "parallel", *PROMPT_COMPARISONS), default="baseline"
    )
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    parser.add_argument(
        "--live", action="store_true", help="Send requests to Ark. May incur charges."
    )
    asyncio.run(main(parser.parse_args()))
