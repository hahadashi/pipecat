#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline web evidence observations, independent of MCP credentials or model output."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from examples.voice import volcengine_investigation_harness as harness
from examples.voice.volcengine_brave import TOOL
from examples.voice.volcengine_web_evidence import content_fingerprint, normalize_url
from examples.voice.volcengine_web_research import (
    BRAVE_RESEARCH,
    BraveEvidencePolicy,
    search_evidence,
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://a.example/Doc", "https://a.example/Doc"),
        ("https://A.Example/Doc?utm_source=ad", "https://a.example/Doc"),
        ("https://a.example/?UTM_Campaign=1&v=2&utm_medium=x", "https://a.example/?v=2"),
        ("https://a.example:8080/?v=1&v=2#s", "https://a.example:8080/?v=1&v=2#s"),
        ("https://a.example/?q=x%2By&lang=zh&flag=", "https://a.example/?q=x%2By&lang=zh&flag="),
        ("https://a.example/?utm_custom=1", "https://a.example/?utm_custom=1"),
        ("http://a.example/Doc", "http://a.example/Doc"),
        ("https://[::1]/A?utm_id=4#/v", "https://[::1]/A#/v"),
    ],
)
def test_tracking_removal_keeps_business_parameters_and_routes(url, expected):
    assert normalize_url(url) == expected
    assert normalize_url(expected) == expected


@pytest.mark.parametrize(
    ("text", "same"),
    [
        ("支持 99 种语言", True),
        (" 支持\n <strong>99</strong>&nbsp;种语言 ", True),
        ("支持 <em>99</em> 种语言", True),
        ("支持 98 种语言", False),
        ("不支持 99 种语言", False),
        ("支持 九十九 种语言", False),
        ("支持 <99 种语言", False),
    ],
)
def test_exact_fingerprint_preserves_distinct_claims(text, same):
    assert (content_fingerprint(text) == content_fingerprint("支持 99 种语言")) is same


def response(*pairs):
    return search_evidence(
        json.dumps({"url": url, "title": "title", "description": text}) for url, text in pairs
    )


def test_query_provenance_and_raw_vs_normalized_counts():
    policy = BraveEvidencePolicy()
    base = "https://a.example/model"
    first = response(
        (base + "?utm_source=test", "摘要甲"),
        (base, "摘要甲"),
        ("https://b.example/copy", "摘要甲"),
    )
    second = response((base + "?v=2", "摘要乙"), (base, "摘要丙"))
    for query, result in [("q1", first), ("q2", second)]:
        policy.observe_tool_fetch(TOOL, {"query": query, "count": 3}, result)
        for _ in range(2):
            policy.observe_tool_result(TOOL, {"query": query, "count": 10}, result)
    assert policy.report_metadata("") == {"web_url_count": 4, "evidence_scope": "search_snippets"}
    event, fields = policy.summary_event(2)
    assert event == "web_evidence_summary"
    assert fields.pop("processing_ms") >= 0
    assert fields == {
        "search_count": 2,
        "raw_result_count": 5,
        "unique_url_count": 3,
        "unique_domain_count": 2,
        "unique_content_count": 3,
        "unique_evidence_count": 4,
        "duplicate_content_count": 2,
        "content_duplicate_ratio": 0.4,
    }
    a, b, c, d = policy.evidence.entries.values()
    assert [a.evidence_id, b.evidence_id, c.evidence_id, d.evidence_id] == ["E1", "E2", "E3", "E4"]
    assert a.normalized_url == d.normalized_url == base
    assert a.content_hash == b.content_hash != d.content_hash
    assert [o.url for o in a.observations] == [base + "?utm_source=test", base]
    assert a.observations[0].retrieved_at == json.loads(first)["retrieved_at"]
    assert d.observations[0].query == "q2"
    assert d.observations[0].description == "摘要丙"


@pytest.mark.parametrize(
    "url", ["", "file:///p", "http://", "http://[bad", "https://user:pw@a.test/"]
)
def test_no_evidence_from_invalid_sources(url):
    assert response((url, "text")) is None


def test_bad_or_unrelated_results_do_not_contribute():
    policy = BraveEvidencePolicy()
    for value in (None, "bad", "[]", '{"scope":"search_snippets","results":[null]}'):
        policy.observe_tool_fetch(TOOL, {}, value)
    policy.observe_tool_fetch("other", {}, response(("https://a.example/", "text")))
    assert not policy.urls and not policy.evidence.entries
    assert policy.summary_event(0)[1]["content_duplicate_ratio"] == 0.0


@pytest.mark.asyncio
async def test_identical_concurrent_results_from_distinct_queries_count_separately():
    result = response(("https://a.example", "one"))
    policy = BraveEvidencePolicy()
    budget = harness.InvestigationBudget("case", harness.InvestigationBudgetSettings(), policy)
    budget.start()
    cache = harness.InvestigationToolCache("case", budget)
    both = asyncio.Barrier(2)

    async def fetch():
        await both.wait()
        return result, True

    async with asyncio.timeout(3):
        answers = await asyncio.gather(
            *(cache.call(TOOL, {"query": q}, fetch) for q in ("q1", "q2", "q1"))
        )
    assert answers == [result] * 3
    assert budget.calls_started == 2
    (entry,) = policy.evidence.entries.values()
    assert {o.query for o in entry.observations} == {"q1", "q2"}
    assert policy.summary_event(2)[1]["raw_result_count"] == 2


@pytest.mark.parametrize("ending", ["", "。", "！", "？"])
def test_missing_snippet_scope_preserves_the_finding_first(ending):
    policy = BraveEvidencePolicy()
    answer = "科技展周六开幕" + ending
    assert answer not in policy.review_text(answer, final=True)
    result = response(("https://a.example/expo", "科技展周六开幕"))
    policy.observe_tool_result(TOOL, {}, result)
    assert policy.review_text(answer, final=False) == answer
    reviewed = policy.review_text(answer, final=True)
    assert reviewed == "科技展周六开幕" + (ending or "。") + "这些信息仅来自搜索摘要。"
    assert policy.review_text(reviewed, final=True) == reviewed
    assert not policy.review_text("  ", final=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["answer", "cancel", "failure"])
async def test_one_anonymous_summary_per_worker_even_on_cancellation(end):
    backend = SimpleNamespace(
        name="test", llm=SimpleNamespace(add_event_handler=Mock()), cancel=AsyncMock()
    )
    create = Mock(return_value=backend)
    worker = harness.InvestigationHarness(create, BRAVE_RESEARCH)
    args = {"query": "private topic"}
    result = response(("https://a.example/model", "private text"))
    fetch = AsyncMock(return_value=(result, True))
    emit = AsyncMock()

    async def events():
        cache, _ = create.call_args.args
        for call_id in ("one", "two"):
            assert await cache.call(TOOL, args, fetch) == result
            yield harness.BackendToolCall("result", TOOL, call_id, args, result)
        if end == "cancel":
            raise asyncio.CancelledError
        if end == "failure":
            raise TimeoutError
        yield harness.BackendOutput("根据搜索摘要，可部署。")
        yield harness.BackendIdle()

    session = Mock(send=AsyncMock(), __aiter__=Mock(side_effect=events))
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    with (
        patch.object(harness, "_BackendSession", return_value=session),
        patch.object(harness, "log_benchmark_event") as log,
    ):
        run = worker.run(
            SimpleNamespace(add_workers=AsyncMock()),
            "request",
            task_id="task",
            version=1,
            is_current=lambda: True,
            emit=emit,
        )
        if end == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            await run
    backend.cancel.assert_awaited_once()
    fetch.assert_awaited_once()
    (summary,) = [
        c.kwargs for c in log.call_args_list if c.args == ("task", "web_evidence_summary")
    ]
    assert summary["raw_result_count"] == summary["search_count"] == 1
    assert all(isinstance(v, (int, float)) for v in summary.values())
    if end == "answer":
        assert emit.await_args.args[0].spoken_text == "根据搜索摘要，可部署。"


@pytest.mark.asyncio
async def test_late_search_in_superseded_version_cannot_mutate_replacement():
    def task(task_id):
        policy = BRAVE_RESEARCH.create_evidence_policy()
        budget = harness.InvestigationBudget(task_id, harness.InvestigationBudgetSettings(), policy)
        budget.start()
        return harness.InvestigationToolCache(task_id, budget), policy

    started, release = asyncio.Event(), asyncio.Event()
    args = {"query": "same query"}

    async def delayed():
        started.set()
        await release.wait()
        return response(("https://a.example", "old")), True

    old, previous = task("old")
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        group.create_task(old.call(TOOL, args, delayed))
        await started.wait()
        new, current = task("new")
        result = response(("https://b.example", "new"))
        await new.call(TOOL, args, AsyncMock(return_value=(result, True)))
        release.set()
    assert previous.urls == {"https://a.example"}
    assert current.urls == {"https://b.example"}
    (entry,) = current.evidence.entries.values()
    assert entry.observations[0].description == "new"
    assert entry.evidence_id == "E1"


def test_summary_failure_does_not_escape_worker_cleanup():
    policy = BraveEvidencePolicy()
    budget = harness.InvestigationBudget("task", harness.InvestigationBudgetSettings(), policy)
    with patch.object(policy, "summary_event", side_effect=ValueError("private")):
        with patch.object(harness.logger, "warning") as warning:
            budget.log_evidence_summary()
    warning.assert_called_once()
    assert "private" not in str(warning.call_args)
