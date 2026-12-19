#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Verify task-local source and date observations without contacting Brave or an LLM."""

import json
from datetime import date
from unittest.mock import patch

import pytest

from examples.voice import volcengine_web_analysis as analysis
from examples.voice.volcengine_brave import TOOL
from examples.voice.volcengine_search_provider import SearchMetadata, SearchResponse, SearchResult
from examples.voice.volcengine_web_research import BraveEvidencePolicy

RETRIEVED = "2026-12-19T15:06:35+00:00"
URL = "https://github.com/example/repo"


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ("GitHub.com.:443/example/repo", "code_host"),
        ("www.github.com/example/repo/issues/123", "community"),
        ("github.com/example/repo/discussions", "community"),
        ("github.com/example/repo/issues-extra", "code_host"),
        ("docs.github.com/en", "documentation"),
        ("example.readthedocs.io/en", "documentation"),
        ("weather.sz.gov.cn", "government"),
        ("blog.csdn.net/name", "blog"),
        ("agent.csdn.net/entry", "community"),
        ("fakecsdn.net/entry", "unknown"),
        ("example.org/blog/my-post", "blog"),
        ("example.org/blogger/my-post", "unknown"),
        ("example.org/group/blog/my-post", "unknown"),
        ("github.com/blog/project", "code_host"),
        ("www.modelscope.cn/models", "model_hub"),
        ("www.weather.com.cn/weather", "weather"),
        ("pypi.org/project/example", "package_registry"),
        ("arxiv.org/abs/123", "preprint"),
        ("news.qq.com/abc", "news"),
        ("github.com.example.com/docs", "unknown"),
        ("notgithub.com", "unknown"),
        ("notreadthedocs.io", "unknown"),
        ("notgov.cn", "unknown"),
        ("foo.github.com", "unknown"),
        ("example.org/github.com/?q=docs.pipecat.ai", "unknown"),
        ("[::1]/example", "unknown"),
    ],
)
def test_source_rules_use_host_boundaries_and_specific_sections(where, expected):
    hints = SearchMetadata(source_name="GitHub", subtype="article")
    features = analysis.analyze("https://" + where, hints, RETRIEVED)
    assert features.source_type == expected
    assert features.page_kind == "article"


@pytest.mark.parametrize(
    ("value", "expected", "age"),
    [
        ("2026-12-19", date(2026, 12, 19), 0),
        ("2026-12-16T22:05:00", date(2026, 12, 16), 3),
        ("2026-12-18T23:00:00.123Z", date(2026, 12, 18), 1),
        ("2026-12-19T01:05:00+08:00", date(2026, 12, 18), 1),
        ("2026-12-18T23:05:00-0700", date(2026, 12, 19), 0),
        ("Dec 17, 2026", date(2026, 12, 17), 2),
        ("December 20, 2026", date(2026, 12, 20), -1),
        ("NOVEMBER 6, 2026", date(2026, 11, 6), 43),
    ],
)
def test_calendar_age_uses_fixed_retrieval_time_and_does_not_clamp_future_days(
    value, expected, age
):
    result = analysis.analyze(URL, SearchMetadata(page_age=value), RETRIEVED)
    assert result.page == analysis.DateHint("absolute", expected, age)
    assert result.article == analysis.DateHint("missing")
    assert result.date_delta_days is None


@pytest.mark.parametrize(
    "bad",
    [
        "2026-02-29",
        "2026-12",
        "2026-13-01",
        "Dec 32, 2026",
        "Decjunk 17, 2026",
        "2026-12-17T01:02:03+09:62",
        "0001-01-01T00:00:00+01:00",
        "12/01/2026",
        "last year",
        "9" * 5000 + " days ago",
    ],
)
def test_malformed_fields_do_not_hide_valid_siblings(bad):
    features = analysis.analyze(
        URL, SearchMetadata(page_age=bad, article_date="Feb 29, 2024"), RETRIEVED
    )
    assert features.page == analysis.DateHint("invalid")
    assert features.article.day == date(2024, 2, 29)
    assert features.date_delta_days is None
    counts = analysis.summarize([features])
    assert counts["date_invalid_count"] == 1
    assert counts["date_missing_count"] == counts["date_disagreement_count"] == 0


@pytest.mark.parametrize("retrieved", [None, "bad", "yesterday"])
def test_unknown_retrieval_time_never_defaults_to_now(retrieved):
    hints = SearchMetadata(page_age="Dec 17, 2026", article_date="2026-12-18")
    features = analysis.analyze(URL, hints, retrieved)
    assert features.page.age_days is None and features.article.age_days is None
    assert features.date_delta_days == -1


def test_different_offsets_refer_to_same_day_and_retrieval_uses_utc():
    hints = SearchMetadata(page_age="2026-12-17T00:30:00+08:00", article_date="2026-12-16")
    features = analysis.analyze(URL, hints, "2026-12-19T00:01:00+08:00")
    assert features.page.age_days == features.article.age_days == 2
    assert features.date_delta_days == 0
    counts = analysis.summarize([features])
    assert counts["date_comparable_count"] == 1
    assert counts["date_disagreement_count"] == 0


@pytest.mark.parametrize(
    ("text", "days"),
    [("3 days ago", 3), ("1 week ago", 7), ("22 hours ago", 0), ("5 minutes ago", 0)],
)
def test_rounded_durations_cannot_supply_or_disagree_with_calendar_dates(text, days):
    features = analysis.analyze(URL, SearchMetadata(age=text), RETRIEVED)
    assert features.display_age == analysis.DateHint("relative", age_days=days)
    assert features.page.day is features.article.day is features.date_delta_days is None
    counts = analysis.summarize([features])
    assert counts["date_missing_count"] == counts["relative_age_count"] == 1
    assert counts["date_comparable_count"] == 0


def batch(*metadata):
    rows = tuple(
        SearchResult(URL, "private title", "private description", item) for item in metadata
    )
    return SearchResponse(rows, RETRIEVED)


def test_task_summary_is_per_occurrence_bounded_and_private():
    response = batch(
        SearchMetadata(page_age="2026-12-20", article_date="Dec 17, 2026", subtype="FAQ"),
        SearchMetadata(page_age="2026-12-17", article_date="Dec 17, 2026", age="2 days ago"),
        SearchMetadata(page_age="2026-12-18", subtype="private subtype"),
        SearchMetadata(source_name="private profile", age="December 18, 2026"),
    )
    policy = BraveEvidencePolicy()
    before = response.model_text()
    policy.observe_tool_fetch(TOOL, {"query": "private query"}, response)
    for _ in range(2):
        policy.observe_tool_result(TOOL, {}, before)
    assert response.model_text() == before
    assert policy.report_metadata("")["web_url_count"] == 1
    (entry,) = policy.evidence.entries.values()
    assert [o.features.date_delta_days for o in entry.observations] == [3, 0, None, None]
    assert entry.observations[-1].features.display_age.age_days == 1
    _, counts = policy.summary_event(1)
    assert counts["analyzed_count"] == counts["raw_result_count"] == 4
    assert counts["source_type_counts"] == {"code_host": 4}
    assert counts["page_kind_counts"] == {"faq": 1, "unknown": 3}
    assert counts["date_disagreement_count"] == counts["date_future_count"] == 1
    assert counts["date_comparable_count"] == counts["article_date_parsed_count"] == 2
    assert counts["date_missing_count"] == counts["relative_age_count"] == 1
    assert counts["page_date_parsed_count"] == 3
    assert counts["processing_ms"] >= counts["analysis_ms"] >= 0
    assert counts["analysis_errors"] == 0
    logged = json.dumps(counts)
    assert "private" not in logged and "github.com" not in logged and "2026-" not in logged
    assert "analyzed_count" not in BraveEvidencePolicy().summary_event(0)[1]


def test_off_skips_both_analysis_and_its_telemetry():
    policy = BraveEvidencePolicy()
    with (
        patch.object(analysis, "analyze") as derive,
        patch.object(analysis, "summarize") as summarize,
    ):
        policy.observe_tool_fetch(TOOL, {}, batch(None))
        _, fields = policy.summary_event(1)
        derive.assert_not_called()
        summarize.assert_not_called()
    assert "analysis_ms" not in fields and "source_type_counts" not in fields
    assert fields["raw_result_count"] == 1


def test_feature_failure_keeps_all_evidence_and_analyzes_later_rows():
    response = batch(SearchMetadata(), SearchMetadata(page_age="2026-12-12"))
    policy = BraveEvidencePolicy()
    second = analysis.analyze(URL, response.results[1].metadata, RETRIEVED)
    with patch.object(analysis, "analyze", side_effect=[ValueError("private"), second]):
        policy.observe_tool_fetch(TOOL, {}, response)
    (entry,) = policy.evidence.entries.values()
    first, last = entry.observations
    assert first.features is None and first.metadata == SearchMetadata()
    assert last.features.page.age_days == 7
    assert policy.review_text("根据搜索摘要，回答。", final=True) == "根据搜索摘要，回答。"
    _, counts = policy.summary_event(1)
    assert counts["analyzed_count"] == counts["analysis_errors"] == 1
    assert counts["raw_result_count"] == 2
    assert "private" not in str(counts)


def test_feature_summary_failure_keeps_baseline_metrics():
    policy = BraveEvidencePolicy()
    policy.observe_tool_fetch(TOOL, {}, batch(SearchMetadata(page_age="2026-12-18")))
    with patch.object(analysis, "summarize", side_effect=RuntimeError("private")):
        _, counts = policy.summary_event(1)
    assert (
        counts["raw_result_count"]
        == counts["page_age_count"]
        == counts["analysis_summary_error"]
        == 1
    )
    assert "private" not in str(counts)
