#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Offline comparisons of Brave web responses, HTTP behavior and optional metadata."""

import asyncio
import json
import ssl
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from examples.voice import volcengine_brave as brave
from examples.voice import volcengine_brave_api as api
from examples.voice.volcengine_search_provider import SearchError, mcp_response

ROW = {
    "url": "https://a.example/doc",
    "title": "Article",
    "description": "主摘要",
    "extra_snippets": ["private snippet", "", 123],
    "profile": {"name": "source"},
    "article": {"date": "Dec 17, 2026"},
    "page_age": "2026-12-16T22:05:00",
    "age": "3 days ago",
    "language": "zh",
    "subtype": "article",
}
CONFIG = {"BRAVE_API_KEY": "dummy-key"}


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.delenv("BRAVE_MCP_CALL_TIMEOUT_SECS", raising=False)
    return api.BraveAPIProvider(CONFIG)


@pytest.mark.parametrize(
    "given,expected",
    [
        ("zh", "zh-hans"),
        (" ZH ", "zh-hans"),
        ("zh-CN", "zh-hans"),
        ("zh-hans", "zh-hans"),
        ("zh-Hant", "zh-hant"),
        ("zh-TW", "zh-hant"),
        ("zh-HK", "zh-hant"),
        ("en-gb", "en-gb"),
        ("pt-br", "pt-br"),
    ],
)
def test_brave_search_language_aliases(provider, given, expected):
    raw = {"query": "模型", "search_lang": given, "ui_lang": "zh-CN"}
    prepared = provider.prepare(raw)
    assert prepared["search_lang"] == expected
    assert prepared["ui_lang"] == "zh-CN" and prepared["country"] == "US"
    assert raw["search_lang"] == given
    assert api.BraveSearchRequest.model_validate_json(json.dumps(raw)).search_lang == expected


def test_brave_ui_language_is_independent_of_query_and_search_language(provider):
    assert provider.prepare({"query": "q", "ui_lang": "el-GR"})["ui_lang"] == "el-GR"
    explicit = provider.prepare({"query": "中文", "ui_lang": "zh-TW"})
    assert explicit["search_lang"] == "en" and explicit["ui_lang"] == "zh-TW"
    assert provider.prepare({"query": "中文", "search_lang": "zh"})["ui_lang"] == "en-US"


def test_config_uses_only_dedicated_proxy_and_trust(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTPS_PROXY", "http://global.invalid")
    monkeypatch.setattr(brave, "ROOT", tmp_path)
    pem = tmp_path / "brave cert.pem"
    pem.touch()
    with (
        patch.object(api.httpx, "AsyncClient") as client,
        patch.object(api.ssl, "create_default_context") as context,
    ):
        api.BraveAPIProvider(CONFIG)
        assert client.call_args.kwargs["proxy"] is None
        assert client.call_args.kwargs["trust_env"] is False
        assert not client.call_args.kwargs["follow_redirects"]
        settings = dict(CONFIG, BRAVE_PROXY="http://127.0.0.1:1234", BRAVE_EXTRA_CA_CERTS=pem.name)
        api.BraveAPIProvider(settings)
        assert client.call_args.kwargs["proxy"] == settings["BRAVE_PROXY"]
        context.return_value.load_verify_locations.assert_called_once_with(cafile=str(pem))


def test_system_certificate_store_keeps_verification_enabled():
    pytest.importorskip("truststore")
    context = api._ssl_context({"BRAVE_USE_SYSTEM_CA": "1"})
    assert context.check_hostname
    assert context.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize(
    "config,reason",
    [
        ({}, "missing_key"),
        (dict(CONFIG, BRAVE_MCP_CALL_TIMEOUT_SECS="0"), "invalid_timeout"),
        (dict(CONFIG, BRAVE_PROXY="file:///tmp/test"), "invalid_proxy"),
        (dict(CONFIG, BRAVE_EXTRA_CA_CERTS="missing-path.pem"), "ca_file_missing"),
    ],
)
def test_invalid_configuration(config, reason):
    with pytest.raises(brave.BraveConfigError, match=reason):
        api.BraveAPIProvider(config)


@pytest.mark.parametrize(
    "args",
    [
        {"query": " "},
        {"query": "a " * 51},
        {"query": "x" * 401},
        {"query": "q", "count": 4},
        {"query": "q", "freshness": "yesterday"},
        {"query": "q", "search_lang": "zz"},
        {"query": "q", "search_lang": "zh-fake"},
        {"query": "q", "search_lang": ["zh"]},
        {"query": "q", "ui_lang": "zh-hans"},
        {"query": "q", "ui_lang": "xx-XX"},
        {"query": "q", "ui_lang": None},
        {"query": "q", "result_filter": ["unknown"]},
        {"query": "q", "url": "https://unknown.example/"},
        {"query": "q", "extra_snippets": "true"},
    ],
)
def test_invalid_parameters_rejected_without_request(provider, args):
    with pytest.raises(SearchError, match="^invalid_arguments$"):
        provider.prepare(args)


@pytest.mark.asyncio
@pytest.mark.parametrize("observe", [True, False])
async def test_same_rows_date_conflicts_and_extra_snippets_stay_private(provider, observe):
    second = dict(
        ROW,
        title="other",
        profile=[],
        article=42,
        age={},
        extra_snippets="not a list",
        url="https://b.example",
        page_age=123,
    )
    news = dict(ROW, title="news", url="https://c.example")
    videos = dict(ROW, title="video", url="https://d.example")
    payload = {
        "web": {"results": [dict(ROW, url="data:bad"), ROW, None, second]},
        "news": {"results": [news]},
        "videos": {"results": [videos]},
        "faq": {"results": [ROW]},
        "discussions": {"results": [ROW]},
    }
    requests = []

    async def send(request, **kwargs):
        requests.append(request)
        return httpx.Response(200, json=payload)

    with patch.object(provider._client, "send", side_effect=send):
        res = await provider.search(
            provider.prepare({"query": "  中英 & audio  "}), observe=observe
        )
    await provider.close()
    assert provider._client.is_closed
    (request,) = requests
    assert request.url.host == "api.search.brave.com" and request.url.path == "/res/v1/web/search"
    assert str(request.url).startswith("https://")
    assert "dummy-key" not in str(request.url)
    assert request.headers["X-Subscription-Token"] == "dummy-key"
    assert dict(request.url.params) == dict(
        q="中英 & audio",
        count="3",
        country="US",
        search_lang="en",
        ui_lang="en-US",
        offset="0",
        safesearch="moderate",
        text_decorations="true",
        spellcheck="true",
        result_filter="web,query",
    )
    rows = [ROW, second, news, videos]
    projected = [{k: r[k] for k in ("url", "title", "description")} for r in rows]
    mcp = mcp_response([json.dumps(projected)], observe=observe)
    assert replace(res, retrieved_at=mcp.retrieved_at).model_text() == mcp.model_text()
    assert json.loads(res.model_text())["results"] == projected
    if not observe:
        assert all(x.metadata is None for x in res.results)
        return
    details = res.results[0].metadata
    assert details.source_name == "source"
    assert details.article_date == "Dec 17, 2026"
    assert details.page_age == "2026-12-16T22:05:00"
    assert details.extra_snippets == ("private snippet",)
    assert (details.age, details.language, details.subtype) == ("3 days ago", "zh", "article")
    other = res.results[1].metadata
    assert other.age is other.source_name is other.article_date is other.page_age is None
    assert not other.extra_snippets


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response,reason",
    [
        (httpx.Response(401, text="secret"), "auth"),
        (httpx.Response(403), "auth"),
        (httpx.Response(429), "rate_limit"),
        (httpx.Response(422, text="secret"), "http_error"),
        (httpx.Response(503), "http_error"),
        (httpx.Response(302, headers={"Location": "https://other.example"}), "http_error"),
        (httpx.Response(200, text="secret"), "invalid_response"),
        (httpx.Response(200, json=[]), "invalid_response"),
        (
            httpx.Response(200, json={"web": {"results": []}, "news": {"results": [ROW]}}),
            "no_results",
        ),
        (httpx.Response(200, json={"web": {"results": [{"title": "partial"}]}}), "no_results"),
        (httpx.ConnectError("secret"), "network"),
        (httpx.ReadTimeout("secret"), "timeout"),
    ],
)
async def test_single_request_failure_does_not_expose_remote_data(provider, response, reason):
    with patch.object(provider._client, "get", side_effect=[response]) as get:
        with pytest.raises(SearchError, match=f"^{reason}$") as caught:
            await provider.search(provider.prepare({"query": "private"}), observe=True)
        expected = (
            response.status_code
            if isinstance(response, httpx.Response) and not response.is_success
            else None
        )
        assert caught.value.http_status == expected
        get.assert_awaited_once()
    await provider.close()


@pytest.mark.asyncio
async def test_deadline_works_even_if_peer_never_finishes(provider):
    async def blocked(*args, **kwargs):
        await asyncio.Event().wait()

    provider._timeout = 0.01
    with patch.object(provider._client, "get", AsyncMock(side_effect=blocked)):
        with pytest.raises(SearchError, match="^timeout$"):
            async with asyncio.timeout(2):
                await provider.search(provider.prepare({"query": "test"}), observe=True)
    await provider.close()


@pytest.mark.asyncio
async def test_explicit_filters_are_forwarded_in_one_request(provider):
    args = provider.prepare(
        dict(
            query="模型",
            country="CN",
            search_lang="zh-hans",
            ui_lang="zh-CN",
            result_filter=["web", "news"],
            freshness="pm",
            extra_snippets=False,
            units="metric",
        )
    )
    with patch.object(
        provider._client, "get", return_value=httpx.Response(200, json={"web": {"results": [ROW]}})
    ) as get:
        await provider.search(args, observe=True)
        get.assert_awaited_once()
        sent = get.await_args.kwargs["params"]
        assert sent["q"] == "模型" and sent["result_filter"] == "web,news"
        assert sent["extra_snippets"] is False
        for key in ("country", "search_lang", "ui_lang", "freshness", "units"):
            assert sent[key] == args[key]
    await provider.close()


def test_repeated_url_and_content_keep_distinct_occurrences_and_dates():
    from examples.voice.volcengine_web_research import BraveEvidencePolicy

    policy = BraveEvidencePolicy()
    for query, date in (("one", "2026-11-05"), ("two", "2026-12-01")):
        response = mcp_response([json.dumps(dict(ROW, page_age=date))], observe=True)
        policy.observe_tool_fetch(brave.TOOL, {"query": query}, response)
        policy.observe_tool_result(brave.TOOL, {"query": query}, response.model_text())
    (entry,) = policy.evidence.entries.values()
    assert [(r.query, r.metadata.page_age) for r in entry.observations] == [
        ("one", "2026-11-05"),
        ("two", "2026-12-01"),
    ]
    summary = policy.summary_event(2)[1]
    assert summary["page_age_count"] == summary["raw_result_count"] == 2
    assert summary["unique_evidence_count"] == 1
