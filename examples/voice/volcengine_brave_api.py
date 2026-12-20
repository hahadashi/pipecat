#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Brave Search HTTP adapter for the background web research tool."""

import asyncio
import ssl
from collections.abc import Mapping
from typing import Any, Literal

import certifi
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

if __package__:
    from . import volcengine_brave as brave
    from .volcengine_search_provider import SearchError, SearchResponse
else:
    import volcengine_brave as brave
    from volcengine_search_provider import SearchError, SearchResponse

_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"


class BraveSearchRequest(BaseModel):
    """Effective background parameters matching the installed MCP's web defaults."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=400, description="Public web search keywords")
    count: int = Field(default=3, ge=1, le=3)
    country: str = Field(default="US", pattern=r"^([A-Z]{2}|ALL)$")
    search_lang: str = Field(default="en", pattern=r"^[a-z]{2,3}(-[a-z]+)?$")
    ui_lang: str = Field(default="en-US", pattern=r"^[a-z]{2}-[A-Z]{2}$")
    offset: int = Field(default=0, ge=0, le=9)
    safesearch: Literal["off", "moderate", "strict"] = "moderate"
    text_decorations: bool = True
    spellcheck: bool = True
    result_filter: list[Literal["web", "query", "news", "videos", "faq", "discussions"]] = [
        "web",
        "query",
    ]
    freshness: str | None = Field(
        default=None, pattern=r"^(pd|pw|pm|py|\d{4}-\d{2}-\d{2}to\d{4}-\d{2}-\d{2})$"
    )
    units: Literal["metric", "imperial"] | None = None
    extra_snippets: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_languages(cls, data: Any) -> Any:
        """Apply the same language rules to live tool arguments and benchmark proposals."""
        return brave.normalize_languages(data) if isinstance(data, Mapping) else data


def _ssl_context(config: Mapping[str, str]) -> ssl.SSLContext:
    if config.get("BRAVE_USE_SYSTEM_CA") == "1":
        import truststore

        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cafile=certifi.where())
    else:
        context = ssl.create_default_context(cafile=certifi.where())
    if ca := brave.extra_ca_file(config):
        context.load_verify_locations(cafile=str(ca))
    return context


def _rows(payload: Any):
    """Project only the result groups exposed by the MCP, in the same order."""
    if not isinstance(payload, dict):
        raise SearchError("invalid_response")
    for group in ("web", "news", "videos"):
        section = payload.get(group)
        rows = section.get("results") if isinstance(section, dict) else None
        if group == "web" and not (isinstance(rows, list) and rows):
            raise SearchError("no_results")
        if isinstance(rows, list):
            yield from rows


class BraveAPIProvider:
    """Reuse one HTTP connection pool without sharing search results across calls."""

    provider_id = "api"

    def __init__(self, config: Mapping[str, str]):
        """Configure one client for the service lifetime.

        Args:
            config: Voice Studio environment with Brave-specific connection settings.
        """
        key = config.get("BRAVE_API_KEY", "").strip()
        if not key:
            raise brave.BraveConfigError("missing_key")
        self._timeout = brave.timeout_seconds("BRAVE_MCP_CALL_TIMEOUT_SECS", 8, config=config)
        url = brave.search_proxy(config)
        context = _ssl_context(config)
        proxy = httpx.Proxy(url, ssl_context=context) if url.lower().startswith("https://") else url
        self._client = httpx.AsyncClient(
            proxy=proxy or None,
            verify=context,
            trust_env=False,
            follow_redirects=False,
            timeout=self._timeout,
            headers={"Accept": "application/json", "X-Subscription-Token": key},
        )

    def prepare(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Normalize defaults before deduplication. Reject unsupported parameters locally."""
        try:
            request = BraveSearchRequest.model_validate(arguments)
        except ValidationError:
            raise SearchError("invalid_arguments") from None
        if len(request.query.split()) > 50:
            raise SearchError("invalid_arguments")
        return request.model_dump(exclude_none=True)

    async def search(self, arguments: Mapping[str, Any], *, observe: bool) -> SearchResponse:
        """Send one request with a wall-clock limit and sanitized errors."""
        params = dict(arguments)
        params["q"] = params.pop("query")
        if groups := params.pop("result_filter", None):
            params["result_filter"] = ",".join(groups)
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.get(_ENDPOINT, params=params)
        except (TimeoutError, httpx.TimeoutException):
            raise SearchError("timeout") from None
        except httpx.HTTPError:
            raise SearchError("network") from None
        if not response.is_success:
            reason = {401: "auth", 403: "auth", 429: "rate_limit"}.get(
                response.status_code, "http_error"
            )
            raise SearchError(reason, http_status=response.status_code)
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            raise SearchError("invalid_response") from None
        return SearchResponse.from_rows(_rows(payload), observe=observe)

    async def close(self) -> None:
        """Release the pool at service shutdown."""
        await self._client.aclose()
