#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Validated search rows shared by the background providers and the task evidence index."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlsplit


class SearchError(Exception):
    """A log-safe reason for failure, without the query, URL or upstream message."""

    def __init__(self, reason: str, *, http_status: int | None = None):
        """Keep the optional HTTP status separate from the stable reason code."""
        super().__init__(reason)
        self.http_status = http_status


@dataclass(frozen=True, slots=True)
class SearchMetadata:
    """Optional source fields kept on one observation, including unmodified date hints."""

    source_name: str | None = None
    page_age: str | None = None
    article_date: str | None = None
    age: str | None = None
    language: str | None = None
    subtype: str | None = None
    extra_snippets: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "SearchMetadata":
        """Ignore malformed optional fields independently of the main snippet."""

        def text(value: Any) -> str | None:
            return (value.strip() or None) if isinstance(value, str) else None

        def nested(key: str, field: str) -> str | None:
            data = row.get(key)
            return text(data.get(field)) if isinstance(data, dict) else None

        extras = row.get("extra_snippets")
        return cls(
            source_name=nested("profile", "name") or text(row.get("source")),
            page_age=text(row.get("page_age")),
            article_date=nested("article", "date"),
            age=text(row.get("age")),
            language=text(row.get("language")),
            subtype=text(row.get("subtype")),
            extra_snippets=tuple(s for v in extras if (s := text(v)))
            if isinstance(extras, list)
            else (),
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    """An attributable main snippet with optional data private to its task."""

    url: str
    title: str
    description: str
    metadata: SearchMetadata | None = None

    @classmethod
    def parse(cls, row: Any, *, observe: bool = False) -> "SearchResult | None":
        """Only retain snippets with a usable address, title and description."""
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("title", "url", "description")
        ):
            return None
        url = row["url"].strip()
        try:
            parts = urlsplit(url)
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.username is not None
            ):
                return None
        except ValueError:
            return None
        return cls(
            url,
            row["title"].strip(),
            row["description"].strip(),
            SearchMetadata.from_row(row) if observe else None,
        )

    def snippet(self) -> dict[str, str]:
        """Allowlist fields that may enter the model context."""
        return {"url": self.url, "title": self.title, "description": self.description}


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """One fresh search with a shared retrieval timestamp for all valid rows."""

    results: tuple[SearchResult, ...]
    retrieved_at: str | None

    @classmethod
    def from_rows(cls, rows: Iterable[Any], *, observe: bool) -> "SearchResponse":
        """Validate in provider order and discard unrelated result shapes."""
        results = tuple(s for row in rows if (s := SearchResult.parse(row, observe=observe)))
        if not results:
            raise SearchError("no_results")
        return cls(results, datetime.now(UTC).isoformat(timespec="seconds"))

    def model_text(self, *, evidence: list[dict[str, str | bool]] | None = None) -> str:
        """Attach optional, projected fields by position, preserving duplicate URLs."""
        rows: list[dict[str, Any]] = [s.snippet() for s in self.results]
        if evidence is not None:
            for row, fields in zip(rows, evidence, strict=True):
                if fields:
                    row["evidence"] = fields
        return json.dumps(
            {
                "scope": "search_snippets",
                "retrieved_at": self.retrieved_at,
                "results": rows,
            },
            ensure_ascii=False,
        )


class SearchProvider(Protocol):
    """One backend per registered search tool. The service owns its connection."""

    provider_id: str

    def prepare(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return effective arguments before taking a budget slot or cache lock."""
        ...

    async def search(self, arguments: Mapping[str, Any], *, observe: bool) -> SearchResponse:
        """Run one bounded fetch, raising SearchError on failure."""
        ...

    async def close(self) -> None:
        """Release provider resources when their owning service shuts down."""
        ...


def mcp_response(chunks: Iterable[str], *, observe: bool) -> SearchResponse:
    """Read individual MCP text chunks and ignore malformed or non-JSON receipts."""

    def rows():
        for chunk in chunks:
            try:
                payload = json.loads(chunk)
            except ValueError:
                continue
            yield from payload if isinstance(payload, list) else [payload]

    return SearchResponse.from_rows(rows(), observe=observe)
