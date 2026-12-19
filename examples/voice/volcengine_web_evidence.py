#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Observe search snippets within one web investigation without changing the model input."""

import hashlib
import html
import re
from dataclasses import dataclass, field
from time import perf_counter_ns
from urllib.parse import urlsplit

if __package__:
    from .volcengine_search_provider import SearchMetadata, SearchResult
else:
    from volcengine_search_provider import SearchMetadata, SearchResult

# Keep business parameters, their order, escaped values and fragment-based routes intact.
_TRACKING_KEYS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id"}
)
_FORMATTING = re.compile(r"</?(?:strong|em|b|i|mark)\s*>", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Group validated HTTP(S) search links conservatively, without fetching the page."""
    parts = urlsplit(url)
    query = "&".join(
        pair
        for pair in parts.query.split("&")
        if pair.partition("=")[0].lower() not in _TRACKING_KEYS
    )
    return parts._replace(netloc=parts.netloc.lower(), query=query).geturl()


def content_fingerprint(description: str) -> str:
    """Ignore search highlighting and whitespace variation, preserving numbers and negation."""
    text = html.unescape(_FORMATTING.sub("", description))
    normalized = " ".join(text.split())
    # A markup-only snippet carries no comparable text. Avoid grouping unrelated placeholders.
    return hashlib.sha256((normalized or description).encode("utf-8", "surrogatepass")).hexdigest()


@dataclass(frozen=True, slots=True)
class WebObservation:
    """A single occurrence, retaining its query and retrieval time in memory only."""

    query: str
    retrieved_at: str | None
    url: str
    title: str
    description: str
    metadata: SearchMetadata | None = field(default=None, repr=False)


@dataclass(slots=True)
class WebEvidence:
    """One normalized URL and snippet pair with all its original observations."""

    evidence_id: str
    normalized_url: str
    domain: str
    content_hash: str
    observations: list[WebObservation] = field(default_factory=list)


class WebEvidenceIndex:
    """Collect provenance per investigation. Only fresh provider responses enter the index."""

    def __init__(self):
        self.entries: dict[tuple[str, str], WebEvidence] = {}
        self._processing_ns = 0

    def record(
        self, query: str, retrieved_at: str | None, snippets: tuple[SearchResult, ...]
    ) -> None:
        """Associate every valid row with its source, including cross-query duplicates."""
        start = perf_counter_ns()
        for snippet in snippets:
            url = normalize_url(snippet.url)
            digest = content_fingerprint(snippet.description)
            key = (url, digest)
            if key not in self.entries:
                self.entries[key] = WebEvidence(
                    evidence_id=f"E{len(self.entries) + 1}",
                    normalized_url=url,
                    domain=urlsplit(url).hostname or "",
                    content_hash=digest,
                )
            self.entries[key].observations.append(
                WebObservation(query, retrieved_at, **snippet.snippet(), metadata=snippet.metadata)
            )
        self._processing_ns += perf_counter_ns() - start

    def summary(self, search_count: int) -> dict[str, int | float]:
        """Return aggregate counts only. Domains do not imply independent sources."""
        entries = self.entries.values()
        rows = sum(len(e.observations) for e in entries)
        contents = len({e.content_hash for e in entries})
        duplicates = rows - contents
        metadata = [o.metadata for e in entries for o in e.observations if o.metadata is not None]
        coverage = {}
        if metadata:
            coverage = {
                "page_age_count": sum(m.page_age is not None for m in metadata),
                "article_date_count": sum(m.article_date is not None for m in metadata),
                "source_name_count": sum(m.source_name is not None for m in metadata),
                "extra_snippet_count": sum(len(m.extra_snippets) for m in metadata),
            }
        return {
            **coverage,
            "search_count": search_count,
            "raw_result_count": rows,
            "unique_url_count": len({e.normalized_url for e in entries}),
            "unique_domain_count": len({e.domain for e in entries}),
            "unique_content_count": contents,
            "unique_evidence_count": len(self.entries),
            "duplicate_content_count": duplicates,
            "content_duplicate_ratio": round(duplicates / rows, 4) if rows else 0.0,
            "processing_ms": round(self._processing_ns / 1_000_000, 3),
        }
