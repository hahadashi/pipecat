#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Share per-occurrence features between evidence observations and optional model input."""

import hashlib
import html
import re
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any
from urllib.parse import urlsplit

if __package__:
    from . import volcengine_web_analysis as analysis
    from .volcengine_search_provider import SearchMetadata, SearchResponse
else:
    import volcengine_web_analysis as analysis
    from volcengine_search_provider import SearchMetadata, SearchResponse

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
class PreparedSearch:
    """A fresh response with one analysis per occurrence, kept out of the tool cache.

    Parameters:
        response: Original provider data.
        features: Parsed features in result order, including gaps for failed rows.
        analysis_ns: Time to derive and project the features.
        enhanced_count: Number of snippets with nonempty fields, or None in observation mode.
    """

    response: SearchResponse
    features: tuple[analysis.WebAnalysis | None, ...]
    analysis_ns: int
    enhanced_count: int | None


def prepare_search(response: SearchResponse, *, enhance: bool) -> tuple[str, PreparedSearch]:
    """Analyze once before caching. Each projection failure falls back to that row's snippet."""
    start = perf_counter_ns()
    features = []
    projections = [] if enhance else None
    for row in response.results:
        feature = None
        fields = {}
        if row.metadata is not None:
            try:
                feature = analysis.analyze(row.url, row.metadata, response.retrieved_at)
                if enhance:
                    fields = feature.model_fields()
            except Exception:
                # Optional analysis cannot invalidate this hit or shift subsequent fields.
                feature = None
        features.append(feature)
        if projections is not None:
            projections.append(fields)
    prepared = PreparedSearch(
        response,
        tuple(features),
        perf_counter_ns() - start,
        sum(bool(f) for f in projections) if projections is not None else None,
    )
    return response.model_text(evidence=projections), prepared


@dataclass(frozen=True, slots=True)
class WebObservation:
    """A single occurrence, retaining its query and retrieval time in memory only."""

    query: str
    retrieved_at: str | None
    url: str
    title: str
    description: str
    metadata: SearchMetadata | None = field(default=None, repr=False)
    features: analysis.WebAnalysis | None = field(default=None, repr=False)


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
        self._analysis_ns = 0
        self._analysis_errors = 0
        self._enhanced_count: int | None = None

    def record(self, query: str, prepared: PreparedSearch) -> None:
        """Associate every valid row with its source, including cross-query duplicates."""
        start = perf_counter_ns()
        self._analysis_ns += prepared.analysis_ns
        if prepared.enhanced_count is not None:
            self._enhanced_count = (self._enhanced_count or 0) + prepared.enhanced_count
        for snippet, feature in zip(prepared.response.results, prepared.features, strict=True):
            if snippet.metadata is not None and feature is None:
                self._analysis_errors += 1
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
                WebObservation(
                    query,
                    prepared.response.retrieved_at,
                    **snippet.snippet(),
                    metadata=snippet.metadata,
                    features=feature,
                )
            )
        self._processing_ns += prepared.analysis_ns + perf_counter_ns() - start

    def summary(self, search_count: int) -> dict[str, Any]:
        """Return aggregate counts only. Domains do not imply independent sources."""
        entries = self.entries.values()
        observations = [o for e in entries for o in e.observations]
        rows = len(observations)
        contents = len({e.content_hash for e in entries})
        duplicates = rows - contents
        metadata = [o.metadata for o in observations if o.metadata is not None]
        coverage = {}
        if metadata:
            coverage = {
                "analysis_ms": round(self._analysis_ns / 1_000_000, 3),
                "analysis_errors": self._analysis_errors,
                "page_age_count": sum(m.page_age is not None for m in metadata),
                "article_date_count": sum(m.article_date is not None for m in metadata),
                "source_name_count": sum(m.source_name is not None for m in metadata),
                "extra_snippet_count": sum(len(m.extra_snippets) for m in metadata),
            }
            if self._enhanced_count is not None:
                coverage["enhanced_result_count"] = self._enhanced_count
            try:
                coverage.update(
                    analysis.summarize([o.features for o in observations if o.features])
                )
            except Exception:
                # Keep baseline counts even if the optional feature summary fails.
                coverage["analysis_summary_error"] = 1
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
