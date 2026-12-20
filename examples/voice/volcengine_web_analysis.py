#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Describe a search occurrence without scoring, filtering or fetching the linked page."""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal
from urllib.parse import urlsplit

if __package__:
    from .volcengine_search_provider import SearchMetadata
else:
    from volcengine_search_provider import SearchMetadata

# Keep platform rules independent of brand names in titles, profiles and query strings.
_HOSTS = {
    "github.com": "code_host",
    "gist.github.com": "code_host",
    "gitlab.com": "code_host",
    "bitbucket.org": "code_host",
    "modelscope.cn": "model_hub",
    "huggingface.co": "model_hub",
    "pypi.org": "package_registry",
    "npmjs.com": "package_registry",
    "arxiv.org": "preprint",
    "docs.github.com": "documentation",
    "docs.livekit.io": "documentation",
    "docs.pipecat.ai": "documentation",
    "docs.python.org": "documentation",
    "stackoverflow.com": "community",
    "reddit.com": "community",
    "zhihu.com": "community",
    "blog.csdn.net": "blog",
    "zhuanlan.zhihu.com": "blog",
    "dev.to": "blog",
    "medium.com": "blog",
    "news.qq.com": "news",
    "weather.com.cn": "weather",
    "accuweather.com": "weather",
}
_PAGE_KINDS = frozenset({"article", "faq", "location", "software", "video", "generic"})
_MONTHS = {
    name: i
    for i, name in enumerate(
        "january february march april may june july august september october november december".split(),
        start=1,
    )
}
_MONTHS.update({name[:3]: n for name, n in _MONTHS.items()})
_ENGLISH = re.compile(r"([a-z]{3,9}) ([0-9]{1,2}), ([0-9]{4})")
_ISO = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:?[0-5][0-9])?)?"
)
_RELATIVE = re.compile(r"([0-9]{1,6}) (second|minute|hour|day|week)s? ago")
_SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}


def _source_type(url: str) -> str:
    parts = urlsplit(url)
    host = (parts.hostname or "").removesuffix(".").removeprefix("www.")
    if host == "github.com" and re.match(r"^/[^/]+/[^/]+/(issues|discussions)(/|$)", parts.path):
        return "community"
    if host in _HOSTS:
        return _HOSTS[host]
    if host == "csdn.net" or host.endswith(".csdn.net"):
        return "community"
    if host.endswith(".readthedocs.io"):
        return "documentation"
    if host.endswith((".gov.cn", ".gov")) or host == "gov.cn":
        return "government"
    # A dedicated blog section can also appear on an otherwise unclassified site.
    # Check known platforms first: /blog/project can be a repository path.
    if re.match(r"^/blog/[^/]+", parts.path):
        return "blog"
    return "unknown"


def _calendar_day(value: str | None) -> date | None:
    """Normalize explicit offsets to UTC, leaving zone-free calendar dates as supplied."""
    if not value:
        return None
    try:
        if _ISO.fullmatch(value):
            stamp = datetime.fromisoformat(value)
            return (stamp.astimezone(UTC) if stamp.tzinfo else stamp).date()
        # Brave uses English month names even on non-English hosts. Avoid process locale.
        if match := _ENGLISH.fullmatch(value.lower()):
            month, day, year = match.groups()
            return date(int(year), _MONTHS.get(month, 0), int(day))
    except (ValueError, OverflowError):
        return None
    return None


@dataclass(frozen=True, slots=True)
class DateHint:
    """One independent date field, preserving uncertainty.

    Parameters:
        status: Whether the provider supplied a usable date, a duration, or neither.
        day: Calendar date for an explicit date only.
        age_days: Signed calendar-day distance from retrieval, or whole days of a duration.
    """

    status: Literal["absolute", "relative", "missing", "invalid"]
    day: date | None = None
    age_days: int | None = None


def _date_hint(value: str | None, retrieved: date | None) -> DateHint:
    if not value:
        return DateHint("missing")
    if day := _calendar_day(value):
        return DateHint("absolute", day, (retrieved - day).days if retrieved else None)
    if match := _RELATIVE.fullmatch(value.lower()):
        amount, unit = match.groups()
        return DateHint("relative", age_days=int(amount) * _SECONDS[unit] // 86400)
    return DateHint("invalid")


@dataclass(frozen=True, slots=True)
class WebAnalysis:
    """Private features of one search result, independent of other hits on the same URL.

    Parameters:
        source_type: Host or known section of a host, with no implied authority.
        page_kind: Bounded provider subtype, independent of the hosting platform.
        page: Provider page date hint.
        article: Provider article date hint.
        display_age: Separate human-readable age hint, never used to fill a date.
    """

    source_type: str
    page_kind: str
    page: DateHint
    article: DateHint
    display_age: DateHint

    def model_fields(self) -> dict[str, str | bool]:
        """Project only known source types and unambiguous calendar fields."""
        fields: dict[str, str | bool] = {}
        if self.source_type != "unknown":
            fields["source_type"] = self.source_type
        if self.article.day is not None:
            fields["article_date"] = self.article.day.isoformat()
        if self.page.day is not None:
            fields["page_date"] = self.page.day.isoformat()
        if self.date_delta_days:
            fields["date_disagreement"] = True
        return fields

    @property
    def date_delta_days(self) -> int | None:
        """Return page day minus article day when both dates are explicit."""
        if self.page.day is None or self.article.day is None:
            return None
        return (self.page.day - self.article.day).days


def analyze(url: str, metadata: SearchMetadata, retrieved_at: str | None) -> WebAnalysis:
    """Derive observational features solely from the current result and retrieval time."""
    retrieved = _calendar_day(retrieved_at)
    subtype = (metadata.subtype or "").lower()
    return WebAnalysis(
        source_type=_source_type(url),
        page_kind=subtype if subtype in _PAGE_KINDS else "unknown",
        page=_date_hint(metadata.page_age, retrieved),
        article=_date_hint(metadata.article_date, retrieved),
        display_age=_date_hint(metadata.age, retrieved),
    )


def summarize(analyses: list[WebAnalysis]) -> dict[str, Any]:
    """Count occurrences, using bounded labels and no user or provider text in logs."""
    deltas = [delta for a in analyses if (delta := a.date_delta_days) is not None]
    pairs = [(a.page, a.article) for a in analyses]
    return {
        "analyzed_count": len(analyses),
        "source_type_counts": dict(Counter(a.source_type for a in analyses)),
        "page_kind_counts": dict(Counter(a.page_kind for a in analyses)),
        "page_date_parsed_count": sum(p.day is not None for p, _ in pairs),
        "article_date_parsed_count": sum(d.day is not None for _, d in pairs),
        "date_missing_count": sum(p.status == d.status == "missing" for p, d in pairs),
        "date_invalid_count": sum("invalid" in (p.status, d.status) for p, d in pairs),
        "date_comparable_count": len(deltas),
        "date_disagreement_count": sum(delta != 0 for delta in deltas),
        "date_future_count": sum(
            any(h.age_days is not None and h.age_days < 0 for h in pair) for pair in pairs
        ),
        "relative_age_count": sum(a.display_age.status == "relative" for a in analyses),
    }
