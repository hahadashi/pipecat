#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Convert GitHub MCP file results into bounded, source-attributed text for the model."""

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote, urlsplit

from mcp.types import EmbeddedResource, TextContent, TextResourceContents

MAX_FILE_CHARS = 24000


def file_result(arguments: Mapping[str, Any], results, error) -> tuple[str, bool]:
    """Accept full-file evidence only for a matching, pinned resource with intact text."""
    repo = f"{arguments.get('owner', '')}/{arguments.get('repo', '')}"
    path = str(arguments.get("path") or "").lstrip("/")
    sha = str(arguments.get("sha") or "")
    ref = str(arguments.get("ref") or "")
    source = {"repo": repo, "path": path, "revision": sha or ref}

    def output(status, body=""):
        payload = dict(source, status=status, text=body)
        if status != "complete":
            payload["limitation"] = "未核实该版本的完整文件，不能声称读过全文。"
        return json.dumps(payload, ensure_ascii=False), status == "complete"

    if error or results is None or getattr(results, "is_error", getattr(results, "isError", False)):
        return output("failed")
    text = "".join(item.text for item in results.content if isinstance(item, TextContent))
    resources = [item.resource for item in results.content if isinstance(item, EmbeddedResource)]
    if not resources:
        # Keep directory listings available without promoting receipts to file evidence.
        if text.lstrip().startswith(("[", "{")):
            return output("listing_or_unverified", text[:MAX_FILE_CHARS])
        return output("no_body")
    if len(resources) != 1 or not isinstance(resources[0], TextResourceContents):
        return output("unsupported")
    resource = resources[0]
    uri = urlsplit(str(resource.uri))
    location = unquote(uri.netloc + uri.path)
    prefix, sep, actual_path = location.partition("/contents/")
    if (
        uri.scheme != "repo"
        or not sep
        or not path
        or actual_path != path
        or not prefix.lower().startswith(repo.lower() + "/")
    ):
        return output("source_mismatch")
    version = prefix[len(repo) + 1 :]
    if sha and version != "sha/" + sha:
        return output("version_mismatch")
    if not sha and ref and version not in (ref, "refs/heads/" + ref, "refs/tags/" + ref):
        return output("version_mismatch")
    body = resource.text
    if not body.strip():
        return output("no_body")
    if (
        len(body) > MAX_FILE_CHARS
        or re.search(r"truncated|partial content", text, re.I)
        or re.search(r"\.\.\.\s*\[truncated\]\s*$", body, re.I)
    ):
        return output("partial", body[:MAX_FILE_CHARS])
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or ref:
        return output("unpinned", body)
    # The download receipt identifies the blob, not the commit in the resource URI.
    digest = re.search(r"\bSHA:\s*([0-9a-f]{40})\b", text, re.I)
    if not digest:
        return output("unverified", body)
    raw = body.encode()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    if blob != digest[1].lower():
        return output("content_mismatch")
    return output("complete", body)
