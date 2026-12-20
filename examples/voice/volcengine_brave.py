#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Brave Search configuration shared by the installer and the voice studio."""

import json
import math
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
MCP_DIR = ROOT / "scripts" / "voice-studio" / "mcp"
PACKAGE = "@brave/brave-search-mcp-server"
TOOL = "brave_web_search"

# Web Search GET and the pinned MCP web tool use separate search and UI language codes.
# https://api-dashboard.search.brave.com/api-reference/web/search/get
_SEARCH_LANGUAGES = frozenset(
    "ar eu bn bg ca zh-hans zh-hant hr cs da nl en en-gb et fi fr gl de el gu he hi hu is "
    "it ja jp kn ko lv lt ms ml mr nb pl pt-br pt-pt pa ro ru sr sk sl es sv ta te th tr uk vi".split()
)
_UI_LANGUAGES = frozenset(
    "es-AR en-AU de-AT nl-BE fr-BE pt-BR en-CA fr-CA es-CL da-DK fi-FI fr-FR de-DE el-GR "
    "zh-HK en-IN en-ID it-IT ja-JP ko-KR en-MY es-MX nl-NL en-NZ no-NO zh-CN pl-PL en-PH "
    "ru-RU en-ZA es-ES sv-SE fr-CH de-CH zh-TW tr-TR en-GB en-US es-US".split()
)
# The locked Brave MCP 2.2.0 UI enum omits this Web Search GET locale.
_MCP_UI_LANGUAGES = _UI_LANGUAGES - {"el-GR"}
_SEARCH_ALIASES = {"zh": "zh-hans", "zh-cn": "zh-hans", "zh-tw": "zh-hant", "zh-hk": "zh-hant"}


def normalize_languages(arguments: Mapping[str, Any], *, mcp: bool = False) -> dict[str, Any]:
    """Canonicalize explicit Brave languages before cache lookup, preserving provider defaults."""
    prepared = dict(arguments)
    ui_languages = _MCP_UI_LANGUAGES if mcp else _UI_LANGUAGES
    for key, allowed in (("search_lang", _SEARCH_LANGUAGES), ("ui_lang", ui_languages)):
        if key not in arguments:
            continue
        value = arguments[key]
        if not isinstance(value, str):
            raise ValueError(key)
        value = value.strip()
        if key == "search_lang":
            value = value.lower()
            value = _SEARCH_ALIASES.get(value, value)
        if value not in allowed:
            raise ValueError(key)
        prepared[key] = value
    return prepared


class BraveConfigError(Exception):
    """A configuration failure with a log-safe reason, never a credential or URL."""


def node_entrypoint() -> tuple[str, Path]:
    """Resolve the locked package's own executable without invoking npm."""
    node = shutil.which("node")
    if not node:
        raise BraveConfigError("node_missing")
    package_dir = MCP_DIR / "node_modules" / PACKAGE
    try:
        project = json.loads((MCP_DIR / "package.json").read_text(encoding="utf-8"))
        package = json.loads((package_dir / "package.json").read_text(encoding="utf-8"))
        if package["version"] != project["dependencies"][PACKAGE]:
            raise BraveConfigError("version_mismatch")
        entry = (package_dir / package["bin"]["brave-search-mcp-server"]).resolve()
        if not entry.is_relative_to(package_dir.resolve()) or not entry.is_file():
            raise BraveConfigError("entry_missing")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise BraveConfigError("package_missing_or_invalid") from exc
    return node, entry


def node_environment(config: Mapping[str, str], *, install: bool = False) -> dict[str, str]:
    """Separate npm installation credentials from the runtime API key."""
    env = {}
    if install:
        # Unlike the MCP SDK, subprocess.run needs an explicit OS environment.
        names = (
            "PATH",
            "HOME",
            "TMPDIR",
            "TEMP",
            "TMP",
            "SYSTEMROOT",
            "SYSTEMDRIVE",
            "COMSPEC",
            "PATHEXT",
            "APPDATA",
            "LOCALAPPDATA",
            "USERPROFILE",
            "HOMEDRIVE",
            "HOMEPATH",
            "USERNAME",
            "PROCESSOR_ARCHITECTURE",
        )
        env.update({name: os.environ[name] for name in names if name in os.environ})
    else:
        env["BRAVE_API_KEY"] = config["BRAVE_API_KEY"]

    proxy = search_proxy(config)
    if proxy:
        env.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
        if install:
            env.update(npm_config_proxy=proxy, npm_config_https_proxy=proxy)
        else:
            env["NODE_USE_ENV_PROXY"] = "1"

    if config.get("BRAVE_USE_SYSTEM_CA") == "1":
        env["NODE_USE_SYSTEM_CA"] = "1"
    if ca := extra_ca_file(config):
        env["NODE_EXTRA_CA_CERTS"] = str(ca)
    return env


def search_proxy(config: Mapping[str, str]) -> str:
    """Use only the dedicated Brave proxy for either search client."""
    proxy = config.get("BRAVE_PROXY", "").strip()
    if proxy:
        try:
            url = urlsplit(proxy)
            if url.scheme not in ("http", "https") or not url.hostname or url.port == 0:
                raise ValueError
        except ValueError:
            raise BraveConfigError("invalid_proxy") from None
    return proxy


def extra_ca_file(config: Mapping[str, str]) -> Path | None:
    """Resolve the optional PEM bundle relative to the repository root."""
    extra_ca = config.get("BRAVE_EXTRA_CA_CERTS", "").strip()
    if extra_ca:
        # Both npm and Node run from MCP_DIR. Resolve relative paths at the repository root.
        try:
            ca = ROOT / Path(extra_ca).expanduser()
            if not ca.is_file():
                raise BraveConfigError("ca_file_missing")
        except (OSError, ValueError, RuntimeError):
            raise BraveConfigError("ca_file_missing") from None
        return ca
    return None


def evidence_mode() -> str:
    """Validate the background search mode independently of foreground MCP startup."""
    mode = os.getenv("VOLCENGINE_WEB_EVIDENCE_MODE", "observe").strip().lower()
    if mode not in ("off", "observe", "enhance"):
        raise BraveConfigError("invalid_evidence_mode")
    return mode


def timeout_seconds(name: str, default: float, *, config: Mapping[str, str] = os.environ) -> float:
    """Keep invalid timeouts from disabling the startup and call limits."""
    try:
        value = float(config.get(name) or default)
    except ValueError:
        raise BraveConfigError("invalid_timeout") from None
    if not math.isfinite(value) or value <= 0:
        raise BraveConfigError("invalid_timeout")
    return value


def failure_reason(message: str) -> str:
    """Report only what the upstream error establishes, without logging raw response text."""
    message = message.lower()
    if "no web results found" in message:
        return "no_results"
    if "401 " in message or "403 " in message or "subscription_token_invalid" in message:
        return "auth"
    if "429 " in message:
        return "rate_limit"
    if "certificate" in message or "cert_in_chain" in message:
        return "tls"
    if "fetch failed" in message or "econnrefused" in message:
        return "network"
    return "tool_error"
