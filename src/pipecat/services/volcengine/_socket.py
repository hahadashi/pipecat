"""WebSocket connections to Doubao Voice."""

import os
from inspect import signature

from websockets.asyncio.client import connect

# websockets began discovering system proxies in version 15.
_SUPPORTS_PROXY = "proxy" in signature(connect).parameters


async def connect_voice(path: str, headers: dict[str, str], *, ping_timeout: float | None = 20):
    """Connect directly or through an explicitly configured voice proxy."""
    proxy = os.getenv("VOLCENGINE_VOICE_PROXY") or None
    if proxy and not _SUPPORTS_PROXY:
        raise ValueError("VOLCENGINE_VOICE_PROXY requires websockets 15 or newer")
    options = {"proxy": proxy} if _SUPPORTS_PROXY else {}
    return await connect(
        f"wss://openspeech.bytedance.com{path}",
        additional_headers=headers,
        open_timeout=10,
        close_timeout=2,
        ping_timeout=ping_timeout,
        **options,
    )
