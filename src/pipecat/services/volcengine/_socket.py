"""Direct WebSocket connections to Doubao Voice."""

from inspect import signature

from websockets.asyncio.client import connect

# websockets began discovering system proxies in version 15.
_DIRECT_OPTIONS = {"proxy": None} if "proxy" in signature(connect).parameters else {}


async def connect_voice(path: str, headers: dict[str, str]):
    """Open a direct connection without macOS automatic proxy discovery."""
    return await connect(
        f"wss://openspeech.bytedance.com{path}",
        additional_headers=headers,
        open_timeout=10,
        close_timeout=2,
        **_DIRECT_OPTIONS,
    )
