"""Read-only local clock tool for the Volcengine voice studio."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.mcpserver import MCPServer

server = MCPServer("voice-studio-clock")


@server.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> dict[str, str]:
    """Get the current local date and time for an IANA zone, e.g. Asia/Shanghai."""
    try:
        zone = ZoneInfo(timezone)
    except (ValueError, ZoneInfoNotFoundError):
        return {"error": "Unknown IANA timezone. Use a zone such as Asia/Shanghai."}
    return {"timezone": zone.key, "local_time": datetime.now(zone).isoformat(timespec="seconds")}


if __name__ == "__main__":
    server.run(transport="stdio")
