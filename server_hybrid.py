"""Digi-Manual MCP server (stdio) with hybrid BM25 + dense retrieval.

Drop-in alternative to server.py: same tool name and output fields, plus a
`mode` argument and per-passage `bm25` / `rrf` scores.
"""
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import hybrid

mcp = MCPServer("digi-manual")


@mcp.tool()
def search_regulations(query: str, top_k: int = 5,
                       mode: Literal["hybrid", "dense", "keyword"] = "hybrid") -> dict[str, Any]:
    """Search the Wyoming Game & Fish regulations by meaning and by exact words
    (hunt area numbers, license types, species). Returns passages with scores."""
    try:
        return {"passages": hybrid.search(query, top_k, mode)}
    except (OSError, RuntimeError) as e:
        raise ToolError(str(e)) from e


if __name__ == "__main__":
    mcp.run("stdio")
