"""Digi-Manual MCP server (stdio). Exposes retrieval as a tool."""
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import rag

mcp = MCPServer("digi-manual")


@mcp.tool()
def search_regulations(query: str, top_k: int = 5) -> dict[str, Any]:
    """Search the Wyoming Game & Fish regulations. Returns passages with scores."""
    try:
        chunks, vectors = rag.load_index()
        scores = vectors @ rag.embed([query], "search_query")[0]
    except (OSError, RuntimeError) as e:
        # ToolError passes the reason through to the client.
        raise ToolError(str(e)) from e
    best = scores.argsort()[::-1][:max(1, min(top_k, 20))]
    return {"passages": [{
        "doc": chunks[i].get("doc", "regulations"),
        "page": chunks[i]["page"],
        "section": chunks[i].get("section", ""),
        "text": chunks[i]["text"],
        "score": round(float(scores[i]), 4),
    } for i in best]}


if __name__ == "__main__":
    mcp.run("stdio")
