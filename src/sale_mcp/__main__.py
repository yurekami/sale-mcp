"""Entry point for running SALE MCP server via python -m sale_mcp."""

from sale_mcp.server import mcp

if __name__ == "__main__":
    mcp.run()
