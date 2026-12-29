"""An MCP server: kika's reading, comparing, plotting and checking, for AI assistants.

``kika mcp FOLDER ...`` serves the evaluations under the given folders to a client that speaks
the Model Context Protocol (Claude Desktop, Claude Code, VS Code, Cursor and others). It runs on
the user's machine over stdin and stdout, opens no port, and only reads: no tool writes, moves
or downloads a file, and a path outside the given folders is refused.

* :mod:`kika.mcp.workspace` -- which files may be read, and the parsed ones kept in memory;
* :mod:`kika.mcp.tools` -- what each tool does, as plain functions that do not know about MCP;
* :mod:`kika.mcp.server` -- the tools' names, descriptions and argument schemas.

Nothing here is imported by ``import kika``.
"""
from __future__ import annotations

__all__ = ["build_server", "Workspace"]


def __getattr__(name):
    if name == "build_server":
        from .server import build_server
        return build_server
    if name == "Workspace":
        from .workspace import Workspace
        return Workspace
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
