"""python -m app.mcp_server [--transport stdio|streamable-http] [--host 127.0.0.1] [--port 8765]"""

from app.mcp_server.server import main

main()
