"""
Run the server over stdio: `python -m jax_finance_mcp`.

stdout carries the MCP protocol, so logs go to stderr. MCP clients keep
little of a server's stderr, so set JAX_FINANCE_MCP_LOG_FILE to a path to
append the same log there as well: warm-up timings, each tool call and its
duration, and errors with their arguments and stack traces.

Warm-up runs in a background thread, so the client's handshake isn't held up
by compilation (MCP clients time out slow starts). A tool called before
warm-up reaches it just compiles on first use. Set
JAX_FINANCE_MCP_SKIP_WARMUP=1 to skip it.
"""

import logging
import os
import sys
import threading
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


def _handlers() -> list[logging.Handler]:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    path = os.environ.get("JAX_FINANCE_MCP_LOG_FILE", "").strip()
    if path:
        log_file = Path(path).expanduser()
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        except OSError as exc:  # a bad path must not stop the server
            print(f"jax_finance_mcp: cannot open log file {log_file}: {exc}", file=sys.stderr)
    return handlers


def main() -> None:
    """Set up logging, start warm-up in the background, and serve over stdio."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, handlers=_handlers())
    logging.getLogger(__name__).info("starting jax-finance MCP server (pid %d)", os.getpid())
    from .server import server
    from .warmup import warm_up

    if os.environ.get("JAX_FINANCE_MCP_SKIP_WARMUP") != "1":
        threading.Thread(target=warm_up, name="warm-up", daemon=True).start()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
