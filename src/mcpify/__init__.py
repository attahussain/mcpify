"""mcpify: turn a document source into an MCP server."""

import logging

__version__ = "0.1.0"

# A library configures no handlers and sets no levels. Without this, a warning from
# ``mcpify.connectors.folder`` reached ``logging.lastResort`` -- unprefixed, unformatted,
# straight to stderr -- in any application that had not configured logging, and the one place
# that *should* decide, ``mcpify.cli``, decided nothing, because there was no ``basicConfig``
# anywhere in ``src/``. The null handler stops that fallback; ``cli._configure_logging``
# attaches a real handler, because the CLI is the process that owns stderr. A library that
# called ``basicConfig`` at import time would configure the root logger of whatever imported
# it, which is not its decision to make.
logging.getLogger(__name__).addHandler(logging.NullHandler())
