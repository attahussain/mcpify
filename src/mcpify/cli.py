"""The ``mcpify`` command line: connect a source, index it, serve it.

Five commands, and between them the whole of what a person has to do to point their own
model at their own documents. ``add`` registers a source, ``list`` says what is registered
and how fresh it is, ``refresh`` indexes one source or all of them, ``remove`` forgets a
source and deletes its chunks, and ``serve`` runs the MCP server over stdin and stdout.

Three decisions here are load-bearing rather than cosmetic.

**Everything a person reads goes to stderr; stdout carries data.** ``serve`` speaks MCP over
stdin and stdout, so a single stray ``print`` on stdout would corrupt the JSON-RPC stream and
break the client's handshake. Rather than keep one rule for ``serve`` and another for the
rest, every message meant for a human -- progress, errors, the empty-listing hint -- is
written to stderr everywhere, and stdout holds only what a script would want to read: the
``list`` table, the id of a source just added, the summary of a refresh.

**``add`` validates before it writes.** The connector's ``validate`` runs first, so a mistyped
path fails with the connector's own message and leaves no row behind. A source persisted and
then reported as broken is worse than one that was never created: it shows up in ``list``,
gets refreshed, and fails again.

**``remove`` deletes chunks before the registry row.** The row is how the chunks can be found;
dropping it first and then failing would leave chunks in the index that nothing names and no
later command would clean up. In the other order a failure leaves a source whose chunks are
gone, which ``refresh`` puts right.

The heavy imports (the index, the embedding model, the server) are deliberately made inside
the commands that need them rather than at the top of the module. Importing the serving stack
costs several seconds, almost all of it loading ONNX and Arrow, and ``mcpify add`` and
``mcpify list`` have no use for any of it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mcpify import __version__
from mcpify.config import Settings
from mcpify.connectors import ConnectorConfigError, connector_types, get_connector
from mcpify.models import Source
from mcpify.registry import Registry

if TYPE_CHECKING:  # pragma: no cover - imported lazily at runtime, see the module docstring
    from mcpify.index import DocumentIndex

__all__ = ["app", "main"]

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Turn a folder of documents into an MCP server with search and fetch.",
)

_HEADER = ("ID", "NAME", "TYPE", "STATUS", "DOCS", "CHUNKS", "LAST REFRESH")


# ---- commands ----------------------------------------------------------------------------


@app.command()
def add(
    source_type: Annotated[
        str, typer.Argument(metavar="TYPE", help=f"One of: {', '.join(connector_types())}.")
    ],
    name: Annotated[str, typer.Option("--name", "-n", help="What to call this source.")],
    path: Annotated[
        str | None, typer.Option("--path", help="The directory a folder source reads.")
    ] = None,
) -> None:
    """Register a source. It is not indexed until you run 'mcpify refresh'."""
    known = connector_types()
    if source_type not in known:
        _fail(f"unknown source type {source_type!r}; known types: {', '.join(known)}")
    config: dict[str, Any] = {} if path is None else {"path": str(Path(path).expanduser())}
    try:
        get_connector(source_type).validate(config)
    except ConnectorConfigError as exc:
        _fail(f"cannot add {source_type} source {name!r}: {exc}")
    source = _registry().add(name=name, type=source_type, config=config)
    typer.echo(f"added {source.type} source {source.name!r} with id {source.id}")
    _note(f"index it with: mcpify refresh {source.id}")


@app.command("list")
def list_sources() -> None:
    """Show every registered source, what it holds, and when it was last refreshed."""
    sources = _registry().list()
    if not sources:
        _note(
            "no sources configured; add one with: "
            "mcpify add folder --name <name> --path <directory>"
        )
        return
    rows = [
        (
            source.id,
            source.name,
            source.type,
            source.status,
            str(source.doc_count),
            str(source.chunk_count),
            source.last_refresh_at.isoformat() if source.last_refresh_at else "never",
        )
        for source in sources
    ]
    widths = [max(len(cell) for cell in column) for column in zip(_HEADER, *rows, strict=True)]
    for row in (_HEADER, *rows):
        line = "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        typer.echo(line.rstrip())
    errored = [s for s in sources if s.status == "error"]
    for source in errored:
        _note(f"{source.name}: last refresh failed: {source.last_error}")


@app.command()
def refresh(
    source_id: Annotated[
        str | None, typer.Argument(help="The source to index, from 'mcpify list'.")
    ] = None,
    refresh_all: Annotated[
        bool, typer.Option("--all", help="Index every registered source instead.")
    ] = False,
) -> None:
    """Index a source: read what has changed since the last run and write it to the index.

    A document whose content has not changed is skipped, so refreshing an unchanged source
    reports zero documents and costs one hash comparison per file.
    """
    if refresh_all and source_id is not None:
        _fail("give a source id or --all, not both")
    if not refresh_all and source_id is None:
        _fail("give a source id (see 'mcpify list') or --all")
    registry = _registry()
    targets = registry.list() if refresh_all else [_source(registry, str(source_id))]
    if not targets:
        _note("no sources configured; nothing to refresh")
        return

    from mcpify.ingest import Ingestor

    ingestor = Ingestor(registry, _index())
    for source in targets:
        _note(f"refreshing {source.name!r} ({source.type})...")
        result = ingestor.run(source.id, progress=_progress(source.name))
        _clear_progress()
        typer.echo(
            f"{source.name}: indexed {result.documents} documents"
            f" ({result.chunks} chunks) in {source.id}"
        )
        for uri, reason in result.skipped:
            _note(f"  skipped {uri}: {reason}")


@app.command()
def remove(
    source_id: Annotated[str, typer.Argument(help="The source to forget, from 'mcpify list'.")],
) -> None:
    """Forget a source and delete its chunks from the index. The source itself is untouched."""
    registry = _registry()
    source = _source(registry, source_id)
    chunks = _index()
    removed = chunks.count(source.id)
    # Chunks first: the registry row is the only thing that names them.
    chunks.delete_source(source.id)
    registry.remove(source.id)
    typer.echo(f"removed {source.type} source {source.name!r} and its {removed} chunks")


@app.command()
def serve() -> None:
    """Serve the indexed sources to an MCP client over stdin and stdout.

    This is the command a client such as Claude Desktop is configured to run. It reads the
    index and never writes to it, so a refresh may run alongside it.
    """
    from mcpify.index import DocumentIndex
    from mcpify.mcp_server import build_server, run_stdio
    from mcpify.retriever import Retriever

    settings = _settings()
    registry = Registry.from_settings(settings)
    index = DocumentIndex(settings, _embedder(settings))
    sources = registry.list()
    _note(f"mcpify {__version__} serving {len(sources)} source(s) over stdio")
    for source in sources:
        _note(
            f"  {source.name} ({source.type}): {source.status},"
            f" {source.doc_count} documents, {source.chunk_count} chunks"
        )
    if not sources:
        _note("  no sources configured; search will return nothing")
    run_stdio(build_server(registry, Retriever(index), index))


# ---- plumbing ----------------------------------------------------------------------------


def _settings() -> Settings:
    return Settings.from_env()


def _registry() -> Registry:
    return Registry.from_settings(_settings())


def _embedder(settings: Settings) -> Any:
    """The embedding model, with a missing-weights error an operator can act on."""
    from mcpify.embeddings import Embedder

    try:
        return Embedder.from_settings(settings)
    except FileNotFoundError as exc:
        _fail(
            f"{exc}\nmcpify embeds text locally and never downloads anything. Put the "
            f"bge-small-en-v1.5 ONNX files in that directory, or point "
            f"MCPIFY_EMBEDDING_MODEL_PATH at them."
        )


def _index() -> DocumentIndex:
    from mcpify.index import DocumentIndex

    settings = _settings()
    return DocumentIndex(settings, _embedder(settings))


def _source(registry: Registry, source_id: str) -> Source:
    source = registry.get(source_id)
    if source is None:
        _fail(f"no such source: {source_id} (see 'mcpify list')")
    return source


def _note(message: str) -> None:
    """Write a message for the person running the command -- never to stdout; see the docstring."""
    typer.echo(message, err=True)


def _fail(message: str) -> Any:
    """Report a failure and exit non-zero. Declared as returning a value so callers can
    ``return _fail(...)`` or fall through after it without a type checker losing the thread."""
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(1)


def _progress(name: str) -> Any:
    """A progress callback, but only when a person is watching: stderr has to be a terminal.

    Through a pipe -- which is every scripted and every tested run -- the callback is ``None``
    and the ingest reports only its summary.
    """
    if not sys.stderr.isatty():
        return None

    def report(progress: Any) -> None:
        total = "?" if progress.total is None else progress.total
        typer.echo(f"\r{name}: {progress.done}/{total} documents", err=True, nl=False)

    return report


def _clear_progress() -> None:
    if sys.stderr.isatty():
        typer.echo("", err=True)


def main() -> None:
    """The ``mcpify`` console script."""
    app()


if __name__ == "__main__":
    main()
