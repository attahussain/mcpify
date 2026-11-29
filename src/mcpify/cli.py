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

import sqlite3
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

_HEADER = ("ID", "NAME", "TYPE", "STATUS", "DOCS", "CHUNKS", "LAST REFRESH", "PATH")

#: The Hugging Face repository the embedding weights come from -- the same string CI fetches
#: and the same quantised ONNX export the benchmark numbers were measured with.
EMBEDDING_MODEL_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"

#: The files :class:`mcpify.embeddings.Embedder` insists on. Named here, rather than left for
#: a reader to find in ``embeddings.py``, because this list is half of the answer to "the
#: model directory is missing something -- what?". A test holds it to
#: ``embeddings._REQUIRED_FILES`` so the two cannot drift apart.
EMBEDDING_MODEL_FILES = (
    "model_optimized.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

#: Roughly what the download costs, so an operator reads the size before it starts rather
#: than after. Almost all of it is ``model_optimized.onnx``.
EMBEDDING_MODEL_SIZE = "about 66 MB"

#: How long ``status --reset`` waits for the ingest lock. Deliberately about a second and not
#: the five minutes an ingest waits: a reset exists to recover a source nobody is indexing,
#: so if a run holds the lock there is nothing to recover and queueing behind it is pointless.
_RESET_LOCK_TIMEOUT = 1.0


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"mcpify {__version__}")
        raise typer.Exit


@app.callback()
def _app_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print the version and exit.",
        ),
    ] = False,
) -> None:
    # No docstring: Typer would use it as the app's help text, which is set on ``Typer``
    # above. The version string already existed and was printed in ``serve``'s banner; a
    # person asking "which mcpify is this?" had to start the server to find out.
    return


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
    if not name.strip():
        # An empty name was accepted, and a source with no name cannot be named to
        # ``refresh`` or ``remove`` and shows as a blank column in ``list``.
        _fail("--name cannot be empty")
    config: dict[str, Any] = {} if path is None else {"path": str(Path(path).expanduser())}
    try:
        get_connector(source_type).validate(config)
    except ConnectorConfigError as exc:
        _fail(f"cannot add {source_type} source {name!r}: {exc}")
    registry = _registry()
    _warn_about_duplicates(registry, name, config.get("path"))
    source = registry.add(name=name, type=source_type, config=config)
    typer.echo(f"added {source.type} source {source.name!r} with id {source.id}")
    _note(f"index it with: mcpify refresh {source.name}")


def _warn_about_duplicates(registry: Registry, name: str, path: object) -> None:
    """Say so when a new source repeats an existing name or folder. Warn, never block.

    Two sources over one folder are legitimate -- different names, different scopes -- and
    ``test_add_twice_creates_two_distinct_sources`` blesses it deliberately. What is not
    legitimate is doing it by accident, which was free and silent: the same name and the
    same folder gave two rows that ``list`` could not tell apart, and the index then held
    every passage twice, so ``limit 10`` returned five distinct passages. A warning plus a
    PATH column in ``list`` is the fix; refusing would break a real use.
    """
    existing = registry.list()
    if any(source.name == name for source in existing):
        _note(
            f"warning: a source called {name!r} already exists; refresh and remove will "
            f"need an id to tell them apart"
        )
    same_path = [s for s in existing if path is not None and s.config.get("path") == path]
    if same_path:
        _note(
            f"warning: {', '.join(repr(s.name) for s in same_path)} already "
            f"{'read' if len(same_path) > 1 else 'reads'} {path}; both copies will be "
            f"indexed and search will return every passage twice"
        )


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
            _stamp(source),
            _path_of(source),
        )
        for source in sources
    ]
    widths = [max(len(cell) for cell in column) for column in zip(_HEADER, *rows, strict=True)]
    for row in (_HEADER, *rows):
        line = "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        typer.echo(line.rstrip())
    for source in sources:
        if source.status == "error":
            _note(f"{source.name}: last refresh failed: {source.last_error}")
        elif source.status == "ready" and source.doc_count == 0:
            # ``ready 0 0`` is a green light over an empty index, and the commonest cause is
            # a mistyped subfolder: the path exists, so nothing failed, and nothing is there.
            _note(
                f"{source.name}: indexed no documents from {_path_of(source)} -- check the "
                f"path, and that it holds files mcpify can read"
            )
    if len({source.name for source in sources}) != len(sources):
        _note("two sources share a name; refresh and remove need an id to tell them apart")


@app.command()
def show(
    source: Annotated[
        str, typer.Argument(metavar="SOURCE", help="A source id, an id prefix, or a name.")
    ],
) -> None:
    """Everything the registry holds about one source, including what it reads.

    ``list`` is a table and has to stay one; this is where the fields that do not fit in a
    column go -- the config, and the whole of ``last_error`` rather than its first line.
    """
    found = _source(_registry(), source)
    fields = [
        ("id", found.id),
        ("name", found.name),
        ("type", found.type),
        ("status", found.status),
        ("documents", str(found.doc_count)),
        ("chunks", str(found.chunk_count)),
        ("last refresh", _stamp(found)),
        ("path", _path_of(found) or "(none)"),
        ("last error", found.last_error or "(none)"),
    ]
    width = max(len(label) for label, _value in fields)
    for label, value in fields:
        typer.echo(f"{label.ljust(width)}  {value}")


def _stamp(source: Source) -> str:
    return source.last_refresh_at.isoformat() if source.last_refresh_at else "never"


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
    writes nothing and costs one hash comparison per file. A document the source no longer
    offers has its chunks removed.

    **``--all`` reports every source, and one failure does not end the run.** It used to:
    the first source that raised took the whole command with it, and stdout was completely
    empty -- not one source reported, including the ones that had already succeeded -- which
    is a poor return for the command the Quickstart teaches. Now each source gets its own
    outcome line on stdout whether it worked or not, and the exit code is non-zero if any of
    them failed.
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
    failed: list[str] = []
    for source in targets:
        _note(f"refreshing {source.name!r} ({source.type})...")
        try:
            result = ingestor.run(source.id, progress=_progress(source.name))
        except Exception as exc:
            _clear_progress()
            # The same division as ``main``: an environment failure is this source's
            # outcome and the next source still gets its turn; a defect in mcpify stops
            # everything and keeps its traceback.
            if not isinstance(exc, _handled_classes()):
                raise
            failed.append(source.name)
            # The outcome on stdout, so a script reading ``--all`` gets one line per source
            # either way; the reason on stderr, because the reason is an error message and
            # those do not go in the data channel. Splitting them is the only way to satisfy
            # both rules at once.
            typer.echo(f"{source.name}: failed")
            _note(f"{source.name}: {_infrastructure_message(exc)}")
            continue
        _clear_progress()
        typer.echo(f"{source.name}: {_outcome(result)} in {source.id}")
        _report_skips(result.skipped)
    if failed:
        _fail(
            f"{len(failed)} of {len(targets)} source(s) failed to refresh: "
            f"{', '.join(failed)}"
        )


def _outcome(result: Any) -> str:
    """One line saying what a run did, in the words the number actually means.

    "indexed 0 documents" was the message for an unchanged folder, which reads as a failure
    -- and reads worse in a terminal, where the counter ticks up to 25 and the summary then
    says 0. The number is right; it counts what was *written*, and writing nothing is the
    correct outcome for a folder nobody has touched. So the zero case says that instead.
    """
    parts: list[str] = []
    if result.documents:
        parts.append(f"indexed {result.documents} documents ({result.chunks} chunks)")
    else:
        parts.append("no changes; every document was already up to date")
    if result.removed:
        parts.append(f"removed {result.removed} no longer in the source")
    if result.skipped:
        parts.append(f"skipped {len(result.skipped)}")
    return ", ".join(parts)


def _report_skips(skipped: list[tuple[str, str]]) -> None:
    """One line per declined document, on stderr, shortest useful form.

    Was four lines and some five hundred characters per skip, with the uri repeated four
    times. One line, uri once, reason once.
    """
    for uri, reason in skipped:
        _note(f"  skipped {uri}: {reason}")


@app.command()
def remove(
    source: Annotated[
        str, typer.Argument(metavar="SOURCE", help="A source id, an id prefix, or a name.")
    ],
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")
    ] = False,
) -> None:
    """Forget a source and delete its chunks from the index. The source itself is untouched.

    Asks first, unless ``--yes``. It cannot be undone by anything cheaper than a full
    re-index of the folder, and a name or an id prefix is easy to get wrong in a way a
    32-hex id is not -- which is the cost of having made those work.
    """
    registry = _registry()
    found = _source(registry, source)
    if not yes and not _confirm(
        f"remove {found.type} source {found.name!r} ({_path_of(found) or found.id}) "
        f"and delete its {found.chunk_count} chunks?"
    ):
        _note("not removed")
        raise typer.Exit(1)
    chunks = _index()
    removed = chunks.count(found.id)
    # Chunks first: the registry row is the only thing that names them.
    chunks.delete_source(found.id)
    registry.remove(found.id)
    typer.echo(f"removed {found.type} source {found.name!r} and its {removed} chunks")


def _confirm(question: str) -> bool:
    """Ask, on stderr, and treat a non-interactive stdin as "no".

    ``typer.confirm`` writes its prompt to stdout, which is the one place a prompt must not
    go. A script that pipes nothing in gets "no" and a non-zero exit rather than a silent
    deletion, so ``--yes`` is the only way to remove a source unattended.
    """
    if not sys.stdin.isatty():
        _note(f"{question} (no tty; pass --yes to remove without asking)")
        return False
    _note(f"{question} [y/N] ")
    try:
        answer = input()
    except EOFError:  # pragma: no cover - a closed stdin on an interactive terminal
        return False
    return answer.strip().lower() in {"y", "yes"}


@app.command()
def status(
    reset: Annotated[
        bool,
        typer.Option(
            "--reset", help="Clear sources left stuck at 'indexing' by an interrupted run."
        ),
    ] = False,
) -> None:
    """Say whether the index is complete, and recover a source an interrupted run wedged.

    Ctrl-C during a refresh leaves a source at ``status=indexing`` permanently, with no
    ``last_error``, and nothing else in the product ever clears it -- ``mcpify list`` shows
    "indexing", which is exactly what a working refresh looks like. The serving process's
    ``index_incomplete`` is a *global* flag, so one wedged source makes a client hedge every
    answer about every source indefinitely, with nothing to say why and no way out.

    ``--reset`` moves every such source to ``error`` with a reason that says to refresh it,
    which is honest (it is partly indexed and nobody is indexing it), visible, actionable,
    and cleared by a successful refresh.

    **It takes the ingest lock first.** ``Registry.reset_stale_indexing``'s contract requires
    it, and for a good reason: holding the lock is what makes "still indexing" mean "nobody
    is indexing it". Without it, a reset racing a live run would mark a healthy refresh
    interrupted. If the lock is held the command says so and changes nothing, because a run
    in progress is the one case where there is nothing to recover.
    """
    registry = _registry()
    wedged = [s for s in registry.list() if s.status == "indexing"]
    if not reset:
        if wedged:
            typer.echo(f"index incomplete: {len(wedged)} source(s) indexing")
            for source in wedged:
                typer.echo(f"  {source.id}  {source.name}")
            _note("if no refresh is running, clear them with: mcpify status --reset")
        else:
            typer.echo("index complete: no source is mid-index")
        return

    from filelock import FileLock, Timeout

    from mcpify.ingest import lock_path

    lock = FileLock(str(lock_path(registry.data_dir)), timeout=_RESET_LOCK_TIMEOUT)
    try:
        lock.acquire()
    except Timeout:
        _fail(
            "a refresh is running (the ingest lock is held), so nothing is wedged; wait for "
            "it to finish and run this again if a source is still marked indexing"
        )
    try:
        reset_ids = registry.reset_stale_indexing()
    finally:
        lock.release()
    if not reset_ids:
        typer.echo("nothing to reset: no source was mid-index")
        return
    typer.echo(f"reset {len(reset_ids)} source(s) left mid-index")
    for source_id in reset_ids:
        typer.echo(f"  {source_id}")
    _note("refresh them to finish indexing")


@app.command("download-model")
def download_model() -> None:
    """Download the embedding model weights. The only command here that uses the network.

    Nothing else in mcpify opens a socket. Indexing, searching and serving are entirely
    local and no API key is involved anywhere; this one command exists because the weights
    have to arrive from somewhere, and fetching them silently on a first ``refresh`` would
    make "no network" false without telling anybody. So it is a command you run on purpose,
    it prints what it is about to fetch and where before it starts, and it is never called
    by ``refresh`` or ``serve`` -- those fail with a message naming this command instead.

    Already-present weights are reported and nothing is downloaded, so running it twice is
    safe and costs one directory listing.
    """
    destination = Path(_settings().embedding_model_path)
    if not _missing_model_files(destination):
        typer.echo(f"embedding model already present in {destination}")
        return
    _note(
        f"downloading {EMBEDDING_MODEL_REPO} ({EMBEDDING_MODEL_SIZE}) into {destination}\n"
        f"this is the only command in mcpify that uses the network."
    )
    try:
        _fetch_model(EMBEDDING_MODEL_REPO, destination)
    except Exception as exc:  # noqa: BLE001 - the hub raises a dozen types; all read the same
        _fail(f"could not download {EMBEDDING_MODEL_REPO} into {destination}: {exc}")
    missing = _missing_model_files(destination)
    if missing:
        _fail(
            f"the download finished but {destination} is still missing: "
            f"{', '.join(missing)}"
        )
    typer.echo(f"embedding model ready in {destination}")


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


def _missing_model_files(directory: Path) -> list[str]:
    """Which of :data:`EMBEDDING_MODEL_FILES` are not in ``directory``, in declaration order.

    Deliberately not ``Embedder``'s own check: this runs before the model is loaded and must
    not import ``mcpify.embeddings``, which costs several seconds of ONNX and -- the part
    that matters for ``download-model`` -- forces ``HF_HUB_OFFLINE=1`` as an import side
    effect. An empty list means a load would find everything it needs.
    """
    return [name for name in EMBEDDING_MODEL_FILES if not (directory / name).is_file()]


def _fetch_model(repo_id: str, destination: Path) -> None:
    """Fetch the model weights into ``destination``. **The only network call site in mcpify.**

    It is a function of its own for three reasons. The suite blocks every non-loopback
    socket, so a test of ``download-model`` has to stub the fetch, and this is what it stubs.
    ``tests/test_download_model.py`` scans the whole package for anything that could reach
    the network and expects to find exactly this one place. And the offline flags have to be
    cleared here: ``huggingface_hub`` reads ``HF_HUB_OFFLINE`` once, at import time, into a
    module constant, so an inherited "1" -- which CI sets, and which ``mcpify.embeddings``
    sets for the rest of the product -- would otherwise refuse the download the operator
    just asked for by name.
    """
    import os

    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(var, None)

    from huggingface_hub import snapshot_download

    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(destination),
        allow_patterns=list(EMBEDDING_MODEL_FILES),
    )


def _embedder(settings: Settings) -> Any:
    """The embedding model, with a missing-weights error an operator can act on.

    This message is the first thing a new user ever sees go wrong, and it used to be a dead
    end: it named the directory and nothing else -- not the repository, not the five files,
    not a command. It now names all of them, because the alternative to saying so is the
    user reading ``embeddings.py``, which is what the reviewer had to do.
    """
    from mcpify.embeddings import Embedder

    try:
        return Embedder.from_settings(settings)
    except FileNotFoundError as exc:
        _fail(
            f"{exc}\n"
            f"mcpify embeds text locally and never downloads anything on its own. Get the "
            f"weights with:\n"
            f"    mcpify download-model\n"
            f"That fetches {EMBEDDING_MODEL_REPO} ({EMBEDDING_MODEL_SIZE}) into "
            f"{settings.embedding_model_path} and is the only command in mcpify that uses "
            f"the network. The files it puts there are "
            f"{', '.join(EMBEDDING_MODEL_FILES)}. Set MCPIFY_EMBEDDING_MODEL_PATH to read "
            f"them from somewhere else instead."
        )


def _index() -> DocumentIndex:
    from mcpify.index import DocumentIndex

    settings = _settings()
    return DocumentIndex(settings, _embedder(settings))


def _source(registry: Registry, token: str) -> Source:
    """The source a person meant: its id, its name, or an unambiguous prefix of its id.

    Only the full 32-hex id worked before, and the error misled: ``mcpify refresh handbook``
    answered "no such source: handbook (see 'mcpify list')" *while ``mcpify list`` was
    showing a source called handbook*. The id is not something anybody types from memory and
    the name is the only handle the Quickstart ever gives them.

    Resolved in order -- exact id, exact name, id prefix -- so adding a name can never change
    what an id already meant. An ambiguous token is a failure that **lists the candidates**
    rather than guessing: picking one of two sources called "handbook" would index or delete
    the wrong one, and either is worse than a question.
    """
    sources = registry.list()
    exact = [s for s in sources if s.id == token]
    if exact:
        return exact[0]
    by_name = [s for s in sources if s.name == token]
    if len(by_name) == 1:
        return by_name[0]
    if len(by_name) > 1:
        _fail(_ambiguous(f"more than one source is called {token!r}", by_name))
    by_prefix = [s for s in sources if token and s.id.startswith(token)]
    if len(by_prefix) == 1:
        return by_prefix[0]
    if len(by_prefix) > 1:
        _fail(_ambiguous(f"{token!r} is a prefix of more than one source id", by_prefix))
    _fail(f"no such source: {token} (see 'mcpify list')")
    raise AssertionError("unreachable")  # pragma: no cover - _fail always raises


def _ambiguous(problem: str, candidates: list[Source]) -> str:
    listing = "\n".join(f"  {s.id}  {s.name}  {_path_of(s)}" for s in candidates)
    return f"{problem}; name one of these ids:\n{listing}"


def _path_of(source: Source) -> str:
    """What the source reads, for a listing. Empty for a config that has no path.

    The only way to learn which folder a source read was to open the SQLite file, so two
    rows with the same name were indistinguishable -- and the index silently held every
    passage twice, which meant ``limit 10`` returned five distinct passages.
    """
    path = source.config.get("path")
    return "" if path is None else str(path)


def _note(message: str) -> None:
    """Write a message for the person running the command -- never to stdout; see the docstring."""
    typer.echo(message, err=True)


def _error(message: str) -> None:
    """The one shape every failure wears: ``error: <what went wrong>``, on stderr.

    Separate from :func:`_fail` because :func:`main`'s handler needs the shape without the
    ``typer.Exit``: outside ``app()`` there is no click runner to turn that into an exit code.
    """
    typer.echo(f"error: {message}", err=True)


def _fail(message: str) -> Any:
    """Report a failure and exit non-zero. Declared as returning a value so callers can
    ``return _fail(...)`` or fall through after it without a type checker losing the thread."""
    _error(message)
    raise typer.Exit(1)


def _handled_classes() -> tuple[type[BaseException], ...]:
    """The exception classes :func:`main` turns into an ``error:`` line.

    All of them mean "the environment is not what mcpify needs" rather than "mcpify has a
    bug": a path that has stopped being a directory, a registry file that is not a database,
    a disk that is full, another ingest holding the data directory.

    ``ConcurrentIngestError`` is looked up through ``sys.modules`` rather than imported,
    because importing ``mcpify.ingest`` pulls in the chunker and the index -- several seconds
    of ONNX and Arrow that ``mcpify list`` has no use for, which is the whole reason the
    heavy imports in this module are inside the commands that need them. If the class has
    not been imported, nothing can have raised it.
    """
    classes: list[type[BaseException]] = [ConnectorConfigError, sqlite3.Error, OSError]
    ingest = sys.modules.get("mcpify.ingest")
    if ingest is not None:
        classes.append(ingest.ConcurrentIngestError)
    return tuple(classes)


def _infrastructure_message(exc: BaseException) -> str:
    """What to print for a handled failure, naming the file when the file is the problem.

    ``sqlite3.DatabaseError: file is not a database`` is the message a corrupt registry
    produced, and it does not say *which* file -- which is the only thing the reader needs,
    because the fix is to move it aside. sqlite3 never names it, so this does.
    """
    reason = str(exc) or type(exc).__name__
    if isinstance(exc, sqlite3.Error):
        try:
            return f"cannot use the registry at {_settings().db_path}: {reason}"
        except Exception:  # noqa: BLE001 - the original failure is the one that matters
            return f"cannot use the registry: {reason}"
    return reason


#: On a non-terminal, a progress line every this many documents. At roughly one document a
#: second that is a line every half minute, which is often enough to show a long run is alive
#: and rare enough not to fill a log.
_PROGRESS_EVERY = 25


def _progress(name: str, *, every: int = _PROGRESS_EVERY) -> Any:
    """A progress callback. **Always one**, and always to stderr.

    It used to return ``None`` whenever stderr was not a terminal, which is every scripted
    run, every run under a scheduler and every run whose output somebody redirected -- so a
    5,000-document refresh, about 85 minutes at a document a second, printed one line at the
    start and nothing again until the end. That is indistinguishable from a hang, and it is
    also why the feature had no test coverage at all: ``CliRunner`` is never a tty either.

    On a terminal, one carriage-returned line that rewrites itself per document. Elsewhere, a
    fresh line every ``every`` documents and again on the last one, so even a short run leaves
    a record of how many documents the walk actually found.

    Never stdout, on either path: ``serve`` is not the only reason for that rule, but it is
    the one that makes it non-negotiable.
    """
    if sys.stderr.isatty():

        def report_tty(progress: Any) -> None:
            total = "?" if progress.total is None else progress.total
            typer.echo(f"\r{name}: {progress.done}/{total} documents", err=True, nl=False)

        return report_tty

    def report_pipe(progress: Any) -> None:
        last = progress.total is not None and progress.done >= progress.total
        if progress.done % every and not last:
            return
        total = "?" if progress.total is None else progress.total
        _note(f"{name}: {progress.done}/{total} documents")

    return report_pipe


def _clear_progress() -> None:
    """End the rewritten line a terminal has been printing over. A no-op on a pipe."""
    if sys.stderr.isatty():
        typer.echo("", err=True)


def main() -> None:
    """The ``mcpify`` console script.

    **Which failures are handled here, and what happens to the rest.** Every command used to
    end an infrastructure failure in a raw Rich traceback -- a concurrent refresh, which
    printed ``C:\\Users\\runneradmin\\.cargo`` build paths from inside LanceDB into the
    user's terminal; a folder that had stopped existing; a registry file that was not a
    database, reported without naming the file. ``_fail`` already produced exactly the right
    shape and nothing routed these through it, because this function was one line.

    The classes in :func:`_handled_classes` become an ``error:`` line and exit 1. They all
    say something about the machine rather than about mcpify, and a traceback tells their
    reader nothing they can act on.

    **Everything else keeps its traceback and its exit code.** A ``TypeError``, an
    ``AttributeError``, a failed assertion inside mcpify is a defect in this program, and
    hiding it behind a tidy one-line message would make it harder to report and no easier to
    live with. The two outcomes are deliberately distinguishable: one line beginning
    ``error:`` means the environment, a traceback means a bug here. ``SystemExit`` and
    ``KeyboardInterrupt`` are ``BaseException`` and pass straight through.
    """
    _configure_logging()
    try:
        app()
    except Exception as exc:
        if not isinstance(exc, _handled_classes()):
            raise
        _error(_infrastructure_message(exc))
        raise SystemExit(1) from exc


def _configure_logging() -> None:
    """Attach the one log handler mcpify ever installs, to stderr, for the CLI process only.

    The package installs a ``NullHandler`` and nothing else (see ``mcpify/__init__.py``), so
    before this a warning from the connector went to ``logging.lastResort`` -- unprefixed,
    unformatted, indistinguishable from the program's own output -- and there was no
    ``basicConfig`` anywhere in ``src/``. This is the right place for it: the CLI is the
    process that owns stderr, and a library that configured the root logger would be
    deciding for whatever imported it.

    Scoped to the ``mcpify`` logger rather than the root, so enabling it does not turn on
    LanceDB's and fastembed's logging as well. ``WARNING`` by default, because everything an
    operator needs to know is already printed as a message; ``MCPIFY_LOG_LEVEL`` raises or
    lowers it for a diagnostic run.
    """
    import logging
    import os

    level = os.environ.get("MCPIFY_LOG_LEVEL", "WARNING").upper()
    logger = logging.getLogger("mcpify")
    logger.setLevel(getattr(logging, level, logging.WARNING))
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("mcpify: %(levelname)s: %(message)s"))
        logger.addHandler(handler)


if __name__ == "__main__":
    main()
