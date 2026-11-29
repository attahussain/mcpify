"""The connector protocol and the registry of connector types.

A connector is the only part of mcpify that touches a source, and it only ever reads one.
Nothing in this package writes to, renames, moves or deletes anything belonging to a source.

A connector does two things. ``validate`` says whether a source's config is usable, and is
the one place that turns a mistyped path or a missing field into a message an operator can
act on. ``discover`` walks the source and yields a :class:`~mcpify.models.RawDoc` per
document, with the bytes and a content hash, leaving extraction, chunking and indexing to
the pipeline above.

Types are looked up by name because that is how a source stores its type: ``Source.type`` is
a string in the registry, and Task 11 turns it into a connector with ``get_connector``
without knowing which module defines it. Importing ``mcpify.connectors`` is therefore enough
to make every built-in connector available -- see the import at the foot of this module.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar, Protocol

from mcpify.models import RawDoc

__all__ = [
    "Connector",
    "ConnectorConfigError",
    "connector_types",
    "get_connector",
    "register_connector",
]


class ConnectorConfigError(Exception):
    """Raised when a source's config cannot be used by its connector.

    The message is read by an operator fixing a source, so it should name what was wrong
    with the config rather than where the code noticed.
    """


class Connector(Protocol):
    """What every source type provides.

    ``discover`` returns an iterator, and may be lazy about reading documents, but is not
    lazy about ``config``: an unusable config raises :class:`ConnectorConfigError` from the
    call itself, not from the first document. A caller that wants only to check a config
    calls ``validate``.

    Two attributes are **optional** and are read by the pipeline after the iterator is
    exhausted. Both default safely for a connector that does not have them, so neither is
    part of what a new connector must implement:

    ``skipped``
        ``[(uri, reason), ...]`` for every document the connector declined -- unreadable,
        too large, or refused on a security ground. Read into ``IngestResult.skipped``, so a
        dropped document is counted and printed rather than silently absent from every
        total. Absent means "nothing to report".

    ``discovery_complete``
        ``True`` only when the walk saw the whole source. The pipeline deletes the chunks of
        documents it did not discover, and may act on that **only** on this word: a partial
        walk makes everything it missed look deleted. Absent is read as ``False``, so a
        connector that says nothing never causes a deletion.
    """

    type_name: ClassVar[str]

    def validate(self, config: dict[str, Any]) -> None: ...

    def discover(self, config: dict[str, Any]) -> Iterator[RawDoc]: ...


_REGISTRY: dict[str, type[Connector]] = {}


def register_connector(cls: type[Connector]) -> None:
    """Make a connector class available under its ``type_name``."""
    name = getattr(cls, "type_name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{cls.__name__} needs a non-empty type_name to be registered")
    _REGISTRY[name] = cls


def get_connector(type_name: str) -> Connector:
    """A fresh connector of the named type. ``KeyError`` if no such type is registered.

    Connectors hold no state between calls, so a new instance per lookup costs nothing and
    means no caller can leave one in a state another caller inherits.
    """
    if type_name not in _REGISTRY:
        raise KeyError(f"no connector registered for source type {type_name!r}")
    return _REGISTRY[type_name]()


def connector_types() -> list[str]:
    """The registered type names, sorted. What a CLI can offer when asked for an unknown one."""
    return sorted(_REGISTRY)


# At the foot of the module, not the top: ``folder`` imports the names defined above, which
# are bound by the time this line runs. Importing a connector module is what registers it,
# so every built-in type is available to anyone who has imported this package.
from mcpify.connectors import folder as _folder  # noqa: E402,F401  (registers "folder")
