"""Registry of built-in data sources."""

from __future__ import annotations

from . import liion, obelix
from .base import ChecksumError, RemoteFile, Source, fetch, sha256_file
from .generic import CsvMapping, load_csv

REGISTRY: dict[str, Source] = {s.name: s for s in (obelix.SOURCE, liion.SOURCE)}


def get_source(name: str) -> Source:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown source {name!r}; available: {sorted(REGISTRY)}") from None


__all__ = [
    "REGISTRY",
    "ChecksumError",
    "CsvMapping",
    "RemoteFile",
    "Source",
    "fetch",
    "get_source",
    "load_csv",
    "sha256_file",
]
