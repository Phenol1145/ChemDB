"""Source registry types and download helpers."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class RemoteFile:
    url: str
    filename: str
    sha256: str | None = None


@dataclass(frozen=True)
class Source:
    """A dataset ChemDB knows how to fetch and stage.

    ``loader`` receives the source's raw directory and must return a
    DataFrame with :data:`chemdb.schema.STAGED_COLUMNS`.
    """

    name: str
    title: str
    homepage: str
    license: str
    citation: str
    doi: str
    files: tuple[RemoteFile, ...]
    loader: Callable[[Path], pd.DataFrame]
    redistributable: bool = False
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def raw_dir(self, root: Path) -> Path:
        return Path(root) / self.name


class ChecksumError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(source: Source, raw_root: Path, force: bool = False, timeout: float = 60.0) -> list[Path]:
    """Download ``source.files`` into ``raw_root/<name>/`` and verify checksums."""
    target = source.raw_dir(raw_root)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    manifest_entries = []
    for rf in source.files:
        dest = target / rf.filename
        if force or not dest.exists():
            req = urllib.request.Request(rf.url, headers={"User-Agent": "chemdb/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (pinned https URLs)
                data = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        digest = sha256_file(dest)
        if rf.sha256 and digest != rf.sha256:
            raise ChecksumError(
                f"{source.name}/{rf.filename}: sha256 {digest} != expected {rf.sha256}. "
                "Upstream changed; re-run with --force after reviewing, or update the pin."
            )
        manifest_entries.append({"filename": rf.filename, "url": rf.url, "sha256": digest})
        paths.append(dest)
    (target / "MANIFEST.json").write_text(json.dumps({
        "source": source.name,
        "license": source.license,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": manifest_entries,
    }, indent=2) + "\n")
    return paths
