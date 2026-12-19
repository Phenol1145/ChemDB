"""Command-line interface: ``chemdb sources | fetch | build | ingest``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .clean import standardize
from .pipeline import build, combine, write_outputs
from .sources import REGISTRY, CsvMapping, fetch, get_source, load_csv


def _cmd_sources(args: argparse.Namespace) -> int:
    for s in REGISTRY.values():
        print(f"{s.name:8s} {s.license:32s} doi:{s.doi}")
        print(f"         {s.title}")
        if s.notes:
            print(f"         note: {s.notes}")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    for name in args.source or sorted(REGISTRY):
        paths = fetch(get_source(name), Path(args.raw_dir), force=args.force)
        for p in paths:
            print(f"[{name}] {p}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    result = build(args.source, Path(args.raw_dir), Path(args.out_dir), do_fetch=not args.no_fetch,
                   conflict_threshold=args.conflict_threshold)
    print(f"measurements: {len(result.measurements)}  rejects: {len(result.rejects)}  "
          f"consensus groups: {len(result.consensus)}  -> {args.out_dir}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    mapping = CsvMapping.from_dict(json.loads(Path(args.mapping).read_text()))
    staged = load_csv(Path(args.csv), mapping)
    m, r = standardize(staged, args.name)
    result = combine([m], [r], {args.name: len(staged)}, args.conflict_threshold)
    write_outputs(result, Path(args.out_dir), [], None)
    print(f"measurements: {len(result.measurements)}  rejects: {len(result.rejects)}  -> {args.out_dir}")
    return 0


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chemdb", description="Curate and clean compound property data.")
    p.add_argument("--version", action="version", version=f"chemdb {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("sources", help="list built-in sources").set_defaults(func=_cmd_sources)

    f = sub.add_parser("fetch", help="download raw files (checksum-verified)")
    f.add_argument("--source", action="append", help="source name (repeatable); default: all")
    f.add_argument("--raw-dir", default="data/raw")
    f.add_argument("--force", action="store_true", help="re-download even if present")
    f.set_defaults(func=_cmd_fetch)

    b = sub.add_parser("build", help="fetch, clean and merge sources")
    b.add_argument("--source", action="append", help="source name (repeatable); default: all")
    b.add_argument("--raw-dir", default="data/raw")
    b.add_argument("--out-dir", default="data/processed")
    b.add_argument("--no-fetch", action="store_true", help="use files already in --raw-dir")
    b.add_argument("--conflict-threshold", type=float, default=1.0,
                   help="log10 spread above which a consensus group is flagged (default 1.0)")
    b.set_defaults(func=_cmd_build)

    i = sub.add_parser("ingest", help="clean a user CSV with a JSON column mapping")
    i.add_argument("csv")
    i.add_argument("--mapping", required=True, help="JSON file with CsvMapping fields")
    i.add_argument("--name", default="user")
    i.add_argument("--out-dir", default="data/processed/user")
    i.add_argument("--conflict-threshold", type=float, default=1.0)
    i.set_defaults(func=_cmd_ingest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
