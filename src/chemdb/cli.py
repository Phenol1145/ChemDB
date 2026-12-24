"""Command-line interface: ``chemdb sources | fetch | build | ingest | crystal | ingest-cif``."""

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
    result = build(
        args.source,
        Path(args.raw_dir),
        Path(args.out_dir),
        do_fetch=not args.no_fetch,
        conflict_threshold=args.conflict_threshold,
    )
    print(
        f"measurements: {len(result.measurements)}  rejects: {len(result.rejects)}  "
        f"consensus groups: {len(result.consensus)}  -> {args.out_dir}"
    )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    mapping = CsvMapping.from_dict(json.loads(Path(args.mapping).read_text()))
    staged = load_csv(Path(args.csv), mapping)
    m, r = standardize(staged, args.name)
    result = combine([m], [r], {args.name: len(staged)}, args.conflict_threshold)
    write_outputs(result, Path(args.out_dir), [], None)
    print(f"measurements: {len(result.measurements)}  rejects: {len(result.rejects)}  -> {args.out_dir}")
    return 0


def _cmd_crystal_sources(args: argparse.Namespace) -> int:
    from .crystal.sources import CRYSTAL_REGISTRY

    for s in CRYSTAL_REGISTRY.values():
        redist = "open-redist" if s.redistributable else "local-only"
        print(f"{s.name:12s} {s.tier:22s} {s.license:32s} [{redist}] version:{s.upstream_version}")
        print(f"             {s.title}")
    return 0


def _cmd_crystal_fetch(args: argparse.Namespace) -> int:
    from .crystal.sources import OPEN_MASTER_SOURCES, fetch_crystal_source, get_crystal_source

    for name in args.source or OPEN_MASTER_SOURCES:
        src = get_crystal_source(name)
        paths = fetch_crystal_source(src, Path(args.raw_dir), force=args.force)
        for p in paths:
            print(f"[crystal:{name}] {p}")
    return 0


def _cmd_crystal_build(args: argparse.Namespace) -> int:
    from .crystal.pipeline import build_crystal_corpus

    res = build_crystal_corpus(
        source_names=args.source,
        raw_root=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        do_fetch=not args.no_fetch,
        include_local=args.include_local,
        allow_local_unlicensed=args.allow_local_unlicensed,
        export_csr=args.export_csr,
        public_release=args.public_release,
        deduplicate_csr=args.deduplicate_csr,
        ood_chemsys_ratio=args.ood_chemsys_ratio,
        workers=args.workers,
        max_records_per_source=args.max_records_per_source,
    )
    print(
        f"structures: {len(res.structures)}  rejects: {len(res.rejects)}  "
        f"polymorphs: {len(res.consensus)}  -> {args.out_dir}"
    )
    return 0


def _cmd_crystal_export_csr(args: argparse.Namespace) -> int:
    from .crystal.io_csr import export_csr_v4

    stats = export_csr_v4(
        Path(args.parquet),
        Path(args.out),
        public_release=args.public_release,
        max_sites_prim=args.max_sites_prim,
        max_e_hull=args.max_e_hull,
        deduplicate_by_structure_key=args.deduplicate,
    )
    print(
        f"export_csr_v4: crystals={stats['num_crystals']}  sites={stats['num_sites']}  "
        f"occupancies={stats['num_occupancies']}  -> {args.out}"
    )
    return 0


def _cmd_ingest_cif(args: argparse.Namespace) -> int:
    from .crystal.pipeline import ingest_local_cifs

    merge_dir = Path(args.merge_master) if args.merge_master else None
    res = ingest_local_cifs(
        input_path=Path(args.path),
        source_name=args.name,
        out_dir=Path(args.out_dir),
        license_name=args.license,
        redistributable=args.redistributable,
        filter_organic_molecular=args.filter_organic,
        allow_local_unlicensed=args.allow_local_unlicensed,
        merge_master_dir=merge_dir,
        export_csr=args.export_csr,
        workers=args.workers,
    )
    print(
        f"structures: {len(res.structures)}  rejects: {len(res.rejects)}  "
        f"polymorphs: {len(res.consensus)}  -> {args.out_dir}"
    )
    return 0


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chemdb", description="Curate and clean compound property and crystal datasets.")
    p.add_argument("--version", action="version", version=f"chemdb {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("sources", help="list built-in property sources").set_defaults(func=_cmd_sources)

    f = sub.add_parser("fetch", help="download raw property files (checksum-verified)")
    f.add_argument("--source", action="append", help="source name (repeatable); default: all")
    f.add_argument("--raw-dir", default="data/raw")
    f.add_argument("--force", action="store_true", help="re-download even if present")
    f.set_defaults(func=_cmd_fetch)

    b = sub.add_parser("build", help="fetch, clean and merge property sources")
    b.add_argument("--source", action="append", help="source name (repeatable); default: all")
    b.add_argument("--raw-dir", default="data/raw")
    b.add_argument("--out-dir", default="data/processed")
    b.add_argument("--no-fetch", action="store_true", help="use files already in --raw-dir")
    b.add_argument(
        "--conflict-threshold",
        type=float,
        default=1.0,
        help="log10 spread above which a consensus group is flagged (default 1.0)",
    )
    b.set_defaults(func=_cmd_build)

    i = sub.add_parser("ingest", help="clean a user CSV with a JSON column mapping")
    i.add_argument("csv")
    i.add_argument("--mapping", required=True, help="JSON file with CsvMapping fields")
    i.add_argument("--name", default="user")
    i.add_argument("--out-dir", default="data/processed/user")
    i.add_argument("--conflict-threshold", type=float, default=1.0)
    i.set_defaults(func=_cmd_ingest)

    # v0.2.0 Crystal Structure Layer subcommands
    c = sub.add_parser("crystal", help="curate, clean, calibrate and export 3D/disordered crystal datasets")
    c_sub = c.add_subparsers(dest="crystal_command", required=True)

    c_sub.add_parser("sources", help="list built-in crystal sources and license status").set_defaults(
        func=_cmd_crystal_sources
    )

    cf = c_sub.add_parser("fetch", help="download pinned crystal dataset archives")
    cf.add_argument("--source", action="append", help="crystal source name (repeatable); default: open master sources")
    cf.add_argument("--raw-dir", default="data/raw")
    cf.add_argument("--force", action="store_true")
    cf.set_defaults(func=_cmd_crystal_fetch)

    cb = c_sub.add_parser("build", help="execute 5-stage crystal cleaning, MP2020 calibration, dedup and splits")
    cb.add_argument("--source", action="append", help="crystal source name (repeatable)")
    cb.add_argument("--raw-dir", default="data/raw")
    cb.add_argument("--out-dir", default="data/processed/structures")
    cb.add_argument("--no-fetch", action="store_true", help="use files already present in --raw-dir")
    cb.add_argument("--include-local", action="store_true", help="include local restricted sources (oqmd, aflow, ...)")
    cb.add_argument("--allow-local-unlicensed", action="store_true")
    cb.add_argument("--export-csr", action="store_true", help="also compile zero-copy export_csr_v4.pt")
    cb.add_argument("--public-release", action="store_true", help="enforce strict redistributable==True license gate")
    cb.add_argument("--deduplicate-csr", action="store_true", help="keep 1 canonical representative per structure_key")
    cb.add_argument("--ood-chemsys-ratio", type=float, default=0.02)
    cb.add_argument("--workers", type=int, default=None)
    cb.add_argument("--max-records-per-source", type=int, default=None)
    cb.set_defaults(func=_cmd_crystal_build)

    ce = c_sub.add_parser("export-csr", help="compile structures.parquet into zero-copy PyTorch export_csr_v4.pt")
    ce.add_argument("--parquet", default="data/processed/structures/structures.parquet")
    ce.add_argument("--out", default="data/processed/structures/export_csr_v4.pt")
    ce.add_argument("--public-release", action="store_true")
    ce.add_argument("--max-sites-prim", type=int, default=60)
    ce.add_argument("--max-e-hull", type=float, default=1.0)
    ce.add_argument("--deduplicate", action="store_true")
    ce.set_defaults(func=_cmd_crystal_export_csr)

    ic = sub.add_parser("ingest-cif", help="clean local CIF/POSCAR directory or archive and optionally merge master")
    ic.add_argument("path", help="directory, .zip, .tar.gz, .jsonl, or .csv containing local crystal structures")
    ic.add_argument("--name", default="local_cif", help="source identifier stamped on ingested records")
    ic.add_argument("--out-dir", default="data/processed/structures_local")
    ic.add_argument("--license", default="Proprietary")
    ic.add_argument("--redistributable", action="store_true", help="mark ingested records as publicly redistributable")
    ic.add_argument("--filter-organic", action="store_true", help="reject 0D C-H organic molecular crystals")
    ic.add_argument("--allow-local-unlicensed", action="store_true")
    ic.add_argument("--merge-master", default=None, help="existing master corpus directory to merge into")
    ic.add_argument("--export-csr", action="store_true")
    ic.add_argument("--workers", type=int, default=1)
    ic.set_defaults(func=_cmd_ingest_cif)

    return p


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
