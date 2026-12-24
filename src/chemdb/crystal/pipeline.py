"""End-to-end 5-stage crystal & disordered structure cleaning pipeline (ChemDB v0.2.0)."""

from __future__ import annotations

import os
import platform
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..sources.base import sha256_file
from .calibration import CalibrationModel, apply_mp2020_calibration, fit_mp2020_calibration
from .consensus import build_structure_consensus
from .dedup import assign_polymorph_structure_keys
from .hull import compute_closed_simplex_e_hull
from .io_csr import export_csr_v4
from .io_parquet import (
    read_rejects_csv,
    read_structures_parquet,
    write_consensus_parquet,
    write_crystal_build_info,
    write_rejects_csv,
    write_structures_parquet,
)
from .report import render_crystal_report
from .schema import enforce_public_release_gate
from .sources import (
    CRYSTAL_REGISTRY,
    OPEN_MASTER_SOURCES,
    CrystalSource,
    fetch_crystal_source,
    get_crystal_source,
    iter_local_cif_archive,
)
from .splits import assign_zero_leakage_splits, audit_zero_leakage
from .types import CrystalReject, RawCrystalInput, StandardizedCrystal
from .validate import (
    check_or_register_upstream_duplicate,
    compute_upstream_dup_keys,
    validate_and_standardize,
)


@dataclass
class CrystalBuildResult:
    """In-memory and on-disk summary returned by :func:`build_crystal_corpus`."""

    structures: list[StandardizedCrystal]
    rejects: list[CrystalReject]
    consensus: list[dict[str, Any]]
    raw_counts: dict[str, int]
    calibration_model: CalibrationModel
    calibration_stats: dict[str, dict[str, object]]
    hull_stats: dict[str, int]
    split_stats: dict[str, object]
    csr_stats: dict[str, int] | None
    report: str


def _worker_validate_chunk(
    chunk: list[RawCrystalInput],
    allow_local_unlicensed: bool,
) -> list[tuple[StandardizedCrystal | None, CrystalReject | None]]:
    return [
        validate_and_standardize(raw, allow_local_unlicensed=allow_local_unlicensed, seen_keys=None)
        for raw in chunk
    ]


def _chunked_iter(it: Iterable[RawCrystalInput], chunk_size: int) -> Iterator[list[RawCrystalInput]]:
    buf: list[RawCrystalInput] = []
    for item in it:
        buf.append(item)
        if len(buf) >= chunk_size:
            yield buf
            buf = []
    if buf:
        yield buf


def clean_raw_crystal_stream(
    raw_iter: Iterable[RawCrystalInput],
    allow_local_unlicensed: bool = False,
    workers: int = 1,
    chunk_size: int = 1000,
    max_records: int | None = None,
) -> tuple[list[StandardizedCrystal], list[CrystalReject], int]:
    """Run Stage-1 validation and Stage-2 symmetry standardization with exact row conservation."""
    accepted: list[StandardizedCrystal] = []
    rejected: list[CrystalReject] = []
    seen_keys: dict[str, str] = {}
    raw_count = 0

    def _limited_iter() -> Iterator[RawCrystalInput]:
        nonlocal raw_count
        if max_records is not None and max_records <= 0:
            return
        for item in raw_iter:
            raw_count += 1
            yield item
            if max_records is not None and raw_count >= max_records:
                break

    if workers <= 1:
        for raw in _limited_iter():
            rec, rej = validate_and_standardize(
                raw,
                allow_local_unlicensed=allow_local_unlicensed,
                seen_keys=seen_keys,
            )
            if rec is not None:
                accepted.append(rec)
            elif rej is not None:
                rejected.append(rej)
    else:
        _ = compute_upstream_dup_keys  # re-exported / invoked via check_or_register_upstream_duplicate
        max_in_flight = max(1, workers * 2)
        in_flight: deque[
            tuple[
                list[tuple[str, str, str, str]],
                Future[list[tuple[StandardizedCrystal | None, CrystalReject | None]]],
            ]
        ] = deque()

        def _drain_oldest() -> None:
            slim_meta, fut = in_flight.popleft()
            results = fut.result()
            for (src, src_rec_id, raw_formula, sha), (rec, rej) in zip(slim_meta, results, strict=True):
                if rej is not None:
                    rejected.append(rej)
                    continue
                assert rec is not None
                dup_rej = check_or_register_upstream_duplicate(
                    rec,
                    seen_keys,
                    source=src,
                    source_record_id=src_rec_id,
                    formula_raw=raw_formula,
                    sha256=sha,
                )
                if dup_rej is not None:
                    rejected.append(dup_rej)
                else:
                    accepted.append(rec)

        eff_chunk_size = max(1, chunk_size)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for ch in _chunked_iter(_limited_iter(), eff_chunk_size):
                slim_meta = [(r.source, r.source_record_id, r.formula_raw, r.sha256) for r in ch]
                fut = pool.submit(_worker_validate_chunk, ch, allow_local_unlicensed)
                del ch
                in_flight.append((slim_meta, fut))
                if len(in_flight) >= max_in_flight:
                    _drain_oldest()
            while in_flight:
                _drain_oldest()

    if len(accepted) + len(rejected) != raw_count:
        raise RuntimeError(
            f"Conservation law violated: accepted({len(accepted)}) + rejected({len(rejected)}) != raw({raw_count})"
        )
    return accepted, rejected, raw_count


def finalize_and_write_crystal_corpus(
    structures: list[StandardizedCrystal],
    rejects: list[CrystalReject],
    raw_counts: dict[str, int],
    out_dir: Path,
    sources_meta: Sequence[CrystalSource] = (),
    raw_root: Path | None = None,
    calibration_model: CalibrationModel | None = None,
    ood_chemsys_ratio: float = 0.02,
    export_csr: bool = False,
    public_release: bool = False,
    deduplicate_csr: bool = False,
    seed: int = 2026,
) -> CrystalBuildResult:
    """Execute Stages 3–5 (Dedup, MP2020 Calibration, Closed Hull, Consensus, Splits) and write outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if public_release:
        enforce_public_release_gate(structures)

    # Stage 4a/4b: Purely geometric + VCA occupancy 3D topological deduplication
    if structures:
        assign_polymorph_structure_keys(structures)

    # Stage 3.1: Fit (or reuse) MP2020 Huber chemical-potential & +U calibration on shared structure_key anchors
    if calibration_model is None:
        calibration_model = fit_mp2020_calibration(structures)
    cal_stats = apply_mp2020_calibration(structures, calibration_model)

    # Stage 3.2: 118-element zeroed closed-simplex convex hull & Tier-1a / Tier-1b classification
    hull_stats = compute_closed_simplex_e_hull(structures) if structures else {"total_dft_evaluated": 0}

    # Cross-source polymorph consensus & conflict exposure
    consensus_rows = build_structure_consensus(structures) if structures else []

    # Stage 5: Dual-track zero-leakage S.U.N. splits + hard zero-leakage audit
    if structures:
        split_stats = assign_zero_leakage_splits(structures, ood_chemsys_ratio=ood_chemsys_ratio, seed=seed)
        audit_zero_leakage(structures)
    else:
        split_stats = {"ood_chemsys_count": 0, "record_split_counts": {0: 0, 1: 0, 2: 0, 3: 0}}

    # Persist all core artifacts
    write_structures_parquet(structures, out_dir / "structures.parquet", public_release=public_release)
    write_consensus_parquet(consensus_rows, out_dir / "structure_consensus.parquet")
    write_rejects_csv(rejects, out_dir / "structure_rejects.csv")
    calibration_model.save_json(out_dir / "calibration_params_v0.2.json")

    csr_stats: dict[str, int] | None = None
    if export_csr:
        csr_stats = export_csr_v4(
            out_dir / "structures.parquet",
            out_dir / "export_csr_v4.pt",
            public_release=public_release,
            deduplicate_by_structure_key=deduplicate_csr,
        )

    report_md = render_crystal_report(
        structures=structures,
        rejects=rejects,
        consensus_rows=consensus_rows,
        raw_counts=raw_counts,
        calibration_stats=cal_stats,
        csr_stats=csr_stats,
    )
    (out_dir / "report.md").write_text(report_md + "\n", encoding="utf-8")

    sources_info: list[dict[str, Any]] = []
    for src in sources_meta:
        s_entry: dict[str, Any] = {
            "name": src.name,
            "tier": src.tier,
            "license": src.license,
            "doi": src.doi,
            "citation": src.citation,
            "upstream_version": src.upstream_version,
            "redistributable": src.redistributable,
            "raw_records": raw_counts.get(src.name, 0),
            "files": [],
        }
        if raw_root is not None:
            s_dir = src.raw_dir(raw_root)
            if s_dir.exists():
                for fp in sorted(s_dir.iterdir()):
                    if fp.is_file() and fp.name != "MANIFEST.json" and not fp.name.endswith(".part"):
                        s_entry["files"].append(
                            {"filename": fp.name, "size_bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
                        )
        sources_info.append(s_entry)

    build_info: dict[str, Any] = {
        "chemdb_version": __version__,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "public_release": bool(public_release),
        "rows": {
            "raw_total": sum(raw_counts.values()),
            "structures": len(structures),
            "rejects": len(rejects),
            "consensus_polymorphs": len(consensus_rows),
        },
        "raw_counts_by_source": dict(raw_counts),
        "hull_stats": hull_stats,
        "csr_stats": csr_stats,
        "sources": sources_info,
    }
    write_crystal_build_info(out_dir / "build_info.json", build_info)

    return CrystalBuildResult(
        structures=structures,
        rejects=rejects,
        consensus=consensus_rows,
        raw_counts=dict(raw_counts),
        calibration_model=calibration_model,
        calibration_stats=cal_stats,
        hull_stats=hull_stats,
        split_stats=split_stats,
        csr_stats=csr_stats,
        report=report_md,
    )


def build_crystal_corpus(
    source_names: Sequence[str] | None,
    raw_root: Path,
    out_dir: Path,
    do_fetch: bool = True,
    include_local: bool = False,
    allow_local_unlicensed: bool = False,
    export_csr: bool = False,
    public_release: bool = False,
    deduplicate_csr: bool = False,
    ood_chemsys_ratio: float = 0.02,
    workers: int | None = None,
    max_records_per_source: int | None = None,
) -> CrystalBuildResult:
    """Fetch (optional), clean, calibrate, deduplicate, split, and persist registered crystal sources."""
    if source_names:
        selected_names = list(source_names)
    elif include_local:
        selected_names = list(CRYSTAL_REGISTRY)
    else:
        selected_names = list(OPEN_MASTER_SOURCES)

    sources = [get_crystal_source(n) for n in selected_names]
    if public_release:
        bad = [s.name for s in sources if not s.redistributable]
        if bad:
            from .schema import LicenseRedistributionError

            raise LicenseRedistributionError(
                f"license_redistribution_violation: non-redistributable sources requested with --public-release: {bad}"
            )

    n_workers = workers if workers is not None else max(1, min(8, (os.cpu_count() or 2)))
    all_structures: list[StandardizedCrystal] = []
    all_rejects: list[CrystalReject] = []
    raw_counts: dict[str, int] = {}

    for src in sources:
        if do_fetch and (src.files or src.custom_fetcher is not None):
            fetch_crystal_source(src, Path(raw_root))
        s_dir = src.raw_dir(Path(raw_root))
        if not s_dir.exists():
            raw_counts[src.name] = 0
            continue
        acc, rej, cnt = clean_raw_crystal_stream(
            src.iter_records(s_dir),
            allow_local_unlicensed=allow_local_unlicensed,
            workers=n_workers,
            max_records=max_records_per_source,
        )
        raw_counts[src.name] = cnt
        all_structures.extend(acc)
        all_rejects.extend(rej)

    return finalize_and_write_crystal_corpus(
        structures=all_structures,
        rejects=all_rejects,
        raw_counts=raw_counts,
        out_dir=Path(out_dir),
        sources_meta=sources,
        raw_root=Path(raw_root),
        ood_chemsys_ratio=ood_chemsys_ratio,
        export_csr=export_csr,
        public_release=public_release,
        deduplicate_csr=deduplicate_csr,
    )


def ingest_local_cifs(
    input_path: Path,
    source_name: str,
    out_dir: Path,
    license_name: str = "Proprietary",
    redistributable: bool = False,
    filter_organic_molecular: bool = False,
    allow_local_unlicensed: bool = False,
    merge_master_dir: Path | None = None,
    export_csr: bool = False,
    workers: int = 1,
) -> CrystalBuildResult:
    """Clean a local CIF/POSCAR/JSONL directory or archive and optionally merge with an Open Master corpus."""
    raw_iter = iter_local_cif_archive(
        Path(input_path),
        source_name=source_name,
        license_name=license_name,
        redistributable=redistributable,
        filter_organic_molecular=filter_organic_molecular,
    )
    acc, rej, cnt = clean_raw_crystal_stream(
        raw_iter,
        allow_local_unlicensed=allow_local_unlicensed,
        workers=workers,
    )

    structures: list[StandardizedCrystal] = []
    rejects: list[CrystalReject] = []
    raw_counts: dict[str, int] = {source_name: cnt}
    cal_model: CalibrationModel | None = None

    if merge_master_dir is not None:
        m_dir = Path(merge_master_dir)
        if (m_dir / "structures.parquet").exists():
            master_structs = read_structures_parquet(m_dir / "structures.parquet")
            structures.extend(master_structs)
        if (m_dir / "structure_rejects.csv").exists():
            master_rejs = read_rejects_csv(m_dir / "structure_rejects.csv")
            rejects.extend(master_rejs)
        if (m_dir / "calibration_params_v0.2.json").exists():
            cal_model = CalibrationModel.load_json(m_dir / "calibration_params_v0.2.json")
        if (m_dir / "build_info.json").exists():
            import json

            b_info = json.loads((m_dir / "build_info.json").read_text(encoding="utf-8"))
            for k, v in (b_info.get("raw_counts_by_source") or {}).items():
                raw_counts[k] = raw_counts.get(k, 0) + int(v)

    structures.extend(acc)
    rejects.extend(rej)

    return finalize_and_write_crystal_corpus(
        structures=structures,
        rejects=rejects,
        raw_counts=raw_counts,
        out_dir=Path(out_dir),
        calibration_model=cal_model,
        export_csr=export_csr,
        public_release=False,
    )
