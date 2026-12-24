"""Streaming Parquet, rejects CSV, and build-info writers/readers for ChemDB v0.2.0 crystals."""

from __future__ import annotations

import csv
import json
import os
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import (
    CONSENSUS_ARROW_SCHEMA,
    STRUCTURES_ARROW_SCHEMA,
    TRAJECTORY_ARROW_SCHEMA,
    CrystalSchemaError,
    enforce_public_release_gate,
    validate_standardized_crystal,
)
from .types import CrystalReject, StandardizedCrystal, TrajectoryFrame

REJECTS_CSV_COLUMNS: tuple[str, ...] = (
    "source",
    "source_record_id",
    "formula_raw",
    "reject_code",
    "detail",
    "sha256",
)


def _make_temp_sibling(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")


def records_to_structures_arrow_table(records: Sequence[StandardizedCrystal]) -> pa.Table:
    """Convert a batch of validated ``StandardizedCrystal`` records into an Arrow ``Table``."""
    if not records:
        return STRUCTURES_ARROW_SCHEMA.empty_table()

    cols: dict[str, list[Any]] = {name: [] for name in STRUCTURES_ARROW_SCHEMA.names}
    for rec in records:
        cols["record_id"].append(rec.record_id)
        cols["source"].append(rec.source)
        cols["source_record_id"].append(rec.source_record_id)
        cols["upstream_commit_or_version"].append(rec.upstream_commit_or_version)
        cols["sha256"].append(rec.sha256)
        cols["doi"].append(rec.doi)
        cols["license"].append(rec.license)
        cols["redistributable"].append(bool(rec.redistributable))
        cols["method"].append(rec.method)
        cols["functional"].append(rec.functional)
        cols["temperature_K"].append(None if rec.temperature_K is None else float(rec.temperature_K))
        cols["pressure_GPa"].append(None if rec.pressure_GPa is None else float(rec.pressure_GPa))

        cols["formula_raw"].append(rec.formula_raw)
        cols["formula"].append(rec.formula)
        cols["formula_key"].append(rec.formula_key)
        cols["formula_key_6dp"].append(rec.formula_key_6dp)
        cols["chemsys"].append(rec.chemsys)
        cols["n_elements"].append(int(rec.n_elements))
        cols["is_stoichiometric"].append(bool(rec.is_stoichiometric))
        cols["has_substitutional_disorder"].append(bool(rec.has_substitutional_disorder))
        cols["has_vacancy_disorder"].append(bool(rec.has_vacancy_disorder))

        cols["num_sites_prim"].append(int(rec.num_sites_prim))
        cols["gram_6"].append([float(v) for v in rec.gram_6])
        cols["volume_A3"].append(float(rec.volume_A3))
        cols["min_dist_A"].append(float(rec.min_dist_A))
        cols["sg_number"].append(int(rec.sg_number))
        cols["bravais"].append(rec.bravais)
        cols["macro_pg"].append(rec.macro_pg)
        cols["wyckoff_signature"].append(rec.wyckoff_signature)
        cols["frac_coords"].append([[float(c[0]), float(c[1]), float(c[2])] for c in rec.frac_coords])
        cols["orbit_ids"].append([int(x) for x in rec.orbit_ids])
        cols["site_pg_ids"].append([int(x) for x in rec.site_pg_ids])
        cols["wyckoff_dims"].append([int(x) for x in rec.wyckoff_dims])
        cols["structure_key"].append(rec.structure_key)

        cols["site_species_occ"].append(
            [[{"z": int(z), "occ": float(occ)} for z, occ in site] for site in rec.site_species_occ]
        )
        cols["min_site_total_occupancy"].append(float(rec.min_site_total_occupancy))
        cols["config_entropy_kB_per_site"].append(float(rec.config_entropy_kB_per_site))
        cols["structure_tier"].append(rec.structure_tier)
        cols["parent_structure_key"].append(rec.parent_structure_key)

        cols["e_tot_raw_eV_per_atom"].append(
            None if rec.e_tot_raw_eV_per_atom is None else float(rec.e_tot_raw_eV_per_atom)
        )
        cols["e_form_raw_eV_per_atom"].append(
            None if rec.e_form_raw_eV_per_atom is None else float(rec.e_form_raw_eV_per_atom)
        )
        cols["e_form_mp2020_cal_eV_per_atom"].append(
            None if rec.e_form_mp2020_cal_eV_per_atom is None else float(rec.e_form_mp2020_cal_eV_per_atom)
        )
        cols["e_above_hull_mp2020_eV_per_atom"].append(
            None
            if rec.e_above_hull_mp2020_eV_per_atom is None
            else float(rec.e_above_hull_mp2020_eV_per_atom)
        )
        cols["band_gap_eV"].append(None if rec.band_gap_eV is None else float(rec.band_gap_eV))
        cols["mag_density"].append(None if rec.mag_density is None else float(rec.mag_density))
        cols["flags"].append(rec.flags)
        cols["split_id"].append(int(rec.split_id))

    return pa.Table.from_pydict(cols, schema=STRUCTURES_ARROW_SCHEMA)


def write_structures_parquet(
    records: Iterable[StandardizedCrystal],
    path: Path,
    chunk_size: int = 50_000,
    public_release: bool = False,
) -> int:
    """Stream validated ``StandardizedCrystal`` chunks to ``structures.parquet`` (Zstandard compression)."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    out_path = Path(path)
    tmp_path = _make_temp_sibling(out_path)
    writer: pq.ParquetWriter | None = None
    total_written = 0
    chunk: list[StandardizedCrystal] = []

    try:
        for rec in records:
            if rec.structure_tier == "tier3_trajectory":
                raise CrystalSchemaError(
                    "tier3_trajectory rows are forbidden in structures.parquet; use trajectories/ partition"
                )
            if public_release:
                enforce_public_release_gate((rec,))
            validate_standardized_crystal(rec)

            chunk.append(rec)
            if len(chunk) >= chunk_size:
                if writer is None:
                    writer = pq.ParquetWriter(tmp_path, STRUCTURES_ARROW_SCHEMA, compression="zstd")
                writer.write_table(records_to_structures_arrow_table(chunk))
                total_written += len(chunk)
                chunk.clear()

        if chunk:
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, STRUCTURES_ARROW_SCHEMA, compression="zstd")
            writer.write_table(records_to_structures_arrow_table(chunk))
            total_written += len(chunk)
            chunk.clear()

        if writer is not None:
            writer.close()
            writer = None
        else:
            pq.write_table(STRUCTURES_ARROW_SCHEMA.empty_table(), tmp_path, compression="zstd")

        tmp_path.replace(out_path)
        return total_written
    except BaseException:
        if writer is not None:
            writer.close()
        tmp_path.unlink(missing_ok=True)
        raise


def read_structures_parquet(path: Path) -> list[StandardizedCrystal]:
    """Read ``structures.parquet`` back into a list of ``StandardizedCrystal`` instances."""
    table = pq.read_table(Path(path))
    n_rows = table.num_rows
    if n_rows == 0:
        return []

    cols = table.to_pydict()
    result: list[StandardizedCrystal] = []
    for idx in range(n_rows):
        g6 = cols["gram_6"][idx]
        gram_6 = (
            float(g6[0]),
            float(g6[1]),
            float(g6[2]),
            float(g6[3]),
            float(g6[4]),
            float(g6[5]),
        )
        frac_coords = [(float(c[0]), float(c[1]), float(c[2])) for c in cols["frac_coords"][idx]]
        site_occ = [
            [(int(entry["z"]), float(entry["occ"])) for entry in site]
            for site in cols["site_species_occ"][idx]
        ]

        temp_val = cols["temperature_K"][idx]
        press_val = cols["pressure_GPa"][idx]
        etot_val = cols["e_tot_raw_eV_per_atom"][idx]
        eform_raw_val = cols["e_form_raw_eV_per_atom"][idx]
        eform_cal_val = cols["e_form_mp2020_cal_eV_per_atom"][idx]
        ehull_val = cols["e_above_hull_mp2020_eV_per_atom"][idx]
        bg_val = cols["band_gap_eV"][idx]
        mag_val = cols["mag_density"][idx]

        result.append(
            StandardizedCrystal(
                record_id=str(cols["record_id"][idx]),
                source=str(cols["source"][idx]),
                source_record_id=str(cols["source_record_id"][idx]),
                upstream_commit_or_version=str(cols["upstream_commit_or_version"][idx]),
                sha256=str(cols["sha256"][idx]),
                doi=None if cols["doi"][idx] is None else str(cols["doi"][idx]),
                license=str(cols["license"][idx]),
                redistributable=bool(cols["redistributable"][idx]),
                method=str(cols["method"][idx]),
                functional=str(cols["functional"][idx]),
                temperature_K=None if temp_val is None else float(temp_val),
                pressure_GPa=None if press_val is None else float(press_val),
                formula_raw=str(cols["formula_raw"][idx]),
                formula=str(cols["formula"][idx]),
                formula_key=str(cols["formula_key"][idx]),
                formula_key_6dp=str(cols["formula_key_6dp"][idx]),
                chemsys=str(cols["chemsys"][idx]),
                n_elements=int(cols["n_elements"][idx]),
                is_stoichiometric=bool(cols["is_stoichiometric"][idx]),
                has_substitutional_disorder=bool(cols["has_substitutional_disorder"][idx]),
                has_vacancy_disorder=bool(cols["has_vacancy_disorder"][idx]),
                num_sites_prim=int(cols["num_sites_prim"][idx]),
                gram_6=gram_6,
                volume_A3=float(cols["volume_A3"][idx]),
                min_dist_A=float(cols["min_dist_A"][idx]),
                sg_number=int(cols["sg_number"][idx]),
                bravais=str(cols["bravais"][idx]),
                macro_pg=str(cols["macro_pg"][idx]),
                wyckoff_signature=str(cols["wyckoff_signature"][idx]),
                frac_coords=frac_coords,
                orbit_ids=[int(x) for x in cols["orbit_ids"][idx]],
                site_pg_ids=[int(x) for x in cols["site_pg_ids"][idx]],
                wyckoff_dims=[int(x) for x in cols["wyckoff_dims"][idx]],
                site_species_occ=site_occ,
                min_site_total_occupancy=float(cols["min_site_total_occupancy"][idx]),
                config_entropy_kB_per_site=float(cols["config_entropy_kB_per_site"][idx]),
                structure_tier=str(cols["structure_tier"][idx]),
                parent_structure_key=(
                    None if cols["parent_structure_key"][idx] is None else str(cols["parent_structure_key"][idx])
                ),
                structure_key=str(cols["structure_key"][idx]),
                e_tot_raw_eV_per_atom=None if etot_val is None else float(etot_val),
                e_form_raw_eV_per_atom=None if eform_raw_val is None else float(eform_raw_val),
                e_form_mp2020_cal_eV_per_atom=None if eform_cal_val is None else float(eform_cal_val),
                e_above_hull_mp2020_eV_per_atom=None if ehull_val is None else float(ehull_val),
                band_gap_eV=None if bg_val is None else float(bg_val),
                mag_density=None if mag_val is None else float(mag_val),
                flags=str(cols["flags"][idx]),
                split_id=int(cols["split_id"][idx]),
            )
        )
    return result


def write_consensus_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    """Write polymorph aggregation rows to ``structure_consensus.parquet`` (Zstandard compression)."""
    for row in rows:
        if row.get("structure_tier") == "tier3_trajectory":
            raise CrystalSchemaError(
                "tier3_trajectory rows are forbidden in structure_consensus.parquet; use trajectories/ partition"
            )

    out_path = Path(path)
    tmp_path = _make_temp_sibling(out_path)
    try:
        if not rows:
            table = CONSENSUS_ARROW_SCHEMA.empty_table()
        else:
            required_names = CONSENSUS_ARROW_SCHEMA.names
            for i, row in enumerate(rows):
                missing = [col for col in required_names if col not in row]
                if missing:
                    raise CrystalSchemaError(f"Consensus row {i} missing required columns: {missing}")
            cols = {name: [row[name] for row in rows] for name in required_names}
            table = pa.Table.from_pydict(cols, schema=CONSENSUS_ARROW_SCHEMA)
        pq.write_table(table, tmp_path, compression="zstd")
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_consensus_parquet(path: Path) -> list[dict[str, Any]]:
    """Read ``structure_consensus.parquet`` into a list of Python dictionaries."""
    return pq.read_table(Path(path)).to_pylist()


def write_rejects_csv(rejects: Iterable[CrystalReject], path: Path) -> int:
    """Write deterministic reject records to ``structure_rejects.csv`` and return total count."""
    out_path = Path(path)
    tmp_path = _make_temp_sibling(out_path)
    count = 0
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(REJECTS_CSV_COLUMNS)
            for rej in rejects:
                writer.writerow(
                    [
                        rej.source,
                        rej.source_record_id,
                        rej.formula_raw,
                        rej.reject_code,
                        rej.detail,
                        rej.sha256,
                    ]
                )
                count += 1
        tmp_path.replace(out_path)
        return count
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_rejects_csv(path: Path) -> list[CrystalReject]:
    """Read ``structure_rejects.csv`` back into ``CrystalReject`` instances."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or tuple(reader.fieldnames) != REJECTS_CSV_COLUMNS:
            raise CrystalSchemaError(
                f"Invalid structure_rejects.csv header {reader.fieldnames!r}; expected {list(REJECTS_CSV_COLUMNS)!r}"
            )
        return [
            CrystalReject(
                source=row["source"],
                source_record_id=row["source_record_id"],
                formula_raw=row["formula_raw"],
                reject_code=row["reject_code"],
                detail=row["detail"],
                sha256=row["sha256"],
            )
            for row in reader
        ]


def write_crystal_build_info(path: Path, info: dict[str, Any]) -> None:
    """Write deterministic JSON build provenance metadata to ``build_info.json``."""
    out_path = Path(path)
    tmp_path = _make_temp_sibling(out_path)
    try:
        payload = json.dumps(info, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_trajectories_parquet(
    frames: Iterable[TrajectoryFrame],
    path: Path,
    public_release: bool = False,
) -> int:
    """Write isolated Tier-3 ``TrajectoryFrame`` shards using ``TRAJECTORY_ARROW_SCHEMA``."""
    frame_list = list(frames)
    if public_release:
        enforce_public_release_gate(frame_list)

    out_path = Path(path)
    tmp_path = _make_temp_sibling(out_path)
    try:
        if not frame_list:
            table = TRAJECTORY_ARROW_SCHEMA.empty_table()
        else:
            cols: dict[str, list[Any]] = {name: [] for name in TRAJECTORY_ARROW_SCHEMA.names}
            for fr in frame_list:
                cols["frame_id"].append(fr.frame_id)
                cols["source"].append(fr.source)
                cols["source_record_id"].append(fr.source_record_id)
                cols["parent_structure_key"].append(fr.parent_structure_key)
                cols["step_index"].append(int(fr.step_index))
                cols["chemsys"].append(fr.chemsys)
                cols["formula_key_6dp"].append(fr.formula_key_6dp)
                cols["num_sites"].append(int(fr.num_sites))
                cols["gram_6"].append([float(v) for v in fr.gram_6])
                cols["volume_A3"].append(float(fr.volume_A3))
                cols["frac_coords"].append([[float(c[0]), float(c[1]), float(c[2])] for c in fr.frac_coords])
                cols["atomic_numbers"].append([int(z) for z in fr.atomic_numbers])
                cols["e_tot_raw_eV_per_atom"].append(float(fr.e_tot_raw_eV_per_atom))
                cols["max_force_eV_A"].append(None if fr.max_force_eV_A is None else float(fr.max_force_eV_A))
                cols["forces_eV_A"].append(
                    None
                    if fr.forces_eV_A is None
                    else [[float(f[0]), float(f[1]), float(f[2])] for f in fr.forces_eV_A]
                )
                cols["stress_voigt_GPa"].append(
                    None if fr.stress_voigt_GPa is None else [float(s) for s in fr.stress_voigt_GPa]
                )
                cols["license"].append(fr.license)
                cols["redistributable"].append(bool(fr.redistributable))
                cols["split_id"].append(int(fr.split_id))
            table = pa.Table.from_pydict(cols, schema=TRAJECTORY_ARROW_SCHEMA)
        pq.write_table(table, tmp_path, compression="zstd")
        tmp_path.replace(out_path)
        return len(frame_list)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
