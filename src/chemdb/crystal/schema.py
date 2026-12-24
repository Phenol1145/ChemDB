"""Arrow schemas, structural invariants, and license redistribution gates for ChemDB v0.2.0 crystals."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from .types import STRUCTURE_TIERS, StandardizedCrystal


class LicenseRedistributionError(RuntimeError):
    """Raised when a public release build or export encounters non-redistributable records."""


class CrystalSchemaError(ValueError):
    """Raised when a crystal record or table violates ChemDB v0.2.0 structural/occupancy invariants."""


SITE_SPECIES_OCC_STRUCT_TYPE: pa.DataType = pa.struct(
    [
        ("z", pa.uint8()),
        ("occ", pa.float32()),
    ]
)

# Exact 47-column schema for data/processed/structures/structures.parquet (docs/crystal-structure-schema.md §2)
STRUCTURES_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        # §2.1 Provenance & Conditions
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("upstream_commit_or_version", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field("doi", pa.string(), nullable=True),
        pa.field("license", pa.string(), nullable=False),
        pa.field("redistributable", pa.bool_(), nullable=False),
        pa.field("method", pa.string(), nullable=False),
        pa.field("functional", pa.string(), nullable=False),
        pa.field("temperature_K", pa.float32(), nullable=True),
        pa.field("pressure_GPa", pa.float32(), nullable=True),
        # §2.2 Composition & Disorder Keys
        pa.field("formula_raw", pa.string(), nullable=False),
        pa.field("formula", pa.string(), nullable=False),
        pa.field("formula_key", pa.string(), nullable=False),
        pa.field("formula_key_6dp", pa.string(), nullable=False),
        pa.field("chemsys", pa.string(), nullable=False),
        pa.field("n_elements", pa.uint8(), nullable=False),
        pa.field("is_stoichiometric", pa.bool_(), nullable=False),
        pa.field("has_substitutional_disorder", pa.bool_(), nullable=False),
        pa.field("has_vacancy_disorder", pa.bool_(), nullable=False),
        # §2.3 Standardized Primitive Cell & Symmetry
        pa.field("num_sites_prim", pa.int32(), nullable=False),
        pa.field("gram_6", pa.list_(pa.float32(), 6), nullable=False),
        pa.field("volume_A3", pa.float32(), nullable=False),
        pa.field("min_dist_A", pa.float32(), nullable=False),
        pa.field("sg_number", pa.int16(), nullable=False),
        pa.field("bravais", pa.string(), nullable=False),
        pa.field("macro_pg", pa.string(), nullable=False),
        pa.field("wyckoff_signature", pa.string(), nullable=False),
        pa.field("frac_coords", pa.list_(pa.list_(pa.float32(), 3)), nullable=False),
        pa.field("orbit_ids", pa.list_(pa.int32()), nullable=False),
        pa.field("site_pg_ids", pa.list_(pa.int16()), nullable=False),
        pa.field("wyckoff_dims", pa.list_(pa.uint8()), nullable=False),
        pa.field("structure_key", pa.string(), nullable=False),
        # §2.4 Unified Site-Occupancy Field
        pa.field(
            "site_species_occ",
            pa.list_(pa.list_(SITE_SPECIES_OCC_STRUCT_TYPE)),
            nullable=False,
        ),
        pa.field("min_site_total_occupancy", pa.float32(), nullable=False),
        pa.field("config_entropy_kB_per_site", pa.float32(), nullable=False),
        pa.field("structure_tier", pa.string(), nullable=False),
        pa.field("parent_structure_key", pa.string(), nullable=True),
        # §2.5 Thermodynamics, Properties & Flags
        pa.field("e_tot_raw_eV_per_atom", pa.float32(), nullable=True),
        pa.field("e_form_raw_eV_per_atom", pa.float32(), nullable=True),
        pa.field("e_form_mp2020_cal_eV_per_atom", pa.float32(), nullable=True),
        pa.field("e_above_hull_mp2020_eV_per_atom", pa.float32(), nullable=True),
        pa.field("band_gap_eV", pa.float32(), nullable=True),
        pa.field("mag_density", pa.float32(), nullable=True),
        pa.field("flags", pa.string(), nullable=False),
        pa.field("split_id", pa.uint8(), nullable=False),
    ]
)

# Exact 22-column schema for data/processed/structures/structure_consensus.parquet (§3)
CONSENSUS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("structure_key", pa.string(), nullable=False),
        pa.field("chemsys", pa.string(), nullable=False),
        pa.field("formula_key_6dp", pa.string(), nullable=False),
        pa.field("sg_number", pa.int16(), nullable=False),
        pa.field("wyckoff_signature", pa.string(), nullable=False),
        pa.field("num_sites_prim", pa.int32(), nullable=False),
        pa.field("n_records", pa.int32(), nullable=False),
        pa.field("n_sources", pa.int32(), nullable=False),
        pa.field("n_dois", pa.int32(), nullable=False),
        pa.field("sources", pa.list_(pa.string()), nullable=False),
        pa.field("source_record_ids", pa.list_(pa.string()), nullable=False),
        pa.field("dois", pa.list_(pa.string()), nullable=False),
        pa.field("e_form_min", pa.float32(), nullable=True),
        pa.field("e_form_max", pa.float32(), nullable=True),
        pa.field("e_form_median", pa.float32(), nullable=True),
        pa.field("e_form_span_meV", pa.float32(), nullable=True),
        pa.field("e_above_hull_min", pa.float32(), nullable=True),
        pa.field("volume_min_A3", pa.float32(), nullable=False),
        pa.field("volume_max_A3", pa.float32(), nullable=False),
        pa.field("volume_span_pct", pa.float32(), nullable=False),
        pa.field("conflict_flag", pa.bool_(), nullable=False),
        pa.field("canonical_representative_id", pa.string(), nullable=False),
    ]
)

# Isolated Tier-3 trajectory shard schema matching TrajectoryFrame
TRAJECTORY_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("frame_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("parent_structure_key", pa.string(), nullable=False),
        pa.field("step_index", pa.int32(), nullable=False),
        pa.field("chemsys", pa.string(), nullable=False),
        pa.field("formula_key_6dp", pa.string(), nullable=False),
        pa.field("num_sites", pa.int32(), nullable=False),
        pa.field("gram_6", pa.list_(pa.float32(), 6), nullable=False),
        pa.field("volume_A3", pa.float32(), nullable=False),
        pa.field("frac_coords", pa.list_(pa.list_(pa.float32(), 3)), nullable=False),
        pa.field("atomic_numbers", pa.list_(pa.uint8()), nullable=False),
        pa.field("e_tot_raw_eV_per_atom", pa.float32(), nullable=False),
        pa.field("max_force_eV_A", pa.float32(), nullable=True),
        pa.field("forces_eV_A", pa.list_(pa.list_(pa.float32(), 3)), nullable=True),
        pa.field("stress_voigt_GPa", pa.list_(pa.float32(), 6), nullable=True),
        pa.field("license", pa.string(), nullable=False),
        pa.field("redistributable", pa.bool_(), nullable=False),
        pa.field("split_id", pa.uint8(), nullable=False),
    ]
)

OCCUPANCY_SIMPLEX_TOL: float = 1e-5


def validate_standardized_crystal(rec: StandardizedCrystal) -> None:
    """Validate structural, symmetry, and occupancy-simplex invariants on a ``StandardizedCrystal``."""
    if not rec.record_id or not rec.source or not rec.source_record_id:
        raise CrystalSchemaError("record_id, source, and source_record_id must be non-empty strings")

    if rec.structure_tier not in STRUCTURE_TIERS:
        raise CrystalSchemaError(f"Unknown structure_tier {rec.structure_tier!r} for record {rec.record_id}")

    if rec.structure_tier == "tier3_trajectory" and not rec.parent_structure_key:
        raise CrystalSchemaError(f"tier3_trajectory record {rec.record_id} requires parent_structure_key")

    if not (0 <= int(rec.n_elements) <= 118):
        raise CrystalSchemaError(f"n_elements={rec.n_elements} out of [0, 118] for record {rec.record_id}")

    if not (0 <= int(rec.split_id) <= 255):
        raise CrystalSchemaError(f"split_id={rec.split_id} out of uint8 bounds for record {rec.record_id}")

    n_sites = int(rec.num_sites_prim)
    if n_sites < 1:
        raise CrystalSchemaError(f"num_sites_prim={n_sites} must be >= 1 for record {rec.record_id}")

    if len(rec.gram_6) != 6 or not all(math.isfinite(float(v)) for v in rec.gram_6):
        raise CrystalSchemaError(f"gram_6 must contain 6 finite floats for record {rec.record_id}")

    if not math.isfinite(float(rec.volume_A3)) or float(rec.volume_A3) <= 0.0:
        raise CrystalSchemaError(f"volume_A3={rec.volume_A3} must be finite and > 0 for record {rec.record_id}")

    if not math.isfinite(float(rec.min_dist_A)) or float(rec.min_dist_A) <= 0.0:
        raise CrystalSchemaError(f"min_dist_A={rec.min_dist_A} must be finite and > 0 for record {rec.record_id}")

    if not (1 <= int(rec.sg_number) <= 230):
        raise CrystalSchemaError(f"sg_number={rec.sg_number} outside 1..230 for record {rec.record_id}")

    if (
        len(rec.frac_coords) != n_sites
        or len(rec.orbit_ids) != n_sites
        or len(rec.site_pg_ids) != n_sites
        or len(rec.wyckoff_dims) != n_sites
        or len(rec.site_species_occ) != n_sites
    ):
        raise CrystalSchemaError(
            f"Site array lengths must equal num_sites_prim={n_sites} for record {rec.record_id}: "
            f"frac_coords={len(rec.frac_coords)}, orbit_ids={len(rec.orbit_ids)}, "
            f"site_pg_ids={len(rec.site_pg_ids)}, wyckoff_dims={len(rec.wyckoff_dims)}, "
            f"site_species_occ={len(rec.site_species_occ)}"
        )

    for i, coord in enumerate(rec.frac_coords):
        if len(coord) != 3 or not all(math.isfinite(float(c)) for c in coord):
            raise CrystalSchemaError(f"Site {i} frac_coords must have 3 finite floats for record {rec.record_id}")

    for i, wdim in enumerate(rec.wyckoff_dims):
        if int(wdim) not in (0, 1, 2, 3):
            raise CrystalSchemaError(
                f"Site {i} wyckoff_dims={wdim} must be in {{0, 1, 2, 3}} for record {rec.record_id}"
            )

    for i, site_occ in enumerate(rec.site_species_occ):
        if not site_occ:
            raise CrystalSchemaError(f"Site {i} has empty site_species_occ for record {rec.record_id}")
        seen_z: set[int] = set()
        occ_sum = 0.0
        for z_raw, occ_raw in site_occ:
            z = int(z_raw)
            occ = float(occ_raw)
            if not (0 <= z <= 118):
                raise CrystalSchemaError(f"Site {i} species z={z} outside 0..118 for record {rec.record_id}")
            if z in seen_z:
                raise CrystalSchemaError(f"Site {i} contains duplicate species z={z} for record {rec.record_id}")
            seen_z.add(z)
            if not math.isfinite(occ) or occ <= 0.0 or occ > 1.0 + OCCUPANCY_SIMPLEX_TOL:
                raise CrystalSchemaError(
                    f"Site {i} occupancy={occ} must lie in (0, 1] for record {rec.record_id}"
                )
            occ_sum += occ
        if abs(occ_sum - 1.0) > OCCUPANCY_SIMPLEX_TOL:
            raise CrystalSchemaError(
                f"Site {i} occupancy simplex sum={occ_sum:.8f} deviates from 1.0 by more than "
                f"{OCCUPANCY_SIMPLEX_TOL} for record {rec.record_id}"
            )

    min_occ = float(rec.min_site_total_occupancy)
    if not math.isfinite(min_occ) or min_occ <= 0.0 or min_occ > 1.0 + OCCUPANCY_SIMPLEX_TOL:
        raise CrystalSchemaError(
            f"min_site_total_occupancy={min_occ} out of (0, 1] for record {rec.record_id}"
        )


def enforce_public_release_gate(records_or_table: Iterable[Any] | pa.Table | pa.RecordBatch) -> None:
    """Assert every record has ``redistributable is True``; otherwise raise ``LicenseRedistributionError``."""
    if isinstance(records_or_table, (pa.Table, pa.RecordBatch)):
        if "redistributable" not in records_or_table.schema.names:
            raise CrystalSchemaError("Table missing required 'redistributable' column for public release gate")
        if records_or_table.num_rows == 0:
            return
        col = records_or_table["redistributable"]
        bad_mask = pc.or_kleene(pc.is_null(col), pc.invert(col)).fill_null(True)
        bad_count = int(pc.sum(pc.cast(bad_mask, pa.int64())).as_py() or 0)
        if bad_count > 0:
            bad_tbl = records_or_table.filter(bad_mask).slice(0, 1)
            src = bad_tbl["source"][0].as_py() if "source" in bad_tbl.schema.names else "unknown"
            srid = (
                bad_tbl["source_record_id"][0].as_py()
                if "source_record_id" in bad_tbl.schema.names
                else "unknown"
            )
            lic = bad_tbl["license"][0].as_py() if "license" in bad_tbl.schema.names else "unknown"
            raise LicenseRedistributionError(
                f"license_redistribution_violation: {bad_count} non-redistributable record(s) blocked "
                f"from public release (first offending record: {src}:{srid}, license={lic!r})"
            )
        return

    for rec in records_or_table:
        if isinstance(rec, dict):
            redist = rec.get("redistributable")
            src = rec.get("source", "unknown")
            srid = rec.get("source_record_id", rec.get("record_id", "unknown"))
            lic = rec.get("license", "unknown")
        else:
            redist = getattr(rec, "redistributable", None)
            src = getattr(rec, "source", "unknown")
            srid = getattr(rec, "source_record_id", getattr(rec, "record_id", "unknown"))
            lic = getattr(rec, "license", "unknown")
        if redist is not True:
            raise LicenseRedistributionError(
                f"license_redistribution_violation: record {src}:{srid} (license={lic!r}, "
                f"redistributable={redist!r}) cannot be included in a public release"
            )
