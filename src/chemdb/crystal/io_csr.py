"""Zero-copy nested CSR v4 PyTorch tensor archive compiler and O(1) mmap loader (schema §5)."""

from __future__ import annotations

import math
import os
import uuid
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .io_parquet import records_to_structures_arrow_table
from .schema import (
    OCCUPANCY_SIMPLEX_TOL,
    CrystalSchemaError,
    enforce_public_release_gate,
    validate_standardized_crystal,
)
from .types import (
    SOURCE_PRIORITY,
    STRUCTURE_TIERS,
    StandardizedCrystal,
    hash_structure_key_int64,
)

CSR_V4_FORMAT_VERSION: int = 4

_SOURCE_PRIORITY_RANK: dict[str, int] = {src: idx for idx, src in enumerate(SOURCE_PRIORITY)}
_UNKNOWN_SOURCE_RANK: int = len(SOURCE_PRIORITY)

_REQUIRED_CSR_V4_KEYS: frozenset[str] = frozenset(
    {
        "format_version",
        "crystal_ptr",
        "gram_6",
        "sg_number",
        "structure_tier_id",
        "e_form_cal",
        "e_hull",
        "band_gap_eV",
        "temperature_K",
        "structure_key_hash",
        "split_id",
        "frac_coords",
        "orbit_ids",
        "site_pg_ids",
        "wyckoff_dims",
        "occ_ptr",
        "occ_z",
        "occ_prob",
    }
)


def _writable_tensor(arr: np.ndarray, dtype: np.dtype) -> torch.Tensor:
    """Convert a NumPy array into a contiguous writable CPU ``torch.Tensor`` without read-only buffer warnings."""
    out = np.array(arr, dtype=dtype, copy=True, order="C")
    return torch.from_numpy(out)


def _extract_1d_list_column(col: pa.ListArray, expected_ptr: np.ndarray, col_name: str, dtype: np.dtype) -> np.ndarray:
    """Extract flattened inner values from a 1-level Arrow ``ListArray`` and verify CSR row offsets."""
    offsets = col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    base = int(offsets[0])
    local_ptr = offsets - base
    if local_ptr.shape != expected_ptr.shape or not np.array_equal(local_ptr, expected_ptr):
        raise CrystalSchemaError(f"Column {col_name!r} site offsets do not match crystal_ptr")
    sliced_vals = col.values[base : int(offsets[-1])]
    return sliced_vals.to_numpy(zero_copy_only=False).astype(dtype, copy=False)


def _select_canonical_indices(table: pa.Table, candidate_idx: np.ndarray) -> np.ndarray:
    """Select one canonical representative index per ``structure_key`` following §3 source/energy priority."""
    if len(candidate_idx) <= 1:
        return candidate_idx

    meta = table.select(["structure_key", "source", "e_form_mp2020_cal_eV_per_atom", "record_id"]).take(
        pa.array(candidate_idx, type=pa.int64())
    )
    structure_keys = meta["structure_key"].to_pylist()
    sources = meta["source"].to_pylist()
    e_forms = meta["e_form_mp2020_cal_eV_per_atom"].to_numpy(zero_copy_only=False)
    record_ids = meta["record_id"].to_pylist()

    best_by_group: dict[str, tuple[tuple[int, str, float, str], int]] = {}
    for pos, row_idx in enumerate(candidate_idx):
        skey = structure_keys[pos] or ""
        rid = record_ids[pos] or ""
        group_key = skey if skey else f"__unkeyed_record__:{rid}:{int(row_idx)}"
        src = sources[pos] or ""
        ef_raw = float(e_forms[pos])
        ef_rank = ef_raw if not math.isnan(ef_raw) else math.inf
        rank = (_SOURCE_PRIORITY_RANK.get(src, _UNKNOWN_SOURCE_RANK), src, ef_rank, rid)

        prev = best_by_group.get(group_key)
        if prev is None or rank < prev[0]:
            best_by_group[group_key] = (rank, int(row_idx))

    selected = sorted(item[1] for item in best_by_group.values())
    return np.asarray(selected, dtype=np.int64)


def _compile_csr_v4_from_table(table: pa.Table) -> tuple[dict[str, torch.Tensor], int, int]:
    """Compile a filtered Arrow ``Table`` matching ``STRUCTURES_ARROW_SCHEMA`` into CSR v4 tensors."""
    m_crystals = table.num_rows
    if m_crystals == 0:
        empty_archive: dict[str, torch.Tensor] = {
            "format_version": torch.tensor([CSR_V4_FORMAT_VERSION], dtype=torch.int32),
            "crystal_ptr": torch.zeros(1, dtype=torch.int64),
            "gram_6": torch.empty((0, 6), dtype=torch.float32),
            "sg_number": torch.empty((0,), dtype=torch.int16),
            "structure_tier_id": torch.empty((0,), dtype=torch.uint8),
            "e_form_cal": torch.empty((0,), dtype=torch.float32),
            "e_hull": torch.empty((0,), dtype=torch.float32),
            "band_gap_eV": torch.empty((0,), dtype=torch.float32),
            "temperature_K": torch.empty((0,), dtype=torch.float32),
            "structure_key_hash": torch.empty((0,), dtype=torch.int64),
            "split_id": torch.empty((0,), dtype=torch.uint8),
            "frac_coords": torch.empty((0, 3), dtype=torch.float32),
            "orbit_ids": torch.empty((0,), dtype=torch.int32),
            "site_pg_ids": torch.empty((0,), dtype=torch.int16),
            "wyckoff_dims": torch.empty((0,), dtype=torch.uint8),
            "occ_ptr": torch.zeros(1, dtype=torch.int64),
            "occ_z": torch.empty((0,), dtype=torch.uint8),
            "occ_prob": torch.empty((0,), dtype=torch.float32),
        }
        return empty_archive, 0, 0

    sel = table.combine_chunks()

    # 1. Level-1 CSR crystal_ptr & frac_coords [S_tot, 3]
    fc_col = sel["frac_coords"].chunk(0)
    fc_offsets = fc_col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    fc_base = int(fc_offsets[0])
    crystal_ptr_np = fc_offsets - fc_base
    s_tot = int(crystal_ptr_np[-1])

    num_sites_np = sel["num_sites_prim"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    if np.any(num_sites_np < 1) or not np.array_equal(np.diff(crystal_ptr_np), num_sites_np):
        raise CrystalSchemaError("frac_coords list lengths do not match num_sites_prim in CSR v4 export")

    fc_inner = fc_col.values[fc_base : int(fc_offsets[-1])]
    frac_coords_np = fc_inner.flatten().to_numpy(zero_copy_only=False).reshape(s_tot, 3)

    # 2. Crystal-level tensors [M, ...]
    gram_col = sel["gram_6"].chunk(0)
    gram_6_np = gram_col.flatten().to_numpy(zero_copy_only=False).reshape(m_crystals, 6)

    sg_np = sel["sg_number"].to_numpy(zero_copy_only=False)
    if np.any((sg_np < 1) | (sg_np > 230)):
        raise CrystalSchemaError("sg_number outside 1..230 encountered in CSR v4 export")

    tier_dict_arr = pc.dictionary_encode(sel["structure_tier"].chunk(0))
    tier_vocab: list[int] = []
    for tier_name in tier_dict_arr.dictionary.to_pylist():
        if tier_name not in STRUCTURE_TIERS:
            raise CrystalSchemaError(f"Unknown structure_tier {tier_name!r} in CSR v4 export")
        tier_vocab.append(STRUCTURE_TIERS[tier_name])
    tier_lut = np.asarray(tier_vocab, dtype=np.uint8)
    tier_id_np = tier_lut[tier_dict_arr.indices.to_numpy(zero_copy_only=False)]

    e_form_np = sel["e_form_mp2020_cal_eV_per_atom"].to_numpy(zero_copy_only=False)
    e_hull_np = sel["e_above_hull_mp2020_eV_per_atom"].to_numpy(zero_copy_only=False)
    band_gap_np = sel["band_gap_eV"].to_numpy(zero_copy_only=False)
    temp_np = sel["temperature_K"].to_numpy(zero_copy_only=False)
    split_np = sel["split_id"].to_numpy(zero_copy_only=False)

    skey_dict_arr = pc.dictionary_encode(sel["structure_key"].chunk(0))
    skey_lut = np.fromiter(
        (hash_structure_key_int64(k or "") for k in skey_dict_arr.dictionary.to_pylist()),
        dtype=np.int64,
        count=len(skey_dict_arr.dictionary),
    )
    skey_hash_np = skey_lut[skey_dict_arr.indices.to_numpy(zero_copy_only=False)]

    # 3. Site-level symmetry tensors [S_tot]
    orbit_ids_np = _extract_1d_list_column(sel["orbit_ids"].chunk(0), crystal_ptr_np, "orbit_ids", np.int32)
    site_pg_ids_np = _extract_1d_list_column(sel["site_pg_ids"].chunk(0), crystal_ptr_np, "site_pg_ids", np.int16)
    wyckoff_dims_np = _extract_1d_list_column(sel["wyckoff_dims"].chunk(0), crystal_ptr_np, "wyckoff_dims", np.uint8)
    if np.any(wyckoff_dims_np > 3):
        raise CrystalSchemaError("wyckoff_dims entry > 3 encountered in CSR v4 export")

    # 4. Level-2 nested CSR occupancy tensors: occ_ptr [S_tot + 1], occ_z [K_tot], occ_prob [K_tot]
    occ_outer = sel["site_species_occ"].chunk(0)
    occ_outer_off = occ_outer.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    occ_outer_base = int(occ_outer_off[0])
    if not np.array_equal(occ_outer_off - occ_outer_base, crystal_ptr_np):
        raise CrystalSchemaError("site_species_occ outer offsets do not match crystal_ptr")

    occ_inner = occ_outer.values[occ_outer_base : int(occ_outer_off[-1])]
    occ_inner_off = occ_inner.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    occ_inner_base = int(occ_inner_off[0])
    occ_ptr_np = occ_inner_off - occ_inner_base
    k_tot = int(occ_ptr_np[-1])

    if np.any(np.diff(occ_ptr_np) < 1):
        raise CrystalSchemaError("Site with zero occupancy entries encountered in CSR v4 export")

    occ_struct = occ_inner.values[occ_inner_base : int(occ_inner_off[-1])]
    occ_z_np = occ_struct.field("z").to_numpy(zero_copy_only=False)
    occ_prob_np = occ_struct.field("occ").to_numpy(zero_copy_only=False)

    if np.any(occ_z_np > 118):
        raise CrystalSchemaError("Species atomic number z > 118 encountered in CSR v4 export")
    if not np.all(np.isfinite(occ_prob_np) & (occ_prob_np > 0.0)):
        raise CrystalSchemaError("Non-positive or non-finite occupancy probability encountered in CSR v4 export")

    site_occ_sums = np.add.reduceat(occ_prob_np.astype(np.float64), occ_ptr_np[:-1])
    max_simplex_err = float(np.max(np.abs(site_occ_sums - 1.0)))
    if max_simplex_err > OCCUPANCY_SIMPLEX_TOL:
        raise CrystalSchemaError(
            f"Occupancy simplex violation in CSR v4 export: max |sum(occ_prob) - 1.0| = "
            f"{max_simplex_err:.3e} > {OCCUPANCY_SIMPLEX_TOL}"
        )

    archive: dict[str, torch.Tensor] = {
        "format_version": torch.tensor([CSR_V4_FORMAT_VERSION], dtype=torch.int32),
        "crystal_ptr": _writable_tensor(crystal_ptr_np, np.int64),
        "gram_6": _writable_tensor(gram_6_np, np.float32),
        "sg_number": _writable_tensor(sg_np, np.int16),
        "structure_tier_id": _writable_tensor(tier_id_np, np.uint8),
        "e_form_cal": _writable_tensor(e_form_np, np.float32),
        "e_hull": _writable_tensor(e_hull_np, np.float32),
        "band_gap_eV": _writable_tensor(band_gap_np, np.float32),
        "temperature_K": _writable_tensor(temp_np, np.float32),
        "structure_key_hash": _writable_tensor(skey_hash_np, np.int64),
        "split_id": _writable_tensor(split_np, np.uint8),
        "frac_coords": _writable_tensor(frac_coords_np, np.float32),
        "orbit_ids": _writable_tensor(orbit_ids_np, np.int32),
        "site_pg_ids": _writable_tensor(site_pg_ids_np, np.int16),
        "wyckoff_dims": _writable_tensor(wyckoff_dims_np, np.uint8),
        "occ_ptr": _writable_tensor(occ_ptr_np, np.int64),
        "occ_z": _writable_tensor(occ_z_np, np.uint8),
        "occ_prob": _writable_tensor(occ_prob_np, np.float32),
    }
    return archive, s_tot, k_tot


def export_csr_v4(
    records_or_parquet: list[StandardizedCrystal] | Path,
    out_path: Path,
    public_release: bool = False,
    max_sites_prim: int = 60,
    max_e_hull: float = 1.0,
    deduplicate_by_structure_key: bool = False,
) -> dict[str, int]:
    """Compile ``StandardizedCrystal`` records or ``structures.parquet`` into a zero-pickle CSR v4 ``.pt`` archive."""
    if isinstance(records_or_parquet, (str, Path)):
        table = pq.read_table(Path(records_or_parquet))
        if public_release:
            enforce_public_release_gate(table)
    elif isinstance(records_or_parquet, Iterable):
        records = list(records_or_parquet)
        if public_release:
            enforce_public_release_gate(records)
        for rec in records:
            validate_standardized_crystal(rec)
        table = records_to_structures_arrow_table(records)
    else:
        raise TypeError(f"Unsupported records_or_parquet type: {type(records_or_parquet)!r}")

    num_input = table.num_rows
    if num_input == 0:
        selected_table = table
        filtered_tier3 = 0
        filtered_max_sites = 0
        filtered_max_e_hull = 0
        filtered_dedup = 0
    else:
        is_tier3 = (
            pc.equal(table["structure_tier"], "tier3_trajectory")
            .fill_null(False)
            .to_numpy(zero_copy_only=False)
            .astype(bool)
        )
        keep = ~is_tier3
        filtered_tier3 = int(is_tier3.sum())

        if max_sites_prim > 0:
            num_sites = table["num_sites_prim"].to_numpy(zero_copy_only=False)
            over_sites = keep & (num_sites > max_sites_prim)
            filtered_max_sites = int(over_sites.sum())
            keep = keep & (~over_sites)
        else:
            filtered_max_sites = 0

        e_hull_arr = table["e_above_hull_mp2020_eV_per_atom"].to_numpy(zero_copy_only=False)
        with np.errstate(invalid="ignore"):
            over_hull = keep & (~np.isnan(e_hull_arr)) & (e_hull_arr > max_e_hull)
        filtered_max_e_hull = int(over_hull.sum())
        keep = keep & (~over_hull)

        surviving_idx = np.flatnonzero(keep)
        if deduplicate_by_structure_key and len(surviving_idx) > 0:
            selected_idx = _select_canonical_indices(table, surviving_idx)
            filtered_dedup = int(len(surviving_idx) - len(selected_idx))
        else:
            selected_idx = surviving_idx
            filtered_dedup = 0

        selected_table = table.take(pa.array(selected_idx, type=pa.int64()))

    archive, s_tot, k_tot = _compile_csr_v4_from_table(selected_table)

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        torch.save(archive, tmp_path)
        tmp_path.replace(target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "num_input_records": int(num_input),
        "num_crystals": int(selected_table.num_rows),
        "num_sites": int(s_tot),
        "num_occupancies": int(k_tot),
        "filtered_tier3": filtered_tier3,
        "filtered_max_sites": filtered_max_sites,
        "filtered_max_e_hull": filtered_max_e_hull,
        "filtered_dedup": filtered_dedup,
    }


def load_csr_v4_archive(path: Path, mmap: bool = True) -> dict[str, torch.Tensor]:
    """Load a CSR v4 tensor archive using ``weights_only=True`` and optional zero-copy ``mmap``."""
    archive = torch.load(Path(path), mmap=mmap, weights_only=True)
    if not isinstance(archive, dict):
        raise CrystalSchemaError(f"Expected CSR v4 tensor dict, got {type(archive)!r}")
    missing = _REQUIRED_CSR_V4_KEYS - set(archive.keys())
    if missing:
        raise CrystalSchemaError(f"CSR v4 archive missing required tensor keys: {sorted(missing)}")
    version = int(archive["format_version"].item())
    if version != CSR_V4_FORMAT_VERSION:
        raise CrystalSchemaError(f"Unsupported CSR format_version={version}; expected {CSR_V4_FORMAT_VERSION}")
    return archive


def get_crystal_slice(archive: dict[str, torch.Tensor], m: int) -> dict[str, torch.Tensor]:
    """O(1) zero-copy crystal view into a loaded CSR v4 tensor archive (docs/crystal-structure-schema.md §5.2)."""
    num_crystals = int(archive["crystal_ptr"].numel()) - 1
    if m < 0 or m >= num_crystals:
        raise IndexError(f"Crystal index {m} out of range for CSR v4 archive with {num_crystals} crystals")

    s0 = int(archive["crystal_ptr"][m])
    s1 = int(archive["crystal_ptr"][m + 1])
    k0 = int(archive["occ_ptr"][s0])
    k1 = int(archive["occ_ptr"][s1])
    return {
        "gram_6": archive["gram_6"][m],
        "sg_number": archive["sg_number"][m],
        "frac_coords": archive["frac_coords"][s0:s1],
        "orbit_ids": archive["orbit_ids"][s0:s1],
        "site_pg_ids": archive["site_pg_ids"][s0:s1],
        "wyckoff_dims": archive["wyckoff_dims"][s0:s1],
        "local_occ_ptr": archive["occ_ptr"][s0 : s1 + 1] - k0,
        "occ_z": archive["occ_z"][k0:k1],
        "occ_prob": archive["occ_prob"][k0:k1],
    }
