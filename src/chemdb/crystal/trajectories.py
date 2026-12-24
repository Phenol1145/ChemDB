"""Issue #8 — Anti-Flooding Tier-3 Non-Equilibrium Trajectory Partition Indexer."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow._parquet as _pq
import pyarrow.parquet as pq

from chemdb.crystal.io_parquet import write_trajectories_parquet
from chemdb.crystal.schema import TRAJECTORY_ARROW_SCHEMA
from chemdb.crystal.types import TrajectoryFrame

_FORBIDDEN_PARQUET_NAMES: frozenset[str] = frozenset(
    {"structures.parquet", "structure_consensus.parquet", "structure_rejects.csv"}
)

__all__ = [
    "TRAJECTORY_ARROW_SCHEMA",
    "read_trajectory_partition",
    "validate_trajectory_frames",
    "write_trajectory_partition",
]


def validate_trajectory_frames(
    frames: list[TrajectoryFrame],
    valid_parent_keys: set[str] | None = None,
) -> None:
    """Validate that every Tier-3 trajectory frame links cleanly to a parent equilibrium polymorph."""
    for idx, frame in enumerate(frames):
        psk = frame.parent_structure_key
        if not isinstance(psk, str) or not psk.strip():
            raise ValueError(f"TrajectoryFrame at index {idx} ({frame.frame_id!r}) has empty parent_structure_key")
        if valid_parent_keys is not None and psk not in valid_parent_keys:
            raise ValueError(
                f"TrajectoryFrame {frame.frame_id!r} references unknown parent_structure_key {psk!r}"
            )


def write_trajectory_partition(
    frames: list[TrajectoryFrame],
    out_root: Path,
    shard_name: str = "part-00000.parquet",
    valid_parent_keys: set[str] | None = None,
    public_release: bool = False,
) -> Path:
    """Write Tier-3 trajectory frames to Zstandard Parquet under ``Path(out_root) / 'trajectories'``."""
    validate_trajectory_frames(frames, valid_parent_keys=valid_parent_keys)

    root_path = Path(out_root)
    shard_rel = Path(shard_name)
    if shard_rel.is_absolute() or ".." in shard_rel.parts:
        raise ValueError(f"Invalid trajectory shard_name {shard_name!r}: must be a safe relative path")
    if root_path.name in _FORBIDDEN_PARQUET_NAMES or shard_rel.name in _FORBIDDEN_PARQUET_NAMES:
        raise ValueError(
            f"Anti-flooding violation: trajectory shard {shard_name!r} must never target {shard_rel.name!r}"
        )

    out_path = root_path / "trajectories" / shard_rel
    write_trajectories_parquet(frames, out_path, public_release=public_release)
    return out_path


def _read_trajectory_arrow_table(path: Path) -> pa.Table:
    """Read a trajectory Parquet shard, working around PyArrow's nullable FixedSizeList reader bug."""
    in_path = Path(path)
    try:
        return pq.read_table(in_path)
    except pa.ArrowInvalid:
        meta = pq.read_metadata(in_path)
        _, (meta_buf,) = meta.__reduce__()
        cleaned_buf = pa.py_buffer(bytes(meta_buf).replace(b"ARROW:schema", b"ARROW:schem_"))
        meta_clean = _pq._reconstruct_filemetadata(cleaned_buf)
        return pq.ParquetFile(in_path, metadata=meta_clean).read()


def read_trajectory_partition(path: Path) -> list[TrajectoryFrame]:
    """Read a Zstandard Parquet trajectory shard back into ``TrajectoryFrame`` objects."""
    table = _read_trajectory_arrow_table(Path(path))
    n_rows = table.num_rows
    if n_rows == 0:
        return []

    cols = table.to_pydict()
    frames: list[TrajectoryFrame] = []
    for idx in range(n_rows):
        g6 = cols["gram_6"][idx]
        gram_6 = (float(g6[0]), float(g6[1]), float(g6[2]), float(g6[3]), float(g6[4]), float(g6[5]))
        frac_coords = [(float(c[0]), float(c[1]), float(c[2])) for c in cols["frac_coords"][idx]]
        atomic_numbers = [int(z) for z in cols["atomic_numbers"][idx]]
        raw_forces = cols["forces_eV_A"][idx]
        forces_eV_A = (
            None
            if raw_forces is None
            else [(float(vec[0]), float(vec[1]), float(vec[2])) for vec in raw_forces]
        )
        raw_stress = cols["stress_voigt_GPa"][idx]
        stress_voigt_GPa = (
            None
            if raw_stress is None
            else (
                float(raw_stress[0]),
                float(raw_stress[1]),
                float(raw_stress[2]),
                float(raw_stress[3]),
                float(raw_stress[4]),
                float(raw_stress[5]),
            )
        )
        max_force = cols["max_force_eV_A"][idx]
        frames.append(
            TrajectoryFrame(
                frame_id=str(cols["frame_id"][idx]),
                source=str(cols["source"][idx]),
                source_record_id=str(cols["source_record_id"][idx]),
                parent_structure_key=str(cols["parent_structure_key"][idx]),
                step_index=int(cols["step_index"][idx]),
                chemsys=str(cols["chemsys"][idx]),
                formula_key_6dp=str(cols["formula_key_6dp"][idx]),
                num_sites=int(cols["num_sites"][idx]),
                gram_6=gram_6,
                volume_A3=float(cols["volume_A3"][idx]),
                frac_coords=frac_coords,
                atomic_numbers=atomic_numbers,
                e_tot_raw_eV_per_atom=float(cols["e_tot_raw_eV_per_atom"][idx]),
                max_force_eV_A=None if max_force is None else float(max_force),
                forces_eV_A=forces_eV_A,
                stress_voigt_GPa=stress_voigt_GPa,
                license=str(cols["license"][idx]),
                redistributable=bool(cols["redistributable"][idx]),
                split_id=int(cols["split_id"][idx]),
            )
        )
    return frames
