"""Issue #8 — Anti-Flooding Tier-3 Non-Equilibrium Trajectory Partition Indexer."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from chemdb.crystal.types import TrajectoryFrame

_FORBIDDEN_PARQUET_NAMES: frozenset[str] = frozenset(
    {"structures.parquet", "structure_consensus.parquet", "structure_rejects.csv"}
)

TRAJECTORY_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("frame_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
        pa.field("parent_structure_key", pa.string(), nullable=False),
        pa.field("step_index", pa.int64(), nullable=False),
        pa.field("chemsys", pa.string(), nullable=False),
        pa.field("formula_key_6dp", pa.string(), nullable=False),
        pa.field("num_sites", pa.int64(), nullable=False),
        pa.field("gram_6", pa.list_(pa.float64()), nullable=False),
        pa.field("volume_A3", pa.float64(), nullable=False),
        pa.field("frac_coords", pa.list_(pa.list_(pa.float64())), nullable=False),
        pa.field("atomic_numbers", pa.list_(pa.int32()), nullable=False),
        pa.field("e_tot_raw_eV_per_atom", pa.float64(), nullable=False),
        pa.field("max_force_eV_A", pa.float64(), nullable=True),
        pa.field("forces_eV_A", pa.list_(pa.list_(pa.float64())), nullable=True),
        pa.field("stress_voigt_GPa", pa.list_(pa.float64()), nullable=True),
        pa.field("license", pa.string(), nullable=False),
        pa.field("redistributable", pa.bool_(), nullable=False),
        pa.field("split_id", pa.int32(), nullable=False),
    ]
)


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
    out_path.parent.mkdir(parents=True, exist_ok=True)

    columns = {
        "frame_id": [f.frame_id for f in frames],
        "source": [f.source for f in frames],
        "source_record_id": [f.source_record_id for f in frames],
        "parent_structure_key": [f.parent_structure_key for f in frames],
        "step_index": [int(f.step_index) for f in frames],
        "chemsys": [f.chemsys for f in frames],
        "formula_key_6dp": [f.formula_key_6dp for f in frames],
        "num_sites": [int(f.num_sites) for f in frames],
        "gram_6": [list(f.gram_6) for f in frames],
        "volume_A3": [float(f.volume_A3) for f in frames],
        "frac_coords": [[list(xyz) for xyz in f.frac_coords] for f in frames],
        "atomic_numbers": [[int(z) for z in f.atomic_numbers] for f in frames],
        "e_tot_raw_eV_per_atom": [float(f.e_tot_raw_eV_per_atom) for f in frames],
        "max_force_eV_A": [None if f.max_force_eV_A is None else float(f.max_force_eV_A) for f in frames],
        "forces_eV_A": [
            None if f.forces_eV_A is None else [list(vec) for vec in f.forces_eV_A] for f in frames
        ],
        "stress_voigt_GPa": [None if f.stress_voigt_GPa is None else list(f.stress_voigt_GPa) for f in frames],
        "license": [f.license for f in frames],
        "redistributable": [bool(f.redistributable) for f in frames],
        "split_id": [int(f.split_id) for f in frames],
    }

    table = pa.Table.from_pydict(columns, schema=TRAJECTORY_ARROW_SCHEMA)
    pq.write_table(table, out_path, compression="zstd")
    return out_path


def read_trajectory_partition(path: Path) -> list[TrajectoryFrame]:
    """Read a Zstandard Parquet trajectory shard back into ``TrajectoryFrame`` objects."""
    table = pq.read_table(Path(path))
    rows = table.to_pylist()
    frames: list[TrajectoryFrame] = []
    for row in rows:
        g6 = row["gram_6"]
        gram_6 = (float(g6[0]), float(g6[1]), float(g6[2]), float(g6[3]), float(g6[4]), float(g6[5]))
        frac_coords = [(float(c[0]), float(c[1]), float(c[2])) for c in row["frac_coords"]]
        atomic_numbers = [int(z) for z in row["atomic_numbers"]]
        raw_forces = row["forces_eV_A"]
        forces_eV_A = (
            None
            if raw_forces is None
            else [(float(vec[0]), float(vec[1]), float(vec[2])) for vec in raw_forces]
        )
        raw_stress = row["stress_voigt_GPa"]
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
        max_force = row["max_force_eV_A"]
        frames.append(
            TrajectoryFrame(
                frame_id=str(row["frame_id"]),
                source=str(row["source"]),
                source_record_id=str(row["source_record_id"]),
                parent_structure_key=str(row["parent_structure_key"]),
                step_index=int(row["step_index"]),
                chemsys=str(row["chemsys"]),
                formula_key_6dp=str(row["formula_key_6dp"]),
                num_sites=int(row["num_sites"]),
                gram_6=gram_6,
                volume_A3=float(row["volume_A3"]),
                frac_coords=frac_coords,
                atomic_numbers=atomic_numbers,
                e_tot_raw_eV_per_atom=float(row["e_tot_raw_eV_per_atom"]),
                max_force_eV_A=None if max_force is None else float(max_force),
                forces_eV_A=forces_eV_A,
                stress_voigt_GPa=stress_voigt_GPa,
                license=str(row["license"]),
                redistributable=bool(row["redistributable"]),
                split_id=int(row["split_id"]),
            )
        )
    return frames
