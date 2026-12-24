"""Issue #8 — Dual-Track Zero-Leakage S.U.N. Split Generator & Auditor."""

from __future__ import annotations

import hashlib
import random

from chemdb.crystal.types import SPLIT_IDS, StandardizedCrystal, TrajectoryFrame


def _track_a_hash_split(structure_key: str, train_permille: int, val_permille: int) -> int:
    bucket = int.from_bytes(hashlib.sha256(structure_key.encode()).digest()[:8], "little", signed=False) % 1000
    if bucket < train_permille:
        return SPLIT_IDS["train"]
    if bucket < train_permille + val_permille:
        return SPLIT_IDS["val"]
    return SPLIT_IDS["id_test"]


def _sample_stratified_ood_chemsys(
    records: list[StandardizedCrystal],
    ood_chemsys_ratio: float,
    seed: int,
) -> set[str]:
    """Stratify multi-element chemsys (>=3, falling back to >=2 in small fixtures) for OOD holdout."""
    if ood_chemsys_ratio <= 0.0:
        return set()

    chemsys_arity: dict[str, int] = {}
    for rec in records:
        if rec.chemsys:
            chemsys_arity[rec.chemsys] = max(chemsys_arity.get(rec.chemsys, 0), int(rec.n_elements))

    ge3 = sorted(cs for cs, ar in chemsys_arity.items() if ar >= 3)
    if ge3:
        candidate_chemsys = ge3
    else:
        candidate_chemsys = sorted(cs for cs, ar in chemsys_arity.items() if ar >= 2)

    n_cand = len(candidate_chemsys)
    if n_cand < 5:
        return set()

    k_total = min(n_cand, max(1, int(round(n_cand * ood_chemsys_ratio))))
    buckets: dict[int, list[str]] = {}
    for cs in candidate_chemsys:
        stratum = min(chemsys_arity[cs], 5)
        buckets.setdefault(stratum, []).append(cs)

    rng = random.Random(seed)
    strata = sorted(buckets)
    shuffled: dict[int, list[str]] = {}
    quotas: dict[int, int] = {}
    remainders: list[tuple[int, int]] = []

    allocated = 0
    for st in strata:
        items = list(buckets[st])
        rng.shuffle(items)
        shuffled[st] = items
        num = len(items) * k_total
        q = num // n_cand
        quotas[st] = q
        allocated += q
        remainders.append((num % n_cand, st))

    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, st in remainders:
        if allocated >= k_total:
            break
        if quotas[st] < len(shuffled[st]):
            quotas[st] += 1
            allocated += 1

    selected: set[str] = set()
    for st in strata:
        selected.update(shuffled[st][: quotas[st]])
    return selected


def assign_zero_leakage_splits(
    records: list[StandardizedCrystal],
    trajectories: list[TrajectoryFrame] | None = None,
    ood_chemsys_ratio: float = 0.02,
    train_permille: int = 900,
    val_permille: int = 50,
    seed: int = 2026,
) -> dict[str, object]:
    """Assign dual-track zero-leakage ``split_id`` across equilibrium records and Tier-3 trajectories."""
    if not (0.0 <= ood_chemsys_ratio < 1.0):
        raise ValueError(f"ood_chemsys_ratio must be in [0.0, 1.0), got {ood_chemsys_ratio}")
    if train_permille < 0 or val_permille < 0 or train_permille + val_permille > 1000:
        raise ValueError(f"Invalid permille split ({train_permille}, {val_permille})")

    for idx, rec in enumerate(records):
        if not isinstance(rec.structure_key, str) or not rec.structure_key.strip():
            raise ValueError(f"Record at index {idx} ({rec.record_id!r}) has empty structure_key")

    c_ood = _sample_stratified_ood_chemsys(records, ood_chemsys_ratio=ood_chemsys_ratio, seed=seed)
    ood_structure_keys = {rec.structure_key for rec in records if rec.chemsys in c_ood}
    if trajectories is not None:
        for idx, frame in enumerate(trajectories):
            if not isinstance(frame.parent_structure_key, str) or not frame.parent_structure_key.strip():
                raise ValueError(f"TrajectoryFrame at index {idx} ({frame.frame_id!r}) has empty parent_structure_key")
            if frame.chemsys in c_ood:
                ood_structure_keys.add(frame.parent_structure_key)

    parent_to_split: dict[str, int] = {}
    rec_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for rec in records:
        if rec.chemsys in c_ood or rec.structure_key in ood_structure_keys:
            sid = SPLIT_IDS["ood_chemsys_test"]
        else:
            sid = _track_a_hash_split(rec.structure_key, train_permille=train_permille, val_permille=val_permille)
        rec.split_id = sid
        parent_to_split[rec.structure_key] = sid
        rec_counts[sid] += 1

    traj_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    if trajectories is not None:
        for frame in trajectories:
            psk = frame.parent_structure_key
            if frame.chemsys in c_ood or psk in ood_structure_keys:
                sid = SPLIT_IDS["ood_chemsys_test"]
            elif psk in parent_to_split:
                sid = parent_to_split[psk]
            else:
                sid = _track_a_hash_split(psk, train_permille=train_permille, val_permille=val_permille)
            frame.split_id = sid
            traj_counts[sid] += 1

    return {
        "ood_chemsys": sorted(c_ood),
        "n_ood_chemsys": len(c_ood),
        "split_counts": {
            "train": rec_counts[0],
            "val": rec_counts[1],
            "id_test": rec_counts[2],
            "ood_chemsys_test": rec_counts[3],
        },
        "trajectory_split_counts": {
            "train": traj_counts[0],
            "val": traj_counts[1],
            "id_test": traj_counts[2],
            "ood_chemsys_test": traj_counts[3],
        },
    }


def audit_zero_leakage(
    records: list[StandardizedCrystal],
    trajectories: list[TrajectoryFrame] | None = None,
) -> dict[str, int]:
    """Assert zero polymorph, chemical-system, or trajectory leakage across all 4 splits."""
    sk_by_split: dict[int, set[str]] = {0: set(), 1: set(), 2: set(), 3: set()}
    chemsys_track_a: set[str] = set()
    chemsys_ood: set[str] = set()
    rec_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}

    for rec in records:
        assert rec.structure_tier != "tier3_trajectory", (
            f"Anti-flooding violation: record {rec.record_id!r} has structure_tier='tier3_trajectory'"
        )
        assert isinstance(rec.structure_key, str) and bool(rec.structure_key.strip()), (
            f"Record {rec.record_id!r} is missing a non-empty structure_key"
        )
        assert rec.split_id in (0, 1, 2, 3), f"Invalid split_id {rec.split_id!r} on record {rec.record_id!r}"

        sk_by_split[rec.split_id].add(rec.structure_key)
        rec_counts[rec.split_id] += 1
        if rec.split_id == 3:
            chemsys_ood.add(rec.chemsys)
        else:
            chemsys_track_a.add(rec.chemsys)

    # 2. Pairwise disjoint structure_key sets across splits 0, 1, 2, 3
    for s1 in range(4):
        for s2 in range(s1 + 1, 4):
            overlap = sk_by_split[s1] & sk_by_split[s2]
            assert not overlap, (
                f"Polymorph structure_key leakage between split {s1} and split {s2}: {sorted(overlap)[:5]}"
            )

    # 3. Disjoint chemsys between Track A (0, 1, 2) and Track B (ood_chemsys_test = 3)
    chemsys_overlap = chemsys_track_a & chemsys_ood
    assert not chemsys_overlap, (
        f"OOD chemsys leakage between train/val/id_test and ood_chemsys_test: {sorted(chemsys_overlap)[:5]}"
    )

    # 4. Trajectory parent_structure_key isolation
    traj_parent_by_split: dict[int, set[str]] = {0: set(), 1: set(), 2: set(), 3: set()}
    n_trajectories = 0
    if trajectories is not None:
        n_trajectories = len(trajectories)
        for frame in trajectories:
            assert isinstance(frame.parent_structure_key, str) and bool(frame.parent_structure_key.strip()), (
                f"TrajectoryFrame {frame.frame_id!r} has empty parent_structure_key"
            )
            assert frame.split_id in (0, 1, 2, 3), (
                f"Invalid split_id {frame.split_id!r} on TrajectoryFrame {frame.frame_id!r}"
            )
            traj_parent_by_split[frame.split_id].add(frame.parent_structure_key)
            if frame.split_id == 3:
                assert frame.chemsys not in chemsys_track_a, (
                    f"TrajectoryFrame {frame.frame_id!r} in OOD split leaks chemsys {frame.chemsys!r}"
                )
            else:
                assert frame.chemsys not in chemsys_ood, (
                    f"TrajectoryFrame {frame.frame_id!r} in split {frame.split_id} leaks OOD chemsys {frame.chemsys!r}"
                )

        for s in range(4):
            for s_other in range(4):
                if s == s_other:
                    continue
                rec_leak = traj_parent_by_split[s] & sk_by_split[s_other]
                assert not rec_leak, (
                    f"Trajectory parent_structure_key leakage from traj split {s} into record split {s_other}: "
                    f"{sorted(rec_leak)[:5]}"
                )
                trj_leak = traj_parent_by_split[s] & traj_parent_by_split[s_other]
                assert not trj_leak, (
                    f"Trajectory parent_structure_key split mismatch between {s} and {s_other}: {sorted(trj_leak)[:5]}"
                )

    return {
        "n_records": len(records),
        "n_trajectories": n_trajectories,
        "train": len(sk_by_split[0]),
        "val": len(sk_by_split[1]),
        "id_test": len(sk_by_split[2]),
        "ood_chemsys_test": len(sk_by_split[3]),
        "n_records_train": rec_counts[0],
        "n_records_val": rec_counts[1],
        "n_records_id_test": rec_counts[2],
        "n_records_ood_chemsys_test": rec_counts[3],
    }
