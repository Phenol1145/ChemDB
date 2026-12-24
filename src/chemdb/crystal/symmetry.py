"""Fast pure-NumPy + C spglib 230-space-group / 978-Wyckoff symmetry standardizer."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import spglib

from chemdb.crystal.types import ParsedCrystal

BRAVAIS_14: tuple[str, ...] = (
    "aP",
    "mP",
    "mS",
    "oP",
    "oS",
    "oI",
    "oF",
    "tP",
    "tI",
    "hR",
    "hP",
    "cP",
    "cI",
    "cF",
)

CENTRING_MULTIPLICITY: dict[str, int] = {
    "aP": 1,
    "mP": 1,
    "mS": 2,
    "oP": 1,
    "oS": 2,
    "oI": 2,
    "oF": 4,
    "tP": 1,
    "tI": 2,
    "hR": 3,
    "hP": 1,
    "cP": 1,
    "cI": 2,
    "cF": 4,
}

POINT_GROUPS_32: tuple[str, ...] = (
    "1",
    "-1",
    "2",
    "m",
    "2/m",
    "222",
    "mm2",
    "mmm",
    "4",
    "-4",
    "4/m",
    "422",
    "4mm",
    "-42m",
    "4/mmm",
    "3",
    "-3",
    "32",
    "3m",
    "-3m",
    "6",
    "-6",
    "6/m",
    "622",
    "6mm",
    "-6m2",
    "6/mmm",
    "23",
    "m-3",
    "432",
    "-43m",
    "m-3m",
)

PG_TO_ID: dict[str, int] = {pg: idx for idx, pg in enumerate(POINT_GROUPS_32)}

_SHIFTS_27: np.ndarray = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)
_NONZERO_SHIFTS_26: np.ndarray = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)],
    dtype=np.float64,
)

_CACHED_TABLES: tuple[
    dict[tuple[int, tuple[tuple[int, int], ...]], int],
    dict[str, int],
    dict[int, int],
] | None = None


def canon_pg(sym: str) -> str:
    """Canonicalize Hermann-Mauguin point group symbol onto ``POINT_GROUPS_32``."""
    s = sym.replace(" ", "").replace(".", "")
    mapping = {
        "1": "1",
        "-1": "-1",
        "2": "2",
        "m": "m",
        "2/m": "2/m",
        "222": "222",
        "mm2": "mm2",
        "2mm": "mm2",
        "m2m": "mm2",
        "mmm": "mmm",
        "4": "4",
        "-4": "-4",
        "4/m": "4/m",
        "422": "422",
        "4mm": "4mm",
        "-42m": "-42m",
        "-4m2": "-42m",
        "4/mmm": "4/mmm",
        "3": "3",
        "-3": "-3",
        "32": "32",
        "321": "32",
        "312": "32",
        "3m": "3m",
        "3m1": "3m",
        "31m": "3m",
        "-3m": "-3m",
        "-3m1": "-3m",
        "-31m": "-3m",
        "6": "6",
        "-6": "-6",
        "6/m": "6/m",
        "622": "622",
        "6mm": "6mm",
        "-6m2": "-6m2",
        "-62m": "-6m2",
        "6/mmm": "6/mmm",
        "23": "23",
        "m-3": "m-3",
        "m3": "m-3",
        "432": "432",
        "-43m": "-43m",
        "m-3m": "m-3m",
        "m3m": "m-3m",
    }
    return mapping.get(s, "1")


def bravais_for_sg(sg_num: int, intl_short: str) -> str:
    """Map ``(sg_number, international_short)`` to one of the 14 3D Bravais symbols."""
    cent = (intl_short.strip()[:1] or "P").upper()
    if sg_num <= 2:
        return "aP"
    if sg_num <= 15:
        return "mP" if cent == "P" else "mS"
    if sg_num <= 74:
        return {"P": "oP", "C": "oS", "A": "oS", "B": "oS", "I": "oI", "F": "oF"}.get(cent, "oP")
    if sg_num <= 142:
        return "tP" if cent == "P" else "tI"
    if sg_num <= 194:
        return "hR" if cent == "R" else "hP"
    return {"P": "cP", "I": "cI", "F": "cF"}.get(cent, "cP")


def _rot_mat_signature(rot_list: list[np.ndarray]) -> tuple[int, tuple[tuple[int, int], ...]]:
    items: list[tuple[int, int]] = []
    for r in rot_list:
        d = int(round(float(np.linalg.det(r))))
        tr = int(round(float(np.trace(r))))
        items.append((d, tr))
    return (len(rot_list), tuple(sorted(items)))


def _norm_hm_key(sym: str) -> str:
    s = sym.strip().lower()
    s = re.sub(r"[\s_]+", "", s)
    s = re.sub(r":.*$", "", s)
    return s


def _get_symmetry_lookup_tables() -> tuple[
    dict[tuple[int, tuple[tuple[int, int], ...]], int],
    dict[str, int],
    dict[int, int],
]:
    global _CACHED_TABLES
    if _CACHED_TABLES is not None:
        return _CACHED_TABLES

    sig_to_pg_id: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}
    hm_to_sg: dict[str, int] = {}
    sg_pg_order: dict[int, int] = {}

    for hall in range(1, 531):
        info = spglib.get_spacegroup_type(hall)
        sg_num = int(info.number)
        for name in (info.international_short, info.international, info.international_full, info.hall_symbol):
            if name:
                hm_to_sg.setdefault(_norm_hm_key(name), sg_num)

        if sg_num not in sg_pg_order:
            rots = spglib.get_symmetry_from_database(hall)["rotations"]
            unique_rots: list[np.ndarray] = []
            for r in rots:
                if not any(np.array_equal(r, u) for u in unique_rots):
                    unique_rots.append(r)
            pg_name = canon_pg(info.pointgroup_international)
            sig_to_pg_id[_rot_mat_signature(unique_rots)] = PG_TO_ID[pg_name]
            sg_pg_order[sg_num] = len(unique_rots)

    _CACHED_TABLES = (sig_to_pg_id, hm_to_sg, sg_pg_order)
    return _CACHED_TABLES


def compute_pbc_min_dist_A(lattice_np: np.ndarray, frac_coords_np: np.ndarray) -> float:
    """Compute exact 27-image PBC minimum interatomic distance (including self-periodic lattice image)."""
    niggli_lat = spglib.niggli_reduce(np.ascontiguousarray(lattice_np, dtype=np.float64))
    if niggli_lat is not None and np.all(np.isfinite(niggli_lat)):
        u_mat = np.round(niggli_lat @ np.linalg.inv(lattice_np))
        if abs(abs(float(np.linalg.det(u_mat))) - 1.0) <= 1e-3:
            lat = np.asarray(niggli_lat, dtype=np.float64)
            frac = (frac_coords_np @ np.linalg.inv(u_mat)) % 1.0
        else:
            lat = lattice_np
            frac = frac_coords_np % 1.0
    else:
        lat = lattice_np
        frac = frac_coords_np % 1.0

    # Periodic self-image shortest lattice vector min_{n != 0} ||n @ L||_2
    self_vecs = _NONZERO_SHIFTS_26 @ lat  # (26, 3)
    min_d2 = float(np.min(np.sum(self_vecs * self_vecs, axis=-1)))

    n_sites = int(frac.shape[0])
    if n_sites <= 1:
        return math.sqrt(max(min_d2, 0.0))

    block = 64
    for i0 in range(0, n_sites, block):
        i1 = min(i0 + block, n_sites)
        f_blk = frac[i0:i1]  # (B, 3)
        diff = f_blk[:, None, :] - frac[None, :, :]  # (B, N, 3)
        diff = diff - np.round(diff)
        shifted = diff[:, :, None, :] + _SHIFTS_27[None, None, :, :]  # (B, N, 27, 3)
        cart = shifted @ lat  # (B, N, 27, 3)
        d2_mat = np.min(np.sum(cart * cart, axis=-1), axis=-1)  # (B, N)
        for bi in range(i1 - i0):
            d2_mat[bi, i0 + bi] = np.inf
        blk_min = float(np.min(d2_mat))
        if blk_min < min_d2:
            min_d2 = blk_min

    return math.sqrt(max(min_d2, 0.0))


def _quantize_virtual_species(
    site_species_occ: list[list[tuple[int, float]]],
    digits: int = 3,
) -> tuple[np.ndarray, dict[int, list[tuple[int, float]]]]:
    keys: list[tuple[tuple[int, float], ...]] = []
    for occ in site_species_occ:
        q = tuple((int(z), round(float(p), digits)) for z, p in occ if round(float(p), digits) > 0.0)
        keys.append(q)

    unique_keys = sorted(set(keys))
    key_to_vid = {k: idx + 1 for idx, k in enumerate(unique_keys)}
    virt_types = np.array([key_to_vid[k] for k in keys], dtype=np.int32)

    # Average occupancies across all input sites sharing each virtual species ID and renormalize to 1.0
    vid_accum: dict[int, list[dict[int, float]]] = {vid: [] for vid in range(1, len(unique_keys) + 1)}
    for vid, occ in zip(virt_types.tolist(), site_species_occ, strict=True):
        vid_accum[int(vid)].append(dict(occ))

    vid_to_occ: dict[int, list[tuple[int, float]]] = {}
    for vid, dict_list in vid_accum.items():
        all_zs = sorted({z for d in dict_list for z in d}, reverse=True)
        n_grp = float(len(dict_list))
        avg_entries = [(z, sum(d.get(z, 0.0) for d in dict_list) / n_grp) for z in all_zs]
        avg_entries = [(z, p) for z, p in avg_entries if p > 1e-9]
        tot = sum(p for _, p in avg_entries)
        avg_entries = [(z, float(p / tot)) for z, p in avg_entries]
        avg_entries.sort(key=lambda zp: -zp[0])
        vid_to_occ[vid] = avg_entries

    return virt_types, vid_to_occ


def _virt_stoich_fractions(vtypes: np.ndarray) -> dict[int, float]:
    vals, counts = np.unique(vtypes, return_counts=True)
    tot = float(np.sum(counts))
    return {int(v): float(c) / tot for v, c in zip(vals.tolist(), counts.tolist(), strict=True)}


def _stoich_preserved(vt_in: np.ndarray, vt_prim: np.ndarray, tol: float = 1e-5) -> bool:
    f_in = _virt_stoich_fractions(vt_in)
    f_pr = _virt_stoich_fractions(vt_prim)
    if f_in.keys() != f_pr.keys():
        return False
    return all(abs(f_in[k] - f_pr[k]) <= tol for k in f_in)


def _occ_linf_diff(occ_a: list[tuple[int, float]], occ_b: list[tuple[int, float]]) -> float:
    da = dict(occ_a)
    db = dict(occ_b)
    all_z = set(da) | set(db)
    return max((abs(da.get(z, 0.0) - db.get(z, 0.0)) for z in all_z), default=0.0)


def _compute_induced_permutations(
    frac_np: np.ndarray,
    virt_types: np.ndarray,
    rots: np.ndarray,
    trans: np.ndarray,
) -> np.ndarray | None:
    """Return permutation table ``perm[g, i] = pi_g(i)`` of shape ``(M, N)``, or ``None`` if inconsistent."""
    m_ops = int(rots.shape[0])
    n_sites = int(frac_np.shape[0])
    perm = np.zeros((m_ops, n_sites), dtype=np.int64)
    same_type = virt_types[:, None] == virt_types[None, :]  # (N, N)

    for g in range(m_ops):
        mapped = (frac_np @ rots[g].T + trans[g]) % 1.0  # (N, 3)
        diff = mapped[:, None, :] - frac_np[None, :, :]  # (N, N, 3)
        diff = diff - np.round(diff)
        d2 = np.sum(diff * diff, axis=-1)  # (N, N)
        d2_masked = np.where(same_type, d2, np.inf)
        idx = np.argmin(d2_masked, axis=-1)
        min_d = np.sqrt(d2_masked[np.arange(n_sites), idx])
        if float(np.max(min_d)) > 5e-2:
            return None
        if len(np.unique(idx)) != n_sites:
            return None
        perm[g] = idx
    return perm


def _snap_torus_coord(x: float) -> float:
    v = float(x) % 1.0
    if abs(v) < 1e-11 or abs(v - 1.0) < 1e-11:
        return 0.0
    return v


def _has_duplicate_rotations(rots: np.ndarray) -> bool:
    n_ops = int(rots.shape[0])
    return len({rots[g].tobytes() for g in range(n_ops)}) < n_ops


def standardize_crystal_symmetry(parsed: ParsedCrystal) -> dict[str, Any]:
    """Occupancy-aware ``spglib`` primitive cell standardization, Reynolds SPD(3) & torus Wyckoff projection."""
    sig_to_pg_id, hm_to_sg, sg_pg_order = _get_symmetry_lookup_tables()

    lattice_in = np.asarray(parsed.lattice, dtype=np.float64)
    frac_in = np.asarray(parsed.frac_coords, dtype=np.float64) % 1.0
    flags: list[str] = []

    declared_sg: int | None = getattr(parsed, "_declared_sg_number", None)
    declared_sym: str | None = getattr(parsed, "_declared_sg_symbol", None)
    if declared_sg is None and declared_sym:
        declared_sg = hm_to_sg.get(_norm_hm_key(declared_sym))

    virt_types, vid_to_occ = _quantize_virtual_species(parsed.site_species_occ, digits=3)

    # Coarse supergroup query (symprec = 5e-2) for Stage-4a dual-symprec union-find protection
    ds_coarse = spglib.get_symmetry_dataset(
        (lattice_in, frac_in, virt_types),
        symprec=5e-2,
        angle_tolerance=5.0,
    )
    sg_number_coarse = int(ds_coarse.number) if ds_coarse is not None else 1

    # Standardize to canonical primitive cell while preserving exact virtual species stoichiometry
    prim_lat: np.ndarray | None = None
    prim_frac: np.ndarray | None = None
    prim_vtypes: np.ndarray | None = None
    ds_prim = None

    for sp, ang in ((1e-2, 5.0), (1e-3, 5.0), (1e-4, -1.0)):
        cand = spglib.standardize_cell(
            (lattice_in, frac_in, virt_types),
            to_primitive=True,
            no_idealize=False,
            symprec=sp,
            angle_tolerance=ang,
        )
        if cand is None:
            continue
        c_lat, c_frac, c_vt = cand
        c_lat = np.asarray(c_lat, dtype=np.float64)
        c_frac = np.asarray(c_frac, dtype=np.float64) % 1.0
        c_vt = np.asarray(c_vt, dtype=np.int32)
        if not _stoich_preserved(virt_types, c_vt):
            continue
        # Query the already-idealized primitive candidate at tight tolerance so wide symprec=1e-2
        # cannot spuriously match a centered supergroup on a 2x non-primitive cell.
        ds_try = spglib.get_symmetry_dataset((c_lat, c_frac, c_vt), symprec=1e-4, angle_tolerance=-1.0)
        if ds_try is None:
            ds_try = spglib.get_symmetry_dataset((c_lat, c_frac, c_vt), symprec=sp, angle_tolerance=ang)
        if ds_try is not None and _has_duplicate_rotations(np.asarray(ds_try.rotations, dtype=np.int64)):
            cand_re = spglib.standardize_cell(
                (c_lat, c_frac, c_vt),
                to_primitive=True,
                no_idealize=False,
                symprec=1e-3,
            )
            if cand_re is not None:
                r_lat = np.asarray(cand_re[0], dtype=np.float64)
                r_frac = np.asarray(cand_re[1], dtype=np.float64) % 1.0
                r_vt = np.asarray(cand_re[2], dtype=np.int32)
                if _stoich_preserved(virt_types, r_vt):
                    ds_re = spglib.get_symmetry_dataset((r_lat, r_frac, r_vt), symprec=1e-4, angle_tolerance=-1.0)
                    if ds_re is not None:
                        c_lat, c_frac, c_vt, ds_try = r_lat, r_frac, r_vt, ds_re
        if ds_try is not None and not _has_duplicate_rotations(np.asarray(ds_try.rotations, dtype=np.int64)):
            prim_lat, prim_frac, prim_vtypes, ds_prim = c_lat, c_frac, c_vt, ds_try
            break

    if prim_lat is None or prim_frac is None or prim_vtypes is None:
        # Fallback to Niggli-reduced cell in P 1 (#1)
        nig = spglib.niggli_reduce(np.ascontiguousarray(lattice_in, dtype=np.float64))
        if nig is not None and np.all(np.isfinite(nig)):
            u_mat = np.round(nig @ np.linalg.inv(lattice_in))
            if abs(abs(float(np.linalg.det(u_mat))) - 1.0) <= 1e-3:
                prim_lat = np.asarray(nig, dtype=np.float64)
                prim_frac = (frac_in @ np.linalg.inv(u_mat)) % 1.0
            else:
                prim_lat = lattice_in.copy()
                prim_frac = frac_in.copy()
        else:
            prim_lat = lattice_in.copy()
            prim_frac = frac_in.copy()
        prim_vtypes = virt_types.copy()
        ds_prim = None

    prim_site_occ = [list(vid_to_occ[int(v)]) for v in prim_vtypes.tolist()]
    n_prim = len(prim_site_occ)

    if ds_prim is not None:
        sg_number = int(ds_prim.number)
        intl_short = str(ds_prim.international)
        macro_pg = canon_pg(str(ds_prim.pointgroup))
        rots = np.asarray(ds_prim.rotations, dtype=np.int64)
        trans = np.asarray(ds_prim.translations, dtype=np.float64) % 1.0
        wyckoff_letters = [str(w) for w in ds_prim.wyckoffs]
        equiv_raw = [int(e) for e in ds_prim.equivalent_atoms]
    else:
        sg_number = 1
        intl_short = "P1"
        macro_pg = "1"
        rots = np.eye(3, dtype=np.int64)[None, :, :]
        trans = np.zeros((1, 3), dtype=np.float64)
        wyckoff_letters = ["a"] * n_prim
        equiv_raw = list(range(n_prim))

    if ds_coarse is None:
        sg_number_coarse = sg_number

    # Deduplicate any lattice-translation-duplicate operators on the primitive cell (if any)
    unique_op_idx: list[int] = []
    seen_rots: list[np.ndarray] = []
    for g in range(int(rots.shape[0])):
        if not any(np.array_equal(rots[g], r_prev) for r_prev in seen_rots):
            seen_rots.append(rots[g])
            unique_op_idx.append(g)
    rots_u = rots[unique_op_idx]
    trans_u = trans[unique_op_idx]

    perm_table = _compute_induced_permutations(prim_frac, prim_vtypes, rots_u, trans_u)
    if perm_table is None:
        # Degrade safely to identity P1 permutation if idealization tolerance conflicted
        sg_number = 1
        intl_short = "P1"
        macro_pg = "1"
        rots_u = np.eye(3, dtype=np.int64)[None, :, :]
        trans_u = np.zeros((1, 3), dtype=np.float64)
        wyckoff_letters = ["a"] * n_prim
        equiv_raw = list(range(n_prim))
        perm_table = np.arange(n_prim, dtype=np.int64)[None, :]

    # Stage-2.3: Verify orbit occupancy invariance: max_{g, i} ||p_{pi_g(i)} - p_i||_inf <= 1e-3
    max_occ_err = 0.0
    for g in range(int(perm_table.shape[0])):
        for i in range(n_prim):
            j = int(perm_table[g, i])
            err = _occ_linf_diff(prim_site_occ[j], prim_site_occ[i])
            if err > max_occ_err:
                max_occ_err = err

    if max_occ_err > 1e-3:
        # Filter strictly to the occupancy-preserving subgroup H = {g : ||p_{pi_g} - p||_inf <= 1e-3}
        valid_g = [
            g
            for g in range(int(perm_table.shape[0]))
            if all(
                _occ_linf_diff(prim_site_occ[int(perm_table[g, i])], prim_site_occ[i]) <= 1e-3
                for i in range(n_prim)
            )
        ]
        rots_u = rots_u[valid_g]
        trans_u = trans_u[valid_g]
        perm_table = perm_table[valid_g]
        flags.append("subgroup_symmetry_demoted")

    if declared_sg is not None and declared_sg > sg_number:
        if sg_pg_order.get(declared_sg, 0) > sg_pg_order.get(sg_number, 0) or declared_sg != sg_number:
            if "subgroup_symmetry_demoted" not in flags:
                flags.append("subgroup_symmetry_demoted")

    bravais = bravais_for_sg(sg_number, intl_short)

    # Reynolds SPD(3) metric projection: G_bar = (1/|G|) sum_g R_g.T @ G @ R_g
    gram_raw = prim_lat @ prim_lat.T
    gram_raw = 0.5 * (gram_raw + gram_raw.T)
    rots_f = rots_u.astype(np.float64)
    gram_proj = np.mean(rots_f.transpose(0, 2, 1) @ gram_raw[None, :, :] @ rots_f, axis=0)
    gram_proj = 0.5 * (gram_proj + gram_proj.T)
    gram_proj = np.where(np.abs(gram_proj) < 1e-12, 0.0, gram_proj)

    det_g = float(np.linalg.det(gram_proj))
    volume_a3 = math.sqrt(max(det_g, 0.0))
    gram_6 = (
        float(gram_proj[0, 0]),
        float(gram_proj[1, 1]),
        float(gram_proj[2, 2]),
        float(gram_proj[1, 2]),
        float(gram_proj[0, 2]),
        float(gram_proj[0, 1]),
    )

    # Canonical Cholesky basis L_proj with L_proj @ L_proj.T == gram_proj for exact metric distance queries
    try:
        lat_proj = np.linalg.cholesky(gram_proj)
    except np.linalg.LinAlgError:
        lat_proj = prim_lat

    # Re-index orbit_ids deterministically 0..n_orbits-1 in order of first appearance
    # Using induced group action orbits from perm_table guarantees exact consistency with rots_u!
    orbit_ids: list[int] = [-1] * n_prim
    orbit_reps: list[int] = []
    next_orb = 0
    for i in range(n_prim):
        if orbit_ids[i] != -1:
            continue
        orbit_reps.append(i)
        members = set(int(perm_table[g, i]) for g in range(int(perm_table.shape[0])))
        # Also union with spglib equivalent_atoms when consistent
        for m in members:
            orbit_ids[m] = next_orb
        next_orb += 1
    _ = equiv_raw

    # Project frac_coords onto Wyckoff stabilizer subspace on torus T^3 and propagate along exact cosets
    frac_proj = np.zeros_like(prim_frac)
    site_pg_ids: list[int] = [0] * n_prim
    wyckoff_dims: list[int] = [3] * n_prim
    m_ops = int(rots_u.shape[0])

    for i in range(n_prim):
        stab_g = [g for g in range(m_ops) if int(perm_table[g, i]) == i]
        stab_rots = [rots_u[g] for g in stab_g]
        u_stab: list[np.ndarray] = []
        for r in stab_rots:
            if not any(np.array_equal(r, u) for u in u_stab):
                u_stab.append(r)
        sig = _rot_mat_signature(u_stab)
        site_pg_ids[i] = sig_to_pg_id.get(sig, 0)
        proj_mat = np.mean(np.asarray(u_stab, dtype=np.float64), axis=0)
        wyckoff_dims[i] = int(round(float(np.trace(proj_mat))))

    for rep_i in orbit_reps:
        f0 = prim_frac[rep_i]
        stab_g = [g for g in range(m_ops) if int(perm_table[g, rep_i]) == rep_i]
        deltas = (rots_f[stab_g] @ f0 + trans_u[stab_g]) - f0[None, :]
        deltas = deltas - np.round(deltas)
        f0_proj = (f0 + np.mean(deltas, axis=0)) % 1.0

        orb_id = orbit_ids[rep_i]
        for j in range(n_prim):
            if orbit_ids[j] != orb_id:
                continue
            if j == rep_i:
                frac_proj[j] = f0_proj
            else:
                coset_g = next(g for g in range(m_ops) if int(perm_table[g, rep_i]) == j)
                frac_proj[j] = (rots_f[coset_g] @ f0_proj + trans_u[coset_g]) % 1.0

    frac_coords_out: list[tuple[float, float, float]] = [
        (_snap_torus_coord(f[0]), _snap_torus_coord(f[1]), _snap_torus_coord(f[2]))
        for f in frac_proj
    ]
    frac_proj_clean = np.asarray(frac_coords_out, dtype=np.float64)

    # Canonical ITA Wyckoff signature sorted by (letter, multiplicity), e.g. '1a_1b_3c', '2a_4f', '4a_4b'
    cent_mult = CENTRING_MULTIPLICITY.get(bravais, 1)
    orbit_tokens: list[tuple[str, int]] = []
    for orb_id, rep_i in enumerate(orbit_reps):
        prim_mult = sum(1 for oid in orbit_ids if oid == orb_id)
        conv_mult = cent_mult * prim_mult
        letter = wyckoff_letters[rep_i] if rep_i < len(wyckoff_letters) else "a"
        orbit_tokens.append((letter, conv_mult))
    orbit_tokens.sort(key=lambda lm: (lm[0], lm[1]))
    wyckoff_signature = "_".join(f"{mult}{letter}" for letter, mult in orbit_tokens)

    min_dist_a = compute_pbc_min_dist_A(lat_proj, frac_proj_clean)

    return {
        "num_sites_prim": n_prim,
        "lattice_prim": lat_proj,
        "gram_6": gram_6,
        "volume_A3": volume_a3,
        "min_dist_A": min_dist_a,
        "sg_number": sg_number,
        "sg_number_coarse": sg_number_coarse,
        "international": intl_short,
        "bravais": bravais,
        "macro_pg": macro_pg,
        "wyckoff_signature": wyckoff_signature,
        "frac_coords": frac_coords_out,
        "orbit_ids": orbit_ids,
        "site_pg_ids": site_pg_ids,
        "wyckoff_dims": wyckoff_dims,
        "site_species_occ": prim_site_occ,
        "flags": flags,
    }
