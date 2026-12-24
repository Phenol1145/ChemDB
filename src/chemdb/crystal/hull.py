"""Stage 3.2 — Million-Scale 118-Element Closed-Simplex Convex Hull & Tier Classifier."""

from __future__ import annotations

import itertools

import numpy as np
import scipy.optimize
import scipy.spatial
from scipy.spatial import QhullError

from chemdb.crystal.types import StandardizedCrystal

_HULL_SOFT_FLAGS: frozenset[str] = frozenset({"high_hull_negative_anchor", "hull_exceeds_1eV"})


def _merge_hull_flag(existing_flags: str, new_flag: str | None) -> str:
    if not existing_flags:
        return "" if new_flag is None else new_flag
    parts = [p for p in existing_flags.split(";") if p and p not in _HULL_SOFT_FLAGS]
    if new_flag is not None:
        parts.append(new_flag)
    return ";".join(parts)


def _binary_lower_envelope(neg_vertices: list[tuple[tuple[float, ...], float]]) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1D lower convex hull on x = c_{Z_2} in [0, 1] via Andrew's Monotone Chain."""
    pts = [(0.0, 0.0)]
    for c_norm, e_val in neg_vertices:
        pts.append((c_norm[1], e_val))
    pts.append((1.0, 0.0))
    pts.sort(key=lambda p: (p[0], p[1]))

    hull: list[tuple[float, float]] = []
    for x3, y3 in pts:
        if hull and abs(hull[-1][0] - x3) <= 1e-12:
            # Sorted by y ascending, so hull[-1] already has the minimum y at this x
            continue
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append((x3, y3))

    hx = np.fromiter((p[0] for p in hull), dtype=np.float64, count=len(hull))
    hy = np.fromiter((p[1] for p in hull), dtype=np.float64, count=len(hull))
    return hx, hy


def _collect_subset_neg_vertices(
    elems: tuple[int, ...],
    neg_by_elems: dict[tuple[int, ...], list[tuple[tuple[float, ...], float]]],
    neg_elem_masks: list[tuple[int, tuple[int, ...]]],
) -> list[tuple[tuple[int, ...], tuple[float, ...], float]]:
    """Collect all negative-energy candidate vertices in non-empty subsets (size >= 2) of ``elems``."""
    k = len(elems)
    collected: list[tuple[tuple[int, ...], tuple[float, ...], float]] = []
    if k <= 12 or (1 << k) < len(neg_by_elems):
        for r in range(2, k + 1):
            for sub in itertools.combinations(elems, r):
                verts = neg_by_elems.get(sub)
                if verts:
                    for c_norm, e_val in verts:
                        collected.append((sub, c_norm, e_val))
    else:
        sup_mask = 0
        for z in elems:
            sup_mask |= 1 << z
        inv_sup = ~sup_mask
        for sub_mask, sub in neg_elem_masks:
            if (sub_mask & inv_sup) == 0:
                for c_norm, e_val in neg_by_elems[sub]:
                    collected.append((sub, c_norm, e_val))
    return collected


def _solve_ternary_lower_hull(
    elems: tuple[int, int, int],
    sub_verts: list[tuple[tuple[int, ...], tuple[float, ...], float]],
    query_c12: np.ndarray,
) -> np.ndarray:
    """Exact 3D lower hull over (c_1, c_2, e) evaluated by vectorized lower-facet matrix multiply."""
    if not sub_verts:
        return np.zeros(query_c12.shape[0], dtype=np.float64)

    z0, z1, _z2 = elems
    n_pts = 4 + len(sub_verts)
    pts = np.zeros((n_pts, 3), dtype=np.float64)
    # 3 pure-element corners at e = 0.0: Z_1=(1,0,0), Z_2=(0,1,0), Z_3=(0,0,0)
    pts[0, 0] = 1.0
    pts[1, 1] = 1.0
    # pts[2] is (0.0, 0.0, 0.0)
    # Interior upper sentinel guarantees full 3D volume and inward-tilted roof facets (n_e > 0)
    pts[3] = (1.0 / 3.0, 1.0 / 3.0, 10.0)

    for idx, (sub_el, c_norm, e_val) in enumerate(sub_verts, start=4):
        for z, frac in zip(sub_el, c_norm, strict=True):
            if z == z0:
                pts[idx, 0] = frac
            elif z == z1:
                pts[idx, 1] = frac
        pts[idx, 2] = e_val

    hull = scipy.spatial.ConvexHull(pts)
    eqs = hull.equations
    lower = eqs[eqs[:, 2] < -1e-12]
    if lower.shape[0] == 0:
        return np.zeros(query_c12.shape[0], dtype=np.float64)

    inv_ne = -1.0 / lower[:, 2]
    slopes = lower[:, :2] * inv_ne[:, None]  # (F, 2)
    intercepts = lower[:, 3] * inv_ne  # (F,)
    # Hull surface energy at each query (Q, 2): max over lower supporting hyperplanes
    hull_e = np.max(query_c12 @ slopes.T + intercepts[None, :], axis=1)
    return np.minimum(0.0, hull_e)


def _solve_quaternary_convex_hull(
    elems: tuple[int, int, int, int],
    sub_verts: list[tuple[tuple[int, ...], tuple[float, ...], float]],
    query_c123: np.ndarray,
) -> np.ndarray | None:
    """Exact 4D lower hull over (c_1, c_2, c_3, e); returns None if Qhull degenerates or too large."""
    if len(sub_verts) > 400:
        return None
    z0, z1, z2, _z3 = elems
    n_pts = 5 + len(sub_verts)
    pts = np.zeros((n_pts, 4), dtype=np.float64)
    pts[0, 0] = 1.0
    pts[1, 1] = 1.0
    pts[2, 2] = 1.0
    # pts[3] is (0, 0, 0, 0) for Z_4
    pts[4] = (0.25, 0.25, 0.25, 10.0)

    for idx, (sub_el, c_norm, e_val) in enumerate(sub_verts, start=5):
        for z, frac in zip(sub_el, c_norm, strict=True):
            if z == z0:
                pts[idx, 0] = frac
            elif z == z1:
                pts[idx, 1] = frac
            elif z == z2:
                pts[idx, 2] = frac
        pts[idx, 3] = e_val

    try:
        hull = scipy.spatial.ConvexHull(pts)
    except QhullError:
        return None

    eqs = hull.equations
    lower = eqs[eqs[:, 3] < -1e-12]
    if lower.shape[0] == 0:
        return np.zeros(query_c123.shape[0], dtype=np.float64)

    inv_ne = -1.0 / lower[:, 3]
    slopes = lower[:, :3] * inv_ne[:, None]  # (F, 3)
    intercepts = lower[:, 4] * inv_ne  # (F,)
    hull_e = np.max(query_c123 @ slopes.T + intercepts[None, :], axis=1)
    return np.minimum(0.0, hull_e)


def _solve_k_simplex_lp_cached(
    elems: tuple[int, ...],
    sub_verts: list[tuple[tuple[int, ...], tuple[float, ...], float]],
    queries: list[tuple[object, tuple[float, ...]]],
) -> list[float]:
    """Exact HiGHS linear-programming lower hull for k >= 4 with per-composition caching."""
    if not sub_verts:
        return [0.0] * len(queries)

    k = len(elems)
    z_to_row = {z: i for i, z in enumerate(elems)}
    m_cols = k + len(sub_verts)
    c_mat = np.zeros((k, m_cols), dtype=np.float64)
    e_obj = np.zeros(m_cols, dtype=np.float64)

    for i in range(k):
        c_mat[i, i] = 1.0

    for col_idx, (sub_el, c_norm, e_val) in enumerate(sub_verts, start=k):
        for z, frac in zip(sub_el, c_norm, strict=True):
            c_mat[z_to_row[z], col_idx] = frac
        e_obj[col_idx] = e_val

    cache: dict[object, float] = {}
    out: list[float] = []
    bounds = (0.0, None)

    for cache_key, q_fracs in queries:
        cached_val = cache.get(cache_key)
        if cached_val is not None:
            out.append(cached_val)
            continue
        b_eq = np.asarray(q_fracs, dtype=np.float64)
        res = scipy.optimize.linprog(e_obj, A_eq=c_mat, b_eq=b_eq, bounds=bounds, method="highs")
        hull_val = float(min(0.0, res.fun)) if res.success else 0.0
        cache[cache_key] = hull_val
        out.append(hull_val)
    return out


def compute_closed_simplex_e_hull(
    records: list[StandardizedCrystal],
    equilibrium_cutoff: float = 0.20,
    high_hull_cutoff: float = 1.00,
) -> dict[str, int]:
    """Compute exact 118-element closed-simplex ``e_hull`` and assign structure tiers + soft flags."""
    # Single-pass physical elemental fraction extraction & pure-element baseline inspection
    dft_indices: list[int] = []
    dft_elems: list[tuple[int, ...]] = []
    dft_rfracs: list[tuple[float, ...]] = []
    dft_cnorms: list[tuple[float, ...]] = []
    dft_energies: list[float] = []

    min_pure_e = np.zeros(119, dtype=np.float64)
    n_exp = 0

    for idx, rec in enumerate(records):
        if rec.method != "dft":
            rec.structure_tier = "tier2_exp_disordered"
            rec.e_above_hull_mp2020_eV_per_atom = None
            n_exp += 1
            continue

        e_cal = rec.e_form_mp2020_cal_eV_per_atom
        if e_cal is None:
            continue

        counts: dict[int, float] = {}
        total = 0.0
        for site in rec.site_species_occ:
            for z, occ in site:
                if 1 <= z <= 118 and occ > 0.0:
                    if z in counts:
                        counts[z] += occ
                    else:
                        counts[z] = occ
                    total += occ

        if total <= 0.0:
            raise ValueError(f"DFT record {rec.record_id!r} has zero physical atomic occupancy")

        e_val = float(e_cal)
        if len(counts) == 1:
            z0 = next(iter(counts))
            elems: tuple[int, ...] = (z0,)
            r_fracs: tuple[float, ...] = (1.0,)
            c_norm: tuple[float, ...] = (1.0,)
            if e_val < min_pure_e[z0]:
                min_pure_e[z0] = e_val
        else:
            elems = tuple(sorted(counts))
            inv_tot = 1.0 / total
            r_fracs = tuple(round(counts[z] * inv_tot, 6) for z in elems)
            r_sum = sum(r_fracs)
            c_norm = r_fracs if abs(r_sum - 1.0) <= 1e-15 else tuple(v / r_sum for v in r_fracs)

        dft_indices.append(idx)
        dft_elems.append(elems)
        dft_rfracs.append(r_fracs)
        dft_cnorms.append(c_norm)
        dft_energies.append(e_val)

    # Elemental baseline zeroing: shift any element with min pure-element e_form < 0 up to 0.0
    epsilon = -min_pure_e  # >= 0.0 where min_pure_e < 0.0
    has_shifts = bool(np.any(epsilon > 0.0))
    if has_shifts:
        for i, rec_idx in enumerate(dft_indices):
            elems = dft_elems[i]
            c_norm = dft_cnorms[i]
            shift = 0.0
            for z, frac in zip(elems, c_norm, strict=True):
                eps_z = float(epsilon[z])
                if eps_z > 0.0:
                    shift += frac * eps_z
            if shift > 0.0:
                shifted = dft_energies[i] + shift
                if len(elems) == 1 and -1e-13 < shifted < 0.0:
                    shifted = 0.0
                dft_energies[i] = shifted
                records[rec_idx].e_form_mp2020_cal_eV_per_atom = float(shifted)

    # Deduplicate negative-energy candidate vertices by 6dp rounded composition, grouping by chemsys
    min_neg_vertex: dict[tuple[tuple[int, ...], tuple[float, ...]], tuple[tuple[float, ...], float]] = {}
    groups_by_elems: dict[tuple[int, ...], list[int]] = {}

    for i, elems in enumerate(dft_elems):
        groups_by_elems.setdefault(elems, []).append(i)
        e_val = dft_energies[i]
        if len(elems) >= 2 and e_val < 0.0:
            v_key = (elems, dft_rfracs[i])
            prev = min_neg_vertex.get(v_key)
            if prev is None or e_val < prev[1]:
                min_neg_vertex[v_key] = (dft_cnorms[i], e_val)

    neg_by_elems: dict[tuple[int, ...], list[tuple[tuple[float, ...], float]]] = {}
    for (elems, _r_fracs), vert in min_neg_vertex.items():
        neg_by_elems.setdefault(elems, []).append(vert)

    neg_elem_masks: list[tuple[int, tuple[int, ...]]] = []
    for sub_elems in neg_by_elems:
        mask = 0
        for z in sub_elems:
            mask |= 1 << z
        neg_elem_masks.append((mask, sub_elems))

    # Solve exact closed-simplex lower hull per element-set group
    e_hulls = np.zeros(len(dft_indices), dtype=np.float64)

    for elems, member_pos in groups_by_elems.items():
        k = len(elems)
        if k == 1:
            # Pure elements: terminal anchor is fixed at 0.0 eV/atom and baseline-zeroed >= 0.0
            for pos in member_pos:
                e_hulls[pos] = max(0.0, dft_energies[pos])
        elif k == 2:
            neg_verts = neg_by_elems.get(elems)
            if not neg_verts:
                for pos in member_pos:
                    e_hulls[pos] = max(0.0, dft_energies[pos])
            else:
                hx, hy = _binary_lower_envelope(neg_verts)
                qx = np.fromiter((dft_cnorms[pos][1] for pos in member_pos), dtype=np.float64, count=len(member_pos))
                qe = np.fromiter((dft_energies[pos] for pos in member_pos), dtype=np.float64, count=len(member_pos))
                hull_y = np.interp(qx, hx, hy)
                diffs = np.maximum(0.0, qe - hull_y)
                for idx_local, pos in enumerate(member_pos):
                    e_hulls[pos] = float(diffs[idx_local])
        elif k == 3:
            sub_verts = _collect_subset_neg_vertices(elems, neg_by_elems, neg_elem_masks)
            if not sub_verts:
                for pos in member_pos:
                    e_hulls[pos] = max(0.0, dft_energies[pos])
            else:
                q_c12 = np.empty((len(member_pos), 2), dtype=np.float64)
                qe = np.empty(len(member_pos), dtype=np.float64)
                for idx_local, pos in enumerate(member_pos):
                    cn = dft_cnorms[pos]
                    q_c12[idx_local, 0] = cn[0]
                    q_c12[idx_local, 1] = cn[1]
                    qe[idx_local] = dft_energies[pos]
                hull_y = _solve_ternary_lower_hull((elems[0], elems[1], elems[2]), sub_verts, q_c12)
                diffs = np.maximum(0.0, qe - hull_y)
                for idx_local, pos in enumerate(member_pos):
                    e_hulls[pos] = float(diffs[idx_local])
        else:
            sub_verts = _collect_subset_neg_vertices(elems, neg_by_elems, neg_elem_masks)
            if not sub_verts:
                for pos in member_pos:
                    e_hulls[pos] = max(0.0, dft_energies[pos])
                continue

            solved_4d: np.ndarray | None = None
            if k == 4 and len(sub_verts) >= 1:
                q_c123 = np.empty((len(member_pos), 3), dtype=np.float64)
                for idx_local, pos in enumerate(member_pos):
                    cn = dft_cnorms[pos]
                    q_c123[idx_local, 0] = cn[0]
                    q_c123[idx_local, 1] = cn[1]
                    q_c123[idx_local, 2] = cn[2]
                solved_4d = _solve_quaternary_convex_hull(
                    (elems[0], elems[1], elems[2], elems[3]), sub_verts, q_c123
                )

            if solved_4d is not None:
                for idx_local, pos in enumerate(member_pos):
                    e_hulls[pos] = max(0.0, float(dft_energies[pos] - solved_4d[idx_local]))
            else:
                lp_queries: list[tuple[object, tuple[float, ...]]] = []
                for pos in member_pos:
                    fk = records[dft_indices[pos]].formula_key_6dp
                    cache_key: object = (fk, dft_rfracs[pos]) if fk else dft_rfracs[pos]
                    lp_queries.append((cache_key, dft_cnorms[pos]))
                hull_vals = _solve_k_simplex_lp_cached(elems, sub_verts, lp_queries)
                for pos, h_val in zip(member_pos, hull_vals, strict=True):
                    e_hulls[pos] = max(0.0, float(dft_energies[pos] - h_val))

    # Write back e_above_hull, structure_tier, and soft flags
    n_eq = 0
    n_high = 0
    n_neg_anchor = 0
    n_exceeds_1ev = 0

    for i, rec_idx in enumerate(dft_indices):
        rec = records[rec_idx]
        eh = float(e_hulls[i])
        if eh < 1e-12:
            eh = 0.0
        rec.e_above_hull_mp2020_eV_per_atom = eh
        if eh <= equilibrium_cutoff:
            rec.structure_tier = "tier1_equilibrium"
            if rec.flags:
                rec.flags = _merge_hull_flag(rec.flags, None)
            n_eq += 1
        elif eh <= high_hull_cutoff:
            rec.structure_tier = "tier1_high_hull_anchor"
            rec.flags = _merge_hull_flag(rec.flags, "high_hull_negative_anchor")
            n_high += 1
            n_neg_anchor += 1
        else:
            rec.structure_tier = "tier1_high_hull_anchor"
            rec.flags = _merge_hull_flag(rec.flags, "hull_exceeds_1eV")
            n_high += 1
            n_exceeds_1ev += 1

    return {
        "tier1_equilibrium": n_eq,
        "tier1_high_hull_anchor": n_high,
        "tier2_exp_disordered": n_exp,
        "high_hull_negative_anchor": n_neg_anchor,
        "hull_exceeds_1eV": n_exceeds_1ev,
        "n_shifted_elements": int(np.sum(epsilon > 0.0)),
    }
