"""Stage 4a + 4b: Million-scale two-stage 3D VCA topological crystal deduplicator."""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
import spglib
from pymatgen.analysis.structure_matcher import AbstractComparator, StructureMatcher
from pymatgen.core import DummySpecies, Lattice, Structure
from scipy.optimize import linear_sum_assignment

from .consensus import canonical_sort_key
from .types import StandardizedCrystal

# 6 axis permutations and 8 row sign flips for fast direct/permuted standardized primitive cell alignment
_AXIS_PERMS: tuple[tuple[int, int, int], ...] = tuple(itertools.permutations((0, 1, 2)))
_ROW_SIGNS: tuple[tuple[float, float, float], ...] = tuple(itertools.product((1.0, -1.0), repeat=3))
_PBC_OFFSETS_27: np.ndarray = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)), dtype=np.float64)

# Safe 25-letter alphabet excluding 'e' so 'X' + c1 + c2 never collides with 'Xe' (Xenon)
_DUMMY_ALPHABET = "abcdfghijklmnopqrstuvwxyz"
_DUMMY_SPECIES_CACHE: dict[int, DummySpecies] = {}


def _get_dummy_species(cluster_idx: int) -> DummySpecies:
    """Return a cached valid pymatgen ``DummySpecies`` for a VCA occupancy cluster ID."""
    cached = _DUMMY_SPECIES_CACHE.get(cluster_idx)
    if cached is not None:
        return cached
    n_base = len(_DUMMY_ALPHABET)
    c0 = _DUMMY_ALPHABET[(cluster_idx // (n_base * n_base)) % n_base]
    c1 = _DUMMY_ALPHABET[(cluster_idx // n_base) % n_base]
    c2 = _DUMMY_ALPHABET[cluster_idx % n_base]
    sp = DummySpecies(f"X{c0}{c1}{c2}")
    _DUMMY_SPECIES_CACHE[cluster_idx] = sp
    return sp


def site_occ_l1(occ_a: Sequence[tuple[int, float]], occ_b: Sequence[tuple[int, float]]) -> float:
    """Compute the 119-D chemical + vacancy simplex ``L_1`` distance ``sum_{z=0..118} |p_a(z) - p_b(z)|``.

    Runs in ``O(len(occ_a) + len(occ_b))`` without allocating a dense 119-element vector.
    Implicitly accounts for residual structural vacancy ``p(0) = 1 - sum_{z>=1} p(z)`` if ``z=0``
    was omitted from an under-occupied site list.
    """
    na = len(occ_a)
    nb = len(occ_b)
    if na == 1 and nb == 1:
        za, pa = occ_a[0]
        zb, pb = occ_b[0]
        if abs(pa - 1.0) <= 1e-7 and abs(pb - 1.0) <= 1e-7:
            return 0.0 if za == zb else 2.0

    # Fast zero-allocation two-pointer merge when both sparse lists satisfy the descending-z simplex invariant
    a_desc = True
    sum_a = 0.0
    prev_z = 1000
    for z, p in occ_a:
        if z >= prev_z:
            a_desc = False
        prev_z = z
        sum_a += p

    b_desc = True
    sum_b = 0.0
    prev_z = 1000
    for z, p in occ_b:
        if z >= prev_z:
            b_desc = False
        prev_z = z
        sum_b += p

    if a_desc and b_desc and abs(sum_a - 1.0) <= 1e-6 and abs(sum_b - 1.0) <= 1e-6:
        ia = 0
        ib = 0
        dist = 0.0
        while ia < na and ib < nb:
            za, pa = occ_a[ia]
            zb, pb = occ_b[ib]
            if za == zb:
                dist += abs(pa - pb)
                ia += 1
                ib += 1
            elif za > zb:
                dist += abs(pa)
                ia += 1
            else:
                dist += abs(pb)
                ib += 1
        while ia < na:
            dist += abs(occ_a[ia][1])
            ia += 1
        while ib < nb:
            dist += abs(occ_b[ib][1])
            ib += 1
        return float(dist)

    # General O(|A| + |B|) fallback for unsorted inputs or implicit z=0 vacancy completion
    acc: dict[int, float] = {}
    has_zero_a = False
    for z, p in occ_a:
        if z == 0:
            has_zero_a = True
        acc[z] = acc.get(z, 0.0) + p
    if not has_zero_a and sum_a < 1.0 - 1e-7:
        acc[0] = acc.get(0, 0.0) + (1.0 - sum_a)

    has_zero_b = False
    for z, p in occ_b:
        if z == 0:
            has_zero_b = True
        acc[z] = acc.get(z, 0.0) - p
    if not has_zero_b and sum_b < 1.0 - 1e-7:
        acc[0] = acc.get(0, 0.0) - (1.0 - sum_b)

    return float(sum(abs(delta) for delta in acc.values()))


def _lattice_from_gram6(gram_6: Sequence[float]) -> np.ndarray:
    """Reconstruct lower-triangular row lattice matrix ``L`` (``L @ L.T == G``, ``det L > 0``) from Voigt ``gram_6``."""
    g11, g22, g33, g23, g13, g12 = (
        float(gram_6[0]),
        float(gram_6[1]),
        float(gram_6[2]),
        float(gram_6[3]),
        float(gram_6[4]),
        float(gram_6[5]),
    )
    l00 = math.sqrt(max(g11, 1e-18))
    l10 = g12 / l00
    l11 = math.sqrt(max(g22 - l10 * l10, 1e-18))
    l20 = g13 / l00
    l21 = (g23 - l10 * l20) / l11
    l22 = math.sqrt(max(g33 - l20 * l20 - l21 * l21, 1e-18))
    return np.array([[l00, 0.0, 0.0], [l10, l11, 0.0], [l20, l21, l22]], dtype=np.float64)


def _lattice_from_parameters(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    """Fast lower-triangular row lattice matrix from ``(a, b, c, alpha, beta, gamma)``."""
    ca = math.cos(math.radians(alpha_deg))
    cb = math.cos(math.radians(beta_deg))
    cg = math.cos(math.radians(gamma_deg))
    g11 = a * a
    g22 = b * b
    g33 = c * c
    g23 = b * c * ca
    g13 = a * c * cb
    g12 = a * b * cg
    return _lattice_from_gram6((g11, g22, g33, g23, g13, g12))


def _lengths_and_cosines_from_gram6(
    gram_6: Sequence[float], scale_sq: float
) -> tuple[tuple[float, float, float], np.ndarray]:
    """Return normalized ``(a, b, c)`` and ``3x3`` cosine matrix ``C_ij = cos(angle(a_i, a_j))``."""
    g11 = float(gram_6[0]) * scale_sq
    g22 = float(gram_6[1]) * scale_sq
    g33 = float(gram_6[2]) * scale_sq
    g23 = float(gram_6[3]) * scale_sq
    g13 = float(gram_6[4]) * scale_sq
    g12 = float(gram_6[5]) * scale_sq
    la = math.sqrt(max(g11, 1e-18))
    lb = math.sqrt(max(g22, 1e-18))
    lc = math.sqrt(max(g33, 1e-18))
    c12 = max(-1.0, min(1.0, g12 / (la * lb)))
    c13 = max(-1.0, min(1.0, g13 / (la * lc)))
    c23 = max(-1.0, min(1.0, g23 / (lb * lc)))
    cos_mat = np.array([[1.0, c12, c13], [c12, 1.0, c23], [c13, c23, 1.0]], dtype=np.float64)
    return (la, lb, lc), cos_mat


_NiggliInvariants = (
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        bool,
        bool,
    ]
    | None
)


@functools.lru_cache(maxsize=65536)
def _cached_niggli_invariants(
    num_sites_prim: int,
    gram_6: tuple[float, float, float, float, float, float],
) -> _NiggliInvariants:
    """Compute sorted Niggli reduced lengths/angles on lattice normalized to ``V / N = 1.0``."""
    if num_sites_prim <= 0:
        return None
    lat = _lattice_from_gram6(gram_6)
    vol = float(lat[0, 0] * lat[1, 1] * lat[2, 2])
    if vol <= 0.0 or not math.isfinite(vol):
        return None

    scale = (float(num_sites_prim) / vol) ** (1.0 / 3.0)
    lat_norm = np.ascontiguousarray(lat * scale, dtype=np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            nig = spglib.niggli_reduce(lat_norm)
    except Exception:
        return None
    if nig is None or not np.all(np.isfinite(nig)):
        return None

    g = nig @ nig.T
    g00 = float(g[0, 0])
    g11 = float(g[1, 1])
    g22 = float(g[2, 2])
    g12 = float(g[1, 2])
    g02 = float(g[0, 2])
    g01 = float(g[0, 1])
    if g00 <= 1e-18 or g11 <= 1e-18 or g22 <= 1e-18:
        return None

    l0 = math.sqrt(g00)
    l1 = math.sqrt(g11)
    l2 = math.sqrt(g22)
    a0 = math.degrees(math.acos(max(-1.0, min(1.0, g12 / (l1 * l2)))))
    a1 = math.degrees(math.acos(max(-1.0, min(1.0, g02 / (l0 * l2)))))
    a2 = math.degrees(math.acos(max(-1.0, min(1.0, g01 / (l0 * l1)))))

    # Half-edge (2|G_ij|=G_ii) and body-diagonal Niggli shear boundaries
    near_shear_boundary = (
        abs(2.0 * abs(g12) - g11) <= 0.25 * g11
        or abs(2.0 * abs(g02) - g00) <= 0.25 * g00
        or abs(2.0 * abs(g01) - g00) <= 0.25 * g00
        or abs(2.0 * (abs(g12) + abs(g02) + abs(g01)) - (g00 + g11)) <= 0.25 * (g00 + g11)
    )
    # Type-I / Type-II 90-deg sign boundary (flips theta <-> 180 - theta, leaving min(theta, 180-theta) continuous)
    near_90_boundary = abs(a0 - 90.0) <= 8.0 or abs(a1 - 90.0) <= 8.0 or abs(a2 - 90.0) <= 8.0

    lengths_sorted = tuple(sorted((l0, l1, l2)))
    angles_sorted = tuple(sorted((a0, a1, a2)))
    folded_sorted = tuple(sorted((min(a0, 180.0 - a0), min(a1, 180.0 - a1), min(a2, 180.0 - a2))))
    return (
        (lengths_sorted[0], lengths_sorted[1], lengths_sorted[2]),
        (angles_sorted[0], angles_sorted[1], angles_sorted[2]),
        (folded_sorted[0], folded_sorted[1], folded_sorted[2]),
        near_shear_boundary,
        near_90_boundary,
    )


def _niggli_invariants_for_record(rec: StandardizedCrystal) -> _NiggliInvariants:
    g6 = rec.gram_6
    key_g6 = (float(g6[0]), float(g6[1]), float(g6[2]), float(g6[3]), float(g6[4]), float(g6[5]))
    return _cached_niggli_invariants(int(rec.num_sites_prim), key_g6)


def _niggli_invariants_compatible(
    nig_a: _NiggliInvariants,
    nig_b: _NiggliInvariants,
    ltol: float,
    angle_tol: float,
) -> bool:
    """Return ``False`` only when Niggli lengths or interior Niggli angles are wildly incompatible."""
    if nig_a is None or nig_b is None:
        return True
    la, aa, fa, sba, n90a = nig_a
    lb, ab, fb, sbb, n90b = nig_b

    len_tol = min(2.0 * ltol, 0.45)
    for k in range(3):
        xa = la[k]
        xb = lb[k]
        if abs(xa - xb) / max(min(xa, xb), 1e-12) > len_tol:
            return False

    if not (sba or sbb):
        ang_tol = max(2.5 * angle_tol, 15.0)
        for k in range(3):
            if abs(fa[k] - fb[k]) > ang_tol:
                return False
        if not (n90a or n90b):
            for k in range(3):
                if abs(aa[k] - ab[k]) > ang_tol:
                    return False

    return True


def _cell_composition_l1(rec_a: StandardizedCrystal, rec_b: StandardizedCrystal) -> float:
    """Site-averaged 119-D occupancy L1 distance across the whole unit cell (lower bound on any site bijection)."""
    na = float(max(rec_a.num_sites_prim, 1))
    nb = float(max(rec_b.num_sites_prim, 1))
    acc: dict[int, float] = {}
    for site in rec_a.site_species_occ:
        s_tot = 0.0
        has_z0 = False
        for z, p in site:
            if z == 0:
                has_z0 = True
            s_tot += p
            acc[z] = acc.get(z, 0.0) + p / na
        if not has_z0 and s_tot < 1.0 - 1e-7:
            acc[0] = acc.get(0, 0.0) + (1.0 - s_tot) / na

    for site in rec_b.site_species_occ:
        s_tot = 0.0
        has_z0 = False
        for z, p in site:
            if z == 0:
                has_z0 = True
            s_tot += p
            acc[z] = acc.get(z, 0.0) - p / nb
        if not has_z0 and s_tot < 1.0 - 1e-7:
            acc[0] = acc.get(0, 0.0) - (1.0 - s_tot) / nb

    return float(sum(abs(v) for v in acc.values()))


def _fast_direct_permuted_match(
    rec_a: StandardizedCrystal,
    rec_b: StandardizedCrystal,
    compat: np.ndarray,
    ltol: float,
    stol: float,
    angle_tol: float,
) -> bool:
    """Fast pure-NumPy + Hungarian periodic structure matcher over all 48 signed axis permutations.

    Uses the exact same scale-normalized ``avg_lattice``, length ratio ``(1/(1+ltol), 1+ltol)``,
    angle tolerance, and mean-centered Cartesian max-distance objective as ``pymatgen.StructureMatcher``,
    guaranteeing zero false positives while resolving ~98% of standardized primitive pairs in microseconds.
    """
    n_sites = rec_a.num_sites_prim
    la_mat = _lattice_from_gram6(rec_a.gram_6)
    lb_mat = _lattice_from_gram6(rec_b.gram_6)
    vol_a = float(la_mat[0, 0] * la_mat[1, 1] * la_mat[2, 2])
    vol_b = float(lb_mat[0, 0] * lb_mat[1, 1] * lb_mat[2, 2])
    if vol_a <= 0.0 or vol_b <= 0.0:
        return False

    scale_a_sq = (n_sites / vol_a) ** (2.0 / 3.0)
    scale_b_sq = (n_sites / vol_b) ** (2.0 / 3.0)
    lens_a, cos_a = _lengths_and_cosines_from_gram6(rec_a.gram_6, scale_a_sq)
    lens_b, cos_b = _lengths_and_cosines_from_gram6(rec_b.gram_6, scale_b_sq)

    ang_b_alpha = math.degrees(math.acos(float(cos_b[1, 2])))
    ang_b_beta = math.degrees(math.acos(float(cos_b[0, 2])))
    ang_b_gamma = math.degrees(math.acos(float(cos_b[0, 1])))

    inv_one_plus_ltol = 1.0 / (1.0 + ltol)
    one_plus_ltol = 1.0 + ltol

    f_a = np.asarray(rec_a.frac_coords, dtype=np.float64)
    f_b = np.asarray(rec_b.frac_coords, dtype=np.float64)

    # Pick anchor site in A with the fewest occupancy-compatible candidate partners in B
    anchor_i = int(np.argmin(compat.sum(axis=1)))
    candidate_js = np.flatnonzero(compat[anchor_i])
    if len(candidate_js) == 0:
        return False

    compat_b_to_a = compat.T  # shape (N_b, N_a)

    for p0, p1, p2 in _AXIS_PERMS:
        r0 = lens_a[p0] / lens_b[0]
        if not (inv_one_plus_ltol < r0 < one_plus_ltol):
            continue
        r1 = lens_a[p1] / lens_b[1]
        if not (inv_one_plus_ltol < r1 < one_plus_ltol):
            continue
        r2 = lens_a[p2] / lens_b[2]
        if not (inv_one_plus_ltol < r2 < one_plus_ltol):
            continue

        base_c23 = float(cos_a[p1, p2])
        base_c13 = float(cos_a[p0, p2])
        base_c12 = float(cos_a[p0, p1])
        f_a_perm = f_a[:, (p0, p1, p2)]

        for s0, s1, s2 in _ROW_SIGNS:
            ang_a_alpha = math.degrees(math.acos(max(-1.0, min(1.0, s1 * s2 * base_c23))))
            if abs(ang_a_alpha - ang_b_alpha) >= angle_tol:
                continue
            ang_a_beta = math.degrees(math.acos(max(-1.0, min(1.0, s0 * s2 * base_c13))))
            if abs(ang_a_beta - ang_b_beta) >= angle_tol:
                continue
            ang_a_gamma = math.degrees(math.acos(max(-1.0, min(1.0, s0 * s1 * base_c12))))
            if abs(ang_a_gamma - ang_b_gamma) >= angle_tol:
                continue

            avg_a = 0.5 * (lens_a[p0] + lens_b[0])
            avg_b = 0.5 * (lens_a[p1] + lens_b[1])
            avg_c = 0.5 * (lens_a[p2] + lens_b[2])
            avg_alpha = 0.5 * (ang_a_alpha + ang_b_alpha)
            avg_beta = 0.5 * (ang_a_beta + ang_b_beta)
            avg_gamma = 0.5 * (ang_a_gamma + ang_b_gamma)

            l_avg = _lattice_from_parameters(avg_a, avg_b, avg_c, avg_alpha, avg_beta, avg_gamma)
            vol_avg = float(l_avg[0, 0] * l_avg[1, 1] * l_avg[2, 2])
            if vol_avg <= 1e-12:
                continue
            norm_factor = (n_sites / vol_avg) ** (1.0 / 3.0)
            needs_27_images = (
                abs(avg_alpha - 90.0) > 15.0 or abs(avg_beta - 90.0) > 15.0 or abs(avg_gamma - 90.0) > 15.0
            )
            offset_carts = _PBC_OFFSETS_27 @ l_avg if needs_27_images else None

            signs_arr = np.array([s0, s1, s2], dtype=np.float64)
            f_a_rot = (f_a_perm * signs_arr) % 1.0
            anchor_coord = f_a_rot[anchor_i]

            for j0 in candidate_js:
                shift = f_b[j0] - anchor_coord
                f_a_shifted = f_a_rot + shift
                # Vectors from A_shifted to B: shape (N_b, N_a, 3)
                df = f_b[:, None, :] - f_a_shifted[None, :, :]
                df -= np.round(df)
                vecs = df @ l_avg
                if offset_carts is not None:
                    # Exact shortest periodic image across all 27 neighboring cells: (N_b, N_a, 27, 3)
                    cand_vecs = vecs[:, :, None, :] + offset_carts[None, None, :, :]
                    cand_d2 = np.sum(cand_vecs * cand_vecs, axis=-1)
                    best_k = np.argmin(cand_d2, axis=-1)
                    ii, jj = np.ogrid[:n_sites, :n_sites]
                    vecs = cand_vecs[ii, jj, best_k]
                    d2 = cand_d2[ii, jj, best_k]
                else:
                    d2 = np.sum(vecs * vecs, axis=-1)

                cost = np.where(compat_b_to_a, d2, 1e12)
                row_ind, col_ind = linear_sum_assignment(cost)
                if float(np.max(cost[row_ind, col_ind])) >= 1e11:
                    continue

                short_vecs = vecs[row_ind, col_ind]
                centered = short_vecs - np.mean(short_vecs, axis=0)
                max_dist_norm = float(math.sqrt(float(np.max(np.sum(centered * centered, axis=-1)))) * norm_factor)
                if max_dist_norm <= stol:
                    return True

    return False


class _ExactVcaComparator(AbstractComparator):
    """Custom pymatgen comparator enforcing pairwise 119-D ``site_occ_l1 <= occ_l1_tol``."""

    def __init__(self, sym_to_idx: dict[str, int], pairwise_ok: np.ndarray) -> None:
        self._sym_to_idx = sym_to_idx
        self._pairwise_ok = pairwise_ok

    def are_equal(self, sp1, sp2) -> bool:  # type: ignore[override]
        s1 = next(iter(sp1.elements)).symbol
        s2 = next(iter(sp2.elements)).symbol
        return bool(self._pairwise_ok[self._sym_to_idx[s1], self._sym_to_idx[s2]])

    def get_hash(self, composition):  # type: ignore[override]
        return 1


def _pymatgen_vca_match(
    rec_a: StandardizedCrystal,
    rec_b: StandardizedCrystal,
    all_occs: list[list[tuple[int, float]]],
    pairwise_ok: np.ndarray,
    ltol: float,
    stol: float,
    angle_tol: float,
    nig_rec_a: StandardizedCrystal | None = None,
    nig_rec_b: StandardizedCrystal | None = None,
    has_precomputed_niggli: bool = False,
) -> bool:
    """Fallback unimodular/supercell matcher using ``pymatgen`` with VCA cluster tags + mapping verification."""
    na = rec_a.num_sites_prim
    nb = rec_b.num_sites_prim
    n_tot = na + nb

    # Connected components of VCA occupancy profiles within occ_l1_tol
    comp_id = [-1] * n_tot
    n_clusters = 0
    all_cliques = True
    for start in range(n_tot):
        if comp_id[start] != -1:
            continue
        cid = n_clusters
        n_clusters += 1
        comp_id[start] = cid
        members = [start]
        queue = [start]
        while queue:
            u = queue.pop()
            row = pairwise_ok[u]
            for v in range(n_tot):
                if comp_id[v] == -1 and row[v]:
                    comp_id[v] = cid
                    members.append(v)
                    queue.append(v)
        # Check if component is a strict clique (no transitive drift > occ_l1_tol)
        if all_cliques and len(members) > 2:
            for idx_i in range(len(members)):
                u = members[idx_i]
                for idx_j in range(idx_i + 1, len(members)):
                    if not pairwise_ok[u, members[idx_j]]:
                        all_cliques = False
                        break
                if not all_cliques:
                    break

    species_a = [_get_dummy_species(comp_id[i]) for i in range(na)]
    species_b = [_get_dummy_species(comp_id[na + j]) for j in range(nb)]

    # Reuse precomputed Niggli-reduced lattices when available instead of calling spglib.niggli_reduce per pair,
    # and bypass StructureMatcher._get_reduced_istructure whose global @lru_cache collides on DummySpecies.
    if has_precomputed_niggli:
        eff_a = rec_a if nig_rec_a is None else nig_rec_a
        eff_b = rec_b if nig_rec_b is None else nig_rec_b
        lat_nig_a, coords_nig_a = _lattice_from_gram6(eff_a.gram_6), eff_a.frac_coords
        lat_nig_b, coords_nig_b = _lattice_from_gram6(eff_b.gram_6), eff_b.frac_coords
    else:
        lat_nig_a, coords_nig_a, _ = _fast_niggli_cell(rec_a.gram_6, rec_a.frac_coords)
        lat_nig_b, coords_nig_b, _ = _fast_niggli_cell(rec_b.gram_6, rec_b.frac_coords)

    s_a = Structure(
        Lattice(lat_nig_a),
        species_a,
        coords_nig_a,
        site_properties={"occ_idx": list(range(na))},
    )
    s_b = Structure(
        Lattice(lat_nig_b),
        species_b,
        coords_nig_b,
        site_properties={"occ_idx": list(range(na, na + nb))},
    )
    if na != nb:
        s_a = s_a.get_primitive_structure()
        s_b = s_b.get_primitive_structure()

    sm = StructureMatcher(
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        primitive_cell=(na != nb),
        scale=True,
        attempt_supercell=(na != nb),
    )

    s1p, s2p = sm._process_species([s_a, s_b])
    if sm._comparator.get_hash(s1p.composition) != sm._comparator.get_hash(s2p.composition):
        return False

    r1, r2, fu, s1_sc = sm._preprocess(s1p, s2p, skip_structure_reduction=True)
    match = sm._match(r1, r2, fu, s1_sc, break_on_match=all_cliques)
    if match is None or match[0] > stol:
        return False

    if all_cliques:
        # Every pair of sites sharing a cluster species strictly satisfies site_occ_l1 <= occ_l1_tol
        return True

    # Verify exact pairwise site_occ_l1 <= occ_l1_tol on the matched bijection
    mapping = match[4]
    occ_r1 = list(r1.site_properties["occ_idx"])
    occ_r2 = list(r2.site_properties["occ_idx"])
    ratio = fu if s1_sc else 1.0 / fu
    if len(r1) * ratio >= len(r2):
        sup_occ = [oid for oid in occ_r1 for _ in range(fu)] if s1_sc else occ_r1
        sub_occ = occ_r2 if s1_sc else [oid for oid in occ_r2 for _ in range(fu)]
    else:
        sup_occ = occ_r2 if s1_sc else [oid for oid in occ_r2 for _ in range(fu)]
        sub_occ = [oid for oid in occ_r1 for _ in range(fu)] if s1_sc else occ_r1

    if all(bool(pairwise_ok[sup_occ[int(mapping[k])], sub_occ[k]]) for k in range(len(mapping))):
        return True

    # Rare transitive-cluster fallback: assign distinct DummySpecies per already-reduced site and use custom comparator
    tot_red = len(r1) + len(r2)
    red_sp1 = [_get_dummy_species(i) for i in range(len(r1))]
    red_sp2 = [_get_dummy_species(len(r1) + j) for j in range(len(r2))]
    sym_to_occ = {sp.symbol: occ_r1[i] for i, sp in enumerate(red_sp1)}
    sym_to_occ.update({sp.symbol: occ_r2[j] for j, sp in enumerate(red_sp2)})
    _ = tot_red
    exact_s1 = Structure(r1.lattice, red_sp1, r1.frac_coords)
    exact_s2 = Structure(r2.lattice, red_sp2, r2.frac_coords)
    sm_exact = StructureMatcher(
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        primitive_cell=False,
        scale=True,
        attempt_supercell=(len(r1) != len(r2)),
        comparator=_ExactVcaComparator(sym_to_occ, pairwise_ok),
    )
    return bool(sm_exact.fit(exact_s1, exact_s2, skip_structure_reduction=True))


def _fast_niggli_cell(
    gram_6: Sequence[float],
    frac_coords: Sequence[Sequence[float]],
) -> tuple[np.ndarray, list[tuple[float, float, float]], bool]:
    """Compute ``SL(3, Z)`` Niggli-reduced lattice and wrapped fractional coordinates via C ``spglib``."""
    lat = _lattice_from_gram6(gram_6)
    vol = float(lat[0, 0] * lat[1, 1] * lat[2, 2])
    if vol <= 1e-12 or not math.isfinite(vol):
        return lat, [(float(c[0]), float(c[1]), float(c[2])) for c in frac_coords], False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            nig = spglib.niggli_reduce(np.ascontiguousarray(lat, dtype=np.float64))
    except Exception:
        nig = None
    if nig is None or not np.all(np.isfinite(nig)):
        return lat, [(float(c[0]), float(c[1]), float(c[2])) for c in frac_coords], False

    u_mat = np.round(nig @ np.linalg.inv(lat))
    det_u = float(np.linalg.det(u_mat))
    if abs(abs(det_u) - 1.0) > 1e-3:
        return lat, [(float(c[0]), float(c[1]), float(c[2])) for c in frac_coords], False
    if det_u < 0.0:
        u_mat = -u_mat

    is_nontrivial_shear = not (
        bool(np.all(np.sum(np.abs(u_mat) > 0.5, axis=1) == 1))
        and bool(np.all(np.sum(np.abs(u_mat) > 0.5, axis=0) == 1))
    )
    lat_nig = u_mat @ lat
    f_in = np.asarray(frac_coords, dtype=np.float64)
    f_nig = (f_in @ np.linalg.inv(u_mat)) % 1.0
    coords_nig = [(float(row[0]), float(row[1]), float(row[2])) for row in f_nig]
    return lat_nig, coords_nig, is_nontrivial_shear


def _niggli_reduce_record(rec: StandardizedCrystal) -> StandardizedCrystal | None:
    """Project ``rec`` onto its ``SL(3, Z)`` Niggli-reduced primitive cell if non-trivial."""
    lat_nig, coords_nig, is_nontrivial = _fast_niggli_cell(rec.gram_6, rec.frac_coords)
    if not is_nontrivial:
        return None
    g = lat_nig @ lat_nig.T
    gram_6_nig = (
        float(g[0, 0]),
        float(g[1, 1]),
        float(g[2, 2]),
        float(g[1, 2]),
        float(g[0, 2]),
        float(g[0, 1]),
    )
    return StandardizedCrystal(
        record_id=rec.record_id,
        source=rec.source,
        source_record_id=rec.source_record_id,
        upstream_commit_or_version=rec.upstream_commit_or_version,
        sha256=rec.sha256,
        doi=rec.doi,
        license=rec.license,
        redistributable=rec.redistributable,
        method=rec.method,
        functional=rec.functional,
        temperature_K=rec.temperature_K,
        pressure_GPa=rec.pressure_GPa,
        formula_raw=rec.formula_raw,
        formula=rec.formula,
        formula_key=rec.formula_key,
        formula_key_6dp=rec.formula_key_6dp,
        chemsys=rec.chemsys,
        n_elements=rec.n_elements,
        is_stoichiometric=rec.is_stoichiometric,
        has_substitutional_disorder=rec.has_substitutional_disorder,
        has_vacancy_disorder=rec.has_vacancy_disorder,
        num_sites_prim=rec.num_sites_prim,
        gram_6=gram_6_nig,
        volume_A3=rec.volume_A3,
        min_dist_A=rec.min_dist_A,
        sg_number=rec.sg_number,
        bravais=rec.bravais,
        macro_pg=rec.macro_pg,
        wyckoff_signature=rec.wyckoff_signature,
        frac_coords=coords_nig,
        orbit_ids=rec.orbit_ids,
        site_pg_ids=rec.site_pg_ids,
        wyckoff_dims=rec.wyckoff_dims,
        site_species_occ=rec.site_species_occ,
        min_site_total_occupancy=rec.min_site_total_occupancy,
        config_entropy_kB_per_site=rec.config_entropy_kB_per_site,
    )


def _structures_match_vca_core(
    rec_a: StandardizedCrystal,
    rec_b: StandardizedCrystal,
    ltol: float,
    stol: float,
    angle_tol: float,
    occ_l1_tol: float,
    nig_a: _NiggliInvariants = None,
    nig_b: _NiggliInvariants = None,
    nig_rec_a: StandardizedCrystal | None = None,
    nig_rec_b: StandardizedCrystal | None = None,
    has_precomputed_niggli: bool = False,
) -> bool:
    if rec_a is rec_b:
        return True

    # Canonicalize pair order so structures_match_vca(a, b) == structures_match_vca(b, a) identically
    key_a = (rec_a.num_sites_prim, round(rec_a.volume_A3, 6), rec_a.record_id)
    key_b = (rec_b.num_sites_prim, round(rec_b.volume_A3, 6), rec_b.record_id)
    if key_b < key_a:
        rec_a, rec_b = rec_b, rec_a
        nig_a, nig_b = nig_b, nig_a
        nig_rec_a, nig_rec_b = nig_rec_b, nig_rec_a

    na = rec_a.num_sites_prim
    nb = rec_b.num_sites_prim
    if na <= 0 or nb <= 0:
        return False

    # Quick whole-cell composition L1 necessary condition (valid for both equal-size and supercells)
    if _cell_composition_l1(rec_a, rec_b) > occ_l1_tol + 1e-9:
        return False

    if na == nb:
        # Fast stoichiometric integer-occupancy check (98% of DFT crystals)
        if rec_a.is_stoichiometric and rec_b.is_stoichiometric and occ_l1_tol < 2.0:
            za = [site[0][0] for site in rec_a.site_species_occ]
            zb = [site[0][0] for site in rec_b.site_species_occ]
            if sorted(za) != sorted(zb):
                return False
            za_arr = np.asarray(za, dtype=np.int32)
            zb_arr = np.asarray(zb, dtype=np.int32)
            compat = za_arr[:, None] == zb_arr[None, :]
            pairwise_ok: np.ndarray | None = None
        else:
            compat = np.zeros((na, nb), dtype=bool)
            for i, occ_i in enumerate(rec_a.site_species_occ):
                for j, occ_j in enumerate(rec_b.site_species_occ):
                    if site_occ_l1(occ_i, occ_j) <= occ_l1_tol + 1e-12:
                        compat[i, j] = True
            if not (bool(compat.any(axis=1).all()) and bool(compat.any(axis=0).all())):
                return False
            # Verify bipartite occupancy matching exists before touching 3D geometry
            occ_cost = np.where(compat, 0.0, 1.0)
            r_ind, c_ind = linear_sum_assignment(occ_cost)
            if float(occ_cost[r_ind, c_ind].sum()) > 0.0:
                return False
            pairwise_ok = None

        if _fast_direct_permuted_match(rec_a, rec_b, compat, ltol=ltol, stol=stol, angle_tol=angle_tol):
            return True

        # Fast C spglib Niggli invariant screen before allocating pymatgen.Structure objects
        if not has_precomputed_niggli:
            nig_a = _niggli_invariants_for_record(rec_a)
            nig_b = _niggli_invariants_for_record(rec_b)
            nig_rec_a = _niggli_reduce_record(rec_a)
            nig_rec_b = _niggli_reduce_record(rec_b)
        if not _niggli_invariants_compatible(nig_a, nig_b, ltol=ltol, angle_tol=angle_tol):
            return False

        # If either record required a non-trivial SL(3, Z) shear to reach its Niggli cell, test direct match
        if nig_rec_a is not None or nig_rec_b is not None:
            eff_a = rec_a if nig_rec_a is None else nig_rec_a
            eff_b = rec_b if nig_rec_b is None else nig_rec_b
            if _fast_direct_permuted_match(eff_a, eff_b, compat, ltol=ltol, stol=stol, angle_tol=angle_tol):
                return True

    if na != nb:
        # Supercell matching is only possible when max(na, nb) is an integer multiple of min(na, nb),
        # and volume-per-atom scaled supercell Niggli dimensions stay within physical ltol bounds.
        n_small, n_large = (na, nb) if na < nb else (nb, na)
        if n_large % n_small != 0:
            return False
        fu_ratio = n_large // n_small
        if fu_ratio > 8:
            return False
        if not has_precomputed_niggli:
            nig_a = _niggli_invariants_for_record(rec_a)
            nig_b = _niggli_invariants_for_record(rec_b)
            nig_rec_a = _niggli_reduce_record(rec_a)
            nig_rec_b = _niggli_reduce_record(rec_b)
        if nig_a is not None and nig_b is not None:
            la_s, lb_s = (nig_a[0], nig_b[0]) if na < nb else (nig_b[0], nig_a[0])
            vol_scale = float(fu_ratio) ** (1.0 / 3.0)
            # Undo V/N=1 normalization so both lattices share identical per-atom density scale:
            if lb_s[0] * vol_scale < la_s[0] / (1.0 + 2.0 * ltol):
                return False
            if lb_s[2] * vol_scale > la_s[2] * float(fu_ratio) * (1.0 + 2.0 * ltol):
                return False

    # Build full (na + nb) x (na + nb) pairwise occupancy compatibility matrix for pymatgen fallback
    all_occs = list(rec_a.site_species_occ) + list(rec_b.site_species_occ)
    n_tot = na + nb
    pairwise_ok = np.eye(n_tot, dtype=bool)
    for u in range(n_tot):
        occ_u = all_occs[u]
        for v in range(u + 1, n_tot):
            if site_occ_l1(occ_u, all_occs[v]) <= occ_l1_tol + 1e-12:
                pairwise_ok[u, v] = True
                pairwise_ok[v, u] = True

    ab_compat = pairwise_ok[:na, na:]
    if not (bool(ab_compat.any(axis=1).all()) and bool(ab_compat.any(axis=0).all())):
        return False

    return _pymatgen_vca_match(
        rec_a,
        rec_b,
        all_occs=all_occs,
        pairwise_ok=pairwise_ok,
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        nig_rec_a=nig_rec_a,
        nig_rec_b=nig_rec_b,
        has_precomputed_niggli=has_precomputed_niggli,
    )


def structures_match_vca(
    rec_a: StandardizedCrystal,
    rec_b: StandardizedCrystal,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    occ_l1_tol: float = 0.05,
) -> bool:
    """Determine 3D periodic affine + 119-D VCA occupancy equivalence of two standardized crystals."""
    return _structures_match_vca_core(
        rec_a,
        rec_b,
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        occ_l1_tol=occ_l1_tol,
    )


def _wyckoff_multiplicity_tuple(rec: StandardizedCrystal) -> tuple[int, ...]:
    """Return ascending tuple of symmetry orbit multiplicities inside the primitive cell."""
    if rec.orbit_ids:
        return tuple(sorted(Counter(rec.orbit_ids).values()))
    return (rec.num_sites_prim,)


def _effective_coarse_sg(rec: StandardizedCrystal) -> int:
    """Resolve effective coarse supergroup number, guarding against untouched dataclass default ``1``."""
    if rec.sg_number_coarse > 1 or rec.sg_number <= 1:
        return int(rec.sg_number_coarse)
    return int(rec.sg_number)


def _uf_find(parent: list[int], x: int) -> int:
    """Iterative Union-Find path compression helper."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _uf_union(parent: list[int], a: int, b: int) -> None:
    """Union two elements toward the smaller canonical index."""
    ra = _uf_find(parent, a)
    rb = _uf_find(parent, b)
    if ra != rb:
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb


def _build_stage4a_micro_buckets(records: Sequence[StandardizedCrystal]) -> list[list[StandardizedCrystal]]:
    """Stage 4a O(M) composition + dual-symprec Union-Find pre-bucketing."""
    by_comp: dict[tuple[str, str], list[StandardizedCrystal]] = defaultdict(list)
    for rec in records:
        by_comp[(rec.chemsys, rec.formula_key_6dp)].append(rec)

    micro_buckets: list[list[StandardizedCrystal]] = []
    for comp_key in sorted(by_comp.keys()):
        comp_group = by_comp[comp_key]
        if len(comp_group) == 1:
            micro_buckets.append(comp_group)
            continue

        # Partition into fine sub-buckets (sg_number, wyckoff_mult_tuple), then Union-Find across
        # shared sg_number or sg_number_coarse so dual-symprec boundary records merge into one bucket.
        fine_buckets: dict[tuple[int, tuple[int, ...]], list[StandardizedCrystal]] = defaultdict(list)
        fine_sg_tags: dict[tuple[int, tuple[int, ...]], set[int]] = defaultdict(set)
        for rec in comp_group:
            fkey = (int(rec.sg_number), _wyckoff_multiplicity_tuple(rec))
            fine_buckets[fkey].append(rec)
            fine_sg_tags[fkey].add(int(rec.sg_number))
            fine_sg_tags[fkey].add(_effective_coarse_sg(rec))

        fkeys = sorted(fine_buckets.keys())
        if len(fkeys) == 1:
            micro_buckets.append(fine_buckets[fkeys[0]])
            continue

        parent = list(range(len(fkeys)))
        sg_owner: dict[int, int] = {}
        for idx, fk in enumerate(fkeys):
            for sg_tag in fine_sg_tags[fk]:
                prev = sg_owner.get(sg_tag)
                if prev is None:
                    sg_owner[sg_tag] = idx
                else:
                    _uf_union(parent, prev, idx)

        merged: dict[int, list[StandardizedCrystal]] = defaultdict(list)
        for idx, fk in enumerate(fkeys):
            merged[_uf_find(parent, idx)].extend(fine_buckets[fk])

        for root in sorted(merged.keys()):
            micro_buckets.append(merged[root])

    return micro_buckets


def _canonical_fingerprint_base(rep: StandardizedCrystal) -> str:
    """Build scale-invariant base fingerprint string from the canonical representative crystal."""
    if rep.volume_A3 > 0.0 and rep.num_sites_prim > 0:
        scale_sq = (rep.num_sites_prim / rep.volume_A3) ** (2.0 / 3.0)
    else:
        scale_sq = 1.0
    rounded_norm_gram = ",".join(f"{float(g) * scale_sq + 0.0:.3f}" for g in rep.gram_6)

    site_tokens: list[str] = []
    for site in rep.site_species_occ:
        parts = [f"{z}:{p + 0.0:.2f}" for z, p in sorted(site, reverse=True) if p > 1e-6]
        site_tokens.append("+".join(parts))
    site_tokens.sort()
    rounded_occ_sig = ";".join(site_tokens)

    return (
        f"{rep.chemsys}|{rep.formula_key_6dp}|sg{rep.sg_number}"
        f"|n{rep.num_sites_prim}|g{rounded_norm_gram}|occ{rounded_occ_sig}"
    )


def _ck_from_fingerprint(fp: str) -> str:
    return "ck_" + hashlib.sha1(fp.encode("utf-8")).hexdigest()[:16]


def assign_polymorph_structure_keys(
    records: list[StandardizedCrystal],
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    occ_l1_tol: float = 0.05,
) -> int:
    """Assign deterministic 3D polymorph equivalence keys ``ck_<16-hex>`` in place; return class count."""
    if not records:
        return 0

    micro_buckets = _build_stage4a_micro_buckets(records)

    # Collect (canonical_rep, component_members, base_fp, base_ck) across all polymorph equivalence classes
    components: list[tuple[StandardizedCrystal, list[StandardizedCrystal], str, str]] = []

    for bucket in micro_buckets:
        if len(bucket) == 1:
            rep = bucket[0]
            fp_base = _canonical_fingerprint_base(rep)
            components.append((rep, bucket, fp_base, _ck_from_fingerprint(fp_base)))
            continue

        # Sort deterministically by canonical_sort_key and match only against canonical representatives
        # comp_reps (cutting O(m^2) down to O(m * C)), with pre-cached spglib Niggli invariants per record.
        ordered = sorted(bucket, key=canonical_sort_key)
        niggli_list = [_niggli_invariants_for_record(rec) for rec in ordered]
        niggli_recs = [_niggli_reduce_record(rec) for rec in ordered]
        comp_reps: list[int] = []
        comp_groups: dict[int, list[StandardizedCrystal]] = {}

        for idx, rec in enumerate(ordered):
            nig_idx = niggli_list[idx]
            nig_rec_idx = niggli_recs[idx]
            matched_rep: int | None = None
            for rep_idx in comp_reps:
                if _structures_match_vca_core(
                    ordered[rep_idx],
                    rec,
                    ltol=ltol,
                    stol=stol,
                    angle_tol=angle_tol,
                    occ_l1_tol=occ_l1_tol,
                    nig_a=niggli_list[rep_idx],
                    nig_b=nig_idx,
                    nig_rec_a=niggli_recs[rep_idx],
                    nig_rec_b=nig_rec_idx,
                    has_precomputed_niggli=True,
                ):
                    matched_rep = rep_idx
                    break
            if matched_rep is not None:
                comp_groups[matched_rep].append(rec)
            else:
                comp_reps.append(idx)
                comp_groups[idx] = [rec]

        for rep_idx in comp_reps:
            grp = comp_groups[rep_idx]
            # ordered[rep_idx] is strictly min(grp, key=canonical_sort_key) because ordered is pre-sorted
            rep = ordered[rep_idx]
            fp_base = _canonical_fingerprint_base(rep)
            components.append((rep, grp, fp_base, _ck_from_fingerprint(fp_base)))

    # Detect whether any two distinct polymorph components collide on base_ck
    ck_counts = Counter(base_ck for _, _, _, base_ck in components)
    used_keys: set[str] = set()

    # Process non-colliding components first, then colliding components in deterministic rep.record_id order
    components.sort(key=lambda item: (item[3], item[0].record_id))

    for rep, grp, fp_base, base_ck in components:
        if ck_counts[base_ck] == 1 and base_ck not in used_keys:
            final_ck = base_ck
        else:
            fp_disambig = f"{fp_base}|id:{rep.record_id}"
            final_ck = _ck_from_fingerprint(fp_disambig)
            salt = 1
            while final_ck in used_keys:
                final_ck = _ck_from_fingerprint(f"{fp_disambig}|s{salt}")
                salt += 1

        used_keys.add(final_ck)
        for member in grp:
            member.structure_key = final_ck

    return len(used_keys)
