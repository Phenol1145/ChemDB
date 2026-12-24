"""Stage-1 9-code hard crystal validator, 0D C-H organic molecular filter & Stage-2 standardizer."""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Sequence

import numpy as np
import spglib

from chemdb.crystal.parser import (
    CrystalParseError,
    compute_composition_and_disorder_metrics,
    parse_raw_crystal,
)
from chemdb.crystal.symmetry import compute_pbc_min_dist_A, standardize_crystal_symmetry
from chemdb.crystal.types import (
    CrystalReject,
    RawCrystalInput,
    StandardizedCrystal,
    make_record_id,
)

# Cordero et al. (Dalton Trans. 2008, 2832-2838) covalent radii in Angstroms for Z = 0..118
# Index 0 = structural vacancy (0.0 A); exact prompt values for H, C, N, O, F, P, S, Cl, Br, I.
CORDERO_RADII_A: tuple[float, ...] = (
    0.00,  # 0: Vac
    0.31, 0.28,  # 1-2: H, He
    1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,  # 3-10: Li..Ne
    1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06,  # 11-18: Na..Ar
    2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,  # 19-30: K..Zn
    1.22, 1.20, 1.19, 1.20, 1.20, 1.16,  # 31-36: Ga..Kr
    2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,  # 37-48: Rb..Cd
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40,  # 49-54: In..Xe
    2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92,  # 55-66: Cs..Dy
    1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36,  # 67-78: Ho..Pt
    1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50,  # 79-86: Au..Rn
    2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69,  # 87-96: Fr..Cm
    1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61,  # 97-103: Bk..Lr
    1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21, 1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,  # 104-118: Rf..Og
)

_CORDERO_NP: np.ndarray = np.array(CORDERO_RADII_A, dtype=np.float64)
_COVALENT_SCALE: float = 1.25
_SHIFTS_27_INT: np.ndarray = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.int64,
)
_UNVERIFIED_LICENSES: frozenset[str] = frozenset({"", "unknown", "unlicensed", "none"})


def is_organic_molecular_crystal(
    lattice_3x3: Sequence[Sequence[float]] | np.ndarray,
    frac_coords: Sequence[Sequence[float]] | np.ndarray,
    site_species_occ: Sequence[Sequence[tuple[int, float]]],
) -> bool:
    """Detect discrete ``0D`` organic/organometallic molecular crystals via periodic Cordero covalent graph.

    Returns ``True`` iff at least one ``C-H`` covalent bond exists (``d <= 1.25 * (r_C + r_H) = 1.3375 A``)
    AND the connected covalent component containing that ``C`` atom has topological dimension ``0D``
    (zero non-trivial periodic lattice-translation cycles in the quotient bond graph).
    """
    n_sites = len(site_species_occ)
    if n_sites == 0:
        return False

    # Dominant physical species Z >= 1 per site (plus track all sites containing C or H with p > 1e-3)
    dom_z = np.zeros((n_sites,), dtype=np.int64)
    has_c = np.zeros((n_sites,), dtype=bool)
    has_h = np.zeros((n_sites,), dtype=bool)
    for i, occ in enumerate(site_species_occ):
        best_z = 0
        best_p = -1.0
        for z, p in occ:
            if z >= 1 and p > 1e-3:
                if z == 6:
                    has_c[i] = True
                elif z == 1:
                    has_h[i] = True
                if p > best_p:
                    best_p = p
                    best_z = int(z)
        dom_z[i] = best_z

    if not np.any(has_c) or not np.any(has_h):
        return False

    lat_in = np.asarray(lattice_3x3, dtype=np.float64)
    frac_in = np.asarray(frac_coords, dtype=np.float64) % 1.0

    # Transform to Niggli-reduced basis so n in {-1, 0, 1}^3 covers all Voronoi neighbors cleanly
    nig = spglib.niggli_reduce(np.ascontiguousarray(lat_in, dtype=np.float64))
    if nig is not None and np.all(np.isfinite(nig)):
        u_mat = np.round(nig @ np.linalg.inv(lat_in))
        if abs(abs(float(np.linalg.det(u_mat))) - 1.0) <= 1e-3:
            lat = np.asarray(nig, dtype=np.float64)
            frac = (frac_in @ np.linalg.inv(u_mat)) % 1.0
        else:
            lat = lat_in
            frac = frac_in
    else:
        lat = lat_in
        frac = frac_in

    # Quick early-exit check: does ANY C-H pair satisfy PBC distance <= 1.25 * (r_C + r_H)?
    c_indices = np.where(has_c)[0]
    h_indices = np.where(has_h)[0]
    ch_cutoff_sq = (_COVALENT_SCALE * (CORDERO_RADII_A[6] + CORDERO_RADII_A[1])) ** 2

    ch_carbon_seeds: list[int] = []
    shifts_f = _SHIFTS_27_INT.astype(np.float64)
    for ci in c_indices.tolist():
        diff_ch = frac[h_indices] - frac[ci][None, :]  # (N_H, 3)
        # Note: keep exact integer floor wrap difference: frac in [0, 1)^3, so frac[h] + shift - frac[c]
        shifted = diff_ch[:, None, :] + shifts_f[None, :, :]  # (N_H, 27, 3)
        cart = shifted @ lat
        d2 = np.sum(cart * cart, axis=-1)
        if float(np.min(d2)) <= ch_cutoff_sq:
            ch_carbon_seeds.append(int(ci))

    if not ch_carbon_seeds:
        return False

    # Build periodic quotient covalent bond graph across all physical sites using Cordero * 1.25
    radii = _CORDERO_NP[dom_z]  # (N,)
    adj: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in range(n_sites)]

    block = 64
    for i0 in range(0, n_sites, block):
        i1 = min(i0 + block, n_sites)
        # Vectorized displacement: (frac[j] + shift) - frac[i]
        diff_blk = frac[None, :, :] - frac[i0:i1, None, :]  # (B, N, 3)
        shifted_blk = diff_blk[:, :, None, :] + shifts_f[None, None, :, :]  # (B, N, 27, 3)
        cart_blk = shifted_blk @ lat  # (B, N, 27, 3)
        d2_blk = np.sum(cart_blk * cart_blk, axis=-1)  # (B, N, 27)
        cutoff_blk = _COVALENT_SCALE * (radii[i0:i1, None] + radii[None, :])  # (B, N)
        cutoff_sq_blk = (cutoff_blk * cutoff_blk)[:, :, None]  # (B, N, 27)

        bonded = (d2_blk <= cutoff_sq_blk) & (d2_blk > 1e-10)
        b_is, js, ks = np.where(bonded)
        for bi, j_idx, k_shift in zip(b_is.tolist(), js.tolist(), ks.tolist(), strict=True):
            u_idx = i0 + bi
            sh = (
                int(_SHIFTS_27_INT[k_shift, 0]),
                int(_SHIFTS_27_INT[k_shift, 1]),
                int(_SHIFTS_27_INT[k_shift, 2]),
            )
            adj[u_idx].append((j_idx, sh))

    # Quotient-graph homology BFS for each connected component containing a C-H carbon seed
    tested_components: set[int] = set()
    for seed in ch_carbon_seeds:
        if seed in tested_components:
            continue
        visited_shift: dict[int, tuple[int, int, int]] = {seed: (0, 0, 0)}
        queue: deque[tuple[int, tuple[int, int, int]]] = deque([(seed, (0, 0, 0))])
        percolates = False

        while queue:
            u, sh_u = queue.popleft()
            for v, d_sh in adj[u]:
                next_sh = (sh_u[0] + d_sh[0], sh_u[1] + d_sh[1], sh_u[2] + d_sh[2])
                prev_sh = visited_shift.get(v)
                if prev_sh is None:
                    visited_shift[v] = next_sh
                    queue.append((v, next_sh))
                elif prev_sh != next_sh:
                    percolates = True
                    break
            if percolates:
                # Drain remaining component vertices only to mark them tested if needed
                break

        tested_components.update(visited_shift.keys())
        if not percolates:
            return True

    return False


def _canonical_coord_occ_hash(
    gram_6: tuple[float, float, float, float, float, float],
    frac_coords: list[tuple[float, float, float]],
    site_species_occ: list[list[tuple[int, float]]],
) -> str:
    gram_part = ",".join(f"{0.0 if abs(g) < 1e-7 else round(g, 3):.3f}" for g in gram_6)
    site_tokens: list[str] = []
    for fc, occ in zip(frac_coords, site_species_occ, strict=True):
        coords_clean = []
        for c in fc:
            v = c % 1.0
            if abs(v) < 5e-5 or abs(v - 1.0) < 5e-5:
                v = 0.0
            coords_clean.append(f"{round(v, 4):.4f}")
        occ_str = ",".join(f"{z}:{round(p, 4):.4f}" for z, p in occ)
        site_tokens.append(f"{occ_str}@{'/'.join(coords_clean)}")
    site_tokens.sort()
    payload = f"{gram_part}|{'|'.join(site_tokens)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def compute_upstream_dup_keys(rec: StandardizedCrystal) -> tuple[str, str]:
    """Compute Stage-1 rule #9 ``(id_key, geom_key)`` for exact upstream duplicate detection."""
    id_key = f"id|{rec.source}|{rec.source_record_id}"
    coord_occ_hash = _canonical_coord_occ_hash(rec.gram_6, rec.frac_coords, rec.site_species_occ)
    e_ref = rec.e_form_raw_eV_per_atom if rec.e_form_raw_eV_per_atom is not None else rec.e_tot_raw_eV_per_atom
    if e_ref is None:
        e_str = "none"
    else:
        r_e = round(float(e_ref), 4)
        e_str = f"{0.0 if abs(r_e) < 1e-9 else r_e:.4f}"
    geom_key = f"geom|{rec.source}|{rec.formula_key_6dp}|{rec.sg_number}|{coord_occ_hash}|{e_str}"
    return id_key, geom_key


def check_or_register_upstream_duplicate(
    rec: StandardizedCrystal,
    seen_keys: dict[str, str] | set[str],
    *,
    source: str | None = None,
    source_record_id: str | None = None,
    formula_raw: str = "",
    sha256: str | None = None,
) -> CrystalReject | None:
    """Check ``rec`` against ``seen_keys`` (Stage-1 rule #9); return ``CrystalReject`` on hit else register."""
    src = rec.source if source is None else source
    src_rec_id = rec.source_record_id if source_record_id is None else source_record_id
    sha = rec.sha256 if sha256 is None else sha256
    id_key, geom_key = compute_upstream_dup_keys(rec)

    if id_key in seen_keys:
        if isinstance(seen_keys, dict):
            primary_id = seen_keys[id_key]
            detail = (
                f"duplicate of primary_record_id={primary_id} "
                f"for (source, source_record_id)=({src}, {src_rec_id})"
            )
        else:
            detail = f"duplicate (source, source_record_id)=({src}, {src_rec_id})"
        return CrystalReject(
            source=src,
            source_record_id=src_rec_id,
            formula_raw=formula_raw or rec.formula,
            reject_code="exact_upstream_duplicate",
            detail=detail,
            sha256=sha,
        )

    if geom_key in seen_keys:
        coord_occ_hash = geom_key.split("|")[4]
        if isinstance(seen_keys, dict):
            primary_id = seen_keys[geom_key]
            detail = (
                f"duplicate of primary_record_id={primary_id} "
                f"for canonical structure {coord_occ_hash} in source {src}"
            )
        else:
            detail = f"duplicate canonical structure {coord_occ_hash} in source {src}"
        return CrystalReject(
            source=src,
            source_record_id=src_rec_id,
            formula_raw=formula_raw or rec.formula,
            reject_code="exact_upstream_duplicate",
            detail=detail,
            sha256=sha,
        )

    if isinstance(seen_keys, dict):
        seen_keys[id_key] = rec.record_id
        seen_keys[geom_key] = rec.record_id
    else:
        seen_keys.add(id_key)
        seen_keys.add(geom_key)
    return None


def _reject(raw: RawCrystalInput, code: str, detail: str, formula_fallback: str = "") -> tuple[None, CrystalReject]:
    return (
        None,
        CrystalReject(
            source=raw.source,
            source_record_id=raw.source_record_id,
            formula_raw=raw.formula_raw or formula_fallback,
            reject_code=code,
            detail=detail,
            sha256=raw.sha256,
        ),
    )


def validate_and_standardize(
    raw: RawCrystalInput,
    allow_local_unlicensed: bool = False,
    seen_keys: dict[str, str] | set[str] | None = None,
) -> tuple[StandardizedCrystal | None, CrystalReject | None]:
    """Execute Stage-1 9-code priority validation and Stage-2 978-symmetry primitive standardization."""
    # 1. unverified_license
    lic = (raw.license or "").strip()
    if lic.lower() in _UNVERIFIED_LICENSES and not allow_local_unlicensed:
        return _reject(raw, "unverified_license", f"unverified or missing license {raw.license!r}")

    # 2. unparseable_structure, 3. non_spd_lattice, 4. occupancy_overfull
    try:
        parsed = parse_raw_crystal(raw)
    except CrystalParseError as exc:
        return _reject(raw, exc.reject_code, exc.detail)

    # 5. interatomic_collision (pre-standardization check catches < symprec collisions before spglib)
    lat_parsed = np.asarray(parsed.lattice, dtype=np.float64)
    frac_parsed = np.asarray(parsed.frac_coords, dtype=np.float64)
    raw_min_dist = compute_pbc_min_dist_A(lat_parsed, frac_parsed)
    if raw_min_dist < 0.70:
        return _reject(
            raw,
            "interatomic_collision",
            f"min_dist_A={raw_min_dist:.4f} < 0.70 A",
            formula_fallback=parsed.formula,
        )

    # Stage-2 occupancy-aware spglib primitive standardization & Reynolds SPD(3)/torus projection
    sym = standardize_crystal_symmetry(parsed)
    min_dist_a = float(sym["min_dist_A"])
    if min_dist_a < 0.70:
        return _reject(
            raw,
            "interatomic_collision",
            f"standardized min_dist_A={min_dist_a:.4f} < 0.70 A",
            formula_fallback=parsed.formula,
        )

    # 6. density_out_of_bounds: rho = (sum_i o_i) / volume_A3 in [0.005, 0.35] A^-3
    volume_a3 = float(sym["volume_A3"])
    prim_site_occ: list[list[tuple[int, float]]] = sym["site_species_occ"]
    total_phys_atoms = sum(sum(p for z, p in occ if z >= 1) for occ in prim_site_occ)
    if volume_a3 <= 0.0:
        return _reject(raw, "non_spd_lattice", f"standardized volume_A3={volume_a3:.4f} <= 0", parsed.formula)
    rho = total_phys_atoms / volume_a3
    if rho < 0.005 or rho > 0.35:
        return _reject(
            raw,
            "density_out_of_bounds",
            f"atomic number density rho={rho:.5f} A^-3 outside [0.005, 0.35]",
            formula_fallback=parsed.formula,
        )

    # 7. dft_unconverged_or_outlier
    if raw.method == "dft":
        if not raw.dft_converged:
            return _reject(raw, "dft_unconverged_or_outlier", "upstream dft_converged is False", parsed.formula)
        if raw.e_tot_raw_eV_per_atom is not None and not math.isfinite(raw.e_tot_raw_eV_per_atom):
            return _reject(
                raw,
                "dft_unconverged_or_outlier",
                f"non-finite e_tot_raw_eV_per_atom={raw.e_tot_raw_eV_per_atom}",
                parsed.formula,
            )
        if raw.e_form_raw_eV_per_atom is not None:
            if not math.isfinite(raw.e_form_raw_eV_per_atom):
                return _reject(
                    raw,
                    "dft_unconverged_or_outlier",
                    f"non-finite e_form_raw_eV_per_atom={raw.e_form_raw_eV_per_atom}",
                    parsed.formula,
                )
            if abs(raw.e_form_raw_eV_per_atom) > 25.0:
                return _reject(
                    raw,
                    "dft_unconverged_or_outlier",
                    f"|e_form_raw_eV_per_atom|={abs(raw.e_form_raw_eV_per_atom):.4f} > 25.0 eV/atom",
                    parsed.formula,
                )

    # 8. organic_molecular_crystal (for mixed experimental sources like COD)
    if raw.filter_organic_molecular and is_organic_molecular_crystal(
        sym["lattice_prim"],
        sym["frac_coords"],
        prim_site_occ,
    ):
        return _reject(
            raw,
            "organic_molecular_crystal",
            "detected 0D covalent cluster containing C-H bonds",
            formula_fallback=parsed.formula,
        )

    # Recompute primitive-cell composition & disorder metrics (so conventional cells reduce e.g. Ti4C3.4 -> TiC0.85)
    prim_metrics = compute_composition_and_disorder_metrics(prim_site_occ)
    formula_key_6dp = str(prim_metrics["formula_key_6dp"])
    sg_number = int(sym["sg_number"])
    gram_6: tuple[float, float, float, float, float, float] = sym["gram_6"]
    frac_coords_prim: list[tuple[float, float, float]] = sym["frac_coords"]

    # Combine soft flags preserving insertion order
    merged_flags: list[str] = []
    for fl in (*parsed.flags, *sym["flags"]):
        if fl and fl not in merged_flags:
            merged_flags.append(fl)

    num_sites_prim = int(sym["num_sites_prim"])
    if num_sites_prim > 60 and "large_prim_cell_gt60" not in merged_flags:
        merged_flags.append("large_prim_cell_gt60")

    if raw.method == "dft":
        temp_out = parsed.temperature_K if parsed.temperature_K is not None else 0.0
        press_out = parsed.pressure_GPa if parsed.pressure_GPa is not None else 0.0
        tier = "tier1_equilibrium"
    else:
        temp_out = parsed.temperature_K
        press_out = parsed.pressure_GPa
        tier = "tier2_exp_disordered"

    record = StandardizedCrystal(
        record_id=make_record_id(raw.source, raw.source_record_id),
        source=raw.source,
        source_record_id=raw.source_record_id,
        upstream_commit_or_version=raw.upstream_commit_or_version,
        sha256=raw.sha256,
        doi=parsed.doi,
        license=raw.license,
        redistributable=raw.redistributable,
        method=raw.method,
        functional=raw.functional,
        temperature_K=temp_out,
        pressure_GPa=press_out,
        formula_raw=parsed.formula_raw,
        formula=prim_metrics["formula"],
        formula_key=prim_metrics["formula_key"],
        formula_key_6dp=formula_key_6dp,
        chemsys=prim_metrics["chemsys"],
        n_elements=int(prim_metrics["n_elements"]),
        is_stoichiometric=bool(prim_metrics["is_stoichiometric"]),
        has_substitutional_disorder=bool(prim_metrics["has_substitutional_disorder"]),
        has_vacancy_disorder=bool(prim_metrics["has_vacancy_disorder"]),
        num_sites_prim=num_sites_prim,
        gram_6=gram_6,
        volume_A3=volume_a3,
        min_dist_A=min_dist_a,
        sg_number=sg_number,
        bravais=str(sym["bravais"]),
        macro_pg=str(sym["macro_pg"]),
        wyckoff_signature=str(sym["wyckoff_signature"]),
        frac_coords=frac_coords_prim,
        orbit_ids=list(sym["orbit_ids"]),
        site_pg_ids=list(sym["site_pg_ids"]),
        wyckoff_dims=list(sym["wyckoff_dims"]),
        site_species_occ=prim_site_occ,
        min_site_total_occupancy=float(prim_metrics["min_site_total_occupancy"]),
        config_entropy_kB_per_site=float(prim_metrics["config_entropy_kB_per_site"]),
        structure_tier=tier,
        parent_structure_key=None,
        structure_key="",
        e_tot_raw_eV_per_atom=raw.e_tot_raw_eV_per_atom,
        e_form_raw_eV_per_atom=raw.e_form_raw_eV_per_atom,
        e_form_mp2020_cal_eV_per_atom=None,
        e_above_hull_mp2020_eV_per_atom=None,
        band_gap_eV=raw.band_gap_eV,
        mag_density=raw.mag_density,
        flags=";".join(merged_flags),
        split_id=0,
        sg_number_coarse=int(sym["sg_number_coarse"]),
    )

    # 9. exact_upstream_duplicate
    if seen_keys is not None:
        dup_rej = check_or_register_upstream_duplicate(
            record,
            seen_keys,
            source=raw.source,
            source_record_id=raw.source_record_id,
            formula_raw=raw.formula_raw,
            sha256=raw.sha256,
        )
        if dup_rej is not None:
            return (None, dup_rej)

    return (record, None)
