"""Tests for Stage 4 3D VCA topological deduplication and cross-source polymorph consensus."""

from __future__ import annotations

import math
import random
import time

import numpy as np
import pytest

from chemdb.crystal.consensus import (
    build_structure_consensus,
    select_canonical_representative,
)
from chemdb.crystal.dedup import (
    assign_polymorph_structure_keys,
    site_occ_l1,
    structures_match_vca,
)
from chemdb.crystal.types import StandardizedCrystal, make_record_id


def _gram6_from_lattice(mat: np.ndarray) -> tuple[tuple[float, float, float, float, float, float], float]:
    """Compute Voigt gram_6 = (G11, G22, G33, G23, G13, G12) and volume from row lattice matrix L."""
    g = mat @ mat.T
    gram_6 = (
        float(g[0, 0]),
        float(g[1, 1]),
        float(g[2, 2]),
        float(g[1, 2]),
        float(g[0, 2]),
        float(g[0, 1]),
    )
    vol = float(abs(np.linalg.det(mat)))
    return gram_6, vol


def _make_crystal(
    *,
    source: str = "mp2020",
    source_record_id: str = "mp-1",
    chemsys: str = "Cl-Na",
    formula_key_6dp: str = "Cl0.500000Na0.500000",
    lattice_mat: np.ndarray | None = None,
    frac_coords: list[tuple[float, float, float]] | None = None,
    site_species_occ: list[list[tuple[int, float]]] | None = None,
    sg_number: int = 225,
    sg_number_coarse: int = 1,
    wyckoff_signature: str = "1a_1b",
    orbit_ids: list[int] | None = None,
    is_stoichiometric: bool = True,
    structure_tier: str = "tier1_equilibrium",
    structure_key: str = "",
    doi: str | None = None,
    e_form_raw: float | None = -2.10,
    e_form_cal: float | None = -2.12,
    e_hull: float | None = 0.0,
) -> StandardizedCrystal:
    if lattice_mat is None:
        lattice_mat = np.diag([4.0, 4.0, 4.0])
    if frac_coords is None:
        frac_coords = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    if site_species_occ is None:
        site_species_occ = [[(11, 1.0)], [(17, 1.0)]]
    n_sites = len(frac_coords)
    if orbit_ids is None:
        orbit_ids = list(range(n_sites))
    gram_6, vol = _gram6_from_lattice(np.asarray(lattice_mat, dtype=np.float64))
    return StandardizedCrystal(
        record_id=make_record_id(source, source_record_id),
        source=source,
        source_record_id=source_record_id,
        upstream_commit_or_version="2026.01",
        sha256="0" * 64,
        doi=doi,
        license="CC-BY-4.0",
        redistributable=True,
        method="dft" if e_form_cal is not None or e_form_raw is not None else "exp_xrd",
        functional="PBE" if e_form_cal is not None or e_form_raw is not None else "exp",
        temperature_K=0.0,
        pressure_GPa=0.0,
        formula_raw=formula_key_6dp,
        formula=formula_key_6dp,
        formula_key=formula_key_6dp,
        formula_key_6dp=formula_key_6dp,
        chemsys=chemsys,
        n_elements=len(chemsys.split("-")),
        is_stoichiometric=is_stoichiometric,
        has_substitutional_disorder=not is_stoichiometric,
        has_vacancy_disorder=any(z == 0 for site in site_species_occ for z, _ in site),
        num_sites_prim=n_sites,
        gram_6=gram_6,
        volume_A3=vol,
        min_dist_A=1.8,
        sg_number=sg_number,
        bravais="cF",
        macro_pg="m-3m",
        wyckoff_signature=wyckoff_signature,
        frac_coords=frac_coords,
        orbit_ids=orbit_ids,
        site_pg_ids=[0] * n_sites,
        wyckoff_dims=[0] * n_sites,
        site_species_occ=site_species_occ,
        min_site_total_occupancy=1.0,
        config_entropy_kB_per_site=0.0,
        structure_tier=structure_tier,
        structure_key=structure_key,
        e_tot_raw_eV_per_atom=-4.5 if e_form_raw is not None else None,
        e_form_raw_eV_per_atom=e_form_raw,
        e_form_mp2020_cal_eV_per_atom=e_form_cal,
        e_above_hull_mp2020_eV_per_atom=e_hull,
        sg_number_coarse=sg_number_coarse,
    )


# ---------------------------------------------------------------------------
# 1. 119-D VCA Site Occupancy L1 Metric Tests
# ---------------------------------------------------------------------------


def test_site_occ_l1_ordered_and_disordered_simplex() -> None:
    assert site_occ_l1([(22, 1.0)], [(22, 1.0)]) == pytest.approx(0.0)
    assert site_occ_l1([(22, 1.0)], [(40, 1.0)]) == pytest.approx(2.0)

    # Ba0.70Sr0.30 vs Ba0.72Sr0.28 -> |0.70-0.72| + |0.30-0.28| = 0.04 <= 0.05
    occ_a = [(56, 0.70), (38, 0.30)]
    occ_b = [(56, 0.72), (38, 0.28)]
    assert site_occ_l1(occ_a, occ_b) == pytest.approx(0.04)

    # Ascending / unsorted input order invariance
    assert site_occ_l1([(38, 0.30), (56, 0.70)], occ_b) == pytest.approx(0.04)

    # Ba0.70Sr0.30 vs Ba0.50Sr0.50 -> 0.40
    assert site_occ_l1(occ_a, [(56, 0.50), (38, 0.50)]) == pytest.approx(0.40)

    # Explicit structural vacancy z=0: TiC0.85□0.15 vs TiC0.87□0.13 -> 0.04; vs full C -> 0.30
    assert site_occ_l1([(6, 0.85), (0, 0.15)], [(6, 0.87), (0, 0.13)]) == pytest.approx(0.04)
    assert site_occ_l1([(6, 0.85), (0, 0.15)], [(6, 1.0)]) == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# 2. Stage 4b structures_match_vca Geometric & VCA Matching Tests
# ---------------------------------------------------------------------------


def test_structures_match_vca_scale_origin_and_axis_permutation() -> None:
    # Orthorhombic cell with 3 distinct axes, scaled by 2.5% (PBE vs PBEsol), origin-shifted, and axis-permuted
    lat_a = np.diag([3.80, 4.10, 5.20])
    coords_a = [(0.0, 0.0, 0.0), (0.5, 0.25, 0.5), (0.0, 0.5, 0.12)]
    occ = [[(56, 1.0)], [(22, 1.0)], [(8, 1.0)]]

    # Permute axes (y, z, x) and scale by 1.025 + shift origin by (0.13, 0.77, 0.41) + tiny relaxation
    lat_b = np.diag([4.10 * 1.025, 5.20 * 1.025, 3.80 * 1.025])
    shift = np.array([0.13, 0.77, 0.41])
    coords_b = []
    for fx, fy, fz in coords_a:
        v = (np.array([fy, fz, fx]) + shift + np.array([0.002, -0.002, 0.001])) % 1.0
        coords_b.append((float(v[0]), float(v[1]), float(v[2])))
    # Shuffle site order in B (swap site 1 and 2)
    coords_b_shuffled = [coords_b[0], coords_b[2], coords_b[1]]
    occ_b_shuffled = [occ[0], occ[2], occ[1]]

    rec_a = _make_crystal(
        source="mp2020",
        source_record_id="mp-10",
        chemsys="Ba-O-Ti",
        formula_key_6dp="Ba0.333333O0.333333Ti0.333333",
        lattice_mat=lat_a,
        frac_coords=coords_a,
        site_species_occ=occ,
        sg_number=47,
    )
    rec_b = _make_crystal(
        source="alexandria",
        source_record_id="agm-10",
        chemsys="Ba-O-Ti",
        formula_key_6dp="Ba0.333333O0.333333Ti0.333333",
        lattice_mat=lat_b,
        frac_coords=coords_b_shuffled,
        site_species_occ=occ_b_shuffled,
        sg_number=47,
    )
    assert structures_match_vca(rec_a, rec_b) is True
    assert structures_match_vca(rec_b, rec_a) is True


def test_structures_match_vca_unimodular_shear_and_supercell_fallback() -> None:
    # Unimodular lattice shear M with det(M) = 1: L_b = M @ L_a, f_b = (f_a @ M^-1) % 1
    lat_a = np.array([[3.9, 0.0, 0.0], [0.2, 4.1, 0.0], [0.0, 0.0, 5.0]])
    f_a = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.25], [0.25, 0.75, 0.5]])
    occ = [[(11, 0.8), (19, 0.2)], [(22, 1.0)], [(8, 1.0)]]

    m_unimod = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    lat_sheared = m_unimod @ lat_a
    f_sheared = (f_a @ np.linalg.inv(m_unimod)) % 1.0

    rec_a = _make_crystal(
        source="mp2020",
        source_record_id="mp-shear-a",
        chemsys="K-Na-O-Ti",
        formula_key_6dp="K0.066667Na0.266667O0.333333Ti0.333333",
        lattice_mat=lat_a,
        frac_coords=[tuple(row) for row in f_a.tolist()],
        site_species_occ=occ,
        is_stoichiometric=False,
    )
    rec_sheared = _make_crystal(
        source="oqmd",
        source_record_id="oqmd-shear-b",
        chemsys="K-Na-O-Ti",
        formula_key_6dp="K0.066667Na0.266667O0.333333Ti0.333333",
        lattice_mat=lat_sheared,
        frac_coords=[tuple(row) for row in f_sheared.tolist()],
        site_species_occ=[[(11, 0.79), (19, 0.21)], [(22, 1.0)], [(8, 1.0)]],
        is_stoichiometric=False,
    )
    assert structures_match_vca(rec_a, rec_sheared) is True

    # Supercell doubling from symprec boundary: 2x1x1 doubled cell with slight coordinate perturbation
    lat_super = np.array([lat_a[0] * 2.0, lat_a[1], lat_a[2]])
    f_super: list[tuple[float, float, float]] = []
    occ_super: list[list[tuple[int, float]]] = []
    for idx, (fx, fy, fz) in enumerate(f_a.tolist()):
        dx = 0.008 if idx == 0 else 0.0
        f_super.append(((fx * 0.5 + dx) % 1.0, fy, fz))
        f_super.append(((fx * 0.5 + 0.5) % 1.0, fy, fz))
        occ_super.append(occ[idx])
        occ_super.append(occ[idx])

    rec_super = _make_crystal(
        source="cod",
        source_record_id="cod-super",
        chemsys="K-Na-O-Ti",
        formula_key_6dp="K0.066667Na0.266667O0.333333Ti0.333333",
        lattice_mat=lat_super,
        frac_coords=f_super,
        site_species_occ=occ_super,
        is_stoichiometric=False,
    )
    assert structures_match_vca(rec_a, rec_super) is True


    # Transitive occupancy chain within unimodular sheared cell:
    # Orthorhombic-like cell with well-separated axis lengths (3.5, 5.2, 7.8 -> ratios > 1.48 >> 1 + ltol) and 4 sites
    # where swapping site 0 (0,0,0) and site 1 (0.35, 0, 0) displaces sites 2 & 3 by > 0.50 normalized (> stol = 0.30).
    # Although 0.70 ~ 0.72 ~ 0.74 form a single connected cluster under L1 <= 0.05, the unique geometric bijection
    # maps site 0 (0.70) onto site 0 (0.74) with L1 = 0.08 > 0.05 -> must return False!
    lat_asym = np.array([[6.0, 0.0, 0.0], [0.2, 7.5, 0.0], [0.0, 0.0, 9.5]])
    lat_asym_sheared = m_unimod @ lat_asym
    f_asym = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.22, 0.0, 0.0], [0.0, 0.25, 0.0]])
    f_asym_sheared = (f_asym @ np.linalg.inv(m_unimod)) % 1.0
    occ_chain_a = [[(11, 0.70), (19, 0.30)], [(11, 0.72), (19, 0.28)], [(8, 1.0)], [(22, 1.0)]]
    occ_chain_b_bad = [[(11, 0.74), (19, 0.26)], [(11, 0.72), (19, 0.28)], [(8, 1.0)], [(22, 1.0)]]
    rec_chain_a = _make_crystal(
        source="cod",
        source_record_id="cod-chain-a",
        chemsys="K-Na-O-Ti",
        formula_key_6dp="K0.145000Na0.355000O0.250000Ti0.250000",
        lattice_mat=lat_asym,
        frac_coords=[tuple(row) for row in f_asym.tolist()],
        site_species_occ=occ_chain_a,
        is_stoichiometric=False,
    )
    rec_chain_b = _make_crystal(
        source="cod",
        source_record_id="cod-chain-b",
        chemsys="K-Na-O-Ti",
        formula_key_6dp="K0.145000Na0.355000O0.250000Ti0.250000",
        lattice_mat=lat_asym_sheared,
        frac_coords=[tuple(row) for row in f_asym_sheared.tolist()],
        site_species_occ=occ_chain_b_bad,
        is_stoichiometric=False,
    )
    assert structures_match_vca(rec_chain_a, rec_chain_b) is False


def test_structures_match_vca_distinguishes_doping_gradients_and_polymorphs() -> None:
    # Perovskite Ba_{1-x}Sr_xTiO3 at x=0.30, x=0.285 (match, L1=0.03), and x=0.50 (reject, L1=0.40)
    lat = np.diag([3.99, 3.99, 3.99])
    coords = [
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
    ]

    def _bst(sr_frac: float, rec_id: str) -> StandardizedCrystal:
        ba_frac = round(1.0 - sr_frac, 6)
        return _make_crystal(
            source="cod",
            source_record_id=rec_id,
            chemsys="Ba-O-Sr-Ti",
            formula_key_6dp=f"Ba{ba_frac / 5:.6f}O0.600000Sr{sr_frac / 5:.6f}Ti0.200000",
            lattice_mat=lat,
            frac_coords=coords,
            site_species_occ=[
                [(56, ba_frac), (38, sr_frac)],
                [(22, 1.0)],
                [(8, 1.0)],
                [(8, 1.0)],
                [(8, 1.0)],
            ],
            sg_number=221,
            orbit_ids=[0, 1, 2, 2, 2],
            is_stoichiometric=False,
        )

    bst_30 = _bst(0.30, "cod-1")
    bst_285 = _bst(0.285, "cod-2")
    bst_34 = _bst(0.34, "cod-3")  # L1 = |0.70-0.66| + |0.30-0.34| = 0.08 > 0.05
    bst_50 = _bst(0.50, "cod-4")

    assert structures_match_vca(bst_30, bst_285) is True
    assert structures_match_vca(bst_30, bst_34) is False
    assert structures_match_vca(bst_30, bst_50) is False

    # Distinct polymorph geometries: Rocksalt FCC primitive vs CsCl-type simple cubic
    fcc_lat = np.array([[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]])
    rocksalt = _make_crystal(
        source="mp2020",
        source_record_id="mp-nacl-rs",
        lattice_mat=fcc_lat,
        frac_coords=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        sg_number=225,
    )
    cscl = _make_crystal(
        source="mp2020",
        source_record_id="mp-nacl-cscl",
        lattice_mat=np.diag([3.50, 3.50, 3.50]),
        frac_coords=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        sg_number=221,
    )
    assert structures_match_vca(rocksalt, cscl) is False


# ---------------------------------------------------------------------------
# 3. Stage 4a Dual-Symprec Union-Find & Deterministic structure_key Collision Tests
# ---------------------------------------------------------------------------


def test_assign_polymorph_keys_dual_symprec_union_and_default_coarse_isolation() -> None:
    # Record A: ideal cubic Pm-3m (#221) perovskite
    coords = [
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
    ]
    occ = [[(38, 1.0)], [(22, 1.0)], [(8, 1.0)], [(8, 1.0)], [(8, 1.0)]]

    rec_cubic = _make_crystal(
        source="mp2020",
        source_record_id="mp-sto",
        chemsys="O-Sr-Ti",
        formula_key_6dp="O0.600000Sr0.200000Ti0.200000",
        lattice_mat=np.diag([3.905, 3.905, 3.905]),
        frac_coords=coords,
        site_species_occ=occ,
        sg_number=221,
        sg_number_coarse=1,  # left at dataclass default 1 -> must map effective coarse to 221
        orbit_ids=[0, 1, 2, 2, 2],
    )
    # Record B: slight 0.4% tetragonal distortion classified as P4/mmm (#123) at 1e-2, coarse=#221 at 5e-2
    rec_tet = _make_crystal(
        source="alexandria",
        source_record_id="agm-sto",
        chemsys="O-Sr-Ti",
        formula_key_6dp="O0.600000Sr0.200000Ti0.200000",
        lattice_mat=np.diag([3.900, 3.900, 3.916]),
        frac_coords=coords,
        site_species_occ=occ,
        sg_number=123,
        sg_number_coarse=221,
        orbit_ids=[0, 1, 2, 3, 3],
    )
    # Record C: distinct trigonal polymorph (#166) in same composition with default sg_number_coarse=1
    rec_trig = _make_crystal(
        source="wbm",
        source_record_id="wbm-sto-hex",
        chemsys="O-Sr-Ti",
        formula_key_6dp="O0.600000Sr0.200000Ti0.200000",
        lattice_mat=np.array([[5.5, 0.0, 0.0], [-2.75, 4.763, 0.0], [0.0, 0.0, 13.5]]),
        frac_coords=[
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.5),
            (0.33, 0.67, 0.25),
            (0.67, 0.33, 0.75),
            (0.5, 0.5, 0.0),
        ],
        site_species_occ=occ,
        sg_number=166,
        sg_number_coarse=1,
        orbit_ids=[0, 1, 2, 2, 3],
    )

    records = [rec_tet, rec_trig, rec_cubic]
    n_classes = assign_polymorph_structure_keys(records)
    assert n_classes == 2
    assert rec_cubic.structure_key.startswith("ck_")
    assert len(rec_cubic.structure_key) == 19
    assert rec_cubic.structure_key == rec_tet.structure_key
    assert rec_trig.structure_key != rec_cubic.structure_key


def test_distinct_polymorphs_same_sg_and_gram_never_collide_and_rebuild_deterministically() -> None:
    # Two distinct cubic crystals in the EXACT same (chemsys, formula_key_6dp, sg_number=221, num_sites_prim=7)
    # sharing the exact same cubic lattice matrix (identical normalized gram_6) and identical site occupancies,
    # differing solely in internal Wyckoff free coordinate x on 6e sites: x = 0.16 vs x = 0.36 (dist > 1.2 A >> stol).
    lat = np.diag([6.0, 6.0, 6.0])
    occ = [[(56, 1.0)]] + [[(6, 1.0)]] * 6

    def _coords_6e(x: float) -> list[tuple[float, float, float]]:
        return [
            (0.0, 0.0, 0.0),
            (x, 0.0, 0.0),
            (1.0 - x, 0.0, 0.0),
            (0.0, x, 0.0),
            (0.0, 1.0 - x, 0.0),
            (0.0, 0.0, x),
            (0.0, 0.0, 1.0 - x),
        ]

    poly1_mp = _make_crystal(
        source="mp2020",
        source_record_id="mp-bac6-a",
        chemsys="Ba-C",
        formula_key_6dp="Ba0.142857C0.857143",
        lattice_mat=lat,
        frac_coords=_coords_6e(0.16),
        site_species_occ=occ,
        sg_number=221,
        orbit_ids=[0, 1, 1, 1, 1, 1, 1],
    )
    poly1_oqmd = _make_crystal(
        source="oqmd",
        source_record_id="oqmd-bac6-a",
        chemsys="Ba-C",
        formula_key_6dp="Ba0.142857C0.857143",
        lattice_mat=lat * 1.01,
        frac_coords=_coords_6e(0.162),
        site_species_occ=occ,
        sg_number=221,
        orbit_ids=[0, 1, 1, 1, 1, 1, 1],
    )
    poly2_alex = _make_crystal(
        source="alexandria",
        source_record_id="agm-bac6-b",
        chemsys="Ba-C",
        formula_key_6dp="Ba0.142857C0.857143",
        lattice_mat=lat,
        frac_coords=_coords_6e(0.36),
        site_species_occ=occ,
        sg_number=221,
        orbit_ids=[0, 1, 1, 1, 1, 1, 1],
    )

    assert structures_match_vca(poly1_mp, poly2_alex) is False

    n_poly = assign_polymorph_structure_keys([poly2_alex, poly1_oqmd, poly1_mp])
    assert n_poly == 2
    key1 = poly1_mp.structure_key
    key2 = poly2_alex.structure_key
    assert key1 == poly1_oqmd.structure_key
    assert key1 != key2

    # Re-run on fresh copies in shuffled order -> must yield bit-for-bit identical structure_keys
    c_mp = _make_crystal(
        source="mp2020",
        source_record_id="mp-bac6-a",
        chemsys="Ba-C",
        formula_key_6dp="Ba0.142857C0.857143",
        lattice_mat=lat,
        frac_coords=_coords_6e(0.16),
        site_species_occ=occ,
        sg_number=221,
        orbit_ids=[0, 1, 1, 1, 1, 1, 1],
    )
    c_oqmd = _make_crystal(
        source="oqmd",
        source_record_id="oqmd-bac6-a",
        chemsys="Ba-C",
        formula_key_6dp="Ba0.142857C0.857143",
        lattice_mat=lat * 1.01,
        frac_coords=_coords_6e(0.162),
        site_species_occ=occ,
        sg_number=221,
        orbit_ids=[0, 1, 1, 1, 1, 1, 1],
    )
    c_alex = _make_crystal(
        source="alexandria",
        source_record_id="agm-bac6-b",
        chemsys="Ba-C",
        formula_key_6dp="Ba0.142857C0.857143",
        lattice_mat=lat,
        frac_coords=_coords_6e(0.36),
        site_species_occ=occ,
        sg_number=221,
        orbit_ids=[0, 1, 1, 1, 1, 1, 1],
    )
    assign_polymorph_structure_keys([c_mp, c_alex, c_oqmd])
    assert c_mp.structure_key == key1
    assert c_alex.structure_key == key2

    # Rebuilding a single crystal on its own with a different record_id but identical structure
    # must produce a deterministic ck_<16-hex> without needing record_id disambiguation
    solo_a = _make_crystal(source="mp2020", source_record_id="mp-solo-1")
    solo_b = _make_crystal(source="alexandria", source_record_id="agm-solo-999")
    assign_polymorph_structure_keys([solo_a])
    assign_polymorph_structure_keys([solo_b])
    assert solo_a.structure_key == solo_b.structure_key


# ---------------------------------------------------------------------------
# 4. Consensus Representative Selection, Aggregation & Conflict Exposure Tests
# ---------------------------------------------------------------------------


def test_select_canonical_representative_priority_and_tiebreakers() -> None:
    with pytest.raises(ValueError):
        select_canonical_representative([])

    r_oqmd = _make_crystal(source="oqmd", source_record_id="1", e_form_cal=-3.50)
    r_alex_hi = _make_crystal(source="alexandria", source_record_id="2", e_form_cal=-2.10)
    r_alex_lo = _make_crystal(source="alexandria", source_record_id="3", e_form_cal=-2.25)
    r_mp_hi = _make_crystal(source="mp2020", source_record_id="mp-9", e_form_cal=-2.05)
    r_mp_lo = _make_crystal(source="mp2020", source_record_id="mp-2", e_form_cal=-2.20)

    # mp2020 beats alexandria/oqmd even though oqmd has lower energy; within mp2020 lowest e_form_cal wins
    rep = select_canonical_representative([r_oqmd, r_alex_hi, r_mp_hi, r_alex_lo, r_mp_lo])
    assert rep.record_id == r_mp_lo.record_id

    # Fallback to e_form_raw when e_form_cal is None, and unknown sources ordered alphabetically after known ones
    u_z = _make_crystal(source="zzz_custom", source_record_id="1", e_form_cal=None, e_form_raw=-3.0)
    u_a1 = _make_crystal(source="aaa_custom", source_record_id="2", e_form_cal=None, e_form_raw=-1.5)
    u_a2 = _make_crystal(source="aaa_custom", source_record_id="1", e_form_cal=None, e_form_raw=-1.8)
    assert select_canonical_representative([u_z, u_a1, u_a2]).record_id == u_a2.record_id


def test_build_structure_consensus_guards_doi_normalization_and_conflicts() -> None:
    # Guard 1: tier3_trajectory forbidden
    bad_tier3 = _make_crystal(structure_tier="tier3_trajectory", structure_key="ck_0123456789abcdef")
    with pytest.raises(ValueError, match="tier3_trajectory"):
        build_structure_consensus([bad_tier3])

    # Guard 2: empty structure_key forbidden
    bad_empty_key = _make_crystal(structure_key="")
    with pytest.raises(ValueError, match="structure_key"):
        build_structure_consensus([bad_empty_key])

    # Group 1 (ck_aaa...): 3 DFT + 1 experimental record, energy span = 80 meV (> 50 meV) -> conflict_flag = True
    g1_mp = _make_crystal(
        source="mp2020",
        source_record_id="mp-100",
        structure_key="ck_1111111111111111",
        lattice_mat=np.diag([4.00, 4.00, 4.00]),
        e_form_cal=-2.000,
        e_hull=0.0,
        doi="https://doi.org/10.1103/PhysRevB.10.100",
        wyckoff_signature="1a_1b",
    )
    g1_alex = _make_crystal(
        source="alexandria",
        source_record_id="agm-200",
        structure_key="ck_1111111111111111",
        lattice_mat=np.diag([4.01, 4.01, 4.01]),
        e_form_cal=-2.080,  # 80 meV lower (e.g. AFM vs FM spin branch)
        e_hull=0.005,
        doi="10.1103/physrevb.10.100",  # duplicate after normalization!
    )
    g1_cod = _make_crystal(
        source="cod",
        source_record_id="9001234",
        structure_key="ck_1111111111111111",
        lattice_mat=np.diag([4.02, 4.02, 4.02]),
        e_form_cal=None,
        e_form_raw=None,
        e_hull=None,
        doi="10.1107/S0108270100001234",
    )

    # Group 2 (ck_222...): Experimental-only group (no DFT energies), peaceful volume span (1.5% <= 6%) -> False
    g2_cod1 = _make_crystal(
        source="cod",
        source_record_id="1001",
        structure_key="ck_2222222222222222",
        lattice_mat=np.diag([5.00, 5.00, 5.00]),
        e_form_cal=None,
        e_form_raw=None,
        e_hull=None,
        doi="",
    )
    g2_cod2 = _make_crystal(
        source="icsd_local",
        source_record_id="2002",
        structure_key="ck_2222222222222222",
        lattice_mat=np.diag([5.02, 5.02, 5.02]),
        e_form_cal=None,
        e_form_raw=None,
        e_hull=None,
        doi=None,
    )

    # Group 3 (ck_333...): Peaceful energy span (10 meV), but layered vdW volume span > 6% -> conflict_flag = True
    g3_mp = _make_crystal(
        source="mp2020",
        source_record_id="mp-vdw",
        structure_key="ck_3333333333333333",
        lattice_mat=np.diag([3.50, 3.50, 12.80]),
        e_form_cal=-1.200,
        e_hull=0.010,
    )
    g3_jarvis = _make_crystal(
        source="jarvis_dft",
        source_record_id="jv-vdw",
        structure_key="ck_3333333333333333",
        lattice_mat=np.diag([3.50, 3.50, 11.80]),  # ~8.1% volume difference
        e_form_cal=-1.210,
        e_hull=0.008,
    )

    rows = build_structure_consensus([g3_jarvis, g2_cod2, g1_cod, g1_alex, g3_mp, g2_cod1, g1_mp])
    assert [r["structure_key"] for r in rows] == [
        "ck_1111111111111111",
        "ck_2222222222222222",
        "ck_3333333333333333",
    ]

    r1, r2, r3 = rows
    assert r1["n_records"] == 3
    assert r1["n_sources"] == 3
    assert r1["sources"] == ["alexandria", "cod", "mp2020"]
    assert r1["source_record_ids"] == ["alexandria:agm-200", "cod:9001234", "mp2020:mp-100"]
    assert r1["n_dois"] == 2
    assert r1["dois"] == ["10.1103/physrevb.10.100", "10.1107/s0108270100001234"]
    assert r1["e_form_min"] == pytest.approx(-2.080)
    assert r1["e_form_max"] == pytest.approx(-2.000)
    assert r1["e_form_median"] == pytest.approx(-2.040)
    assert r1["e_form_span_meV"] == pytest.approx(80.0)
    assert r1["e_above_hull_min"] == pytest.approx(0.0)
    assert r1["conflict_flag"] is True
    assert r1["canonical_representative_id"] == g1_mp.record_id

    assert r2["e_form_min"] is None
    assert r2["e_form_max"] is None
    assert r2["e_form_median"] is None
    assert r2["e_form_span_meV"] is None
    assert r2["e_above_hull_min"] is None
    assert r2["n_dois"] == 0
    assert r2["dois"] == []
    assert r2["conflict_flag"] is False
    assert r2["canonical_representative_id"] == g2_cod1.record_id

    assert r3["e_form_span_meV"] == pytest.approx(10.0)
    assert r3["volume_span_pct"] > 6.0
    assert r3["conflict_flag"] is True
    assert r3["e_above_hull_min"] == pytest.approx(0.008)


# ---------------------------------------------------------------------------
# 5. Throughput Benchmark Test: 5,000 Records in < 2.0s
# ---------------------------------------------------------------------------


def test_throughput_5000_synthetic_records_under_2s() -> None:
    assert assign_polymorph_structure_keys([]) == 0
    assert build_structure_consensus([]) == []

    rng = random.Random(42)
    records: list[StandardizedCrystal] = []

    # 3,800 genuinely distinct singleton crystals (~76% singleton micro-buckets, matching million-scale distribution)
    for i in range(3800):
        z1 = (i % 65) + 3          # 3..67
        z2 = (i // 65) + 68        # 68..126 -> keep within 68..118 (65 * 51 = 3,315; add z3 offset for >3,315)
        z3 = 1 if i >= 3250 else 2
        z2_clamped = 68 + ((i // 65) % 50)
        chemsys = f"E{z3}-E{z1}-E{z2_clamped}"
        fkey = f"E{z3}0.200000E{z1}0.400000E{z2_clamped}0.400000"
        a = 3.6 + (i % 17) * 0.1
        records.append(
            _make_crystal(
                source="alexandria",
                source_record_id=f"agm-single-{i}",
                chemsys=chemsys,
                formula_key_6dp=fkey,
                lattice_mat=np.diag([a, a * 1.05, a * 1.12]),
                frac_coords=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5)],
                site_species_occ=[[(z3, 1.0)], [(z1, 1.0)], [(z2_clamped, 1.0)]],
                sg_number=(i % 230) + 1,
            )
        )

    # 400 distinct multi-source polymorph clusters x 3 cross-source replicas = 1,200 records (total 5,000)
    sources_cycle = ("mp2020", "alexandria", "oqmd")
    for c in range(400):
        z1 = (c % 40) + 11
        z2 = ((c // 40) % 30) + 52
        chemsys = f"X{z1}-Y{z2}"
        fkey = f"X{z1}0.500000Y{z2}0.500000"
        base_a = 3.8 + (c % 11) * 0.12
        sg = (c % 200) + 15
        for rep_idx, src in enumerate(sources_cycle):
            scale = 1.0 + rep_idx * 0.012
            shift = 0.25 * rep_idx
            records.append(
                _make_crystal(
                    source=src,
                    source_record_id=f"{src}-dup-{c}-{rep_idx}",
                    chemsys=chemsys,
                    formula_key_6dp=fkey,
                    lattice_mat=np.diag([base_a * scale, base_a * 1.08 * scale, base_a * 1.15 * scale]),
                    frac_coords=[
                        ((0.0 + shift) % 1.0, (0.0 + shift) % 1.0, 0.0),
                        ((0.5 + shift + 0.002 * rep_idx) % 1.0, (0.5 + shift) % 1.0, 0.5),
                    ],
                    site_species_occ=[[(z1, 1.0)], [(z2, 1.0)]],
                    sg_number=sg,
                    e_form_cal=-1.5 - 0.01 * rep_idx,
                )
            )

    rng.shuffle(records)
    assert len(records) == 5000

    t0 = time.perf_counter()
    n_unique = assign_polymorph_structure_keys(records)
    elapsed = time.perf_counter() - t0

    assert n_unique == 3800 + 400
    assert elapsed < 2.0, f"Deduplicating 5,000 crystals took {elapsed:.3f}s (expected < 2.0s)"
    assert not any(math.isnan(r.volume_A3) or not r.structure_key for r in records)


def test_high_multiplicity_sio2_bucket_300_records_15_polymorphs_under_0_5s() -> None:
    """Important #9: 300 SiO2 records in a single micro-bucket across 15 polymorphs group in < 0.5s."""
    rng = random.Random(2026)
    sources = ("mp2020", "alexandria", "oqmd", "cod", "mc3d")
    occ_base = [[(14, 1.0)], [(14, 1.0)], [(8, 1.0)], [(8, 1.0)], [(8, 1.0)], [(8, 1.0)]]
    base_coords = np.array(
        [
            [0.10, 0.20, 0.15],
            [0.60, 0.70, 0.65],
            [0.25, 0.45, 0.35],
            [0.75, 0.95, 0.85],
            [0.40, 0.15, 0.55],
            [0.90, 0.65, 0.05],
        ],
        dtype=np.float64,
    )
    m_unimod = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    m_unimod_inv = np.linalg.inv(m_unimod)

    # 15 genuinely distinct reduced 3D SiO2 unit-cell shapes across a 5 x 3 (c/a, b/a + angle) grid:
    # All 300 records share (chemsys="O-Si", formula_key_6dp="O0.666667Si0.333333", sg_number=14,
    # orbit_ids=[0,0,1,1,2,2]) so Stage 4a places all 300 records into ONE single micro-bucket of size m = 300!
    records: list[StandardizedCrystal] = []
    expected_poly_by_id: dict[str, int] = {}

    for p_idx in range(15):
        tier = p_idx // 3  # 0..4 -> c/a grows by 1.55^tier
        branch = p_idx % 3  # 0..2 -> orthorhombic rod, monoclinic plate (gamma=72 deg), triclinic (73, 73, 73 deg)
        c_scale = 4.60 * (1.58**tier)
        if branch == 0:
            # Rod-like orthorhombic: (3.8, 4.1, c_scale), angles (90, 90, 90)
            base_lat = np.diag([3.80, 4.10, c_scale])
        elif branch == 1:
            # Plate-like monoclinic: (3.3, c_scale, c_scale) with angle 72 deg (interior to Niggli domain)
            ang = math.radians(72.0)
            base_lat = np.array(
                [
                    [3.30, 0.0, 0.0],
                    [0.0, c_scale, 0.0],
                    [0.0, c_scale * math.cos(ang), c_scale * math.sin(ang)],
                ],
                dtype=np.float64,
            )
        else:
            # Triclinic / anisotropic with angle 73 deg and distinct (a, 1.52*a, c_scale) aspect ratio
            ang = math.radians(73.0)
            b_mid = 5.40 * (1.28**tier)
            base_lat = np.array(
                [
                    [3.60, 0.0, 0.0],
                    [3.60 * math.cos(ang), b_mid * math.sin(ang), 0.0],
                    [0.0, b_mid * math.cos(ang) * 0.5, c_scale],
                ],
                dtype=np.float64,
            )

        # Distinct internal Wyckoff motif per polymorph p_idx
        motif_offset = np.array(
            [
                [0.0, 0.023 * p_idx, 0.0],
                [0.0, -0.023 * p_idx, 0.0],
                [0.019 * p_idx, 0.0, 0.0],
                [-0.019 * p_idx, 0.0, 0.0],
                [0.0, 0.0, 0.017 * p_idx],
                [0.0, 0.0, -0.017 * p_idx],
            ],
            dtype=np.float64,
        )
        poly_coords = (base_coords + motif_offset) % 1.0
        for r_idx in range(20):
            src = sources[r_idx % len(sources)]
            srid = f"{src}-sio2-p{p_idx:02d}-r{r_idx:02d}"
            scale = 1.0 + (r_idx - 10) * 0.0015
            shift = np.array([0.07 * r_idx, 0.11 * r_idx, 0.05 * r_idx], dtype=np.float64)
            jitter = np.array(
                [[((i + r_idx) % 3 - 1) * 0.0008, ((i * 2 + r_idx) % 3 - 1) * 0.0008, 0.0] for i in range(6)],
                dtype=np.float64,
            )
            coords = (poly_coords + jitter + shift) % 1.0
            lat = base_lat * scale

            if r_idx == 19:
                # Include a unimodular-sheared replica per polymorph to ensure fallback path stays 100% intact
                lat = m_unimod @ lat
                coords = (coords @ m_unimod_inv) % 1.0
            elif r_idx % 4 == 2:
                # Axis permutation (b, c, a)
                lat = lat[(1, 2, 0), :]
                coords = coords[:, (1, 2, 0)]

            # Permute site listing order on odd replicas (preserving Si vs O occupancies)
            perm = [1, 0, 3, 2, 5, 4] if (r_idx % 2 == 1) else [0, 1, 2, 3, 4, 5]
            coords_list = [(float(coords[k, 0]), float(coords[k, 1]), float(coords[k, 2])) for k in perm]
            occ_list = [occ_base[k] for k in perm]

            rec = _make_crystal(
                source=src,
                source_record_id=srid,
                chemsys="O-Si",
                formula_key_6dp="O0.666667Si0.333333",
                lattice_mat=lat,
                frac_coords=coords_list,
                site_species_occ=occ_list,
                sg_number=14,
                sg_number_coarse=14,
                orbit_ids=[0, 0, 1, 1, 2, 2],
                e_form_cal=-3.05 + 0.01 * p_idx + 0.0002 * r_idx,
            )
            records.append(rec)
            expected_poly_by_id[rec.record_id] = p_idx

    rng.shuffle(records)
    assert len(records) == 300

    t0 = time.perf_counter()
    n_classes = assign_polymorph_structure_keys(records)
    elapsed = time.perf_counter() - t0

    assert n_classes == 15
    keys_by_poly: dict[int, set[str]] = {p: set() for p in range(15)}
    for rec in records:
        keys_by_poly[expected_poly_by_id[rec.record_id]].add(rec.structure_key)
    for p in range(15):
        assert len(keys_by_poly[p]) == 1, f"Polymorph {p} split across {keys_by_poly[p]}"
    assert len({next(iter(s)) for s in keys_by_poly.values()}) == 15
    assert elapsed < 0.5, f"300-record single-bucket SiO2 dedup took {elapsed:.3f}s (expected < 0.5s)"
