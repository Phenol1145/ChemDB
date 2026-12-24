"""Unit tests for Issue #2 [Crystal-Core]: parser, symmetry standardizer, and 9-code validator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chemdb.crystal.parser import CrystalParseError, parse_raw_crystal
from chemdb.crystal.symmetry import POINT_GROUPS_32, _quantize_virtual_species, standardize_crystal_symmetry
from chemdb.crystal.types import REJECT_CODES_ORDERED, RawCrystalInput, make_record_id
from chemdb.crystal.validate import (
    compute_upstream_dup_keys,
    is_organic_molecular_crystal,
    validate_and_standardize,
)


def _raw(
    payload: object,
    *,
    fmt: str = "cif",
    source: str = "mp2020",
    source_record_id: str = "mp-test-1",
    license_str: str = "CC-BY-4.0",
    redistributable: bool = True,
    method: str = "dft",
    functional: str = "PBE",
    formula_raw: str = "",
    doi: str | None = None,
    temperature_K: float | None = None,
    pressure_GPa: float | None = None,
    e_tot_raw_eV_per_atom: float | None = -7.5,
    e_form_raw_eV_per_atom: float | None = -3.2,
    dft_converged: bool = True,
    filter_organic_molecular: bool = False,
) -> RawCrystalInput:
    return RawCrystalInput(
        source=source,
        source_record_id=source_record_id,
        upstream_commit_or_version="v2026",
        sha256="a" * 64,
        license=license_str,
        redistributable=redistributable,
        method=method,
        functional=functional,
        format=fmt,
        payload=payload,
        formula_raw=formula_raw,
        doi=doi,
        temperature_K=temperature_K,
        pressure_GPa=pressure_GPa,
        e_tot_raw_eV_per_atom=e_tot_raw_eV_per_atom,
        e_form_raw_eV_per_atom=e_form_raw_eV_per_atom,
        dft_converged=dft_converged,
        filter_organic_molecular=filter_organic_molecular,
    )


PM3M_48_SYMOPS = [
    "x, y, z", "-x, -y, z", "-x, y, -z", "x, -y, -z",
    "z, x, y", "z, -x, -y", "-z, -x, y", "-z, x, -y",
    "y, z, x", "-y, z, -x", "y, -z, -x", "-y, -z, x",
    "y, x, -z", "-y, -x, -z", "y, -x, z", "-y, x, z",
    "x, z, -y", "-x, z, y", "-x, -z, -y", "x, -z, y",
    "z, y, -x", "z, -y, x", "-z, y, x", "-z, -y, -x",
    "-x, -y, -z", "x, y, -z", "x, -y, z", "-x, y, z",
    "-z, -x, -y", "-z, x, y", "z, x, -y", "z, -x, y",
    "-y, -z, -x", "y, -z, x", "-y, z, x", "y, z, -x",
    "-y, -x, z", "y, x, z", "-y, x, -z", "y, -x, -z",
    "-x, -z, y", "x, -z, -y", "x, z, y", "-x, z, -y",
    "-z, -y, x", "-z, y, -x", "z, -y, -x", "z, y, x",
]


def _symop_loop_str(ops: list[str]) -> str:
    lines = ["loop_", " _space_group_symop_operation_xyz"]
    for op in ops:
        lines.append(f"  '{op}'")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Parser tests: CIF (asymmetric symop expansion, oxidation states, D, split sites, vacancies)
# ---------------------------------------------------------------------------


def test_parse_cif_disordered_bst_with_48_symops_no_multiplicity_double_count() -> None:
    """Ba0.7Sr0.3TiO3 CIF with 48 Pm-3m symops: 1a split rows expand once each and merge; 3c expands to 3."""
    cif = f"""
data_BST
_symmetry_space_group_name_H-M   'P m -3 m'
_symmetry_Int_Tables_number      221
_cell_length_a                   3.947(2)
_cell_length_b                   3.947(2)
_cell_length_c                   3.947(2)
_cell_angle_alpha                90
_cell_angle_beta                 90
_cell_angle_gamma                90
_diffrn_ambient_temperature      298(2)
_diffrn_ambient_pressure         101.325(5)
_journal_paper_doi               'https://doi.org/10.1107/S1600576715021871'
{_symop_loop_str(PM3M_48_SYMOPS)}
loop_
 _atom_site_label
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Ba1  Ba2+  0.0000  0.0000  0.0000  0.700
  Sr1  Sr2+  0.0000  0.0000  0.0000  0.300
  Ti1  Ti4+  0.5000  0.5000  0.5000  1.000
  O1   O2-   0.5000  0.5000  0.0000  1.000
"""
    raw = _raw(
        cif,
        fmt="cif",
        source="cod",
        source_record_id="cod-1512124",
        method="exp_xrd",
        functional="exp",
        e_tot_raw_eV_per_atom=None,
        e_form_raw_eV_per_atom=None,
    )
    parsed = parse_raw_crystal(raw)
    assert len(parsed.frac_coords) == 5
    assert parsed.chemsys == "Ba-O-Sr-Ti"
    assert parsed.n_elements == 4
    assert parsed.is_stoichiometric is False
    assert parsed.has_substitutional_disorder is True
    assert parsed.has_vacancy_disorder is False
    assert parsed.min_site_total_occupancy == pytest.approx(1.0)
    assert "split_site_merged" in parsed.flags
    assert "ambient_temperature_missing" not in parsed.flags
    assert "missing_doi" not in parsed.flags
    assert parsed.temperature_K == pytest.approx(298.0)
    assert parsed.pressure_GPa == pytest.approx(101.325e-6)
    assert parsed.doi == "10.1107/s1600576715021871"

    # Find the A-site at (0, 0, 0): must be sorted by z descending [(56, 0.7), (38, 0.3)]
    a_sites = [
        occ
        for fc, occ in zip(parsed.frac_coords, parsed.site_species_occ, strict=True)
        if sum(fc) < 1e-4
    ]
    assert len(a_sites) == 1
    assert a_sites[0][0][0] == 56 and a_sites[0][0][1] == pytest.approx(0.7)
    assert a_sites[0][1][0] == 38 and a_sites[0][1][1] == pytest.approx(0.3)

    expected_s = -(0.7 * math.log(0.7) + 0.3 * math.log(0.3)) / 5.0
    assert parsed.config_entropy_kB_per_site == pytest.approx(expected_s, rel=1e-5)


def test_parse_cif_vacancy_tic085_and_missing_exp_metadata_flags() -> None:
    """Vacancy CIF TiC0.85 completes explicit vacancy (0, 0.15) and sets exp missing flags."""
    cif = """
data_TiC085
_cell_length_a   4.320
_cell_length_b   4.320
_cell_length_c   4.320
_cell_angle_alpha 90
_cell_angle_beta  90
_cell_angle_gamma 90
loop_
 _atom_site_label
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Ti1 Ti 0.0 0.0 0.0 1.0
  Ti2 Ti 0.0 0.5 0.5 1.0
  Ti3 Ti 0.5 0.0 0.5 1.0
  Ti4 Ti 0.5 0.5 0.0 1.0
  C1  C  0.5 0.0 0.0 0.85
  C2  C  0.0 0.5 0.0 0.85
  C3  C  0.0 0.0 0.5 0.85
  C4  C  0.5 0.5 0.5 0.85
"""
    raw = _raw(
        cif,
        fmt="cif",
        source="cod",
        source_record_id="cod-9008566",
        method="exp_neutron",
        functional="exp",
        e_tot_raw_eV_per_atom=None,
        e_form_raw_eV_per_atom=None,
    )
    parsed = parse_raw_crystal(raw)
    assert parsed.has_vacancy_disorder is True
    assert parsed.has_substitutional_disorder is False
    assert parsed.is_stoichiometric is False
    assert parsed.min_site_total_occupancy == pytest.approx(0.85)
    assert "ambient_temperature_missing" in parsed.flags
    assert "missing_doi" in parsed.flags

    # Standardize to primitive cell (8 sites -> 2 sites in Fm-3m cF)
    std, rej = validate_and_standardize(raw)
    assert rej is None
    assert std is not None
    assert std.sg_number == 225
    assert std.bravais == "cF"
    assert std.num_sites_prim == 2
    assert std.wyckoff_signature == "4a_4b"
    assert std.formula == "TiC0.85"
    assert std.structure_tier == "tier2_exp_disordered"
    c_sites = [occ for occ in std.site_species_occ if occ[0][0] == 6]
    assert len(c_sites) == 1
    assert c_sites[0] == [(6, pytest.approx(0.85)), (0, pytest.approx(0.15))]


def test_parse_deuterium_and_reject_dummy_symbols() -> None:
    """Deuterium D maps to Z=1, while X / Dummy / ? raise CrystalParseError('unparseable_structure')."""
    cif_d = """
data_LiD
_cell_length_a 4.08
_cell_length_b 4.08
_cell_length_c 4.08
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
  Li+ 0.0 0.0 0.0
  D-  0.5 0.5 0.5
"""
    parsed = parse_raw_crystal(_raw(cif_d))
    assert parsed.chemsys == "H-Li"
    assert sorted(occ[0][0] for occ in parsed.site_species_occ) == [1, 3]

    for bad_sym in ("X", "Dummy", "?"):
        bad_cif = cif_d.replace("D-", bad_sym)
        with pytest.raises(CrystalParseError) as exc_info:
            parse_raw_crystal(_raw(bad_cif))
        assert exc_info.value.reject_code == "unparseable_structure"


def test_parse_poscar_pmg_dict_and_lattice_sites() -> None:
    """POSCAR (Direct & Cartesian), pmg_dict (including ComputedStructureEntry), and lattice_sites."""
    poscar_direct = """SrTiO3 cubic
1.0
3.905 0.0 0.0
0.0 3.905 0.0
0.0 0.0 3.905
Sr Ti O
1 1 3
Direct
0.0 0.0 0.0
0.5 0.5 0.5
0.5 0.5 0.0
0.5 0.0 0.5
0.0 0.5 0.5
"""
    p_dir = parse_raw_crystal(_raw(poscar_direct, fmt="poscar"))
    assert p_dir.formula == "SrTiO3"
    assert p_dir.is_stoichiometric is True

    poscar_cart = """Si2
5.43
0.0 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
Si
2
Selective dynamics
Cartesian
0.0 0.0 0.0 T T T
0.25 0.25 0.25 T T T
"""
    p_cart = parse_raw_crystal(_raw(poscar_cart, fmt="poscar"))
    assert p_cart.formula == "Si"
    std_si, rej_si = validate_and_standardize(_raw(poscar_cart, fmt="poscar"))
    assert rej_si is None and std_si is not None
    assert std_si.sg_number == 227

    cse_payload = {
        "energy": -35.2,
        "structure": {
            "lattice": {"matrix": [[3.95, 0.0, 0.0], [0.0, 3.95, 0.0], [0.0, 0.0, 3.95]]},
            "sites": [
                {"species": [{"element": "Ba", "occu": 0.5}, {"element": "Sr", "occu": 0.5}], "abc": [0.0, 0.0, 0.0]},
                {"species": [{"element": "Ti", "occu": 1.0}], "abc": [0.5, 0.5, 0.5]},
                {"species": [{"element": "O", "occu": 1.0}], "abc": [0.5, 0.5, 0.0]},
                {"species": [{"element": "O", "occu": 1.0}], "abc": [0.5, 0.0, 0.5]},
                {"species": [{"element": "O", "occu": 1.0}], "abc": [0.0, 0.5, 0.5]},
            ],
        },
    }
    p_pmg = parse_raw_crystal(_raw(cse_payload, fmt="pmg_dict"))
    assert p_pmg.has_substitutional_disorder is True
    assert p_pmg.chemsys == "Ba-O-Sr-Ti"

    ls_payload = {
        "lattice": [[3.95, 0.0, 0.0], [0.0, 3.95, 0.0], [0.0, 0.0, 3.95]],
        "sites": [
            {"abc": [0.0, 0.0, 0.0], "species": {56: 0.703, 38: 0.300}},  # 1.003 -> renormalized!
            {"abc": [0.5, 0.5, 0.5], "species": {22: 1.0}},
            {"abc": [0.5, 0.5, 0.0], "species": {8: 1.0}},
            {"abc": [0.5, 0.0, 0.5], "species": {8: 1.0}},
            {"abc": [0.0, 0.5, 0.5], "species": {8: 1.0}},
        ],
    }
    p_ls = parse_raw_crystal(_raw(ls_payload, fmt="lattice_sites"))
    assert "occupancy_renormalized" in p_ls.flags
    assert sum(occ for _, occ in p_ls.site_species_occ[0]) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Symmetry tests: Hexagonal #194, Rhombohedral #166, Torus projection, Subgroup demotion
# ---------------------------------------------------------------------------


def test_symmetry_hexagonal_194_and_rhombohedral_166_reynolds_gram() -> None:
    """Reynolds Gram projection must preserve gamma=120° (G12 = -0.5 a^2) in #194 and rhombohedral metric in #166."""
    # Hexagonal hcp Mg (#194, P6_3/mmc)
    a, c = 3.20, 5.20
    lat_hex = [[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]]
    raw_hex = _raw(
        {
            "lattice": lat_hex,
            "sites": [
                {"abc": [1.0 / 3.0, 2.0 / 3.0, 0.25], "species": {12: 1.0}},
                {"abc": [2.0 / 3.0, 1.0 / 3.0, 0.75], "species": {12: 1.0}},
            ],
        },
        fmt="lattice_sites",
    )
    parsed_hex = parse_raw_crystal(raw_hex)
    sym_hex = standardize_crystal_symmetry(parsed_hex)
    assert sym_hex["sg_number"] == 194
    assert sym_hex["bravais"] == "hP"
    assert sym_hex["macro_pg"] == "6/mmm"
    g11, g22, g33, g23, g13, g12 = sym_hex["gram_6"]
    assert g11 == pytest.approx(a * a, rel=1e-5)
    assert g22 == pytest.approx(a * a, rel=1e-5)
    assert g33 == pytest.approx(c * c, rel=1e-5)
    assert g12 == pytest.approx(-0.5 * a * a, rel=1e-5)
    assert abs(g23) < 1e-6 and abs(g13) < 1e-6
    assert all(0 <= pid < len(POINT_GROUPS_32) for pid in sym_hex["site_pg_ids"])
    assert sym_hex["wyckoff_dims"] == [0, 0]

    # Rhombohedral #166 (R-3m) in hexagonal 3-atom cell -> 1-atom hR primitive cell (c/a != sqrt(6) so not FCC #225)
    a_r, c_r = 3.05, 9.50
    lat_rh = [[a_r, 0.0, 0.0], [-0.5 * a_r, 0.5 * math.sqrt(3.0) * a_r, 0.0], [0.0, 0.0, c_r]]
    raw_rh = _raw(
        {
            "lattice": lat_rh,
            "sites": [
                {"abc": [0.0, 0.0, 0.0], "species": {83: 1.0}},
                {"abc": [2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], "species": {83: 1.0}},
                {"abc": [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], "species": {83: 1.0}},
            ],
        },
        fmt="lattice_sites",
    )
    std_rh, rej_rh = validate_and_standardize(raw_rh)
    assert rej_rh is None and std_rh is not None
    assert std_rh.sg_number == 166
    assert std_rh.bravais == "hR"
    assert std_rh.num_sites_prim == 1
    rg11, rg22, rg33, rg23, rg13, rg12 = std_rh.gram_6
    assert rg11 == pytest.approx(rg22, rel=1e-5)
    assert rg22 == pytest.approx(rg33, rel=1e-5)
    assert rg23 == pytest.approx(rg13, rel=1e-5)
    assert rg13 == pytest.approx(rg12, rel=1e-5)
    # 1-atom cell min_dist_A must be finite shortest periodic self-image distance (> 0.70 A, NOT 1e9!)
    assert 2.5 < std_rh.min_dist_A < 4.5


def test_symmetry_subgroup_demotion_pm3m_to_p4mmm() -> None:
    """CIF declaring Pm-3m (#221) with local unequal O occupancies on 3c demotes to P4/mmm (#123)."""
    cif = """
data_DemotedPerovskite
_symmetry_space_group_name_H-M   'P m -3 m'
_symmetry_Int_Tables_number      221
_cell_length_a   3.95
_cell_length_b   3.95
_cell_length_c   3.95
_cell_angle_alpha 90
_cell_angle_beta  90
_cell_angle_gamma 90
_diffrn_ambient_temperature 300
_journal_paper_doi '10.1103/PhysRevB.100.014101'
loop_
 _symmetry_equiv_pos_as_xyz
  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Sr  0.0005  0.9995  0.000  1.0
  Ti  0.500  0.500  0.500  1.0
  O   0.500  0.500  0.000  1.0
  O   0.500  0.000  0.500  0.6
  O   0.000  0.500  0.500  0.6
"""
    raw = _raw(
        cif,
        fmt="cif",
        source="cod",
        source_record_id="cod-demote-1",
        method="exp_xrd",
        functional="exp",
        e_tot_raw_eV_per_atom=None,
        e_form_raw_eV_per_atom=None,
    )
    std, rej = validate_and_standardize(raw)
    assert rej is None and std is not None
    assert std.sg_number == 123
    assert std.bravais == "tP"
    assert std.macro_pg == "4/mmm"
    assert "subgroup_symmetry_demoted" in std.flags.split(";")
    # Sr noisy (0.0005, 0.9995, 0.0) across 0/1 torus wrap must project cleanly onto 0D Wyckoff anchor
    for fc, wdim in zip(std.frac_coords, std.wyckoff_dims, strict=True):
        assert wdim == 0
        for coord in fc:
            assert min(abs(coord), abs(coord - 0.5)) < 1e-6


# ---------------------------------------------------------------------------
# 3. Organic molecular crystal 0D C-H topological filter tests
# ---------------------------------------------------------------------------


def test_is_organic_molecular_crystal_0d_vs_inorganic_and_3d_framework() -> None:
    """0D molecular crystal with C-H (methane/benzene) -> True; LiBH4, CaCO3, and 1D/3D C-H polymers -> False."""
    # 0D molecular benzene ring in a 10x10x10 box
    lat_box = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    benzene_sites = []
    r_cc, r_ch = 1.39, 2.47  # C at 1.39 A from center, H at 2.47 A (C-H = 1.08 A)
    for k in range(6):
        theta = k * math.pi / 3.0
        cx = 5.0 + r_cc * math.cos(theta)
        cy = 5.0 + r_cc * math.sin(theta)
        hx = 5.0 + r_ch * math.cos(theta)
        hy = 5.0 + r_ch * math.sin(theta)
        benzene_sites.append(([cx / 10.0, cy / 10.0, 0.5], [(6, 1.0)]))
        benzene_sites.append(([hx / 10.0, hy / 10.0, 0.5], [(1, 1.0)]))
    assert is_organic_molecular_crystal(
        lat_box,
        [s[0] for s in benzene_sites],
        [s[1] for s in benzene_sites],
    ) is True

    # Inorganic hydride LiBH4 (B-H ~ 1.22 A, NO C-H bonds) -> False
    libh4_frac = [
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.5 + 0.12, 0.5 + 0.12, 0.5 + 0.12),
        (0.5 + 0.12, 0.5 - 0.12, 0.5 - 0.12),
        (0.5 - 0.12, 0.5 + 0.12, 0.5 - 0.12),
        (0.5 - 0.12, 0.5 - 0.12, 0.5 + 0.12),
    ]
    libh4_occ = [[(3, 1.0)], [(5, 1.0)], [(1, 1.0)], [(1, 1.0)], [(1, 1.0)], [(1, 1.0)]]
    assert is_organic_molecular_crystal([[5.8, 0, 0], [0, 5.8, 0], [0, 0, 5.8]], libh4_frac, libh4_occ) is False

    # Inorganic carbonate CaCO3 (has C, no H) -> False
    caco3_frac = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.72, 0.5), (0.72, 0.5, 0.5), (0.28, 0.28, 0.5)]
    caco3_occ = [[(20, 1.0)], [(6, 1.0)], [(8, 1.0)], [(8, 1.0)], [(8, 1.0)]]
    assert is_organic_molecular_crystal([[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]], caco3_frac, caco3_occ) is False

    # 1D infinite polyacetylene chain along a-axis (a = 2.50 A, two C atoms bonded across PBC + H) -> False!
    lat_1d = [[2.50, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]
    # C0 at x=0.0, C1 at x=0.5 (C0-C1 = 1.25 A inside cell AND 1.25 A across x=1.0 boundary -> 1D percolating!)
    chain_frac = [(0.0, 0.5, 0.5), (0.5, 0.5, 0.5), (0.0, 0.635, 0.5), (0.5, 0.365, 0.5)]
    chain_occ = [[(6, 1.0)], [(6, 1.0)], [(1, 1.0)], [(1, 1.0)]]
    assert is_organic_molecular_crystal(lat_1d, chain_frac, chain_occ) is False


# ---------------------------------------------------------------------------
# 4. All 9 Stage-1 Reject Codes in Strict Priority Order
# ---------------------------------------------------------------------------


def test_all_9_reject_codes_and_priority_order() -> None:
    """Trigger every one of the 9 REJECT_CODES_ORDERED and verify priority ordering."""
    triggered: list[str] = []

    # 1. unverified_license (even if payload is garbage, license check #1 wins!)
    std, rej = validate_and_standardize(_raw("BROKEN_CIF", license_str="unknown"))
    assert std is None and rej is not None and rej.reject_code == "unverified_license"
    triggered.append(rej.reject_code)
    # allow_local_unlicensed=True moves past #1 to #2 unparseable_structure
    std2, rej2 = validate_and_standardize(_raw("BROKEN_CIF", license_str="unknown"), allow_local_unlicensed=True)
    assert std2 is None and rej2 is not None and rej2.reject_code == "unparseable_structure"
    triggered.append(rej2.reject_code)

    # 3. non_spd_lattice (det(G) <= 1.0 AND ill-conditioned cond(G) > 1e4)
    tiny_lat = {"lattice": [[0.8, 0, 0], [0, 0.8, 0], [0, 0, 0.8]], "sites": [{"abc": [0, 0, 0], "species": {14: 1.0}}]}
    _, rej3a = validate_and_standardize(_raw(tiny_lat, fmt="lattice_sites"))
    assert rej3a is not None and rej3a.reject_code == "non_spd_lattice"
    sheared_lat = {
        "lattice": [[10.0, 0.0, 0.0], [9.999, 0.04, 0.0], [0.0, 0.0, 10.0]],
        "sites": [{"abc": [0.0, 0.0, 0.0], "species": {14: 1.0}}],
    }
    _, rej3b = validate_and_standardize(_raw(sheared_lat, fmt="lattice_sites"))
    assert rej3b is not None and rej3b.reject_code == "non_spd_lattice"
    triggered.append(rej3a.reject_code)

    # 4. occupancy_overfull (sum > 1.005 or negative < -1e-4)
    overfull = {
        "lattice": [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]],
        "sites": [{"abc": [0.0, 0.0, 0.0], "species": {56: 0.7, 38: 0.35}}],
    }
    _, rej4 = validate_and_standardize(_raw(overfull, fmt="lattice_sites"))
    assert rej4 is not None and rej4.reject_code == "occupancy_overfull"
    triggered.append(rej4.reject_code)

    # 5. interatomic_collision (two distinct sites 0.40 A apart, AND 1-atom collapsed vector 0.60 A with V > 1.0)
    collision = {
        "lattice": [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]],
        "sites": [
            {"abc": [0.0, 0.0, 0.0], "species": {11: 1.0}},
            {"abc": [0.10, 0.0, 0.0], "species": {17: 1.0}},  # 0.40 A < 0.70 A
        ],
    }
    _, rej5a = validate_and_standardize(_raw(collision, fmt="lattice_sites"))
    assert rej5a is not None and rej5a.reject_code == "interatomic_collision"
    self_collision = {
        "lattice": [[0.60, 0, 0], [0, 2.0, 0], [0, 0, 2.0]],  # V = 2.4 > 1.0, cond(G) < 12, self-dist = 0.60 < 0.70
        "sites": [{"abc": [0.0, 0.0, 0.0], "species": {29: 1.0}}],
    }
    _, rej5b = validate_and_standardize(_raw(self_collision, fmt="lattice_sites"))
    assert rej5b is not None and rej5b.reject_code == "interatomic_collision"
    triggered.append(rej5a.reject_code)

    # 6. density_out_of_bounds (rho < 0.005 vacuum box and rho > 0.35 ultra-dense)
    low_rho = {
        "lattice": [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],  # 1 atom / 1000 A^3 = 0.001 < 0.005
        "sites": [{"abc": [0.0, 0.0, 0.0], "species": {14: 1.0}}],
    }
    _, rej6a = validate_and_standardize(_raw(low_rho, fmt="lattice_sites"))
    assert rej6a is not None and rej6a.reject_code == "density_out_of_bounds"
    # 4 atoms in 8 A^3 (FCC a=2.0, min_dist=1.414) -> rho=0.50 > 0.35
    high_rho = {
        "lattice": [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]],
        "sites": [
            {"abc": [0.0, 0.0, 0.0], "species": {6: 1.0}},
            {"abc": [0.0, 0.5, 0.5], "species": {6: 1.0}},
            {"abc": [0.5, 0.0, 0.5], "species": {6: 1.0}},
            {"abc": [0.5, 0.5, 0.0], "species": {6: 1.0}},
        ],
    }
    _, rej6b = validate_and_standardize(_raw(high_rho, fmt="lattice_sites"))
    assert rej6b is not None and rej6b.reject_code == "density_out_of_bounds"
    triggered.append(rej6a.reject_code)

    # 7. dft_unconverged_or_outlier
    valid_nacl = {
        "lattice": [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]],
        "sites": [
            {"abc": [0.0, 0.0, 0.0], "species": {11: 1.0}},
            {"abc": [0.5, 0.5, 0.5], "species": {17: 1.0}},
        ],
    }
    _, rej7a = validate_and_standardize(_raw(valid_nacl, fmt="lattice_sites", dft_converged=False))
    assert rej7a is not None and rej7a.reject_code == "dft_unconverged_or_outlier"
    _, rej7b = validate_and_standardize(_raw(valid_nacl, fmt="lattice_sites", e_form_raw_eV_per_atom=-28.5))
    assert rej7b is not None and rej7b.reject_code == "dft_unconverged_or_outlier"
    _, rej7c = validate_and_standardize(_raw(valid_nacl, fmt="lattice_sites", e_tot_raw_eV_per_atom=float("nan")))
    assert rej7c is not None and rej7c.reject_code == "dft_unconverged_or_outlier"
    triggered.append(rej7a.reject_code)

    # 8. organic_molecular_crystal (CH4 molecule in 6x6x6 box: 5 atoms / 216 A^3 = 0.0231 A^-3 in [0.005, 0.35])
    d_ch = 0.63 / 6.0  # (0.63, 0.63, 0.63) -> bond length sqrt(3)*0.63 = 1.091 A
    ch4_crystal = {
        "lattice": [[6.0, 0, 0], [0, 6.0, 0], [0, 0, 6.0]],
        "sites": [
            {"abc": [0.5, 0.5, 0.5], "species": {6: 1.0}},
            {"abc": [0.5 + d_ch, 0.5 + d_ch, 0.5 + d_ch], "species": {1: 1.0}},
            {"abc": [0.5 + d_ch, 0.5 - d_ch, 0.5 - d_ch], "species": {1: 1.0}},
            {"abc": [0.5 - d_ch, 0.5 + d_ch, 0.5 - d_ch], "species": {1: 1.0}},
            {"abc": [0.5 - d_ch, 0.5 - d_ch, 0.5 + d_ch], "species": {1: 1.0}},
        ],
    }
    _, rej8 = validate_and_standardize(
        _raw(
            ch4_crystal,
            fmt="lattice_sites",
            source="cod",
            method="exp_xrd",
            functional="exp",
            e_tot_raw_eV_per_atom=None,
            e_form_raw_eV_per_atom=None,
            filter_organic_molecular=True,
        )
    )
    assert rej8 is not None and rej8.reject_code == "organic_molecular_crystal"
    triggered.append(rej8.reject_code)

    # 9. exact_upstream_duplicate (both duplicate record_id and duplicate geometry+energy)
    seen: set[str] = set()
    ok1, r1 = validate_and_standardize(_raw(valid_nacl, fmt="lattice_sites", source_record_id="mp-1"), seen_keys=seen)
    assert ok1 is not None and r1 is None
    _, rej9a = validate_and_standardize(_raw(valid_nacl, fmt="lattice_sites", source_record_id="mp-1"), seen_keys=seen)
    assert rej9a is not None and rej9a.reject_code == "exact_upstream_duplicate"
    _, rej9b = validate_and_standardize(_raw(valid_nacl, fmt="lattice_sites", source_record_id="mp-2"), seen_keys=seen)
    assert rej9b is not None and rej9b.reject_code == "exact_upstream_duplicate"
    triggered.append(rej9a.reject_code)

    assert tuple(triggered) == REJECT_CODES_ORDERED


def test_large_prim_cell_gt60_soft_flag() -> None:
    """P1 primitive cell with > 60 inequivalent sites gets soft flag 'large_prim_cell_gt60'."""
    rng = np.random.default_rng(42)
    # 4 x 4 x 4 = 64 grid sites in 12 x 12 x 12 box (spacing ~3.0 A, V = 1728 A^3, rho = 64/1728 = 0.037 A^-3)
    sites = []
    idx = 0
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                jitter = rng.uniform(-0.01, 0.01, size=3)
                abc = [((ix + 0.5) / 4.0 + float(jitter[0])) % 1.0,
                       ((iy + 0.5) / 4.0 + float(jitter[1])) % 1.0,
                       ((iz + 0.5) / 4.0 + float(jitter[2])) % 1.0]
                z = 14 if idx % 2 == 0 else 8
                sites.append({"abc": abc, "species": {z: 1.0}})
                idx += 1
    raw = _raw({"lattice": [[12.0, 0, 0], [0, 12.0, 0], [0, 0, 12.0]], "sites": sites}, fmt="lattice_sites")
    std, rej = validate_and_standardize(raw)
    assert rej is None and std is not None
    assert std.num_sites_prim == 64
    assert "large_prim_cell_gt60" in std.flags.split(";")


def test_monoclinic_and_rutile_1d_wyckoff_and_multiline_doi() -> None:
    """Verify monoclinic G13 preservation, Rutile 1D 4f Wyckoff projection, and CIF multiline DOI parsing."""
    # Rutile TiO2 (#136, P4_2/mnm) with slight noise off the (x, x, 0) 4f diagonal
    a_t, c_t = 4.594, 2.959
    rutile = {
        "lattice": [[a_t, 0.0, 0.0], [0.0, a_t, 0.0], [0.0, 0.0, c_t]],
        "sites": [
            {"abc": [0.0, 0.0, 0.0], "species": {22: 1.0}},
            {"abc": [0.5, 0.5, 0.5], "species": {22: 1.0}},
            {"abc": [0.3048, 0.3052, 0.9998], "species": {8: 1.0}},
            {"abc": [0.6951, 0.6949, 0.0002], "species": {8: 1.0}},
            {"abc": [0.8051, 0.1949, 0.5001], "species": {8: 1.0}},
            {"abc": [0.1948, 0.8052, 0.4999], "species": {8: 1.0}},
        ],
    }
    std_rut, rej_rut = validate_and_standardize(_raw(rutile, fmt="lattice_sites"))
    assert rej_rut is None and std_rut is not None
    assert std_rut.sg_number == 136
    assert std_rut.bravais == "tP"
    assert std_rut.wyckoff_signature == "2a_4f"
    assert sorted(std_rut.wyckoff_dims) == [0, 0, 1, 1, 1, 1]

    # Monoclinic C2/m (#12, beta = 110 deg -> non-zero G13 preserved by Reynolds projector!) + multiline DOI
    cif_mono = """
data_MonoTest
_cell_length_a   5.20
_cell_length_b   3.10
_cell_length_c   4.80
_cell_angle_alpha 90
_cell_angle_beta  110.0
_cell_angle_gamma 90
_diffrn_ambient_temperature '150 K'
_publ_section_references
;
Smith et al., J. Solid State Chem. (2022), DOI: 10.1016/j.jssc.2022.123456.
;
loop_
 _atom_site_label
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
  Cu1 0.0 0.0 0.0
  O1  0.25 0.5 0.25
  O2  0.75 0.5 0.75
"""
    std_m, rej_m = validate_and_standardize(
        _raw(
            cif_mono,
            fmt="cif",
            source="cod",
            method="exp_xrd",
            functional="exp",
            e_tot_raw_eV_per_atom=None,
            e_form_raw_eV_per_atom=None,
        )
    )
    assert rej_m is None and std_m is not None
    assert std_m.bravais in ("mP", "mS")
    assert std_m.temperature_K == pytest.approx(150.0)
    assert std_m.doi == "10.1016/j.jssc.2022.123456"
    # Monoclinic unique-axis b requires G23 == G12 == 0 and non-zero G13!
    _, _, _, g23, g13, g12 = std_m.gram_6
    assert abs(g23) < 1e-6 and abs(g12) < 1e-6
    assert abs(g13) > 1.0


# ---------------------------------------------------------------------------
# 5. Senior Code Review Regression Tests (#6, #7, #11)
# ---------------------------------------------------------------------------


P63MMC_24_SYMOPS = [
    "x, y, z",
    "-y, x-y, z",
    "-x+y, -x, z",
    "-x, -y, z+1/2",
    "y, -x+y, z+1/2",
    "x-y, x, z+1/2",
    "y, x, -z",
    "x-y, -y, -z",
    "-x, -x+y, -z",
    "-y, -x, -z+1/2",
    "-x+y, y, -z+1/2",
    "x, x-y, -z+1/2",
    "-x, -y, -z",
    "y, -x+y, -z",
    "x-y, x, -z",
    "x, y, -z+1/2",
    "-y, x-y, -z+1/2",
    "-x+y, -x, -z+1/2",
    "-y, -x, z",
    "-x+y, y, z",
    "x, x-y, z",
    "y, x, z+1/2",
    "x-y, -y, z+1/2",
    "-x, -x+y, z+1/2",
]


def test_symmetry_perturbed_centered_cells_no_supergroup_coset_drop() -> None:
    """Important #6: Perturbed tI (#139, #141) and mS (#12) cells must never leak centered 2x non-primitive cells."""
    import spglib

    # 1. Perturbed I4/mmm (#139) conventional cell
    a139, c139 = 4.0, 10.0
    lat139 = [[a139, 0.0, 0.0], [0.0, a139, 0.0], [0.0, 0.0, c139]]
    sites139 = [
        {"abc": [0.0, 0.0, 0.0], "species": {22: 1.0}},
        {"abc": [0.5, 0.5, 0.5], "species": {22: 1.0}},
        {"abc": [0.0, 0.0, 0.20], "species": {8: 1.0}},
        {"abc": [0.0, 0.0, 0.80], "species": {8: 1.0}},
        {"abc": [0.5, 0.5, 0.70], "species": {8: 1.0}},
        {"abc": [0.5, 0.5, 0.30], "species": {8: 1.0}},
    ]

    # 2. Perturbed I4_1/amd (#141, Anatase) conventional cell
    a141, c141, u141 = 3.785, 9.514, 0.208
    lat141 = [[a141, 0.0, 0.0], [0.0, a141, 0.0], [0.0, 0.0, c141]]
    ti141 = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.25], [0.5, 0.5, 0.5], [0.5, 0.0, 0.75]]
    o141_half = [
        [0.0, 0.0, u141],
        [0.0, 0.5, u141 + 0.25],
        [0.5, 0.0, 0.75 - u141],
        [0.5, 0.5, 0.5 - u141],
    ]
    o141 = o141_half + [[(x + 0.5) % 1.0, (y + 0.5) % 1.0, (z + 0.5) % 1.0] for x, y, z in o141_half]
    sites141 = [{"abc": p, "species": {22: 1.0}} for p in ti141] + [{"abc": p, "species": {8: 1.0}} for p in o141]

    # 3. Perturbed C2/m (#12) conventional cell
    a12, b12, c12, beta12 = 5.2, 3.1, 4.8, math.radians(110.0)
    lat12 = [[a12, 0.0, 0.0], [0.0, b12, 0.0], [c12 * math.cos(beta12), 0.0, c12 * math.sin(beta12)]]
    sites12 = [
        {"abc": [0.0, 0.0, 0.0], "species": {29: 1.0}},
        {"abc": [0.5, 0.5, 0.0], "species": {29: 1.0}},
        {"abc": [0.25, 0.0, 0.20], "species": {8: 1.0}},
        {"abc": [0.75, 0.0, 0.80], "species": {8: 1.0}},
        {"abc": [0.75, 0.5, 0.20], "species": {8: 1.0}},
        {"abc": [0.25, 0.5, 0.80], "species": {8: 1.0}},
    ]

    rng = np.random.default_rng(123)
    for expected_sg_small, base_lat, base_sites in (
        (139, lat139, sites139),
        (141, lat141, sites141),
        (12, lat12, sites12),
    ):
        for trial in range(45):
            # Trial 0 uses small noise (must recover exact centered supergroup primitive cell);
            # subsequent trials sweep across the symprec=1e-2 boundary where double-1e-2 used to break.
            eps = 5e-4 if trial == 0 else float(rng.uniform(0.002, 0.015))
            l_pert = np.asarray(base_lat, dtype=np.float64) + rng.normal(0.0, eps * 0.4, size=(3, 3))
            s_pert = [
                {
                    "abc": (np.asarray(s["abc"], dtype=np.float64) + rng.normal(0.0, eps * 0.15, size=3)).tolist(),
                    "species": s["species"],
                }
                for s in base_sites
            ]
            parsed = parse_raw_crystal(_raw({"lattice": l_pert.tolist(), "sites": s_pert}, fmt="lattice_sites"))
            sym = standardize_crystal_symmetry(parsed)
            if trial == 0:
                assert sym["sg_number"] == expected_sg_small
                assert sym["num_sites_prim"] == len(base_sites) // 2

            vt, _ = _quantize_virtual_species(sym["site_species_occ"], digits=3)
            frac_np = np.asarray(sym["frac_coords"], dtype=np.float64)
            ds_tight = spglib.get_symmetry_dataset(
                (sym["lattice_prim"], frac_np, vt),
                symprec=1e-5,
                angle_tolerance=-1.0,
            )
            assert ds_tight is not None
            assert int(ds_tight.number) == sym["sg_number"]
            rots_tight = np.asarray(ds_tight.rotations, dtype=np.int64)
            uniq_rots = {rots_tight[g].tobytes() for g in range(int(rots_tight.shape[0]))}
            assert len(uniq_rots) == int(rots_tight.shape[0]), "non-primitive centering coset duplication detected!"

            prim_recheck = spglib.standardize_cell(
                (sym["lattice_prim"], frac_np, vt),
                to_primitive=True,
                no_idealize=True,
                symprec=1e-5,
                angle_tolerance=-1.0,
            )
            assert prim_recheck is not None
            assert len(prim_recheck[2]) == sym["num_sites_prim"]


def test_parse_cif_4dp_hexagonal_large_cell_special_positions_and_author_apostrophe() -> None:
    """Important #7: 4-dp (0.3333, 0.6667, 0.25) in a=12.8 A P6_3/mmc snaps to (1/3, 2/3) & 'O'Keeffe, M.' parses."""
    cif = f"""
data_HexLargeCell4dp
_symmetry_space_group_name_H-M   'P 63/m m c'
_symmetry_Int_Tables_number      194
_cell_length_a                   12.8000
_cell_length_b                   12.8000
_cell_length_c                   6.4000
_cell_angle_alpha                90
_cell_angle_beta                 90
_cell_angle_gamma                120
_diffrn_ambient_temperature      298
_journal_paper_doi               '10.1107/S2052520620000001'
loop_
 _publ_author_name
 _publ_author_address
  'O'Keeffe, M.'   'Department of Chemistry, Arizona State University'  # senior author with apostrophe
  'Yaghi, O. M.'   "University of California, Berkeley"
{_symop_loop_str(P63MMC_24_SYMOPS)}
loop_
 _atom_site_label
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Zr1  Zr4+  0.0000  0.0000  0.0000  1.000
  Si1  Si4+  0.3333  0.6667  0.2500  1.000
  Ba1  Ba2+  0.3333  0.6667  0.7500  0.600
  Sr1  Sr2+  0.3333  0.66665 0.7500  0.400
  O1   O2-   0.1667  0.3334  0.2500  1.000
"""
    raw = _raw(
        cif,
        fmt="cif",
        source="cod",
        source_record_id="cod-hex-4dp",
        method="exp_xrd",
        functional="exp",
        e_tot_raw_eV_per_atom=None,
        e_form_raw_eV_per_atom=None,
    )
    parsed = parse_raw_crystal(raw)
    # 2a (Zr: 2) + 2c (Si: 2) + 2d split (Ba/Sr: 2) + 6h (O: 6) = 12 sites in primitive hP cell
    assert len(parsed.frac_coords) == 12
    assert "split_site_merged" in parsed.flags

    # Verify Si 2c orbit coordinates snapped cleanly back to (1/3, 2/3, 0.25) and (2/3, 1/3, 0.75)
    si_coords = sorted(
        fc
        for fc, occ in zip(parsed.frac_coords, parsed.site_species_occ, strict=True)
        if occ[0][0] == 14
    )
    assert len(si_coords) == 2
    assert si_coords[0] == pytest.approx((1.0 / 3.0, 2.0 / 3.0, 0.25), abs=1e-6)
    assert si_coords[1] == pytest.approx((2.0 / 3.0, 1.0 / 3.0, 0.75), abs=1e-6)

    std, rej = validate_and_standardize(raw)
    assert rej is None and std is not None
    assert std.sg_number == 194
    assert std.num_sites_prim == 12


def test_upstream_dup_keys_dict_primary_record_id_and_set_compat() -> None:
    """Minor #11: seen_keys dict records primary_record_id in detail, while set remains backward-compatible."""
    valid_nacl = {
        "lattice": [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]],
        "sites": [
            {"abc": [0.0, 0.0, 0.0], "species": {11: 1.0}},
            {"abc": [0.5, 0.5, 0.5], "species": {17: 1.0}},
        ],
    }
    seen_dict: dict[str, str] = {}
    rec1, rej1 = validate_and_standardize(
        _raw(valid_nacl, fmt="lattice_sites", source="mp2020", source_record_id="mp-100"),
        seen_keys=seen_dict,
    )
    assert rec1 is not None and rej1 is None
    id_k, geom_k = compute_upstream_dup_keys(rec1)
    assert seen_dict[id_k] == rec1.record_id
    assert seen_dict[geom_k] == rec1.record_id
    expected_primary = make_record_id("mp2020", "mp-100")
    assert rec1.record_id == expected_primary

    # Same record_id -> detail includes primary_record_id
    _, rej_id = validate_and_standardize(
        _raw(valid_nacl, fmt="lattice_sites", source="mp2020", source_record_id="mp-100"),
        seen_keys=seen_dict,
    )
    assert rej_id is not None and rej_id.reject_code == "exact_upstream_duplicate"
    assert f"primary_record_id={expected_primary}" in rej_id.detail

    # Different record_id, identical canonical geometry + energy -> detail includes primary_record_id
    _, rej_geom = validate_and_standardize(
        _raw(valid_nacl, fmt="lattice_sites", source="mp2020", source_record_id="mp-101"),
        seen_keys=seen_dict,
    )
    assert rej_geom is not None and rej_geom.reject_code == "exact_upstream_duplicate"
    assert f"primary_record_id={expected_primary}" in rej_geom.detail


