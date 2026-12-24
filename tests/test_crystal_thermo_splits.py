"""TDD test suite for ChemDB v0.2.0 Issues #6 & #8 (Thermodynamics, Trajectories, Splits)."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from chemdb.crystal.calibration import (
    CalibrationModel,
    apply_mp2020_calibration,
    fit_mp2020_calibration,
)
from chemdb.crystal.hull import compute_closed_simplex_e_hull
from chemdb.crystal.schema import TRAJECTORY_ARROW_SCHEMA as CANONICAL_TRAJECTORY_ARROW_SCHEMA
from chemdb.crystal.splits import assign_zero_leakage_splits, audit_zero_leakage
from chemdb.crystal.trajectories import (
    TRAJECTORY_ARROW_SCHEMA as TRAJECTORIES_MOD_SCHEMA,
)
from chemdb.crystal.trajectories import (
    read_trajectory_partition,
    validate_trajectory_frames,
    write_trajectory_partition,
)
from chemdb.crystal.types import Z_TO_SYMBOL, StandardizedCrystal, TrajectoryFrame, make_record_id


def _make_crystal(
    source: str,
    source_record_id: str,
    comp: dict[int, float],
    *,
    method: str = "dft",
    functional: str = "PBE",
    structure_key: str = "ck_default",
    sg_number: int = 225,
    e_form_raw: float | None = None,
    e_tot_raw: float | None = None,
    e_form_cal: float | None = None,
    mag_density: float | None = None,
    is_stoichiometric: bool = True,
    has_vacancy: bool = False,
    flags: str = "",
    structure_tier: str = "tier1_equilibrium",
) -> StandardizedCrystal:
    """Build a minimal valid StandardizedCrystal for thermodynamic and split unit tests."""
    phys_elems = sorted(z for z, amt in comp.items() if z > 0 and amt > 0.0)
    chemsys = "-".join(sorted(Z_TO_SYMBOL[z] for z in phys_elems))
    total_phys = sum(amt for z, amt in comp.items() if z > 0 and amt > 0.0)
    fk_parts = [f"{Z_TO_SYMBOL[z]}:{comp[z] / total_phys:.6f}" for z in phys_elems]
    formula_key_6dp = "|".join(fk_parts)
    formula = "".join(f"{Z_TO_SYMBOL[z]}{comp[z]:g}" for z in phys_elems)

    site_species_occ: list[list[tuple[int, float]]] = []
    for z, amt in sorted(comp.items(), reverse=True):
        if z == 0:
            continue
        if has_vacancy:
            for _ in range(max(1, int(round(amt)))):
                site_species_occ.append([(z, 0.8), (0, 0.2)])
        elif is_stoichiometric and float(amt).is_integer() and int(amt) <= 12:
            for _ in range(int(amt)):
                site_species_occ.append([(z, 1.0)])
        else:
            site_species_occ.append([(z, float(amt) / max(1.0, total_phys))])

    n_sites = len(site_species_occ)
    return StandardizedCrystal(
        record_id=make_record_id(source, source_record_id),
        source=source,
        source_record_id=source_record_id,
        upstream_commit_or_version="v1",
        sha256="0" * 64,
        doi=None,
        license="CC-BY-4.0",
        redistributable=True,
        method=method,
        functional=functional,
        temperature_K=None if method == "dft" else 298.0,
        pressure_GPa=None,
        formula_raw=formula,
        formula=formula,
        formula_key=formula_key_6dp,
        formula_key_6dp=formula_key_6dp,
        chemsys=chemsys,
        n_elements=len(phys_elems),
        is_stoichiometric=is_stoichiometric and not has_vacancy,
        has_substitutional_disorder=not is_stoichiometric,
        has_vacancy_disorder=has_vacancy,
        num_sites_prim=n_sites,
        gram_6=(16.0, 16.0, 16.0, 0.0, 0.0, 0.0),
        volume_A3=64.0,
        min_dist_A=2.0,
        sg_number=sg_number,
        bravais="cF",
        macro_pg="m-3m",
        wyckoff_signature="a",
        frac_coords=[(0.0, 0.0, 0.0)] * n_sites,
        orbit_ids=list(range(n_sites)),
        site_pg_ids=[0] * n_sites,
        wyckoff_dims=[0] * n_sites,
        site_species_occ=site_species_occ,
        min_site_total_occupancy=0.8 if has_vacancy else 1.0,
        config_entropy_kB_per_site=0.0,
        structure_tier=structure_tier,
        parent_structure_key=None,
        structure_key=structure_key,
        e_tot_raw_eV_per_atom=e_tot_raw,
        e_form_raw_eV_per_atom=e_form_raw,
        e_form_mp2020_cal_eV_per_atom=e_form_cal,
        e_above_hull_mp2020_eV_per_atom=None,
        band_gap_eV=None,
        mag_density=mag_density,
        flags=flags,
        split_id=0,
    )


def _make_frame(
    frame_id: str,
    parent_structure_key: str,
    chemsys: str = "Fe-O",
    formula_key_6dp: str = "Fe:0.400000|O:0.600000",
    step_index: int = 0,
    with_forces: bool = True,
) -> TrajectoryFrame:
    return TrajectoryFrame(
        frame_id=frame_id,
        source="mptrj",
        source_record_id=f"trj-{frame_id}",
        parent_structure_key=parent_structure_key,
        step_index=step_index,
        chemsys=chemsys,
        formula_key_6dp=formula_key_6dp,
        num_sites=2,
        gram_6=(16.0, 16.0, 16.0, 0.0, 0.0, 0.0),
        volume_A3=64.0,
        frac_coords=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        atomic_numbers=[26, 8],
        e_tot_raw_eV_per_atom=-6.5,
        max_force_eV_A=0.12 if with_forces else None,
        forces_eV_A=[(0.1, -0.05, 0.02), (-0.1, 0.05, -0.02)] if with_forces else None,
        stress_voigt_GPa=(0.5, 0.5, 0.5, 0.0, 0.0, 0.0) if with_forces else None,
    )


# ---------------------------------------------------------------------------
# 1. Stage 3.1 — Calibration Tests
# ---------------------------------------------------------------------------


def test_calibration_e_form_shift_hubbard_u_outliers_and_json_roundtrip(tmp_path: Path) -> None:
    """Mode A (e_form_shift) recovers Δμ_Z and +U O/F bridge terms, resists outliers, and serializes."""
    rng = np.random.default_rng(42)
    # Ground-truth synthetic shifts for oqmd::PBE relative to mp2020:
    # e_form_cal = e_form_raw - sum_Z c_Z Δμ_Z + sum_{m in M_U} I_{O_or_F} c_m δ_{U,m}
    # => e_form_raw = e_form_mp + sum_Z c_Z Δμ_Z - sum_{m in M_U} I_{O_or_F} c_m δ_{U,m}
    true_dmu = {3: 0.04, 8: -0.18, 9: -0.12, 16: -0.05, 25: 0.08, 26: 0.11}  # Li, O, F, S, Mn, Fe
    true_du = {25: -0.42, 26: -0.55}  # Mn, Fe +U shifts only when O(8) or F(9) present

    compositions = [
        {3: 2, 8: 1},       # Li2O (no TM)
        {3: 1, 9: 1},       # LiF (no TM)
        {3: 2, 16: 1},      # Li2S (no O/F, no TM)
        {26: 1, 16: 1},     # FeS (TM without O/F -> δ_U inactive!)
        {26: 1, 16: 2},     # FeS2 (TM without O/F -> δ_U inactive!)
        {25: 1, 16: 1},     # MnS (TM without O/F -> δ_U inactive!)
        {25: 1, 16: 2},     # MnS2 (TM without O/F -> δ_U inactive!)
        {26: 2, 8: 3},      # Fe2O3 (TM + O -> δ_{U,Fe} active)
        {26: 1, 8: 1},      # FeO
        {26: 1, 9: 3},      # FeF3 (TM + F -> δ_{U,Fe} active)
        {25: 1, 8: 2},      # MnO2 (TM + O -> δ_{U,Mn} active)
        {25: 1, 9: 2},      # MnF2 (TM + F -> δ_{U,Mn} active)
        {3: 1, 26: 1, 8: 2},  # LiFeO2
        {3: 1, 25: 1, 8: 2},  # LiMnO2
        {3: 2, 26: 1, 16: 2},  # Li2FeS2 (TM without O/F)
    ]

    records: list[StandardizedCrystal] = []
    # Generate 45 anchor pairs (>= 20 so 10% validation holdout activates)
    for idx in range(45):
        comp = compositions[idx % len(compositions)]
        sk = f"ck_anchor_{idx:03d}"
        total = sum(comp.values())
        c_frac = {z: v / total for z, v in comp.items()}
        has_of = (8 in c_frac) or (9 in c_frac)

        e_mp = -1.5 + 0.03 * (idx % 7)
        shift = sum(c_frac[z] * true_dmu[z] for z in c_frac)
        u_term = sum(c_frac.get(m, 0.0) * true_du[m] for m in true_du) if has_of else 0.0
        noise = float(rng.normal(0.0, 0.0015))
        # Inject one extreme +1.8 eV/atom spin-state outlier at idx == 5
        if idx == 5:
            noise += 1.80

        e_oqmd_raw = e_mp + shift - u_term + noise
        records.append(
            _make_crystal(
                "mp2020", f"mp-{idx}", comp, functional="GGA/GGA+U",
                structure_key=sk, e_form_raw=e_mp, mag_density=0.05,
            )
        )
        records.append(
            _make_crystal(
                "oqmd", f"oqmd-{idx}", comp, functional="PBE",
                structure_key=sk, e_form_raw=e_oqmd_raw, mag_density=0.055,
            )
        )

    # Add a mismatched magnetic-density pair (|0.25 - 0.05| = 0.20 > 0.02) with huge bad energy:
    # must be filtered out of anchor extraction!
    records.append(
        _make_crystal(
            "mp2020", "mp-mag", {26: 1, 8: 1}, functional="GGA/GGA+U",
            structure_key="ck_mag_mismatch", e_form_raw=-1.4, mag_density=0.05,
        )
    )
    records.append(
        _make_crystal(
            "oqmd", "oqmd-mag", {26: 1, 8: 1}, functional="PBE",
            structure_key="ck_mag_mismatch", e_form_raw=+9.9, mag_density=0.25,
        )
    )

    # Add an experimental COD crystal -> must remain e_form_mp2020_cal_eV_per_atom = None
    exp_rec = _make_crystal(
        "cod", "cod-1001", {3: 2, 8: 1}, method="exp_xrd", functional="exp",
        structure_key="ck_exp_1", e_form_raw=None, is_stoichiometric=False,
    )
    records.append(exp_rec)

    model = fit_mp2020_calibration(records, huber_delta=0.03, prior_reg=1e-4)
    json_path = tmp_path / "calibration_params_v0.2.json"
    model.save_json(json_path)
    assert json_path.exists()

    loaded = CalibrationModel.load_json(json_path)
    assert loaded.to_dict() == model.to_dict()

    summary = apply_mp2020_calibration(records, loaded)
    assert "oqmd::PBE" in summary
    oqmd_stats = summary["oqmd::PBE"]
    assert oqmd_stats["val_anchor_mae_meV"] is not None
    assert oqmd_stats["val_anchor_mae_meV"] < 15.0
    assert oqmd_stats["full_anchor_mae_meV"] is not None

    # Verify experimental record left untouched as None and mp2020 exact passthrough
    assert exp_rec.e_form_mp2020_cal_eV_per_atom is None
    mp_rec = next(r for r in records if r.source == "mp2020" and r.source_record_id == "mp-0")
    assert mp_rec.e_form_mp2020_cal_eV_per_atom == pytest.approx(mp_rec.e_form_raw_eV_per_atom)

    # Verify calibrated non-outlier Fe2O3 (idx=6) matches mp2020 within ~5 meV/atom
    mp_fe2o3 = next(r for r in records if r.source_record_id == "mp-6")
    oq_fe2o3 = next(r for r in records if r.source_record_id == "oqmd-6")
    assert oq_fe2o3.e_form_mp2020_cal_eV_per_atom == pytest.approx(
        mp_fe2o3.e_form_raw_eV_per_atom, abs=0.01
    )


def test_calibration_e_tot_ref_mode_and_fallback_anchor_key() -> None:
    """Mode B (e_tot_ref) fits full chemical potentials μ_Z with elemental priors and fallback keys."""
    true_mu = {11: -1.30, 17: -1.80, 18: -0.05}  # Na, Cl, Ar (Ar unanchored -> falls back to prior)
    records = [
        # Pure element raw total energies in mc3d::PBEsol provide priors
        _make_crystal(
            "mc3d", "mc-na", {11: 1}, functional="PBEsol",
            structure_key="", sg_number=229, e_tot_raw=-1.29,
        ),
        _make_crystal(
            "mc3d", "mc-cl", {17: 1}, functional="PBEsol",
            structure_key="", sg_number=64, e_tot_raw=-1.79,
        ),
        _make_crystal(
            "mc3d", "mc-ar", {18: 1}, functional="PBEsol",
            structure_key="", sg_number=225, e_tot_raw=-0.05,
        ),
        # Anchor pair matched via fallback (formula_key_6dp, sg_number) because structure_key == ""
        _make_crystal(
            "mp2020", "mp-nacl", {11: 1, 17: 1}, functional="GGA/GGA+U",
            structure_key="", sg_number=225, e_form_raw=-2.10,
        ),
        _make_crystal(
            "mc3d", "mc-nacl", {11: 1, 17: 1}, functional="PBEsol",
            structure_key="", sg_number=225, e_tot_raw=0.5 * (-1.30 - 1.80) - 2.10,
        ),
    ]
    model = fit_mp2020_calibration(records)
    apply_mp2020_calibration(records, model)

    mc_nacl = next(r for r in records if r.source_record_id == "mc-nacl")
    mc_ar = next(r for r in records if r.source_record_id == "mc-ar")
    assert mc_nacl.e_form_mp2020_cal_eV_per_atom == pytest.approx(-2.10, abs=0.01)
    # Unanchored Ar uses prior min elemental e_tot_raw(-0.05) -> calibrated pure Ar ~ 0.0
    assert mc_ar.e_form_mp2020_cal_eV_per_atom == pytest.approx(0.0, abs=1e-4)
    assert true_mu[18] == pytest.approx(-0.05)


def test_calibration_e_tot_ref_guards_uncalibrated_elements_and_extreme_outliers() -> None:
    """Critical #4: QE-style deep semicore e_tot_ref channels skip uncalibrated elements & >25 eV outliers."""
    # QE SSSP deep semicore chemical potentials (eV/atom): Sr(38), Ti(22), O(8)
    mu_qe = {38: -3751.40, 22: -1604.20, 8: -442.80}

    def _qe_etot(comp: dict[int, int], e_form_true: float) -> float:
        tot = float(sum(comp.values()))
        ref_sum = sum((amt / tot) * mu_qe[z] for z, amt in comp.items())
        return ref_sum + e_form_true

    # Full-rank Sr-Ti-O anchors (SrO, TiO2, TiO, SrTiO3) + held-out Sr2TiO4 + unanchored BaTiO3 & XeO3
    anchor_specs = [
        ("sro", {38: 1, 8: 1}, -3.060, "ck_qe_sro"),
        ("tio2", {22: 1, 8: 2}, -3.260, "ck_qe_tio2"),
        ("tio", {22: 1, 8: 1}, -2.680, "ck_qe_tio"),
        ("srtio3", {38: 1, 22: 1, 8: 3}, -3.450, "ck_qe_srtio3"),
    ]
    records: list[StandardizedCrystal] = []
    for tag, comp, e_form, sk in anchor_specs:
        records.append(
            _make_crystal(
                "mp2020", f"mp-{tag}", comp, functional="GGA/GGA+U",
                structure_key=sk, e_form_raw=e_form,
            )
        )
        records.append(
            _make_crystal(
                "mc3d", f"mc-{tag}", comp, functional="PBEsol",
                structure_key=sk, e_form_raw=None, e_tot_raw=_qe_etot(comp, e_form),
            )
        )

    # Held-out non-anchor Sr2TiO4 in mc3d::PBEsol (Sr=38, Ti=22, O=8 are all calibrated!)
    true_eform_sr2tio4 = -3.310
    mc_sr2tio4 = _make_crystal(
        "mc3d", "mc-sr2tio4", {38: 2, 22: 1, 8: 4}, functional="PBEsol",
        structure_key="ck_qe_sr2tio4_only", e_form_raw=None,
        e_tot_raw=_qe_etot({38: 2, 22: 1, 8: 4}, true_eform_sr2tio4),
    )
    # Unanchored Ba(56) and Xe(54): NEITHER mp2020 anchor NOR pure-element record in mc3d::PBEsol!
    mc_batio3_uncal = _make_crystal(
        "mc3d", "mc-batio3-uncal", {56: 1, 22: 1, 8: 3}, functional="PBEsol",
        structure_key="ck_qe_batio3_uncal", e_form_raw=None, e_tot_raw=-1385.60,
    )
    mc_xeo3_uncal = _make_crystal(
        "mc3d", "mc-xeo3-uncal", {54: 1, 8: 3}, functional="PBEsol",
        structure_key="ck_qe_xeo3_uncal", e_form_raw=None, e_tot_raw=-768.20,
    )
    # Corrupted extreme-outlier record on calibrated elements (|pred_e| ~ 48.45 > 25.0 eV/atom)
    mc_sto_outlier = _make_crystal(
        "mc3d", "mc-srtio3-outlier", {38: 1, 22: 1, 8: 3}, functional="PBEsol",
        structure_key="ck_qe_srtio3_bad", e_form_raw=None,
        e_tot_raw=_qe_etot({38: 1, 22: 1, 8: 3}, -48.45),
    )
    records.extend([mc_sr2tio4, mc_batio3_uncal, mc_xeo3_uncal, mc_sto_outlier])

    model = fit_mp2020_calibration(records)
    ch_cal = model.channels["mc3d::PBEsol"]
    assert ch_cal.energy_mode == "e_tot_ref"
    # Only anchored or pure-element species {8, 22, 38} may appear in element_params!
    assert set(ch_cal.element_params.keys()) == {8, 22, 38}
    assert 56 not in ch_cal.element_params
    assert 54 not in ch_cal.element_params

    stats = apply_mp2020_calibration(records, model)
    mc_stats = stats["mc3d::PBEsol"]
    assert mc_stats["n_calibrated"] == 5  # 4 anchors + held-out Sr2TiO4
    assert mc_stats["n_skipped"] == 3  # BaTiO3, XeO3, and extreme outlier SrTiO3

    # Calibrated compounds recover < 5 meV/atom accuracy!
    mc_sto = next(r for r in records if r.source_record_id == "mc-srtio3")
    assert mc_sto.e_form_mp2020_cal_eV_per_atom == pytest.approx(-3.450, abs=0.005)
    assert mc_sr2tio4.e_form_mp2020_cal_eV_per_atom == pytest.approx(true_eform_sr2tio4, abs=0.005)

    # Unanchored & extreme outlier compounds safely guarded to None
    assert mc_batio3_uncal.e_form_mp2020_cal_eV_per_atom is None
    assert mc_xeo3_uncal.e_form_mp2020_cal_eV_per_atom is None
    assert mc_sto_outlier.e_form_mp2020_cal_eV_per_atom is None

    # Convex hull remains uncorrupted (SrTiO3 lies on hull at 0.0 eV/atom instead of +1800 eV/atom collapse!)
    # Exact tie-line for Sr2TiO4 (2/7 SrO + 5/7 SrTiO3) = (2*(-3.060) + 5*(-3.450))/7 = -3.338571 -> e_hull = 0.028571
    compute_closed_simplex_e_hull(records)
    assert mc_sto.e_above_hull_mp2020_eV_per_atom is not None
    assert mc_sto.e_above_hull_mp2020_eV_per_atom == pytest.approx(0.0, abs=0.005)
    assert mc_sr2tio4.e_above_hull_mp2020_eV_per_atom == pytest.approx(0.028571, abs=0.005)
    assert mc_batio3_uncal.e_above_hull_mp2020_eV_per_atom is None
    assert mc_xeo3_uncal.e_above_hull_mp2020_eV_per_atom is None
    assert mc_sto_outlier.e_above_hull_mp2020_eV_per_atom is None


# ---------------------------------------------------------------------------
# 2. Stage 3.2 — Closed-Simplex Convex Hull & Tier Classifier Tests
# ---------------------------------------------------------------------------


def test_closed_simplex_hull_baseline_zeroing_vacancies_and_exact_k1_to_k5() -> None:
    """Tests baseline zeroing, vacancy fraction handling, and exact k=1..5 hull + tier flags."""
    records = [
        # k=1: Li has a slightly negative pure-element polymorph (-0.04 eV/atom) -> must shift +0.04!
        _make_crystal("mp2020", "li-gs", {3: 1}, structure_key="ck_li0", e_form_cal=-0.04),
        _make_crystal("mp2020", "li-meta", {3: 1}, structure_key="ck_li1", e_form_cal=+0.06),
        # Note: O(8) has NO pure-element record in input -> closed-simplex must still inject O at 0.0!
        # k=2: Li2O (c_Li=2/3, c_O=1/3). Before shift e=-1.80; after +2/3*0.04 shift -> -1.773333...
        _make_crystal("mp2020", "li2o-gs", {3: 2, 8: 1}, structure_key="ck_li2o_0", e_form_cal=-1.80),
        # Metastable Li2O polymorph 0.50 eV above ground state -> tier1_high_hull_anchor + flag
        _make_crystal(
            "oqmd", "li2o-high", {3: 2, 8: 1}, structure_key="ck_li2o_1",
            e_form_cal=-1.30, flags="split_site_merged",
        ),
        # Extreme Li2O polymorph 1.25 eV above ground state -> hull_exceeds_1eV
        _make_crystal("aflow", "li2o-ext", {3: 2, 8: 1}, structure_key="ck_li2o_2", e_form_cal=-0.55),
        # Vacancy-containing DFT Li2O_{1} structure (20% vacancy on every site -> still 2:1 Li:O!)
        _make_crystal(
            "alexandria", "li2o-vac", {3: 2, 8: 1}, structure_key="ck_li2o_vac",
            e_form_cal=-1.70, has_vacancy=True,
        ),
        # k=3: Li-Fe-O ternary
        _make_crystal("mp2020", "fe2o3", {26: 2, 8: 3}, structure_key="ck_fe2o3", e_form_cal=-1.70),
        # Composition of LiFeO2 is (Li=0.25, Fe=0.25, O=0.50), i.e. 3/8 * Li2O + 5/8 * Fe2O3.
        # Decomposition energy before Li shift = 3/8 * (-1.80) + 5/8 * (-1.70) = -1.7375 eV/atom.
        # Put stable LiFeO2 at -1.8375 (0.10 below tie-line) and polymorph at -1.6875 (+0.15 above)!
        _make_crystal("mp2020", "lifeo2-gs", {3: 1, 26: 1, 8: 2}, structure_key="ck_lfo0", e_form_cal=-1.8375),
        _make_crystal("mp2020", "lifeo2-m", {3: 1, 26: 1, 8: 2}, structure_key="ck_lfo1", e_form_cal=-1.6875),
        # k=4: Li-Fe-P-O quaternary (LiFePO4: Li=1/7, Fe=1/7, P=1/7, O=4/7)
        _make_crystal("mp2020", "p2o5", {15: 2, 8: 5}, structure_key="ck_p2o5", e_form_cal=-2.20),
        _make_crystal("mp2020", "lifepo4-gs", {3: 1, 26: 1, 15: 1, 8: 4}, structure_key="ck_lfpo0", e_form_cal=-2.40),
        _make_crystal("mp2020", "lifepo4-hi", {3: 1, 26: 1, 15: 1, 8: 4}, structure_key="ck_lfpo1", e_form_cal=-2.05),
        # k=5: Li-Fe-Mn-P-O quinary (solves via cached HiGHS LP)
        _make_crystal(
            "mp2020", "lfmpo-gs", {3: 2, 26: 1, 25: 1, 15: 2, 8: 8},
            structure_key="ck_lfmpo0", e_form_cal=-2.35,
        ),
        _make_crystal(
            "mp2020", "lfmpo-poly", {3: 2, 26: 1, 25: 1, 15: 2, 8: 8},
            structure_key="ck_lfmpo1", e_form_cal=-2.20,
        ),
        # Tier-2 experimental disordered record -> must stay tier2_exp_disordered
        _make_crystal(
            "cod", "cod-exp", {3: 1, 26: 1, 8: 2}, method="exp_xrd", functional="exp",
            structure_key="ck_cod_lfo", e_form_cal=None, is_stoichiometric=False,
            structure_tier="tier2_exp_disordered",
        ),
    ]

    counts = compute_closed_simplex_e_hull(records, equilibrium_cutoff=0.20, high_hull_cutoff=1.00)
    by_id = {r.source_record_id: r for r in records}

    # Pure element ground state shifted to exact 0.0; polymorph at +0.10
    assert by_id["li-gs"].e_form_mp2020_cal_eV_per_atom == pytest.approx(0.0, abs=1e-9)
    assert by_id["li-gs"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.0, abs=1e-9)
    assert by_id["li-meta"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.10, abs=1e-9)

    # Binary Li2O polymorphs + vacancy equivalence
    assert by_id["li2o-gs"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.0, abs=1e-7)
    assert by_id["li2o-gs"].structure_tier == "tier1_equilibrium"

    assert by_id["li2o-high"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.50, abs=1e-6)
    assert by_id["li2o-high"].structure_tier == "tier1_high_hull_anchor"
    assert by_id["li2o-high"].flags == "split_site_merged;high_hull_negative_anchor"

    assert by_id["li2o-ext"].e_above_hull_mp2020_eV_per_atom == pytest.approx(1.25, abs=1e-6)
    assert by_id["li2o-ext"].structure_tier == "tier1_high_hull_anchor"
    assert "hull_exceeds_1eV" in by_id["li2o-ext"].flags

    # Vacancy crystal has identical Li:O = 2:1 physical molar fraction -> e_hull = 0.10 eV/atom
    assert by_id["li2o-vac"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.10, abs=1e-6)

    # Ternary, Quaternary, Quinary exact hull distances
    assert by_id["lifeo2-gs"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.0, abs=1e-6)
    assert by_id["lifeo2-m"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.15, abs=1e-6)
    assert by_id["lifepo4-gs"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.0, abs=1e-6)
    assert by_id["lifepo4-hi"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.35, abs=1e-6)
    assert by_id["lifepo4-hi"].structure_tier == "tier1_high_hull_anchor"
    assert by_id["lfmpo-gs"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.0, abs=1e-6)
    assert by_id["lfmpo-poly"].e_above_hull_mp2020_eV_per_atom == pytest.approx(0.15, abs=1e-6)

    # Experimental record stays tier2_exp_disordered
    assert by_id["cod-exp"].structure_tier == "tier2_exp_disordered"
    assert by_id["cod-exp"].e_above_hull_mp2020_eV_per_atom is None
    assert counts["tier2_exp_disordered"] == 1


def test_closed_simplex_hull_matches_pymatgen_phase_diagram_oracle() -> None:
    """Cross-checks closed-simplex e_hull against pymatgen PhaseDiagram across random k=2..5 phases."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    rng = np.random.default_rng(123)
    elems = [3, 8, 15, 25, 26]
    records: list[StandardizedCrystal] = []
    pd_entries = [PDEntry(Composition(Z_TO_SYMBOL[z]), 0.0) for z in elems]

    for idx in range(50):
        k = int(rng.integers(2, 6))
        chosen = sorted(rng.choice(elems, size=k, replace=False).tolist())
        cnts = rng.integers(1, 5, size=k).tolist()
        comp = {z: int(c) for z, c in zip(chosen, cnts, strict=True)}
        e_form = float(rng.uniform(-2.8, 0.4))
        records.append(_make_crystal("mp2020", f"pmg-{idx}", comp, structure_key=f"ck_p_{idx}", e_form_cal=e_form))
        n_atoms = sum(cnts)
        formula_str = "".join(f"{Z_TO_SYMBOL[z]}{c}" for z, c in comp.items())
        pd_entries.append(PDEntry(Composition(formula_str), e_form * n_atoms, name=f"pmg-{idx}"))

    compute_closed_simplex_e_hull(records)
    pd = PhaseDiagram(pd_entries)
    pmg_hull = {e.name: pd.get_e_above_hull(e) for e in pd_entries if e.name}

    for rec in records:
        assert rec.e_above_hull_mp2020_eV_per_atom == pytest.approx(pmg_hull[rec.source_record_id], abs=1e-5)


def test_closed_simplex_hull_throughput_scaling() -> None:
    """100,000 mixed unary/binary/ternary/quaternary crystals solve well within 3s (<30s at 1M)."""
    template_records = [
        _make_crystal("mp2020", "t-b0", {11: 1, 17: 1}, structure_key="ck_b0", e_form_cal=-2.1),
        _make_crystal("oqmd", "t-b1", {11: 1, 17: 1}, structure_key="ck_b1", e_form_cal=-1.7),
        _make_crystal("alexandria", "t-t0", {11: 1, 26: 1, 8: 2}, structure_key="ck_t0", e_form_cal=-1.9),
        _make_crystal("wbm", "t-t1", {11: 2, 26: 1, 8: 3}, structure_key="ck_t1", e_form_cal=-1.5),
        _make_crystal("gnome", "t-q0", {11: 1, 26: 1, 15: 1, 8: 4}, structure_key="ck_q0", e_form_cal=-2.3),
    ]
    records = [copy.copy(template_records[i % 5]) for i in range(100_000)]

    t0 = time.perf_counter()
    summary = compute_closed_simplex_e_hull(records)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"100k hull took {elapsed:.2f}s (would exceed 30s at 1M scale)"
    assert summary["tier1_equilibrium"] + summary["tier1_high_hull_anchor"] == 100_000


# ---------------------------------------------------------------------------
# 3. Issue #8 — Tier-3 Trajectory Partition Indexer Tests
# ---------------------------------------------------------------------------


def test_trajectory_validation_and_zstd_parquet_partition_roundtrip(tmp_path: Path) -> None:
    """Validates parent_structure_key anti-flooding rules and Zstandard Parquet roundtrip."""
    f1 = _make_frame("f-001", "ck_parent_a", step_index=0, with_forces=True)
    f2 = _make_frame("f-002", "ck_parent_b", step_index=1, with_forces=False)

    # Empty parent_structure_key must raise ValueError
    bad_empty = _make_frame("f-bad", "")
    with pytest.raises(ValueError, match="parent_structure_key"):
        validate_trajectory_frames([bad_empty])

    # Unknown parent_structure_key must raise ValueError when valid_parent_keys provided
    with pytest.raises(ValueError, match="parent_structure_key"):
        validate_trajectory_frames([f1, f2], valid_parent_keys={"ck_parent_a"})

    # Minor #12: unified schema between chemdb.crystal.schema and chemdb.crystal.trajectories
    assert TRAJECTORIES_MOD_SCHEMA is CANONICAL_TRAJECTORY_ARROW_SCHEMA

    # Writing must strictly target out_root / "trajectories" / shard_name with ZSTD compression
    out_path = write_trajectory_partition(
        [f1, f2],
        tmp_path,
        shard_name="part-00000.parquet",
        valid_parent_keys={"ck_parent_a", "ck_parent_b"},
    )
    assert out_path == tmp_path / "trajectories" / "part-00000.parquet"
    assert not (tmp_path / "structures.parquet").exists()

    pf = pq.ParquetFile(out_path)
    assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"
    assert pf.schema_arrow.equals(CANONICAL_TRAJECTORY_ARROW_SCHEMA)

    loaded = read_trajectory_partition(out_path)
    assert len(loaded) == 2
    for orig, got in zip([f1, f2], loaded, strict=True):
        assert got.frame_id == orig.frame_id
        assert got.source == orig.source
        assert got.source_record_id == orig.source_record_id
        assert got.parent_structure_key == orig.parent_structure_key
        assert got.step_index == orig.step_index
        assert got.chemsys == orig.chemsys
        assert got.formula_key_6dp == orig.formula_key_6dp
        assert got.num_sites == orig.num_sites
        assert got.gram_6 == pytest.approx(orig.gram_6, abs=1e-6)
        assert got.volume_A3 == pytest.approx(orig.volume_A3, abs=1e-5)
        for c_got, c_orig in zip(got.frac_coords, orig.frac_coords, strict=True):
            assert c_got == pytest.approx(c_orig, abs=1e-6)
        assert got.atomic_numbers == orig.atomic_numbers
        assert got.e_tot_raw_eV_per_atom == pytest.approx(orig.e_tot_raw_eV_per_atom, abs=1e-6)
        if orig.max_force_eV_A is None:
            assert got.max_force_eV_A is None
        else:
            assert got.max_force_eV_A == pytest.approx(orig.max_force_eV_A, abs=1e-6)
        if orig.forces_eV_A is None:
            assert got.forces_eV_A is None
        else:
            assert got.forces_eV_A is not None
            for v_got, v_orig in zip(got.forces_eV_A, orig.forces_eV_A, strict=True):
                assert v_got == pytest.approx(v_orig, abs=1e-6)
        if orig.stress_voigt_GPa is None:
            assert got.stress_voigt_GPa is None
        else:
            assert got.stress_voigt_GPa == pytest.approx(orig.stress_voigt_GPa, abs=1e-6)
        assert got.license == orig.license
        assert got.redistributable == orig.redistributable
        assert got.split_id == orig.split_id

    # Guard against writing structures.parquet or path traversal as shard_name
    with pytest.raises(ValueError):
        write_trajectory_partition([f1], tmp_path, shard_name="structures.parquet")
    with pytest.raises(ValueError):
        write_trajectory_partition([f1], tmp_path, shard_name="../escape.parquet")


# ---------------------------------------------------------------------------
# 4. Issue #8 — Zero-Leakage S.U.N. Split Generator & Auditor Tests
# ---------------------------------------------------------------------------


def test_zero_leakage_splits_polymorph_binding_ood_chemsys_and_stability() -> None:
    """Polymorphs, OOD chemical systems, and trajectories stay 100% bound without cross-split leakage."""
    records: list[StandardizedCrystal] = []
    trajectories: list[TrajectoryFrame] = []

    # Create 60 distinct ternary chemsys so 2% OOD sampling holds out max(1, round(60 * 0.02)) = 1 chemsys
    elems_pool = [3, 4, 11, 12, 13, 14, 15, 16, 19, 20, 22, 26]
    idx = 0
    for i in range(len(elems_pool)):
        for j in range(i + 1, len(elems_pool)):
            for k in range(j + 1, len(elems_pool)):
                if idx >= 60:
                    break
                comp = {elems_pool[i]: 1, elems_pool[j]: 1, elems_pool[k]: 2, 8: 0}
                sk = f"ck_tern_{idx:03d}"
                # Multi-source polymorph pair sharing the exact same structure_key
                r_mp = _make_crystal("mp2020", f"mp-t{idx}", comp, structure_key=sk, e_form_cal=-1.0)
                r_al = _make_crystal("alexandria", f"al-t{idx}", comp, structure_key=sk, e_form_cal=-1.01)
                # Second distinct polymorph in the SAME chemsys (tests chemsys-wide OOD removal)
                r_p2 = _make_crystal(
                    "gnome", f"gn-t{idx}", comp, structure_key=f"ck_tern_p2_{idx:03d}", e_form_cal=-0.85
                )
                records.extend([r_mp, r_al, r_p2])
                trajectories.append(_make_frame(f"trj-{idx}-a", sk, chemsys=r_mp.chemsys))
                trajectories.append(_make_frame(f"trj-{idx}-b", r_p2.structure_key, chemsys=r_p2.chemsys))
                idx += 1
            if idx >= 60:
                break
        if idx >= 60:
            break

    report = assign_zero_leakage_splits(
        records,
        trajectories=trajectories,
        ood_chemsys_ratio=0.05,  # 5% of 60 = 3 OOD chemsys
        train_permille=800,
        val_permille=100,
        seed=2026,
    )
    audit = audit_zero_leakage(records, trajectories=trajectories)
    assert audit["n_records"] == len(records)

    ood_chemsys = set(report["ood_chemsys"])  # type: ignore[arg-type]
    assert len(ood_chemsys) == 3

    # Every record and trajectory in OOD chemsys has split_id == 3; none outside has split_id == 3
    for rec in records:
        if rec.chemsys in ood_chemsys:
            assert rec.split_id == 3
        else:
            assert rec.split_id in (0, 1, 2)
    for frame in trajectories:
        if frame.chemsys in ood_chemsys:
            assert frame.split_id == 3

    # Check hash bucket stability for Track A when new Track-A records are added
    track_a_before = {rec.structure_key: rec.split_id for rec in records if rec.split_id != 3}
    extra_binary = _make_crystal("wbm", "wbm-bin-new", {11: 1, 17: 1}, structure_key="ck_new_nacl")
    records_extended = [copy.copy(r) for r in records] + [extra_binary]
    assign_zero_leakage_splits(
        records_extended,
        ood_chemsys_ratio=0.05,
        train_permille=800,
        val_permille=100,
        seed=2026,
    )
    for rec in records_extended:
        if rec.structure_key in track_a_before and rec.split_id != 3:
            assert rec.split_id == track_a_before[rec.structure_key]


def test_zero_leakage_auditor_catches_all_four_violation_modes() -> None:
    """audit_zero_leakage raises AssertionError on missing key, Tier-3 injection, sk, chemsys, or trj leak."""
    # Empty structure_key rejected by assign_zero_leakage_splits
    bad_rec = _make_crystal("mp2020", "mp-nokey", {11: 1, 17: 1}, structure_key="")
    with pytest.raises(ValueError, match="structure_key"):
        assign_zero_leakage_splits([bad_rec])

    # Small binary-only fixture tests fallback to n_elements >= 2 OOD candidate stratification
    base_records = [
        _make_crystal("mp2020", f"b-{i}", {3 + i: 1, 8: 1}, structure_key=f"ck_b_{i}")
        for i in range(6)
    ]
    base_trajs = [_make_frame(f"tf-{i}", f"ck_b_{i}", chemsys=base_records[i].chemsys) for i in range(6)]
    assign_zero_leakage_splits(base_records, trajectories=base_trajs, ood_chemsys_ratio=0.20, seed=7)
    audit_zero_leakage(base_records, trajectories=base_trajs)

    # Violation 1: tier3_trajectory inside records
    v1 = [copy.copy(r) for r in base_records]
    v1[0].structure_tier = "tier3_trajectory"
    with pytest.raises(AssertionError, match="tier3_trajectory"):
        audit_zero_leakage(v1, trajectories=base_trajs)

    # Violation 2: duplicate structure_key across two different splits
    v2 = [copy.copy(r) for r in base_records]
    dup = copy.copy(v2[0])
    dup.split_id = (v2[0].split_id + 1) % 3
    v2.append(dup)
    with pytest.raises(AssertionError, match="structure_key"):
        audit_zero_leakage(v2)

    # Violation 3: chemsys overlap between Track A (0/1/2) and ood_chemsys_test (3)
    v3 = [copy.copy(r) for r in base_records]
    ood_rec = next(r for r in v3 if r.split_id == 3)
    leak_chemsys = _make_crystal(
        "oqmd", "oq-leak", {3: 1, 8: 1}, structure_key="ck_distinct_poly",
    )
    leak_chemsys.chemsys = ood_rec.chemsys
    leak_chemsys.split_id = 0
    v3.append(leak_chemsys)
    with pytest.raises(AssertionError, match="chemsys"):
        audit_zero_leakage(v3)

    # Violation 4: trajectory frame parent_structure_key belonging to a different split
    v4_trajs = [copy.copy(t) for t in base_trajs]
    v4_trajs[0].split_id = (base_records[0].split_id + 1) % 3
    with pytest.raises(AssertionError, match="parent_structure_key"):
        audit_zero_leakage(base_records, trajectories=v4_trajs)
