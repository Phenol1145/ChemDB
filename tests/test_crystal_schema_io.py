"""Tests for ChemDB v0.2.0 Crystal Schema, Parquet/CSV IO, and CSR v4 Tensor Archive (Issue #3)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from chemdb.crystal.io_csr import export_csr_v4, get_crystal_slice, load_csr_v4_archive
from chemdb.crystal.io_parquet import (
    read_consensus_parquet,
    read_rejects_csv,
    read_structures_parquet,
    write_consensus_parquet,
    write_crystal_build_info,
    write_rejects_csv,
    write_structures_parquet,
)
from chemdb.crystal.schema import (
    CONSENSUS_ARROW_SCHEMA,
    STRUCTURES_ARROW_SCHEMA,
    TRAJECTORY_ARROW_SCHEMA,
    CrystalSchemaError,
    LicenseRedistributionError,
    enforce_public_release_gate,
    validate_standardized_crystal,
)
from chemdb.crystal.types import (
    STRUCTURE_TIERS,
    CrystalReject,
    StandardizedCrystal,
    TrajectoryFrame,
    hash_structure_key_int64,
    make_record_id,
)


def _make_ordered_tio2(
    source: str = "mp2020",
    source_record_id: str = "mp-2657",
    *,
    redistributable: bool = True,
    structure_tier: str = "tier1_equilibrium",
    structure_key: str = "ck_0123456789abcdef",
    e_form_cal: float | None = -3.21,
    e_hull: float | None = 0.0,
    split_id: int = 0,
) -> StandardizedCrystal:
    """Ordered stoichiometric rutile TiO2 (N=3 toy primitive cell: 1 Ti + 2 O)."""
    return StandardizedCrystal(
        record_id=make_record_id(source, source_record_id),
        source=source,
        source_record_id=source_record_id,
        upstream_commit_or_version="2023.11.1",
        sha256="a" * 64,
        doi="10.1103/physrevb.1.1",
        license="CC-BY-4.0" if redistributable else "Proprietary",
        redistributable=redistributable,
        method="dft",
        functional="PBE+U",
        temperature_K=0.0,
        pressure_GPa=0.0,
        formula_raw="TiO2",
        formula="TiO2",
        formula_key="O:0.6667|Ti:0.3333",
        formula_key_6dp="O:0.666667|Ti:0.333333",
        chemsys="O-Ti",
        n_elements=2,
        is_stoichiometric=True,
        has_substitutional_disorder=False,
        has_vacancy_disorder=False,
        num_sites_prim=3,
        gram_6=(21.16, 21.16, 8.76, 0.0, 0.0, 0.0),
        volume_A3=62.55,
        min_dist_A=1.94,
        sg_number=136,
        bravais="tP",
        macro_pg="4/mmm",
        wyckoff_signature="2a_4f",
        frac_coords=[(0.0, 0.0, 0.0), (0.305, 0.305, 0.0), (0.695, 0.695, 0.0)],
        orbit_ids=[0, 1, 1],
        site_pg_ids=[410, 415, 415],
        wyckoff_dims=[0, 1, 1],
        site_species_occ=[[(22, 1.0)], [(8, 1.0)], [(8, 1.0)]],
        min_site_total_occupancy=1.0,
        config_entropy_kB_per_site=0.0,
        structure_tier=structure_tier,
        parent_structure_key=None,
        structure_key=structure_key,
        e_tot_raw_eV_per_atom=-8.95,
        e_form_raw_eV_per_atom=-3.18,
        e_form_mp2020_cal_eV_per_atom=e_form_cal,
        e_above_hull_mp2020_eV_per_atom=e_hull,
        band_gap_eV=1.82,
        mag_density=0.0,
        flags="",
        split_id=split_id,
    )


def _make_disordered_bst() -> StandardizedCrystal:
    """Substitutional solid solution Ba0.7Sr0.3TiO3 from COD (experimental, None DFT energies)."""
    s_a = -(0.7 * math.log(0.7) + 0.3 * math.log(0.3))
    return StandardizedCrystal(
        record_id=make_record_id("cod", "cod-1512124"),
        source="cod",
        source_record_id="cod-1512124",
        upstream_commit_or_version="svn-2024",
        sha256="b" * 64,
        doi=None,
        license="CC0-1.0",
        redistributable=True,
        method="exp_xrd",
        functional="exp",
        temperature_K=298.0,
        pressure_GPa=None,
        formula_raw="Ba0.7 Sr0.3 Ti O3",
        formula="Ba0.7Sr0.3TiO3",
        formula_key="Ba:0.1400|O:0.6000|Sr:0.0600|Ti:0.2000",
        formula_key_6dp="Ba:0.140000|O:0.600000|Sr:0.060000|Ti:0.200000",
        chemsys="Ba-O-Sr-Ti",
        n_elements=4,
        is_stoichiometric=False,
        has_substitutional_disorder=True,
        has_vacancy_disorder=False,
        num_sites_prim=5,
        gram_6=(15.76, 15.76, 15.76, 0.0, 0.0, 0.0),
        volume_A3=62.57,
        min_dist_A=1.985,
        sg_number=221,
        bravais="cP",
        macro_pg="m-3m",
        wyckoff_signature="1a_1b_3c",
        frac_coords=[
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5),
        ],
        orbit_ids=[0, 1, 2, 2, 2],
        site_pg_ids=[950, 951, 954, 954, 954],
        wyckoff_dims=[0, 0, 0, 0, 0],
        site_species_occ=[
            [(56, 0.7), (38, 0.3)],
            [(22, 1.0)],
            [(8, 1.0)],
            [(8, 1.0)],
            [(8, 1.0)],
        ],
        min_site_total_occupancy=1.0,
        config_entropy_kB_per_site=float(s_a / 5.0),
        structure_tier="tier2_exp_disordered",
        parent_structure_key=None,
        structure_key="ck_bst0700300000001",
        e_tot_raw_eV_per_atom=None,
        e_form_raw_eV_per_atom=None,
        e_form_mp2020_cal_eV_per_atom=None,
        e_above_hull_mp2020_eV_per_atom=None,
        band_gap_eV=None,
        mag_density=None,
        flags="split_site_merged;missing_doi",
        split_id=1,
    )


def _make_vacancy_tic() -> StandardizedCrystal:
    """Vacancy-disordered rock-salt TiC0.85[]0.15 with explicit z=0 vacancy."""
    s_c = -(0.85 * math.log(0.85) + 0.15 * math.log(0.15))
    return StandardizedCrystal(
        record_id=make_record_id("cod", "cod-9008566"),
        source="cod",
        source_record_id="cod-9008566",
        upstream_commit_or_version="svn-2024",
        sha256="c" * 64,
        doi="10.1016/j.actamat.2020.01.001",
        license="CC0-1.0",
        redistributable=True,
        method="exp_neutron",
        functional="exp",
        temperature_K=None,
        pressure_GPa=0.0001,
        formula_raw="Ti C0.85",
        formula="TiC0.85",
        formula_key="C:0.4595|Ti:0.5405",
        formula_key_6dp="C:0.459459|Ti:0.540541",
        chemsys="C-Ti",
        n_elements=2,
        is_stoichiometric=False,
        has_substitutional_disorder=False,
        has_vacancy_disorder=True,
        num_sites_prim=2,
        gram_6=(9.36, 9.36, 9.36, 4.68, 4.68, 4.68),
        volume_A3=20.25,
        min_dist_A=2.16,
        sg_number=225,
        bravais="cF",
        macro_pg="m-3m",
        wyckoff_signature="4a_4b",
        frac_coords=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        orbit_ids=[0, 1],
        site_pg_ids=[965, 966],
        wyckoff_dims=[0, 0],
        site_species_occ=[[(22, 1.0)], [(6, 0.85), (0, 0.15)]],
        min_site_total_occupancy=0.85,
        config_entropy_kB_per_site=float(s_c / 2.0),
        structure_tier="tier2_exp_disordered",
        parent_structure_key=None,
        structure_key="ck_tic085vac0150001",
        e_tot_raw_eV_per_atom=None,
        e_form_raw_eV_per_atom=None,
        e_form_mp2020_cal_eV_per_atom=None,
        e_above_hull_mp2020_eV_per_atom=None,
        band_gap_eV=None,
        mag_density=None,
        flags="ambient_temperature_missing",
        split_id=2,
    )


# ---------------------------------------------------------------------------
# 1. Arrow Schema & Validation Tests
# ---------------------------------------------------------------------------


def test_exception_hierarchy() -> None:
    assert issubclass(LicenseRedistributionError, RuntimeError)
    assert issubclass(CrystalSchemaError, ValueError)


def test_structures_arrow_schema_exact_fields_and_types() -> None:
    expected: list[tuple[str, pa.DataType]] = [
        ("record_id", pa.string()),
        ("source", pa.string()),
        ("source_record_id", pa.string()),
        ("upstream_commit_or_version", pa.string()),
        ("sha256", pa.string()),
        ("doi", pa.string()),
        ("license", pa.string()),
        ("redistributable", pa.bool_()),
        ("method", pa.string()),
        ("functional", pa.string()),
        ("temperature_K", pa.float32()),
        ("pressure_GPa", pa.float32()),
        ("formula_raw", pa.string()),
        ("formula", pa.string()),
        ("formula_key", pa.string()),
        ("formula_key_6dp", pa.string()),
        ("chemsys", pa.string()),
        ("n_elements", pa.uint8()),
        ("is_stoichiometric", pa.bool_()),
        ("has_substitutional_disorder", pa.bool_()),
        ("has_vacancy_disorder", pa.bool_()),
        ("num_sites_prim", pa.int32()),
        ("gram_6", pa.list_(pa.float32(), 6)),
        ("volume_A3", pa.float32()),
        ("min_dist_A", pa.float32()),
        ("sg_number", pa.int16()),
        ("bravais", pa.string()),
        ("macro_pg", pa.string()),
        ("wyckoff_signature", pa.string()),
        ("frac_coords", pa.list_(pa.list_(pa.float32(), 3))),
        ("orbit_ids", pa.list_(pa.int32())),
        ("site_pg_ids", pa.list_(pa.int16())),
        ("wyckoff_dims", pa.list_(pa.uint8())),
        ("structure_key", pa.string()),
        (
            "site_species_occ",
            pa.list_(pa.list_(pa.struct([("z", pa.uint8()), ("occ", pa.float32())]))),
        ),
        ("min_site_total_occupancy", pa.float32()),
        ("config_entropy_kB_per_site", pa.float32()),
        ("structure_tier", pa.string()),
        ("parent_structure_key", pa.string()),
        ("e_tot_raw_eV_per_atom", pa.float32()),
        ("e_form_raw_eV_per_atom", pa.float32()),
        ("e_form_mp2020_cal_eV_per_atom", pa.float32()),
        ("e_above_hull_mp2020_eV_per_atom", pa.float32()),
        ("band_gap_eV", pa.float32()),
        ("mag_density", pa.float32()),
        ("flags", pa.string()),
        ("split_id", pa.uint8()),
    ]
    actual = [(field.name, field.type) for field in STRUCTURES_ARROW_SCHEMA]
    assert actual == expected


def test_consensus_and_trajectory_arrow_schemas() -> None:
    expected_consensus = [
        ("structure_key", pa.string()),
        ("chemsys", pa.string()),
        ("formula_key_6dp", pa.string()),
        ("sg_number", pa.int16()),
        ("wyckoff_signature", pa.string()),
        ("num_sites_prim", pa.int32()),
        ("n_records", pa.int32()),
        ("n_sources", pa.int32()),
        ("n_dois", pa.int32()),
        ("sources", pa.list_(pa.string())),
        ("source_record_ids", pa.list_(pa.string())),
        ("dois", pa.list_(pa.string())),
        ("e_form_min", pa.float32()),
        ("e_form_max", pa.float32()),
        ("e_form_median", pa.float32()),
        ("e_form_span_meV", pa.float32()),
        ("e_above_hull_min", pa.float32()),
        ("volume_min_A3", pa.float32()),
        ("volume_max_A3", pa.float32()),
        ("volume_span_pct", pa.float32()),
        ("conflict_flag", pa.bool_()),
        ("canonical_representative_id", pa.string()),
    ]
    assert [(f.name, f.type) for f in CONSENSUS_ARROW_SCHEMA] == expected_consensus

    traj_fields = {f.name for f in dataclasses.fields(TrajectoryFrame)}
    assert {f.name for f in TRAJECTORY_ARROW_SCHEMA} == traj_fields


def test_validate_standardized_crystal_and_public_release_gate() -> None:
    validate_standardized_crystal(_make_ordered_tio2())
    validate_standardized_crystal(_make_disordered_bst())
    validate_standardized_crystal(_make_vacancy_tic())

    bad_occ = dataclasses.replace(
        _make_ordered_tio2(),
        site_species_occ=[[(22, 0.8)], [(8, 1.0)], [(8, 1.0)]],
    )
    with pytest.raises(CrystalSchemaError, match="simplex|occupancy|1.0"):
        validate_standardized_crystal(bad_occ)

    bad_z = dataclasses.replace(
        _make_ordered_tio2(),
        site_species_occ=[[(119, 1.0)], [(8, 1.0)], [(8, 1.0)]],
    )
    with pytest.raises(CrystalSchemaError):
        validate_standardized_crystal(bad_z)

    bad_sites = dataclasses.replace(_make_ordered_tio2(), num_sites_prim=4)
    with pytest.raises(CrystalSchemaError):
        validate_standardized_crystal(bad_sites)

    bad_sg = dataclasses.replace(_make_ordered_tio2(), sg_number=231)
    with pytest.raises(CrystalSchemaError):
        validate_standardized_crystal(bad_sg)

    enforce_public_release_gate([_make_ordered_tio2(), _make_disordered_bst()])
    non_redist = _make_ordered_tio2(source="icsd_local", source_record_id="icsd-1", redistributable=False)
    with pytest.raises(LicenseRedistributionError, match="license_redistribution_violation"):
        enforce_public_release_gate([_make_ordered_tio2(), non_redist])


# ---------------------------------------------------------------------------
# 2. Parquet, CSV, and Build-Info IO Tests
# ---------------------------------------------------------------------------


def test_structures_parquet_roundtrip_and_zstd(tmp_path: Path) -> None:
    records = [_make_ordered_tio2(), _make_disordered_bst(), _make_vacancy_tic()]
    out_path = tmp_path / "structures" / "structures.parquet"

    written = write_structures_parquet(records, out_path, chunk_size=2, public_release=True)
    assert written == 3
    assert out_path.exists()

    meta = pq.ParquetFile(out_path).metadata
    assert meta.num_rows == 3
    assert "ZSTD" in meta.row_group(0).column(0).compression.upper()

    loaded = read_structures_parquet(out_path)
    assert len(loaded) == 3

    for orig, rec in zip(records, loaded, strict=True):
        assert rec.record_id == orig.record_id
        assert rec.source == orig.source
        assert rec.doi == orig.doi
        assert rec.redistributable == orig.redistributable
        assert rec.num_sites_prim == orig.num_sites_prim
        assert rec.sg_number == orig.sg_number
        assert rec.structure_key == orig.structure_key
        assert rec.structure_tier == orig.structure_tier
        assert rec.split_id == orig.split_id
        assert len(rec.gram_6) == 6
        assert rec.gram_6 == pytest.approx(orig.gram_6, rel=1e-6)
        assert len(rec.site_species_occ) == orig.num_sites_prim
        for s_orig, s_rec in zip(orig.site_species_occ, rec.site_species_occ, strict=True):
            assert [z for z, _ in s_rec] == [z for z, _ in s_orig]
            assert [p for _, p in s_rec] == pytest.approx([p for _, p in s_orig], abs=1e-6)
        if orig.e_form_mp2020_cal_eV_per_atom is None:
            assert rec.e_form_mp2020_cal_eV_per_atom is None
        else:
            assert rec.e_form_mp2020_cal_eV_per_atom == pytest.approx(orig.e_form_mp2020_cal_eV_per_atom, abs=1e-6)


def test_structures_parquet_empty_list(tmp_path: Path) -> None:
    out_path = tmp_path / "empty_structures.parquet"
    written = write_structures_parquet([], out_path)
    assert written == 0
    assert out_path.exists()
    tbl = pq.read_table(out_path)
    assert tbl.num_rows == 0
    assert [(f.name, f.type) for f in tbl.schema] == [(f.name, f.type) for f in STRUCTURES_ARROW_SCHEMA]
    assert read_structures_parquet(out_path) == []


def test_structures_parquet_guards_tier3_occupancy_and_public_release(tmp_path: Path) -> None:
    tier3_rec = _make_ordered_tio2(structure_tier="tier3_trajectory")
    tier3_rec = dataclasses.replace(tier3_rec, parent_structure_key="ck_0123456789abcdef")
    p_tier3 = tmp_path / "tier3_attempt.parquet"
    with pytest.raises(
        CrystalSchemaError,
        match="tier3_trajectory rows are forbidden in structures.parquet; use trajectories/ partition",
    ):
        write_structures_parquet([_make_ordered_tio2(), tier3_rec], p_tier3, chunk_size=1)
    assert not p_tier3.exists()

    bad_occ = dataclasses.replace(
        _make_vacancy_tic(),
        site_species_occ=[[(22, 1.0)], [(6, 0.85)]],  # missing vacancy (0, 0.15) -> sum = 0.85 != 1.0
    )
    p_occ = tmp_path / "bad_occ.parquet"
    with pytest.raises(CrystalSchemaError):
        write_structures_parquet([bad_occ], p_occ)
    assert not p_occ.exists()

    non_redist = _make_ordered_tio2(source="oqmd", source_record_id="oqmd-99", redistributable=False)
    p_pub = tmp_path / "pub_fail.parquet"
    with pytest.raises(LicenseRedistributionError, match="license_redistribution_violation"):
        write_structures_parquet([_make_ordered_tio2(), non_redist], p_pub, chunk_size=1, public_release=True)
    assert not p_pub.exists()


def test_consensus_parquet_roundtrip_and_guard(tmp_path: Path) -> None:
    rows = [
        {
            "structure_key": "ck_0123456789abcdef",
            "chemsys": "O-Ti",
            "formula_key_6dp": "O:0.666667|Ti:0.333333",
            "sg_number": 136,
            "wyckoff_signature": "2a_4f",
            "num_sites_prim": 3,
            "n_records": 2,
            "n_sources": 2,
            "n_dois": 1,
            "sources": ["alexandria", "mp2020"],
            "source_record_ids": ["alexandria:agm001", "mp2020:mp-2657"],
            "dois": ["10.1103/physrevb.1.1"],
            "e_form_min": -3.23,
            "e_form_max": -3.21,
            "e_form_median": -3.22,
            "e_form_span_meV": 20.0,
            "e_above_hull_min": 0.0,
            "volume_min_A3": 62.10,
            "volume_max_A3": 62.55,
            "volume_span_pct": 0.72,
            "conflict_flag": False,
            "canonical_representative_id": make_record_id("mp2020", "mp-2657"),
        }
    ]
    out_path = tmp_path / "structure_consensus.parquet"
    write_consensus_parquet(rows, out_path)
    loaded = read_consensus_parquet(out_path)
    assert len(loaded) == 1
    assert loaded[0]["structure_key"] == "ck_0123456789abcdef"
    assert loaded[0]["sources"] == ["alexandria", "mp2020"]
    assert loaded[0]["conflict_flag"] is False
    assert loaded[0]["e_form_span_meV"] == pytest.approx(20.0)

    empty_path = tmp_path / "empty_consensus.parquet"
    write_consensus_parquet([], empty_path)
    assert read_consensus_parquet(empty_path) == []

    bad_row = dict(rows[0], structure_tier="tier3_trajectory")
    with pytest.raises(CrystalSchemaError, match="tier3_trajectory"):
        write_consensus_parquet([bad_row], tmp_path / "bad_consensus.parquet")


def test_rejects_csv_and_build_info_roundtrip(tmp_path: Path) -> None:
    rejects = [
        CrystalReject(
            source="cod",
            source_record_id="cod-1000001",
            formula_raw='Ba0.7, "Sr0.3" TiO3',
            reject_code="occupancy_overfull",
            detail="sum_occ=1.180 at site 0 (Ba, Sr)",
            sha256="d" * 64,
        ),
        CrystalReject(
            source="aflow",
            source_record_id="aflow:abc",
            formula_raw="Fe2O3",
            reject_code="interatomic_collision",
            detail="min_dist=0.412A between site 2 (O) and site 5 (Fe)",
            sha256="e" * 64,
        ),
    ]
    csv_path = tmp_path / "structure_rejects.csv"
    count = write_rejects_csv(rejects, csv_path)
    assert count == 2
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "source,source_record_id,formula_raw,reject_code,detail,sha256"
    assert read_rejects_csv(csv_path) == rejects

    empty_csv = tmp_path / "empty_rejects.csv"
    assert write_rejects_csv([], empty_csv) == 0
    assert read_rejects_csv(empty_csv) == []

    build_path = tmp_path / "build_info.json"
    info = {"schema_version": "0.2.0", "sources": {"mp2020": {"rows": 3}}, "public_release": True}
    write_crystal_build_info(build_path, info)
    assert json.loads(build_path.read_text(encoding="utf-8")) == info


# ---------------------------------------------------------------------------
# 3. CSR v4 Tensor Archive Export & O(1) Slice Tests
# ---------------------------------------------------------------------------


def test_export_csr_v4_exact_layout_and_parquet_parity(tmp_path: Path) -> None:
    r_tio2_mp = _make_ordered_tio2(
        source="mp2020",
        source_record_id="mp-2657",
        structure_key="ck_rutile_tio2_0001",
        e_form_cal=-3.21,
        e_hull=0.0,
        split_id=0,
    )
    # Duplicate polymorph from lower-priority source (oqmd) to test deduplicate_by_structure_key
    r_tio2_oqmd = _make_ordered_tio2(
        source="oqmd",
        source_record_id="oqmd-100",
        structure_key="ck_rutile_tio2_0001",
        e_form_cal=-3.25,
        e_hull=0.01,
        split_id=0,
    )
    r_bst = _make_disordered_bst()  # e_hull is None -> MUST be kept!
    r_tic = _make_vacancy_tic()  # vacancy z=0, e_hull is None -> MUST be kept!
    # High-hull outlier (> 1.0 eV/atom) -> filtered out by max_e_hull=1.0
    r_high_hull = _make_ordered_tio2(
        source="wbm",
        source_record_id="wbm-999",
        structure_key="ck_high_hull_000001",
        e_form_cal=0.5,
        e_hull=1.45,
    )
    # Large primitive cell (> 5 sites when max_sites_prim=5) -> filtered out
    r_large = dataclasses.replace(
        _make_ordered_tio2(source="alexandria", source_record_id="agm-big", structure_key="ck_large_cell_00001"),
        num_sites_prim=6,
        frac_coords=[(0.0, 0.0, float(i) / 6.0) for i in range(6)],
        orbit_ids=[0] * 6,
        site_pg_ids=[1] * 6,
        wyckoff_dims=[3] * 6,
        site_species_occ=[[(14, 1.0)] for _ in range(6)],
    )

    records = [r_tio2_oqmd, r_tio2_mp, r_bst, r_tic, r_high_hull, r_large]
    parquet_path = tmp_path / "structures.parquet"
    write_structures_parquet(records, parquet_path)

    pt_mem = tmp_path / "csr_from_mem.pt"
    pt_pq = tmp_path / "csr_from_parquet.pt"

    stats_mem = export_csr_v4(
        records,
        pt_mem,
        public_release=True,
        max_sites_prim=5,
        max_e_hull=1.0,
        deduplicate_by_structure_key=True,
    )
    stats_pq = export_csr_v4(
        parquet_path,
        pt_pq,
        public_release=True,
        max_sites_prim=5,
        max_e_hull=1.0,
        deduplicate_by_structure_key=True,
    )
    assert stats_mem == stats_pq
    assert stats_mem["num_crystals"] == 3  # r_tio2_mp (canonical over oqmd), r_bst, r_tic

    # Verify zero-pickle weights_only=True + mmap=True load directly via torch.load
    raw_loaded = torch.load(pt_pq, mmap=True, weights_only=True)
    archive_mem = load_csr_v4_archive(pt_mem, mmap=True)
    archive_pq = load_csr_v4_archive(pt_pq, mmap=True)

    expected_keys_dtypes = {
        "format_version": torch.int32,
        "crystal_ptr": torch.int64,
        "gram_6": torch.float32,
        "sg_number": torch.int16,
        "structure_tier_id": torch.uint8,
        "e_form_cal": torch.float32,
        "e_hull": torch.float32,
        "band_gap_eV": torch.float32,
        "temperature_K": torch.float32,
        "structure_key_hash": torch.int64,
        "split_id": torch.uint8,
        "frac_coords": torch.float32,
        "orbit_ids": torch.int32,
        "site_pg_ids": torch.int16,
        "wyckoff_dims": torch.uint8,
        "occ_ptr": torch.int64,
        "occ_z": torch.uint8,
        "occ_prob": torch.float32,
    }
    assert set(raw_loaded.keys()) == set(expected_keys_dtypes.keys())
    for key, dt in expected_keys_dtypes.items():
        assert archive_pq[key].dtype == dt
        assert torch.equal(
            torch.nan_to_num(archive_mem[key], nan=-9999.0),
            torch.nan_to_num(archive_pq[key], nan=-9999.0),
        )
        if archive_pq[key].is_floating_point():
            assert torch.equal(torch.isnan(archive_mem[key]), torch.isnan(archive_pq[key]))

    # M = 3 crystals: N_0 = 3 (TiO2), N_1 = 5 (BST), N_2 = 2 (TiC0.85) -> S_tot = 10
    # K_0 = 3, K_1 = 6 (A site has 2 species + 4 ordered sites), K_2 = 3 (Ti + C + Vac) -> K_tot = 12
    assert archive_pq["format_version"].tolist() == [4]
    assert archive_pq["crystal_ptr"].tolist() == [0, 3, 8, 10]
    assert archive_pq["gram_6"].shape == (3, 6)
    assert archive_pq["sg_number"].tolist() == [136, 221, 225]
    assert archive_pq["structure_tier_id"].tolist() == [
        STRUCTURE_TIERS["tier1_equilibrium"],
        STRUCTURE_TIERS["tier2_exp_disordered"],
        STRUCTURE_TIERS["tier2_exp_disordered"],
    ]
    assert archive_pq["split_id"].tolist() == [0, 1, 2]
    assert archive_pq["structure_key_hash"].tolist() == [
        hash_structure_key_int64("ck_rutile_tio2_0001"),
        hash_structure_key_int64("ck_bst0700300000001"),
        hash_structure_key_int64("ck_tic085vac0150001"),
    ]
    # Canonical representative for TiO2 must be mp2020 (-3.21), NOT oqmd (-3.25)
    assert archive_pq["e_form_cal"][0].item() == pytest.approx(-3.21, abs=1e-5)
    assert math.isnan(archive_pq["e_form_cal"][1].item())
    assert math.isnan(archive_pq["e_hull"][1].item())
    assert math.isnan(archive_pq["temperature_K"][2].item())
    assert archive_pq["frac_coords"].shape == (10, 3)
    assert archive_pq["occ_ptr"].shape == (11,)
    assert archive_pq["occ_z"].shape == (12,)
    assert archive_pq["occ_prob"].shape == (12,)

    # Verify O(1) get_crystal_slice on vacancy-disordered TiC0.85[]0.15 (m = 2)
    sl_tic = get_crystal_slice(archive_pq, 2)
    assert set(sl_tic.keys()) == {
        "gram_6",
        "sg_number",
        "frac_coords",
        "orbit_ids",
        "site_pg_ids",
        "wyckoff_dims",
        "local_occ_ptr",
        "occ_z",
        "occ_prob",
    }
    assert sl_tic["sg_number"].item() == 225
    assert sl_tic["frac_coords"].shape == (2, 3)
    assert sl_tic["local_occ_ptr"].tolist() == [0, 1, 3]
    assert sl_tic["occ_z"].tolist() == [22, 6, 0]
    assert sl_tic["occ_prob"].tolist() == pytest.approx([1.0, 0.85, 0.15], abs=1e-6)

    with pytest.raises(IndexError):
        get_crystal_slice(archive_pq, 3)
    with pytest.raises(IndexError):
        get_crystal_slice(archive_pq, -1)


def test_export_csr_v4_public_release_checks_before_filtering(tmp_path: Path) -> None:
    # Non-redistributable record has e_hull = 5.0 (> max_e_hull=1.0), so filtering would drop it
    # if the license gate were mistakenly applied after filtering.
    clean = _make_ordered_tio2(redistributable=True)
    tainted_filtered = _make_ordered_tio2(
        source="icsd_local",
        source_record_id="icsd-999",
        redistributable=False,
        e_hull=5.0,
    )
    pq_path = tmp_path / "mixed_private.parquet"
    write_structures_parquet([clean, tainted_filtered], pq_path, public_release=False)

    with pytest.raises(LicenseRedistributionError, match="license_redistribution_violation"):
        export_csr_v4([clean, tainted_filtered], tmp_path / "out1.pt", public_release=True, max_e_hull=1.0)

    with pytest.raises(LicenseRedistributionError, match="license_redistribution_violation"):
        export_csr_v4(pq_path, tmp_path / "out2.pt", public_release=True, max_e_hull=1.0)


def test_export_csr_v4_empty_archive(tmp_path: Path) -> None:
    out_pt = tmp_path / "empty.pt"
    stats = export_csr_v4([], out_pt)
    assert stats["num_crystals"] == 0
    arch = load_csr_v4_archive(out_pt)
    assert arch["format_version"].tolist() == [4]
    assert arch["crystal_ptr"].tolist() == [0]
    assert arch["occ_ptr"].tolist() == [0]
    assert arch["gram_6"].shape == (0, 6)
    assert arch["frac_coords"].shape == (0, 3)


def test_export_csr_v4_rejects_corrupted_parquet_occupancy_simplex(tmp_path: Path) -> None:
    rec = _make_ordered_tio2()
    good_pq = tmp_path / "good.parquet"
    write_structures_parquet([rec], good_pq)

    # Tamper with site_species_occ directly at the Arrow level (occ = 0.5 instead of 1.0)
    tbl = pq.read_table(good_pq)
    bad_occ_col = pa.array(
        [[[{"z": 22, "occ": 0.5}], [{"z": 8, "occ": 1.0}], [{"z": 8, "occ": 1.0}]]],
        type=STRUCTURES_ARROW_SCHEMA.field("site_species_occ").type,
    )
    bad_tbl = tbl.set_column(tbl.schema.get_field_index("site_species_occ"), "site_species_occ", bad_occ_col)
    bad_pq = tmp_path / "corrupted_occ.parquet"
    pq.write_table(bad_tbl, bad_pq)

    with pytest.raises(CrystalSchemaError, match="simplex"):
        export_csr_v4(bad_pq, tmp_path / "should_not_exist.pt")

