"""End-to-end TDD suite for Issue #9: chemdb crystal pipeline, report, and CLI commands."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from chemdb.cli import main
from chemdb.crystal.io_csr import get_crystal_slice, load_csr_v4_archive
from chemdb.crystal.io_parquet import (
    read_consensus_parquet,
    read_rejects_csv,
    read_structures_parquet,
)
from chemdb.crystal.pipeline import build_crystal_corpus
from chemdb.crystal.schema import LicenseRedistributionError

SRTIO3_CIF = """data_SrTiO3
_cell_length_a 3.905
_cell_length_b 3.905
_cell_length_c 3.905
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Sr 0.0 0.0 0.0 1.0
Ti 0.5 0.5 0.5 1.0
O  0.5 0.5 0.0 1.0
O  0.5 0.0 0.5 1.0
O  0.0 0.5 0.5 1.0
"""

BATIO3_CIF = """data_BaTiO3
_cell_length_a 4.010
_cell_length_b 4.010
_cell_length_c 4.010
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ba 0.0 0.0 0.0 1.0
Ti 0.5 0.5 0.5 1.0
O  0.5 0.5 0.0 1.0
O  0.5 0.0 0.5 1.0
O  0.0 0.5 0.5 1.0
"""

DISORDERED_BST_CIF = """data_BST70
_diffrn_ambient_temperature 300
_diffrn_ambient_pressure 100
_journal_paper_doi '10.1103/PhysRevB.99.014101'
_cell_length_a 3.965
_cell_length_b 3.965
_cell_length_c 3.965
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ba2+ 0.0 0.0 0.0 0.7
Sr2+ 0.0 0.0 0.0 0.3
Ti4+ 0.5 0.5 0.5 1.0
O2-  0.5 0.5 0.0 1.0
O2-  0.5 0.0 0.5 1.0
O2-  0.0 0.5 0.5 1.0
"""

VACANCY_TIC_CIF = """data_TiC0p85
_diffrn_ambient_temperature 298
_cell_length_a 4.328
_cell_length_b 4.328
_cell_length_c 4.328
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ti 0.0 0.0 0.0 1.0
Ti 0.0 0.5 0.5 1.0
Ti 0.5 0.0 0.5 1.0
Ti 0.5 0.5 0.0 1.0
C  0.5 0.5 0.5 0.85
C  0.5 0.0 0.0 0.85
C  0.0 0.5 0.0 0.85
C  0.0 0.0 0.5 0.85
"""

ORGANIC_METHANE_BOX_CIF = """data_Methane0D
_cell_length_a 6.0
_cell_length_b 6.0
_cell_length_c 6.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C 0.5 0.5 0.5 1.0
H 0.605 0.605 0.605 1.0
H 0.395 0.395 0.605 1.0
H 0.395 0.605 0.395 1.0
H 0.605 0.395 0.395 1.0
"""

COLLISION_CIF = """data_BadCollision
_cell_length_a 4.0
_cell_length_b 4.0
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ti 0.0 0.0 0.0 1.0
O  0.05 0.0 0.0 1.0
"""


def _stage_synthetic_raw_root(raw_root: Path) -> None:
    import csv
    import io

    mp_dir = raw_root / "crystal" / "mp2020"
    mp_dir.mkdir(parents=True, exist_ok=True)
    mp_buf = io.StringIO()
    w_mp = csv.writer(mp_buf)
    w_mp.writerow(["material_id", "pretty_formula", "formation_energy_per_atom", "e_above_hull", "band_gap", "cif"])
    w_mp.writerow(["mp-5229", "SrTiO3", "-3.450", "0.0", "1.85", SRTIO3_CIF])
    w_mp.writerow(["mp-5020", "BaTiO3", "-3.420", "0.0", "1.75", BATIO3_CIF])
    (mp_dir / "train.csv").write_text(mp_buf.getvalue(), encoding="utf-8")

    alex_dir = raw_root / "crystal" / "alexandria"
    alex_dir.mkdir(parents=True, exist_ok=True)
    alex_buf = io.StringIO()
    w_alex = csv.writer(alex_buf)
    w_alex.writerow(["material_id", "pretty_formula", "formation_energy_per_atom", "e_above_hull", "band_gap", "cif"])
    w_alex.writerow(["agm000001", "SrTiO3", "-3.370", "0.0", "1.82", SRTIO3_CIF.replace("3.905", "3.920")])
    w_alex.writerow(["agm000002", "BaTiO3", "-3.340", "0.0", "1.72", BATIO3_CIF.replace("4.010", "4.022")])
    w_alex.writerow(["agm_bad_coll", "TiO", "-1.0", "0.0", "0.0", COLLISION_CIF])
    with zipfile.ZipFile(alex_dir / "alex_mp_20.zip", "w") as zf:
        zf.writestr("train.csv", alex_buf.getvalue())

    cod_dir = raw_root / "crystal" / "cod"
    cod_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cod_dir / "cod_inorganic.zip", "w") as zf:
        zf.writestr("9000001.cif", DISORDERED_BST_CIF)
        zf.writestr("9000002.cif", VACANCY_TIC_CIF)
        zf.writestr("9000003.cif", ORGANIC_METHANE_BOX_CIF)


def test_end_to_end_crystal_pipeline_conservation_calibration_and_csr(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "out_structures"
    _stage_synthetic_raw_root(raw_root)

    res = build_crystal_corpus(
        source_names=["mp2020", "alexandria", "cod"],
        raw_root=raw_root,
        out_dir=out_dir,
        do_fetch=False,
        export_csr=True,
        public_release=True,
        workers=1,
    )

    # Zero silent data loss conservation law: 2 (mp) + 3 (alex) + 3 (cod) = 8 raw records
    assert sum(res.raw_counts.values()) == 8
    assert len(res.structures) + len(res.rejects) == 8
    assert len(res.structures) == 6
    assert len(res.rejects) == 2

    reject_codes = {r.reject_code for r in res.rejects}
    assert reject_codes == {"interatomic_collision", "organic_molecular_crystal"}

    # Verify Parquet, CSV, calibration JSON, build_info, report, and CSR v4 all written
    assert (out_dir / "structures.parquet").exists()
    assert (out_dir / "structure_consensus.parquet").exists()
    assert (out_dir / "structure_rejects.csv").exists()
    assert (out_dir / "calibration_params_v0.2.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "build_info.json").exists()
    assert (out_dir / "export_csr_v4.pt").exists()

    loaded = read_structures_parquet(out_dir / "structures.parquet")
    assert len(loaded) == 6
    rejects_disk = read_rejects_csv(out_dir / "structure_rejects.csv")
    assert len(rejects_disk) == 2
    consensus_disk = read_consensus_parquet(out_dir / "structure_consensus.parquet")
    # 4 unique polymorphs: SrTiO3 (merged mp+alex), BaTiO3 (merged mp+alex), Ba0.7Sr0.3TiO3, TiC0.85
    assert len(consensus_disk) == 4

    # Verify Alexandria +0.080 eV/atom systematic shift was calibrated onto MP2020 (< 5 meV residual)
    alex_srtio3 = next(r for r in loaded if r.source_record_id == "agm000001")
    assert alex_srtio3.e_form_mp2020_cal_eV_per_atom is not None
    assert abs(alex_srtio3.e_form_mp2020_cal_eV_per_atom - (-3.450)) < 0.01

    # Verify zero-copy mmap CSR v4 loads cleanly with weights_only=True
    archive = load_csr_v4_archive(out_dir / "export_csr_v4.pt", mmap=True)
    assert int(archive["crystal_ptr"].numel()) - 1 == 6
    sl0 = get_crystal_slice(archive, 0)
    assert sl0["gram_6"].shape == (6,)


def test_cli_crystal_commands_and_local_ingest_merge_license_gate(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    open_out = tmp_path / "open_master"
    _stage_synthetic_raw_root(raw_root)

    # 1. chemdb crystal sources
    assert main(["crystal", "sources"]) == 0

    # 2. chemdb crystal build --no-fetch --export-csr --public-release
    rc = main(
        [
            "crystal",
            "build",
            "--source",
            "mp2020",
            "--source",
            "alexandria",
            "--source",
            "cod",
            "--raw-dir",
            str(raw_root),
            "--out-dir",
            str(open_out),
            "--no-fetch",
            "--export-csr",
            "--public-release",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    assert (open_out / "export_csr_v4.pt").exists()

    # 3. chemdb ingest-cif on a private local CIF folder merged with open_master
    priv_cifs = tmp_path / "private_icsd_cifs"
    priv_cifs.mkdir()
    (priv_cifs / "icsd_001.cif").write_text(VACANCY_TIC_CIF.replace("4.328", "4.335"), encoding="utf-8")

    merged_out = tmp_path / "merged_local"
    rc_ing = main(
        [
            "ingest-cif",
            str(priv_cifs),
            "--name",
            "icsd_local",
            "--out-dir",
            str(merged_out),
            "--merge-master",
            str(open_out),
        ]
    )
    assert rc_ing == 0
    merged_records = read_structures_parquet(merged_out / "structures.parquet")
    assert len(merged_records) == 7
    assert any(r.source == "icsd_local" and not r.redistributable for r in merged_records)

    # 4. Attempting --public-release CSR export on merged corpus containing redistributable=False MUST fail!
    with pytest.raises(LicenseRedistributionError, match="license_redistribution_violation"):
        main(
            [
                "crystal",
                "export-csr",
                "--parquet",
                str(merged_out / "structures.parquet"),
                "--out",
                str(merged_out / "illegal_public.pt"),
                "--public-release",
            ]
        )

    # Without --public-release, local CSR export succeeds!
    assert (
        main(
            [
                "crystal",
                "export-csr",
                "--parquet",
                str(merged_out / "structures.parquet"),
                "--out",
                str(merged_out / "local_train.pt"),
            ]
        )
        == 0
    )
    info = json.loads((open_out / "build_info.json").read_text(encoding="utf-8"))
    assert info["chemdb_version"] == "0.2.0"
