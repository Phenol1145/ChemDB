"""Offline TDD tests for ChemDB v0.2.0 Tier-1, Tier-2, and Local crystal source connectors."""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import json
import sqlite3
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pytest

from chemdb.crystal.sources import (
    CRYSTAL_REGISTRY,
    LOCAL_RESTRICTED_SOURCES,
    OPEN_MASTER_SOURCES,
    CrystalSource,
    fetch_crystal_source,
    get_crystal_source,
    iter_local_cif_archive,
)
from chemdb.crystal.sources.base import iter_json_stream
from chemdb.crystal.sources.tier1 import fetch_mc3d_optimade
from chemdb.crystal.sources.tier2_and_local import fetch_cod_inorganic_sample
from chemdb.crystal.types import RawCrystalInput
from chemdb.sources.base import ChecksumError, RemoteFile

SAMPLE_SRTIO3_CIF = """data_SrTiO3
_chemical_formula_sum 'Sr Ti O3'
_cell_length_a 3.905
_cell_length_b 3.905
_cell_length_c 3.905
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P m -3 m'
_symmetry_Int_Tables_number 221
loop_
 _atom_site_label
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
 Sr1 Sr 0.0 0.0 0.0 1.0
 Ti1 Ti 0.5 0.5 0.5 1.0
 O1 O 0.5 0.5 0.0 1.0
 O2 O 0.5 0.0 0.5 1.0
 O3 O 0.0 0.5 0.5 1.0
"""

SAMPLE_DISORDERED_COD_CIF = """data_1512124
_cod_database_code 1512124
_chemical_formula_sum 'Ba0.7 Sr0.3 Ti O3'
_journal_paper_doi 10.1107/S0108768100001234
_diffrn_ambient_temperature 298(2)
_diffrn_ambient_pressure 101.3(5)
_cell_length_a 3.971
_cell_length_b 3.971
_cell_length_c 3.971
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
 _atom_site_label
 _atom_site_type_symbol
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
 Ba1 Ba 0.0 0.0 0.0 0.7
 Sr1 Sr 0.0 0.0 0.0 0.3
 Ti1 Ti 0.5 0.5 0.5 1.0
 O1 O 0.5 0.5 0.0 1.0
"""

SAMPLE_POSCAR = """SrTiO3 cubic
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


def _sample_pmg_structure(a: float = 3.905) -> dict:
    return {
        "@module": "pymatgen.core.structure",
        "@class": "Structure",
        "lattice": {
            "matrix": [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        },
        "sites": [
            {"species": [{"element": "Sr", "occu": 1.0}], "abc": [0.0, 0.0, 0.0]},
            {"species": [{"element": "Ti", "occu": 1.0}], "abc": [0.5, 0.5, 0.5]},
            {"species": [{"element": "O", "occu": 1.0}], "abc": [0.5, 0.5, 0.0]},
            {"species": [{"element": "O", "occu": 1.0}], "abc": [0.5, 0.0, 0.5]},
            {"species": [{"element": "O", "occu": 1.0}], "abc": [0.0, 0.5, 0.5]},
        ],
    }


def test_registry_and_license_audit(tmp_path: Path) -> None:
    assert OPEN_MASTER_SOURCES == (
        "mp2020",
        "alexandria",
        "gnome",
        "wbm",
        "jarvis_dft",
        "mc3d",
        "cod",
    )
    assert LOCAL_RESTRICTED_SOURCES == (
        "oqmd",
        "aflow",
        "icsd_local",
        "pcd_local",
    )
    assert set(CRYSTAL_REGISTRY) == set(OPEN_MASTER_SOURCES) | set(LOCAL_RESTRICTED_SOURCES)

    for name in OPEN_MASTER_SOURCES:
        src = get_crystal_source(name)
        assert isinstance(src, CrystalSource)
        assert src.redistributable is True
        assert src.license
        assert src.upstream_version
        assert src.raw_dir(tmp_path) == tmp_path / "crystal" / name

    for name in LOCAL_RESTRICTED_SOURCES:
        src = get_crystal_source(name)
        assert src.redistributable is False
        assert src.files == ()
        assert src.license

    assert get_crystal_source("cod").tier == "tier2_exp_disordered"
    assert get_crystal_source("mp2020").tier == "tier1_equilibrium"

    with pytest.raises(KeyError):
        get_crystal_source("nonexistent_crystal_db")


def test_fetch_crystal_source_streams_1mb_chunks_and_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"ABCD" * (650 * 1024)  # 2.6 MB (> 2 x 1 MB chunks)
    expected_sha = hashlib.sha256(payload).hexdigest()
    read_sizes: list[int | None] = []

    class FakeResponse:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def read(self, size: int | None = None) -> bytes:
            read_sizes.append(size)
            return self._buf.read(size)

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120.0: FakeResponse(payload))

    src = CrystalSource(
        name="synthetic_src",
        tier="tier1_equilibrium",
        title="Synthetic",
        homepage="https://example.org",
        license="CC-BY-4.0",
        citation="Test (2026)",
        doi="10.0000/test",
        upstream_version="v1.0",
        redistributable=True,
        files=(RemoteFile(url="https://example.org/archive.bin", filename="archive.bin", sha256=expected_sha),),
        iter_records=lambda p: iter(()),
    )

    paths = fetch_crystal_source(src, tmp_path)
    assert len(paths) == 1
    assert paths[0].read_bytes() == payload
    # Confirm chunked reads of 1 MB (never unchunked read(None))
    assert None not in read_sizes
    assert all(sz == (1 << 20) for sz in read_sizes)
    assert len(read_sizes) >= 3
    assert not list((tmp_path / "crystal" / "synthetic_src").glob("*.part"))

    manifest = json.loads((tmp_path / "crystal" / "synthetic_src" / "MANIFEST.json").read_text())
    assert manifest["source"] == "synthetic_src"
    assert manifest["upstream_version"] == "v1.0"
    assert manifest["license"] == "CC-BY-4.0"
    assert manifest["redistributable"] is True
    assert manifest["files"][0]["sha256"] == expected_sha
    assert manifest["files"][0]["url"] == "https://example.org/archive.bin"

    # Bad sha256 must raise ChecksumError
    bad_src = CrystalSource(
        name="bad_src",
        tier="tier1_equilibrium",
        title="Bad",
        homepage="https://example.org",
        license="CC-BY-4.0",
        citation="Test (2026)",
        doi="10.0000/test",
        upstream_version="v1.0",
        redistributable=True,
        files=(RemoteFile(url="https://example.org/archive.bin", filename="archive.bin", sha256="0" * 64),),
        iter_records=lambda p: iter(()),
    )
    with pytest.raises(ChecksumError):
        fetch_crystal_source(bad_src, tmp_path, force=True)


def test_mp2020_computed_entries_and_mp20_csv_fallback(tmp_path: Path) -> None:
    src = get_crystal_source("mp2020")
    raw_dir = tmp_path / "mp_cse"
    raw_dir.mkdir()

    cse_payload = {
        "mp-5229": {
            "@class": "ComputedStructureEntry",
            "entry_id": "mp-5229",
            "energy": -35.0,  # 5 atoms -> -7.0 eV/atom
            "parameters": {"run_type": "GGA+U"},
            "structure": _sample_pmg_structure(),
        },
        "mp-9999-r2scan": {
            "@class": "ComputedStructureEntry",
            "entry_id": "mp-9999-r2scan",
            "energy": -40.0,  # 5 atoms -> -8.0 eV/atom
            "parameters": {"run_type": "r2SCAN"},
            "structure": _sample_pmg_structure(3.88),
        },
    }
    with gzip.open(raw_dir / "2023-02-07-mp-computed-structure-entries.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(cse_payload, fh)

    energies_csv = (
        "material_id,formula,energy_per_atom,formation_energy_per_atom,e_above_hull,band_gap\n"
        "mp-5229,SrTiO3,-7.412,-3.485,0.0,1.82\n"
        "mp-9999-r2scan,SrTiO3,-8.000,-3.510,0.0,2.15\n"
    )
    with gzip.open(raw_dir / "2023-01-10-mp-energies.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write(energies_csv)

    records = list(src.iter_records(raw_dir))
    assert len(records) == 2
    by_id = {r.source_record_id: r for r in records}

    r1 = by_id["mp-5229"]
    assert isinstance(r1, RawCrystalInput)
    assert r1.source == "mp2020"
    assert r1.redistributable is True
    assert r1.license == "CC-BY-4.0"
    assert r1.method == "dft"
    assert r1.functional == "PBE+U"
    assert r1.format == "pmg_dict"
    assert r1.temperature_K == 0.0
    assert r1.pressure_GPa == 0.0
    assert r1.e_tot_raw_eV_per_atom == pytest.approx(-7.0)
    assert r1.e_form_raw_eV_per_atom == pytest.approx(-3.485)
    assert r1.band_gap_eV == pytest.approx(1.82)

    r2 = by_id["mp-9999-r2scan"]
    assert r2.functional == "r2SCAN"
    assert r2.e_tot_raw_eV_per_atom == pytest.approx(-8.0)
    assert r2.e_form_raw_eV_per_atom == pytest.approx(-3.510)

    # Test MP-20 CSV zip fallback
    fallback_dir = tmp_path / "mp_20_fallback"
    fallback_dir.mkdir()
    csv_body = (
        "material_id,pretty_formula,formation_energy_per_atom,e_above_hull,band_gap,cif\n"
        f'mp-5229,SrTiO3,-3.485,0.0,1.82,"{SAMPLE_SRTIO3_CIF}"\n'
    )
    with zipfile.ZipFile(fallback_dir / "mp_20.zip", "w") as zf:
        zf.writestr("mp_20/train.csv", csv_body)

    fb_records = list(src.iter_records(fallback_dir))
    assert len(fb_records) == 1
    assert fb_records[0].source_record_id == "mp-5229"
    assert fb_records[0].format == "cif"
    assert fb_records[0].e_form_raw_eV_per_atom == pytest.approx(-3.485)
    assert fb_records[0].band_gap_eV == pytest.approx(1.82)


def test_alexandria_zip_dedup_and_bz2_functional_separation(tmp_path: Path) -> None:
    src = get_crystal_source("alexandria")
    raw_dir = tmp_path / "alex"
    raw_dir.mkdir()

    # 1. alex_mp_20.zip containing agm* (keep) and mp-*/mvc-* (skip so mp2020 isn't duplicated!)
    csv_text = (
        "material_id,pretty_formula,formation_energy_per_atom,dft_band_gap,cif\n"
        f'agm000111,SrTiO3,-3.42,1.79,"{SAMPLE_SRTIO3_CIF}"\n'
        f'mp-5229,SrTiO3,-3.48,1.82,"{SAMPLE_SRTIO3_CIF}"\n'
        f'mvc-100,SrTiO3,-3.40,1.75,"{SAMPLE_SRTIO3_CIF}"\n'
    )
    with zipfile.ZipFile(raw_dir / "alex_mp_20.zip", "w") as zf:
        zf.writestr("train.csv", csv_text)

    # 2. Bochum ICAMS .json.bz2 shards across PBE, PBEsol, and SCAN
    for fname, mat_id in [
        ("alexandria_000.json.bz2", "agm100_pbe"),
        ("alexandria_ps_000.json.bz2", "agm100_pbesol"),
        ("alexandria_scan_000.json.bz2", "agm100_scan"),
    ]:
        shard = {
            "entries": [
                {
                    "energy": -36.5,
                    "structure": _sample_pmg_structure(4.0),  # volume = 64.0 A^3
                    "data": {
                        "mat_id": mat_id,
                        "formula": "SrTiO3",
                        "e_form": -3.45,
                        "gap": 1.91,
                        "total_mag": 1.28,  # 1.28 / 64.0 = 0.02 mu_B/A^3
                    },
                }
            ]
        }
        with bz2.open(raw_dir / fname, "wt", encoding="utf-8") as fh:
            json.dump(shard, fh)

    records = list(src.iter_records(raw_dir))
    by_id = {r.source_record_id: r for r in records}
    assert "mp-5229" not in by_id
    assert "mvc-100" not in by_id
    assert set(by_id) == {"agm000111", "agm100_pbe", "agm100_pbesol", "agm100_scan"}

    assert by_id["agm000111"].functional == "PBE"
    assert by_id["agm000111"].format == "cif"
    assert by_id["agm000111"].band_gap_eV == pytest.approx(1.79)

    assert by_id["agm100_pbe"].functional == "PBE"
    assert by_id["agm100_pbesol"].functional == "PBEsol"
    assert by_id["agm100_scan"].functional == "SCAN"
    assert by_id["agm100_pbe"].e_tot_raw_eV_per_atom == pytest.approx(-36.5 / 5.0)
    assert by_id["agm100_pbe"].e_form_raw_eV_per_atom == pytest.approx(-3.45)
    assert by_id["agm100_pbe"].mag_density == pytest.approx(1.28 / 64.0)


def test_gnome_streaming_zip_join_without_disk_extraction(tmp_path: Path) -> None:
    src = get_crystal_source("gnome")
    raw_dir = tmp_path / "gnome"
    raw_dir.mkdir()

    summary_csv = (
        "Material Id,Reduced Formula,NSites,Corrected Energy,Formation Energy Per Atom,"
        "Decomposition Energy Per Atom,Bandgap\n"
        "2d4e8a1b9c,O3SrTi,5,-37.25,-3.491,-0.012,1.84\n"
    )
    (raw_dir / "stable_materials_summary.csv").write_text(summary_csv, encoding="utf-8")

    with zipfile.ZipFile(raw_dir / "by_reduced_formula.zip", "w") as zf:
        zf.writestr("by_reduced_formula/O3SrTi/2d4e8a1b9c.CIF", SAMPLE_SRTIO3_CIF)

    records = list(src.iter_records(raw_dir))
    assert len(records) == 1
    rec = records[0]
    assert rec.source == "gnome"
    assert rec.source_record_id == "2d4e8a1b9c"
    assert rec.format == "cif"
    assert rec.functional == "PBE+U"
    assert rec.redistributable is True
    assert rec.e_form_raw_eV_per_atom == pytest.approx(-3.491)
    assert rec.e_tot_raw_eV_per_atom == pytest.approx(-37.25 / 5.0)
    assert rec.band_gap_eV == pytest.approx(1.84)
    # Confirm zip was streamed in memory without unpacking .CIF files onto disk
    assert not list(raw_dir.rglob("*.CIF"))


def test_wbm_pandas_split_json_bz2_and_step_flags(tmp_path: Path) -> None:
    src = get_crystal_source("wbm")
    raw_dir = tmp_path / "wbm"
    raw_dir.mkdir()

    # pandas orient="split" JSON as distributed by Matbench-Discovery Figshare
    split_json = {
        "columns": ["formula_from_cse", "computed_structure_entry"],
        "index": ["wbm-1-101", "wbm-4-888"],
        "data": [
            ["SrTiO3", {"entry_id": "wbm-1-101", "energy": -35.5, "structure": _sample_pmg_structure()}],
            ["SrTiO3", {"entry_id": "wbm-4-888", "energy": -34.0, "structure": _sample_pmg_structure(3.95)}],
        ],
    }
    with bz2.open(raw_dir / "2022-10-19-wbm-computed-structure-entries.json.bz2", "wt", encoding="utf-8") as fh:
        json.dump(split_json, fh)

    wbm_summary = (
        "material_id,formula,uncorrected_energy,e_form_per_atom_mp2020_corrected,band_gap_pbe\n"
        "wbm-1-101,SrTiO3,-35.5,-3.44,1.76\n"
        "wbm-4-888,SrTiO3,-34.0,-3.12,1.20\n"
    )
    with gzip.open(raw_dir / "2023-12-13-wbm-summary.csv.gz", "wt", encoding="utf-8") as fh:
        fh.write(wbm_summary)

    records = list(src.iter_records(raw_dir))
    assert len(records) == 2
    by_id = {r.source_record_id: r for r in records}
    assert "wbm_step_1" in by_id["wbm-1-101"].extra_flags
    assert "wbm_step_4" in by_id["wbm-4-888"].extra_flags
    assert by_id["wbm-1-101"].e_form_raw_eV_per_atom == pytest.approx(-3.44)
    assert by_id["wbm-1-101"].e_tot_raw_eV_per_atom == pytest.approx(-35.5 / 5.0)
    assert by_id["wbm-1-101"].band_gap_eV == pytest.approx(1.76)


def test_jarvis_dft_optb88vdw_and_tbmbj_flag(tmp_path: Path) -> None:
    src = get_crystal_source("jarvis_dft")
    raw_dir = tmp_path / "jarvis"
    raw_dir.mkdir()

    jarvis_entries = [
        {
            "jid": "JVASP-8184",
            "formula": "SrTiO3",
            "formation_energy_peratom": -3.512,
            "optb88vdw_total_energy": -6.591,  # per-atom in JARVIS jdft_3d!
            "mbj_bandgap": 2.68,
            "optb88vdw_bandgap": 1.81,
            "atoms": {
                "lattice_mat": [[3.94, 0.0, 0.0], [0.0, 3.94, 0.0], [0.0, 0.0, 3.94]],
                "coords": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
                "elements": ["Sr", "Ti", "O", "O", "O"],
                "cartesian": False,
            },
        },
        {
            "jid": "JVASP-1002",
            "formula": "Si",
            "formation_energy_peratom": 0.0,
            "optb88vdw_total_energy": -4.1691,
            "mbj_bandgap": "na",
            "optb88vdw_bandgap": 0.73,
            "atoms": {
                "lattice_mat": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                "coords": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
                "elements": ["Si", "Si"],
                "cartesian": True,
            },
        },
    ]
    with zipfile.ZipFile(raw_dir / "jdft_3d.json.zip", "w") as zf:
        zf.writestr("jdft_3d.json", json.dumps(jarvis_entries))

    records = list(src.iter_records(raw_dir))
    assert len(records) == 2
    by_id = {r.source_record_id: r for r in records}

    r_mbj = by_id["JVASP-8184"]
    assert r_mbj.functional == "OptB88vdW"
    assert r_mbj.license == "CC0-1.0"
    assert r_mbj.redistributable is True
    assert r_mbj.e_tot_raw_eV_per_atom == pytest.approx(-6.591)
    assert r_mbj.e_form_raw_eV_per_atom == pytest.approx(-3.512)
    assert r_mbj.band_gap_eV == pytest.approx(2.68)
    assert "bandgap_tbmbj" in r_mbj.extra_flags

    r_opt = by_id["JVASP-1002"]
    assert r_opt.band_gap_eV == pytest.approx(0.73)
    assert "bandgap_tbmbj" not in r_opt.extra_flags
    assert isinstance(r_opt.payload, dict)
    assert r_opt.payload["sites"][1]["abc"] == pytest.approx([0.25, 0.25, 0.25])


def test_mc3d_cif_tarball_optimade_fractional_occ_and_fetcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = get_crystal_source("mc3d")
    raw_dir = tmp_path / "mc3d"
    raw_dir.mkdir()

    # 1. Tarball of CIF
    with tarfile.open(raw_dir / "mc3d_cifs.tar.gz", "w:gz") as tf:
        cif_bytes = SAMPLE_SRTIO3_CIF.encode("utf-8")
        info = tarfile.TarInfo(name="mc3d-10001.cif")
        info.size = len(cif_bytes)
        tf.addfile(info, io.BytesIO(cif_bytes))

    # 2. OPTIMADE JSONL.gz with solid-solution + vacancy species concentration
    optimade_rec = {
        "id": "mc3d-90002",
        "type": "structures",
        "attributes": {
            "chemical_formula_descriptive": "Ba0.7Sr0.3TiO2.85",
            "lattice_vectors": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            "cartesian_site_positions": [
                [0.0, 0.0, 0.0],
                [2.0, 2.0, 2.0],
                [2.0, 2.0, 0.0],
            ],
            "species_at_sites": ["BaSr", "Ti", "O_vac"],
            "species": [
                {"name": "BaSr", "chemical_symbols": ["Ba", "Sr"], "concentration": [0.7, 0.3]},
                {"name": "Ti", "chemical_symbols": ["Ti"], "concentration": [1.0]},
                {"name": "O_vac", "chemical_symbols": ["O", "vacancy"], "concentration": [0.85, 0.15]},
            ],
        },
    }
    with gzip.open(raw_dir / "mc3d_optimade.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(optimade_rec) + "\n")

    records = list(src.iter_records(raw_dir))
    by_id = {r.source_record_id: r for r in records}
    assert set(by_id) == {"mc3d-10001", "mc3d-90002"}
    assert by_id["mc3d-10001"].functional == "PBEsol"
    assert by_id["mc3d-10001"].format == "cif"

    opt_r = by_id["mc3d-90002"]
    assert opt_r.format == "pmg_dict"
    assert isinstance(opt_r.payload, dict)
    sites = opt_r.payload["sites"]
    assert sites[0]["species"] == [{"element": "Ba", "occu": 0.7}, {"element": "Sr", "occu": 0.3}]
    assert sites[1]["abc"] == pytest.approx([0.5, 0.5, 0.5])
    # Vacancy component is omitted from real element species so real occupancy sums to 0.85
    assert sites[2]["species"] == [{"element": "O", "occu": 0.85}]

    # 3. Paginated OPTIMADE fetcher helper offline mock
    pages = {
        "https://optimade.test/v1/structures?page_limit=2": {
            "data": [optimade_rec, {**optimade_rec, "id": "mc3d-90003"}],
            "links": {"next": {"href": "https://optimade.test/v1/structures?page_limit=2&page_offset=2"}},
        },
        "https://optimade.test/v1/structures?page_limit=2&page_offset=2": {
            "data": [{**optimade_rec, "id": "mc3d-90004"}],
            "links": {"next": None},
        },
    }

    class FakeOptimadeResp:
        def __init__(self, body: dict) -> None:
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def read(self, size: int | None = None) -> bytes:
            return self._buf.read(size)

        def __enter__(self) -> FakeOptimadeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    def fake_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> FakeOptimadeResp:
        return FakeOptimadeResp(pages[req.full_url])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    fetched_dir = tmp_path / "mc3d_fetched"
    out_file = fetch_mc3d_optimade(
        fetched_dir,
        max_records=3,
        page_limit=2,
        base_url="https://optimade.test/v1/structures",
    )
    assert out_file.exists()
    fetched_records = list(src.iter_records(fetched_dir))
    assert [r.source_record_id for r in fetched_records] == ["mc3d-90002", "mc3d-90003", "mc3d-90004"]


def test_cod_tier2_disordered_cif_and_sample_fetcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = get_crystal_source("cod")
    raw_dir = tmp_path / "cod"
    raw_dir.mkdir()

    with zipfile.ZipFile(raw_dir / "cod_sample.zip", "w") as zf:
        zf.writestr("1/51/21/1512124.cif", SAMPLE_DISORDERED_COD_CIF)

    records = list(src.iter_records(raw_dir))
    assert len(records) == 1
    rec = records[0]
    assert rec.source == "cod"
    assert rec.source_record_id == "1512124"
    assert rec.license == "CC0-1.0"
    assert rec.redistributable is True
    assert rec.method == "exp_xrd"
    assert rec.functional == "exp"
    assert rec.filter_organic_molecular is True
    assert rec.doi == "10.1107/S0108768100001234"
    assert rec.temperature_K == pytest.approx(298.0)
    assert rec.pressure_GPa == pytest.approx(101.3e-6)

    # Test fetch_cod_inorganic_sample offline mock
    def fake_cod_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> object:
        url = req.full_url
        if "result.php" in url:
            body = b"https://www.crystallography.net/cod/1512124.cif\n"
        else:
            body = SAMPLE_DISORDERED_COD_CIF.encode("utf-8")

        class _R:
            def __init__(self, b: bytes) -> None:
                self._b = io.BytesIO(b)

            def read(self, sz: int | None = None) -> bytes:
                return self._b.read(sz)

            def __enter__(self) -> _R:
                return self

            def __exit__(self, *args: object) -> None:
                pass

        return _R(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_cod_urlopen)
    cod_fetch_dir = tmp_path / "cod_fetched"
    zip_path = fetch_cod_inorganic_sample(cod_fetch_dir, max_records=5)
    assert zip_path.name == "cod_inorganic.zip"
    fetched = list(src.iter_records(cod_fetch_dir))
    assert len(fetched) == 1
    assert fetched[0].source_record_id == "1512124"


def test_local_restricted_adapters_oqmd_aflow_icsd_pcd(tmp_path: Path) -> None:
    # 1. OQMD: test both SQLite oqmd.db and OQMD REST JSONL
    oqmd_src = get_crystal_source("oqmd")
    oqmd_dir = tmp_path / "oqmd"
    oqmd_dir.mkdir()

    conn = sqlite3.connect(oqmd_dir / "oqmd.db")
    conn.execute(
        "CREATE TABLE entries (entry_id TEXT, formula TEXT, delta_e REAL, energy_pa REAL, band_gap REAL, cif TEXT)"
    )
    conn.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?)",
        ("oqmd-101", "SrTiO3", -3.41, -7.12, 1.80, SAMPLE_SRTIO3_CIF),
    )
    conn.commit()
    conn.close()

    oqmd_rest_line = {
        "entry_id": 202,
        "name": "SrTiO3",
        "delta_e": -3.39,
        "band_gap": 1.78,
        "unit_cell": [[3.91, 0.0, 0.0], [0.0, 3.91, 0.0], [0.0, 0.0, 3.91]],
        "sites": [
            "Sr @ 0.0 0.0 0.0",
            "Ti @ 0.5 0.5 0.5",
            "O @ 0.5 0.5 0.0",
            "O @ 0.5 0.0 0.5",
            "O @ 0.0 0.5 0.5",
        ],
    }
    (oqmd_dir / "oqmd_api.jsonl").write_text(json.dumps(oqmd_rest_line) + "\n", encoding="utf-8")

    oqmd_recs = list(oqmd_src.iter_records(oqmd_dir))
    assert len(oqmd_recs) == 2
    assert all(r.redistributable is False and r.license == "OQMD-Terms" for r in oqmd_recs)
    assert all(r.method == "dft" and r.functional == "PBE" for r in oqmd_recs)

    # 2. AFLOW: test AFLUX JSONL + POSCAR
    aflow_src = get_crystal_source("aflow")
    aflow_dir = tmp_path / "aflow"
    aflow_dir.mkdir()
    aflux_entry = {
        "auid": "aflow:1122334455",
        "compound": "O3Sr1Ti1",
        "geometry": [3.92, 3.92, 3.92, 90.0, 90.0, 90.0],
        "positions_fractional": [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        "species": ["Sr", "Ti", "O", "O", "O"],
        "enthalpy_formation_atom": -3.43,
        "enthalpy_atom": -7.15,
        "Egap": 1.83,
    }
    (aflow_dir / "aflux.jsonl").write_text(json.dumps(aflux_entry) + "\n", encoding="utf-8")
    (aflow_dir / "aflow_poscar_01.vasp").write_text(SAMPLE_POSCAR, encoding="utf-8")

    aflow_recs = list(aflow_src.iter_records(aflow_dir))
    assert len(aflow_recs) == 2
    assert all(r.redistributable is False and r.license == "AFLOW-Terms" for r in aflow_recs)
    by_aflow_id = {r.source_record_id: r for r in aflow_recs}
    assert by_aflow_id["aflow:1122334455"].format == "pmg_dict"
    assert by_aflow_id["aflow:1122334455"].e_form_raw_eV_per_atom == pytest.approx(-3.43)
    assert by_aflow_id["aflow_poscar_01"].format == "poscar"

    # 3. ICSD & PCD local restricted adapters + iter_local_cif_archive
    for local_name in ("icsd_local", "pcd_local"):
        lsrc = get_crystal_source(local_name)
        ldir = tmp_path / local_name
        ldir.mkdir()
        (ldir / "entry_001.cif").write_text(SAMPLE_DISORDERED_COD_CIF, encoding="utf-8")
        (ldir / "POSCAR_002").write_text(SAMPLE_POSCAR, encoding="utf-8")

        lrecs = list(lsrc.iter_records(ldir))
        assert len(lrecs) == 2
        assert all(r.source == local_name for r in lrecs)
        assert all(r.redistributable is False and r.license == "Proprietary" for r in lrecs)
        assert {r.format for r in lrecs} == {"cif", "poscar"}
        assert all(len(r.sha256) == 64 for r in lrecs)

    # Direct iter_local_cif_archive on a single .zip archive
    zip_archive = tmp_path / "custom_private.zip"
    with zipfile.ZipFile(zip_archive, "w") as zf:
        zf.writestr("c1.cif", SAMPLE_SRTIO3_CIF)
        zf.writestr("c2.vasp", SAMPLE_POSCAR)
    direct_recs = list(
        iter_local_cif_archive(
            zip_archive,
            source_name="custom_lab",
            license_name="Internal-Lab",
            redistributable=False,
            filter_organic_molecular=True,
            upstream_version="2026.12",
        )
    )
    assert len(direct_recs) == 2
    assert all(r.source == "custom_lab" and r.filter_organic_molecular is True for r in direct_recs)
    assert direct_recs[0].sha256 == hashlib.sha256(SAMPLE_SRTIO3_CIF.encode("utf-8")).hexdigest()


def test_iter_json_stream_small_chunk_boundaries_and_zero_metallic_floats(tmp_path: Path) -> None:
    # Verify tiny chunk_size=13 streaming across all JSON container layouts + 0.0 float preservation
    payloads = [
        json.dumps([{"id": "a", "val": 123.456}, {"id": "b", "val": 0.0}]),
        json.dumps({"entries": [{"id": "a", "val": 123.456}, {"id": "b", "val": 0.0}]}),
        json.dumps({"links": {"next": None}, "data": [{"id": "opt-1", "val": 0.0}]}),
        json.dumps({"columns": ["val"], "index": ["row-1", "row-2"], "data": [[123.456], [0.0]]}),
        json.dumps({"cse": {"wbm-1-1": {"val": 0.0}, "wbm-2-2": {"val": -1.25}}}),
        '{"id": "line1", "val": 0.0}\n{"id": "line2", "val": 42.5}\n',
    ]
    expected_counts = [2, 2, 1, 2, 2, 2]
    for text, exp_n in zip(payloads, expected_counts, strict=True):
        items = list(iter_json_stream(io.StringIO(text), chunk_size=13))
        assert len(items) == exp_n

    # Verify metallic band_gap == 0.0 and elemental formation_energy == 0.0 are never coerced to None
    wbm_src = get_crystal_source("wbm")
    wbm_dir = tmp_path / "wbm_zero"
    wbm_dir.mkdir()
    zero_entry = [
        {
            "entry_id": "wbm-2-999",
            "energy": -25.0,
            "formation_energy_per_atom": 0.0,
            "band_gap": 0.0,
            "structure": _sample_pmg_structure(),
        }
    ]
    (wbm_dir / "wbm_list.json").write_text(json.dumps(zero_entry), encoding="utf-8")
    recs = list(wbm_src.iter_records(wbm_dir))
    assert len(recs) == 1
    assert recs[0].e_form_raw_eV_per_atom == 0.0
    assert recs[0].band_gap_eV == 0.0
    assert "wbm_step_2" in recs[0].extra_flags

