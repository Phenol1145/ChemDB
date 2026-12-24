"""Shared data structures and constants for the ChemDB v0.2.0 Crystal Structure Layer."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

# Complete IUPAC 1..118 periodic table (index 0 = structural vacancy 'Vac' / '□')
SYMBOLS_0_TO_118: tuple[str, ...] = (
    "Vac",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

SYMBOL_TO_Z: dict[str, int] = {sym: z for z, sym in enumerate(SYMBOLS_0_TO_118) if z >= 1}
SYMBOL_TO_Z["D"] = 1  # Deuterium maps explicitly to Z=1 (Hydrogen isotope)

Z_TO_SYMBOL: dict[int, str] = {z: sym for z, sym in enumerate(SYMBOLS_0_TO_118)}

# Deterministic Stage-1 reject codes in strict priority order (docs/crystal-cleaning-pipeline.md §1)
REJECT_CODES_ORDERED: tuple[str, ...] = (
    "unverified_license",
    "unparseable_structure",
    "non_spd_lattice",
    "occupancy_overfull",
    "interatomic_collision",
    "density_out_of_bounds",
    "dft_unconverged_or_outlier",
    "organic_molecular_crystal",
    "exact_upstream_duplicate",
)

STRUCTURE_TIERS: dict[str, int] = {
    "tier1_equilibrium": 0,
    "tier1_high_hull_anchor": 1,
    "tier2_exp_disordered": 2,
    "tier3_trajectory": 3,
}

TIER_ID_TO_NAME: dict[int, str] = {v: k for k, v in STRUCTURE_TIERS.items()}

SPLIT_IDS: dict[str, int] = {
    "train": 0,
    "val": 1,
    "id_test": 2,
    "ood_chemsys_test": 3,
}

# Canonical source priority for selecting representative structure per 3D polymorph class
SOURCE_PRIORITY: tuple[str, ...] = (
    "mp2020",
    "alexandria",
    "gnome",
    "mc3d",
    "wbm",
    "jarvis_dft",
    "cod",
    "oqmd",
    "aflow",
    "icsd_local",
    "pcd_local",
)


def make_record_id(source: str, source_record_id: str) -> str:
    """Stable 16-hex primary key: ``sha1(source|source_record_id)[:16]``."""
    digest = hashlib.sha1(f"{source}|{source_record_id}".encode()).hexdigest()
    return digest[:16]


def hash_structure_key_int64(structure_key: str) -> int:
    """Deterministic signed 64-bit hash of ``structure_key`` for CSR v4 tensor storage."""
    raw = hashlib.sha256(structure_key.encode()).digest()[:8]
    return int.from_bytes(raw, byteorder="little", signed=True)


@dataclass
class RawCrystalInput:
    """Staged upstream crystal record yielded by any Tier-1/Tier-2/Local source connector."""

    source: str
    source_record_id: str
    upstream_commit_or_version: str
    sha256: str
    license: str
    redistributable: bool
    method: str  # "dft" | "exp_xrd" | "exp_neutron" | "exp_ed"
    functional: str  # "PBE" | "PBE+U" | "PBEsol" | "SCAN" | "r2SCAN" | "OptB88vdW" | "TBmBJ" | "exp"
    format: str  # "cif" | "poscar" | "pmg_dict" | "lattice_sites"
    payload: object  # str (CIF/POSCAR) or dict (pmg Structure dict or {"lattice": ..., "sites": ...})
    formula_raw: str = ""
    doi: str | None = None
    temperature_K: float | None = None
    pressure_GPa: float | None = None
    e_tot_raw_eV_per_atom: float | None = None
    e_form_raw_eV_per_atom: float | None = None
    band_gap_eV: float | None = None
    mag_density: float | None = None
    dft_converged: bool = True
    filter_organic_molecular: bool = False  # True for mixed experimental databases like COD
    extra_flags: list[str] = field(default_factory=list)


@dataclass
class CrystalReject:
    """Deterministic reject entry written to ``structure_rejects.csv``."""

    source: str
    source_record_id: str
    formula_raw: str
    reject_code: str
    detail: str
    sha256: str


@dataclass
class ParsedCrystal:
    """Intermediate crystal after format parsing and PBC co-incident split-site merging."""

    lattice: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    frac_coords: list[tuple[float, float, float]]
    # Per-site sparse occupancy list sorted by z descending: [(z, occ), ...], z in 0..118, sum(occ) == 1.0
    site_species_occ: list[list[tuple[int, float]]]
    formula_raw: str
    formula: str
    formula_key: str
    formula_key_6dp: str
    chemsys: str
    n_elements: int
    is_stoichiometric: bool
    has_substitutional_disorder: bool
    has_vacancy_disorder: bool
    min_site_total_occupancy: float
    config_entropy_kB_per_site: float
    temperature_K: float | None = None
    pressure_GPa: float | None = None
    doi: str | None = None
    flags: list[str] = field(default_factory=list)


@dataclass
class StandardizedCrystal:
    """Canonical record corresponding 1-to-1 with a row of ``structures.parquet``."""

    record_id: str
    source: str
    source_record_id: str
    upstream_commit_or_version: str
    sha256: str
    doi: str | None
    license: str
    redistributable: bool
    method: str
    functional: str
    temperature_K: float | None
    pressure_GPa: float | None
    formula_raw: str
    formula: str
    formula_key: str
    formula_key_6dp: str
    chemsys: str
    n_elements: int
    is_stoichiometric: bool
    has_substitutional_disorder: bool
    has_vacancy_disorder: bool
    num_sites_prim: int
    gram_6: tuple[float, float, float, float, float, float]
    volume_A3: float
    min_dist_A: float
    sg_number: int
    bravais: str
    macro_pg: str
    wyckoff_signature: str
    frac_coords: list[tuple[float, float, float]]
    orbit_ids: list[int]
    site_pg_ids: list[int]
    wyckoff_dims: list[int]
    site_species_occ: list[list[tuple[int, float]]]
    min_site_total_occupancy: float
    config_entropy_kB_per_site: float
    structure_tier: str = "tier1_equilibrium"
    parent_structure_key: str | None = None
    structure_key: str = ""
    e_tot_raw_eV_per_atom: float | None = None
    e_form_raw_eV_per_atom: float | None = None
    e_form_mp2020_cal_eV_per_atom: float | None = None
    e_above_hull_mp2020_eV_per_atom: float | None = None
    band_gap_eV: float | None = None
    mag_density: float | None = None
    flags: str = ""
    split_id: int = 0
    sg_number_coarse: int = 1  # Transient helper for Stage 4a dual-symprec union-find


@dataclass
class TrajectoryFrame:
    """Isolated Tier-3 non-equilibrium frame written exclusively to ``trajectories/``."""

    frame_id: str
    source: str
    source_record_id: str
    parent_structure_key: str
    step_index: int
    chemsys: str
    formula_key_6dp: str
    num_sites: int
    gram_6: tuple[float, float, float, float, float, float]
    volume_A3: float
    frac_coords: list[tuple[float, float, float]]
    atomic_numbers: list[int]
    e_tot_raw_eV_per_atom: float
    max_force_eV_A: float | None = None
    forces_eV_A: list[tuple[float, float, float]] | None = None
    stress_voigt_GPa: tuple[float, float, float, float, float, float] | None = None
    license: str = "CC-BY-4.0"
    redistributable: bool = True
    split_id: int = 0
