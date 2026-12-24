"""ChemDB v0.2.0 Crystal & Disordered Structure Layer."""

from .calibration import CalibrationModel, apply_mp2020_calibration, fit_mp2020_calibration
from .consensus import build_structure_consensus, select_canonical_representative
from .dedup import assign_polymorph_structure_keys, site_occ_l1, structures_match_vca
from .hull import compute_closed_simplex_e_hull
from .io_csr import export_csr_v4, get_crystal_slice, load_csr_v4_archive
from .io_parquet import (
    read_consensus_parquet,
    read_rejects_csv,
    read_structures_parquet,
    write_consensus_parquet,
    write_rejects_csv,
    write_structures_parquet,
)
from .parser import CrystalParseError, parse_raw_crystal
from .pipeline import CrystalBuildResult, build_crystal_corpus, ingest_local_cifs
from .schema import CrystalSchemaError, LicenseRedistributionError
from .splits import assign_zero_leakage_splits, audit_zero_leakage
from .types import (
    REJECT_CODES_ORDERED,
    SOURCE_PRIORITY,
    SPLIT_IDS,
    STRUCTURE_TIERS,
    SYMBOL_TO_Z,
    SYMBOLS_0_TO_118,
    Z_TO_SYMBOL,
    CrystalReject,
    ParsedCrystal,
    RawCrystalInput,
    StandardizedCrystal,
    TrajectoryFrame,
    hash_structure_key_int64,
    make_record_id,
)
from .validate import is_organic_molecular_crystal, validate_and_standardize

__all__ = [
    "CalibrationModel",
    "CrystalBuildResult",
    "CrystalParseError",
    "CrystalReject",
    "CrystalSchemaError",
    "LicenseRedistributionError",
    "ParsedCrystal",
    "REJECT_CODES_ORDERED",
    "RawCrystalInput",
    "SOURCE_PRIORITY",
    "SPLIT_IDS",
    "STRUCTURE_TIERS",
    "SYMBOLS_0_TO_118",
    "SYMBOL_TO_Z",
    "StandardizedCrystal",
    "TrajectoryFrame",
    "Z_TO_SYMBOL",
    "apply_mp2020_calibration",
    "assign_polymorph_structure_keys",
    "assign_zero_leakage_splits",
    "audit_zero_leakage",
    "build_crystal_corpus",
    "build_structure_consensus",
    "compute_closed_simplex_e_hull",
    "export_csr_v4",
    "fit_mp2020_calibration",
    "get_crystal_slice",
    "hash_structure_key_int64",
    "ingest_local_cifs",
    "is_organic_molecular_crystal",
    "load_csr_v4_archive",
    "make_record_id",
    "parse_raw_crystal",
    "read_consensus_parquet",
    "read_rejects_csv",
    "read_structures_parquet",
    "select_canonical_representative",
    "site_occ_l1",
    "structures_match_vca",
    "validate_and_standardize",
    "write_consensus_parquet",
    "write_rejects_csv",
    "write_structures_parquet",
]
