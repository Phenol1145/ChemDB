"""Canonical ChemDB record schema.

ChemDB stores data in *long* format: one row per (compound, property,
condition) measurement. This keeps heterogeneous sources — conductivity
tables, activation-energy tables, user CSVs — in a single tidy table.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PropertySpec:
    name: str
    unit: str
    log_scale: bool
    min_value: float
    max_value: float
    description: str


PROPERTIES: dict[str, PropertySpec] = {
    p.name: p
    for p in [
        PropertySpec("ionic_conductivity", "S/cm", True, 1e-20, 10.0,
                     "Ionic conductivity as reported (total unless stated)"),
        PropertySpec("ionic_conductivity_total", "S/cm", True, 1e-20, 10.0,
                     "Total (bulk + grain boundary) ionic conductivity"),
        PropertySpec("ionic_conductivity_bulk", "S/cm", True, 1e-20, 10.0,
                     "Bulk (grain) ionic conductivity"),
        PropertySpec("activation_energy", "eV", False, 0.0, 3.0,
                     "Arrhenius activation energy for ion transport"),
    ]
}

# Staged columns produced by source loaders (input to the cleaning step).
STAGED_COLUMNS: list[str] = [
    "source_record_id",
    "formula_raw",
    "formula_alt",
    "property",
    "value_raw",
    "unit",
    "temperature_raw",
    "temperature_unit",
    "mobile_ion",
    "material_family",
    "phase_hint",
    "space_group",
    "space_group_number",
    "structure_ref",
    "external_ids",
    "doi",
    "notes",
]

# Canonical output columns with one-line descriptions (rendered in docs/schema.md).
COLUMNS: dict[str, str] = {
    "record_id": "Stable 12-hex id: sha1(source|source_record_id|property)",
    "source": "Source dataset name (e.g. obelix, liion)",
    "source_record_id": "Row identifier inside the source dataset",
    "formula_raw": "Formula string exactly as in the source",
    "formula": "Normalized human-readable formula",
    "formula_key": "Scale-invariant identity key from atomic fractions",
    "chemsys": "Alphabetical element system, e.g. Cl-Li-Zr",
    "n_elements": "Number of distinct elements",
    "mobile_ion": "Conducting ion (Li, Na, ...)",
    "property": "Property name, see chemdb.schema.PROPERTIES",
    "value": "Value converted to the canonical unit",
    "unit": "Canonical unit of the property",
    "log10_value": "log10(value) for log-scale properties, else empty",
    "censor": "Inequality qualifier from the source: '<', '>', '~' or empty",
    "temperature_K": "Measurement temperature in kelvin",
    "is_room_temperature": "True if 288.15 K <= T <= 308.15 K",
    "material_family": "Structural / chemical family label from the source",
    "phase_state": "crystalline | amorphous | unknown",
    "space_group": "Hermann–Mauguin symbol without spaces",
    "space_group_number": "International Tables number (1–230)",
    "structure_ref": "Pointer to a structure file (e.g. obelix:<ID>)",
    "external_ids": "Semicolon-separated cross references (icsd:..., liion:...)",
    "doi": "Normalized lowercase DOI of the original measurement",
    "flags": "Semicolon-separated quality flags (see docs/cleaning-rules.md)",
    "notes": "Free-text notes carried over from the source",
}

CONSENSUS_COLUMNS: list[str] = [
    "formula_key",
    "formula",
    "chemsys",
    "mobile_ion",
    "property",
    "unit",
    "temperature_bucket",
    "phase_state",
    "value_median",
    "log10_median",
    "log10_min",
    "log10_max",
    "log10_spread",
    "n_measurements",
    "n_sources",
    "n_dois",
    "sources",
    "censored_only",
    "conflict",
    "dois",
    "record_ids",
]


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS})


class SchemaError(ValueError):
    pass


def validate(df: pd.DataFrame) -> None:
    """Validate a canonical measurements table; raise :class:`SchemaError`."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    if df.empty:
        return
    unknown = set(df["property"]) - set(PROPERTIES)
    if unknown:
        raise SchemaError(f"unknown properties: {sorted(unknown)}")
    if df["record_id"].duplicated().any():
        dups = df.loc[df["record_id"].duplicated(), "record_id"].tolist()[:5]
        raise SchemaError(f"duplicate record_id values, e.g. {dups}")
    if (pd.to_numeric(df["value"]) < 0).any():
        raise SchemaError("negative values present")
    bad_phase = set(df["phase_state"]) - {"crystalline", "amorphous", "unknown"}
    if bad_phase:
        raise SchemaError(f"invalid phase_state values: {sorted(bad_phase)}")
