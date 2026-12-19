"""Generic CSV ingestion driven by a column mapping.

Lets users clean their own tables (lab notebooks, literature extractions)
with exactly the same rules as the built-in sources.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

from ..schema import STAGED_COLUMNS


@dataclass
class CsvMapping:
    """Map staged fields to columns of a user CSV.

    ``*_col`` attributes name columns in the CSV; plain attributes are
    constants applied to every row (e.g. ``property="activation_energy"``).
    """

    formula_col: str
    value_col: str
    property: str = "ionic_conductivity"
    unit: str = ""
    unit_col: str | None = None
    temperature_col: str | None = None
    temperature_unit: str = "K"
    id_col: str | None = None
    doi_col: str | None = None
    family_col: str | None = None
    space_group_col: str | None = None
    mobile_ion: str = ""
    notes_col: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> CsvMapping:
        allowed = {f.name for f in fields(cls)}
        unknown = set(d) - allowed
        if unknown:
            raise ValueError(f"unknown mapping keys: {sorted(unknown)}")
        return cls(**d)


def load_csv(path: Path, mapping: CsvMapping) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in (mapping.formula_col, mapping.value_col, mapping.temperature_col, mapping.id_col,
                mapping.doi_col, mapping.family_col, mapping.space_group_col, mapping.unit_col,
                mapping.notes_col):
        if col and col not in df.columns:
            raise KeyError(f"column {col!r} not found in {path}; available: {list(df.columns)}")

    def col(name: str | None, default: str = "") -> pd.Series:
        return df[name] if name else pd.Series([default] * len(df), index=df.index)

    staged = pd.DataFrame({
        "source_record_id": col(mapping.id_col) if mapping.id_col else pd.Series(
            [str(i + 1) for i in range(len(df))], index=df.index),
        "formula_raw": df[mapping.formula_col],
        "formula_alt": "",
        "property": mapping.property,
        "value_raw": df[mapping.value_col],
        "unit": col(mapping.unit_col, mapping.unit) if mapping.unit_col else mapping.unit,
        "temperature_raw": col(mapping.temperature_col),
        "temperature_unit": mapping.temperature_unit,
        "mobile_ion": mapping.mobile_ion,
        "material_family": col(mapping.family_col),
        "phase_hint": "",
        "space_group": col(mapping.space_group_col),
        "space_group_number": "",
        "structure_ref": "",
        "external_ids": "",
        "doi": col(mapping.doi_col),
        "notes": col(mapping.notes_col),
    })
    return staged[STAGED_COLUMNS]
