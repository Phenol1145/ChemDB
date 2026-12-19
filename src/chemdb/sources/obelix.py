"""OBELiX — Open solid Battery Electrolytes with Li: an eXperimental dataset.

599 Li solid electrolytes with room-temperature ionic conductivity, space
group, lattice parameters and (for ~320 entries) CIF files. CC BY 4.0.

Caveat: the public OBELiX CIFs have random noise added to atomic positions
(see upstream ``data/README.md``); treat ``structure_ref`` as a pointer to a
symmetry-preserving but perturbed structure, not refined coordinates.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..schema import STAGED_COLUMNS
from .base import RemoteFile, Source

COMMIT = "4eaac889809dd489e3bae468c45d5c0e02b9147a"
_RAW = f"https://raw.githubusercontent.com/NRC-Mila/OBELiX/{COMMIT}"

_PROPERTY_COLUMNS = {
    "Ionic conductivity (S cm-1)": "ionic_conductivity",
    "IC (Total)": "ionic_conductivity_total",
    "IC (Bulk)": "ionic_conductivity_bulk",
}


def _external_ids(row: pd.Series) -> str:
    ids = []
    for col, prefix in (("ICSD ID", "icsd"), ("Liion ID", "liion"), ("Laskowski ID", "laskowski")):
        v = row.get(col)
        if pd.notna(v) and str(v).strip():
            try:
                ids.append(f"{prefix}:{int(float(v))}")
            except ValueError:
                ids.append(f"{prefix}:{str(v).strip()}")
    return ";".join(ids)


def load(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(raw_dir) / "all.csv", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    rows = []
    for _, r in df.iterrows():
        notes = "; ".join(x for x in (r.get("note", ""), r.get("Checked", "") and f"checked={r['Checked']}") if x)
        has_cif = str(r.get("Cif ID", "")).strip().lower() == "done"
        for col, prop in _PROPERTY_COLUMNS.items():
            raw_value = str(r.get(col, "")).strip()
            if prop != "ionic_conductivity" and not raw_value:
                continue  # optional columns: skip silently when blank
            rows.append({
                "source_record_id": r["ID"],
                "formula_raw": r["Reduced Composition"],
                "formula_alt": r.get("True Composition", ""),
                "property": prop,
                "value_raw": raw_value,
                "unit": "S/cm",
                "temperature_raw": "RT",
                "temperature_unit": "",
                "mobile_ion": "Li",
                "material_family": r.get("Family", ""),
                "phase_hint": "",
                "space_group": r.get("Space group", ""),
                "space_group_number": r.get("Space group #", ""),
                "structure_ref": f"obelix:{r['ID']}" if has_cif else "",
                "external_ids": _external_ids(r),
                "doi": r.get("DOI", ""),
                "notes": notes,
            })
    return pd.DataFrame(rows, columns=STAGED_COLUMNS)


SOURCE = Source(
    name="obelix",
    title="OBELiX: curated experimental ionic conductivities of Li solid electrolytes",
    homepage="https://github.com/NRC-Mila/OBELiX",
    license="CC-BY-4.0",
    citation=(
        "Therrien F. et al., OBELiX: a curated dataset of crystal structures and experimentally "
        "measured ionic conductivities for lithium solid-state electrolytes, Digital Discovery (2026)."
    ),
    doi="10.1039/d5dd00441a",
    files=(
        RemoteFile(
            url=f"{_RAW}/data/downloads/all.csv",
            filename="all.csv",
            sha256="54f6265ef84d16a919d08c6815f14b0fd7465fa00090bee2511c16c042e57f3c",
        ),
    ),
    loader=load,
    redistributable=True,
    notes="Room-temperature values only; public CIFs carry randomized atomic noise.",
    tags=("Li", "solid-electrolyte", "experimental", "ionic-conductivity"),
)
