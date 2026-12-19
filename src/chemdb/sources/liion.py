"""The Liverpool Ionics Dataset (LiIon).

~820 A.C.-impedance conductivities of Li-ion conductors from 200+ papers,
with measurement temperatures in °C (5–873 °C). Fetched from the copy
mirrored in the OBELiX repository at a pinned commit, because the original
host (pcwww.liv.ac.uk/~msd30/lmds/LiIonDatabase.html) is not always reachable.

No explicit data licence is published with the dataset, so ChemDB never
commits this file or its derivatives to git; it is downloaded at build time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..schema import STAGED_COLUMNS
from .base import RemoteFile, Source
from .obelix import COMMIT


def load(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(raw_dir) / "LiIonDatabase.csv", dtype=str, encoding="utf-8-sig",
                     keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    rows = []
    for _, r in df.iterrows():
        family = r.get("family", "").strip()
        rows.append({
            "source_record_id": r["ID"].strip(),
            "formula_raw": r["composition"],
            "formula_alt": "",
            "property": "ionic_conductivity",
            "value_raw": r["target"],
            "unit": "S/cm",
            "temperature_raw": r["temperature"],
            "temperature_unit": "C",
            "mobile_ion": "Li",
            "material_family": family,
            "phase_hint": "amorphous" if family.lower() == "glass" else "",
            "space_group": "",
            "space_group_number": "",
            "structure_ref": "",
            "external_ids": "",
            "doi": r.get("source", ""),
            "notes": f"chemical_family={r['ChemicalFamily'].strip()}" if r.get("ChemicalFamily", "").strip() else "",
        })
    return pd.DataFrame(rows, columns=STAGED_COLUMNS)


SOURCE = Source(
    name="liion",
    title="The Liverpool Ionics Dataset of experimental Li solid electrolyte conductivities",
    homepage="http://pcwww.liv.ac.uk/~msd30/lmds/LiIonDatabase.html",
    license="unspecified (cite the paper; not redistributed by ChemDB)",
    citation=(
        "Hargreaves C. J. et al., A database of experimentally measured lithium solid electrolyte "
        "conductivities evaluated with machine learning, npj Computational Materials 9, 9 (2023)."
    ),
    doi="10.1038/s41524-022-00951-z",
    files=(
        RemoteFile(
            url=f"https://raw.githubusercontent.com/NRC-Mila/OBELiX/{COMMIT}/data/misc/LiIonDatabase.csv",
            filename="LiIonDatabase.csv",
            sha256="d24ed972b88c3aba14194b6f9347fb3c8e8f9249b82fec22d961e709c1c06e5d",
        ),
    ),
    loader=load,
    redistributable=False,
    notes="Temperatures in °C; family 'Glass' mapped to phase_state=amorphous.",
    tags=("Li", "solid-electrolyte", "experimental", "ionic-conductivity", "temperature-dependent"),
)
