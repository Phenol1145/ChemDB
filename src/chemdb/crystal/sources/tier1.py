"""Open-license (``redistributable=True``) Tier-1 0 K DFT crystal connectors."""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from chemdb.crystal.sources.base import (
    CrystalSource,
    build_pmg_dict,
    cartesian_to_fractional,
    count_pmg_atoms,
    extract_cif_metadata,
    first_float,
    iter_json_stream,
    lattice_volume,
    open_compressed_text,
    opt_float,
    optimade_to_pmg_dict,
    pmg_structure_volume,
    sha256_bytes,
    sha256_json,
    sha256_text,
)
from chemdb.crystal.types import RawCrystalInput
from chemdb.sources.base import RemoteFile

MP2020_UPSTREAM_VERSION = "mp-2023.02.07-mp2020"
ALEXANDRIA_UPSTREAM_VERSION = "alexandria-2023.12.29-pbe-pbesol-scan"
GNOME_UPSTREAM_VERSION = "gnome-2023.11"
WBM_UPSTREAM_VERSION = "wbm-2022.10.19"
JARVIS_UPSTREAM_VERSION = "jdft_3d-2023"
MC3D_UPSTREAM_VERSION = "mc3d-pbesol-v2"

MC3D_OPTIMADE_DEFAULT_URL = "https://optimade.materialscloud.org/main/mc3d-pbesol-v2/v1/structures"

_WBM_STEP_RE = re.compile(r"^wbm[-_](?:step[-_])?([1-5])\b", re.IGNORECASE)
_MP_ENTRY_SUFFIX_RE = re.compile(r"-(?:GGA(?:\+U)?|r2SCAN).*$", re.IGNORECASE)


def _is_json_file(path: Path) -> bool:
    name = path.name.lower()
    if name == "manifest.json":
        return False
    return any(
        name.endswith(ext)
        for ext in (".json", ".json.gz", ".json.bz2", ".jsonl", ".jsonl.gz", ".jsonl.bz2")
    )


def _is_csv_file(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".csv") or name.endswith(".csv.gz") or name.endswith(".csv.bz2")


def _unwrap_cse_dict(outer_key: str | None, raw_obj: Any) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Extract ``(record_id, cse_dict, wrapper_row)`` from raw/pandas/dict-of-dicts CSE entries."""
    if not isinstance(raw_obj, dict):
        return str(outer_key or ""), {}, {}

    # Check if pandas row wrapped the ComputedStructureEntry inside a sub-column
    cse: dict[str, Any] = raw_obj
    for col in ("computed_structure_entry", "cse", "entry"):
        sub = raw_obj.get(col)
        if isinstance(sub, dict) and ("structure" in sub or "energy" in sub or "@class" in sub):
            cse = sub
            break
        if isinstance(sub, str) and sub.lstrip().startswith("{"):
            try:
                parsed = json.loads(sub)
                if isinstance(parsed, dict):
                    cse = parsed
                    break
            except json.JSONDecodeError:
                pass

    data = cse.get("data") if isinstance(cse.get("data"), dict) else {}
    non_numeric_outer = outer_key if (outer_key and not outer_key.isdigit()) else None
    rec_id = str(
        non_numeric_outer
        or data.get("mat_id")
        or data.get("material_id")
        or cse.get("material_id")
        or raw_obj.get("material_id")
        or cse.get("entry_id")
        or cse.get("mat_id")
        or cse.get("id")
        or raw_obj.get("entry_id")
        or outer_key
        or ""
    ).strip()
    return rec_id, cse, raw_obj


def _iter_csv_rows_from_zip_or_file(
    path: Path,
) -> Iterator[tuple[str, dict[str, str]]]:
    """Stream CSV rows from either a ``.csv[.gz/.bz2]`` file or all ``*.csv`` members inside a ``.zip``."""
    lower = path.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            members = sorted(
                info.filename
                for info in zf.infolist()
                if not info.is_dir()
                and info.filename.lower().endswith(".csv")
                and not Path(info.filename).name.startswith("._")
            )
            for member in members:
                with zf.open(member, "r") as raw_fp:
                    text_fp = io.TextIOWrapper(raw_fp, encoding="utf-8", errors="replace", newline="")
                    reader = csv.DictReader(text_fp)
                    for idx, row in enumerate(reader):
                        yield f"{Path(member).stem}:{idx}", row
    else:
        with open_compressed_text(path) as text_fp:
            reader = csv.DictReader(text_fp)
            for idx, row in enumerate(reader):
                yield f"{path.stem}:{idx}", row


# ---------------------------------------------------------------------------
# 1. Materials Project MP2020 (CC-BY-4.0)
# ---------------------------------------------------------------------------


def _load_mp_energies_lookup(raw_dir: Path) -> dict[str, tuple[float | None, float | None, float | None]]:
    """Load ``material_id -> (energy_per_atom, e_form_per_atom, band_gap)`` from ``*energies*.csv*``."""
    lookup: dict[str, tuple[float | None, float | None, float | None]] = {}
    if not raw_dir.exists():
        return lookup
    for p in sorted(raw_dir.iterdir()):
        if not p.is_file() or not _is_csv_file(p) or "energies" not in p.name.lower():
            continue
        with open_compressed_text(p) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                mid = (
                    row.get("material_id")
                    or row.get("entry_id")
                    or row.get("id")
                    or row.get("")
                    or row.get("Unnamed: 0")
                    or ""
                ).strip()
                if not mid:
                    continue
                e_pa = first_float(row.get("energy_per_atom"), row.get("uncorrected_energy_per_atom"))
                e_form = first_float(
                    row.get("formation_energy_per_atom"),
                    row.get("e_form_per_atom_mp2020_corrected"),
                    row.get("e_form_per_atom"),
                )
                gap = first_float(row.get("band_gap"), row.get("band_gap_pbe"))
                lookup[mid] = (e_pa, e_form, gap)
    return lookup


def _detect_mp_functional(rec_id: str, cse: dict[str, Any]) -> str:
    params = cse.get("parameters") if isinstance(cse.get("parameters"), dict) else {}
    data = cse.get("data") if isinstance(cse.get("data"), dict) else {}
    probe = " ".join(
        str(x)
        for x in (
            rec_id,
            cse.get("entry_id", ""),
            cse.get("functional", ""),
            params.get("run_type", ""),
            data.get("run_type", ""),
        )
    ).lower()
    if "r2scan" in probe:
        return "r2SCAN"
    return "PBE+U"


def iter_mp2020_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream Materials Project MP2020 ComputedStructureEntries (or fallback MP-20 CSVs)."""
    if not raw_dir.exists():
        return

    energies_map = _load_mp_energies_lookup(raw_dir)
    json_files = sorted(p for p in raw_dir.iterdir() if p.is_file() and _is_json_file(p))

    yielded_any = False
    for jf in json_files:
        with open_compressed_text(jf) as fp:
            for idx, (outer_key, raw_obj) in enumerate(iter_json_stream(fp)):
                rec_id, cse, wrapper = _unwrap_cse_dict(outer_key, raw_obj)
                if not rec_id:
                    rec_id = f"{jf.stem}:{idx}"
                structure = cse.get("structure") or wrapper.get("structure")
                n_atoms = count_pmg_atoms(structure)

                base_id = _MP_ENTRY_SUFFIX_RE.sub("", rec_id)
                csv_e_pa, csv_e_form, csv_gap = energies_map.get(
                    rec_id,
                    energies_map.get(base_id, (None, None, None)),
                )
                raw_energy = opt_float(cse.get("energy"))
                if raw_energy is not None and n_atoms > 0.0:
                    e_tot_pa: float | None = raw_energy / n_atoms
                else:
                    e_tot_pa = csv_e_pa if csv_e_pa is not None else opt_float(cse.get("energy_per_atom"))

                data = cse.get("data") if isinstance(cse.get("data"), dict) else {}
                e_form = first_float(
                    csv_e_form,
                    cse.get("formation_energy_per_atom"),
                    data.get("formation_energy_per_atom"),
                    wrapper.get("formation_energy_per_atom"),
                )
                gap = first_float(
                    csv_gap,
                    cse.get("band_gap"),
                    data.get("band_gap"),
                    wrapper.get("band_gap"),
                )
                formula_raw = str(
                    data.get("pretty_formula")
                    or wrapper.get("pretty_formula")
                    or wrapper.get("formula")
                    or ""
                )
                mag_density = opt_float(data.get("mag_density"))
                if mag_density is None:
                    tot_mag = first_float(data.get("total_magnetization"), data.get("total_mag"))
                    vol = pmg_structure_volume(structure)
                    if tot_mag is not None and vol > 1e-6:
                        mag_density = tot_mag / vol

                yielded_any = True
                yield RawCrystalInput(
                    source="mp2020",
                    source_record_id=rec_id,
                    upstream_commit_or_version=MP2020_UPSTREAM_VERSION,
                    sha256=sha256_json(cse or raw_obj),
                    license="CC-BY-4.0",
                    redistributable=True,
                    method="dft",
                    functional=_detect_mp_functional(rec_id, cse),
                    format="pmg_dict",
                    payload=structure if isinstance(structure, dict) else {},
                    formula_raw=formula_raw,
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                    e_tot_raw_eV_per_atom=e_tot_pa,
                    e_form_raw_eV_per_atom=e_form,
                    band_gap_eV=gap,
                    mag_density=mag_density,
                )

    if yielded_any:
        return

    # Fallback: MP-20 CSV or mp_20.zip (material_id, pretty_formula, formation_energy_per_atom, ..., cif)
    csv_or_zips = sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file()
        and (p.name.lower().endswith(".zip") or (_is_csv_file(p) and "energies" not in p.name.lower()))
    )
    for archive in csv_or_zips:
        for fallback_tag, row in _iter_csv_rows_from_zip_or_file(archive):
            cif_text = row.get("cif")
            if cif_text is None:
                continue
            mid = (row.get("material_id") or row.get("id") or fallback_tag).strip()
            base_mid = _MP_ENTRY_SUFFIX_RE.sub("", mid)
            csv_e_pa, csv_e_form, csv_gap = energies_map.get(
                mid,
                energies_map.get(base_mid, (None, None, None)),
            )
            e_tot_pa = first_float(row.get("energy_per_atom"), csv_e_pa)
            e_form = first_float(
                row.get("formation_energy_per_atom"),
                row.get("dft_formation_energy_per_atom"),
                csv_e_form,
            )
            gap = first_float(row.get("band_gap"), row.get("dft_band_gap"), csv_gap)
            yield RawCrystalInput(
                source="mp2020",
                source_record_id=mid,
                upstream_commit_or_version=MP2020_UPSTREAM_VERSION,
                sha256=sha256_text(cif_text),
                license="CC-BY-4.0",
                redistributable=True,
                method="dft",
                functional="PBE+U",
                format="cif",
                payload=cif_text,
                formula_raw=(row.get("pretty_formula") or row.get("formula") or "").strip(),
                temperature_K=0.0,
                pressure_GPa=0.0,
                e_tot_raw_eV_per_atom=e_tot_pa,
                e_form_raw_eV_per_atom=e_form,
                band_gap_eV=gap,
                mag_density=opt_float(row.get("mag_density") or row.get("dft_mag_density")),
            )


# ---------------------------------------------------------------------------
# 2. Alexandria (CC-BY-4.0, strictly separating PBE / PBEsol / SCAN)
# ---------------------------------------------------------------------------

ALEXANDRIA_PBE_BASE_URL = "https://alexandria.icams.rub.de/data/pbe/2023.12.29"
ALEXANDRIA_PBESOL_SHARD_URL = "https://alexandria.icams.rub.de/data/pbesol/alexandria_ps_000.json.bz2"
ALEXANDRIA_MAX_PBE_SHARDS = 45
ALEXANDRIA_DEFAULT_PBE_SHARDS = 3
ALEXANDRIA_KNOWN_SHA256: dict[str, str] = {
    "alexandria_000.json.bz2": "b0aa98ca5cc2e4b9b8cacff3b21bf4e60edfb58857f8e217f152df7b9ff1f0a7",
    "alexandria_001.json.bz2": "3518572e4834e62e503da622e7504d75d12835ad8e97f6ea8f16ee5d7a1590ce",
    "alexandria_002.json.bz2": "1dcb6e21c1bf65ac9dec195b5bf3f71741d4f457ddfe64924683cd3aa33c3025",
    "alexandria_ps_000.json.bz2": "21f9070c55281ffda11a7aa0be4483ac301a4eeb38a0aa4accadf4574ae4d8cb",
}


def get_alexandria_shard_files(
    num_pbe_shards: int | None = None,
    *,
    include_pbesol: bool = True,
) -> tuple[RemoteFile, ...]:
    """Return Bochum ICAMS Alexandria ``.json.bz2`` shard descriptors (up to 45 PBE shards + PBEsol shard)."""
    if num_pbe_shards is None:
        env_raw = os.environ.get("CHEMDB_ALEXANDRIA_PBE_SHARDS", "").strip()
        n_pbe = int(env_raw) if env_raw else ALEXANDRIA_DEFAULT_PBE_SHARDS
    else:
        n_pbe = int(num_pbe_shards)
    n_pbe = max(0, min(n_pbe, ALEXANDRIA_MAX_PBE_SHARDS))

    shards: list[RemoteFile] = [
        RemoteFile(
            url=f"{ALEXANDRIA_PBE_BASE_URL}/alexandria_{idx:03d}.json.bz2",
            filename=f"alexandria_{idx:03d}.json.bz2",
            sha256=ALEXANDRIA_KNOWN_SHA256.get(f"alexandria_{idx:03d}.json.bz2"),
        )
        for idx in range(n_pbe)
    ]
    if include_pbesol:
        shards.append(
            RemoteFile(
                url=ALEXANDRIA_PBESOL_SHARD_URL,
                filename="alexandria_ps_000.json.bz2",
                sha256=ALEXANDRIA_KNOWN_SHA256["alexandria_ps_000.json.bz2"],
            )
        )
    return tuple(shards)


def _detect_alexandria_functional(filename: str, cse: dict[str, Any]) -> str:
    params = cse.get("parameters") if isinstance(cse.get("parameters"), dict) else {}
    data = cse.get("data") if isinstance(cse.get("data"), dict) else {}
    explicit = str(
        cse.get("functional") or params.get("functional") or data.get("functional") or params.get("run_type") or ""
    ).lower()
    fname = filename.lower()

    if "r2scan" in explicit or "r2scan" in fname:
        return "r2SCAN"
    if "scan" in explicit or "_scan" in fname or fname.startswith("alexandria_scan"):
        return "SCAN"
    if "pbesol" in explicit or "_ps_" in fname or "_ps." in fname or "pbesol" in fname:
        return "PBEsol"
    return "PBE"


def iter_alexandria_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream Bochum ICAMS ``.json.bz2`` shards (PBE/PBEsol/SCAN) and ``alex_mp_20.zip`` (skipping ``mp-*``)."""
    if not raw_dir.exists():
        return

    # 1. Bochum ICAMS JSON/JSON.BZ2/JSON.GZ/JSONL shards
    json_files = sorted(p for p in raw_dir.iterdir() if p.is_file() and _is_json_file(p))
    for jf in json_files:
        with open_compressed_text(jf) as fp:
            for idx, (outer_key, raw_obj) in enumerate(iter_json_stream(fp)):
                rec_id, cse, _ = _unwrap_cse_dict(outer_key, raw_obj)
                if not rec_id:
                    rec_id = f"{jf.stem}:{idx}"
                structure = cse.get("structure")
                n_atoms = count_pmg_atoms(structure)
                data = cse.get("data") if isinstance(cse.get("data"), dict) else {}

                raw_energy = opt_float(cse.get("energy"))
                e_tot_pa = (
                    raw_energy / n_atoms
                    if (raw_energy is not None and n_atoms > 0.0)
                    else first_float(data.get("energy_per_atom"), cse.get("energy_per_atom"))
                )
                e_form = first_float(
                    data.get("e_form"),
                    data.get("formation_energy_per_atom"),
                    cse.get("formation_energy_per_atom"),
                )
                gap = first_float(
                    data.get("gap"),
                    data.get("band_gap"),
                    data.get("band_gap_ind"),
                )
                mag_density = opt_float(data.get("mag_density"))
                if mag_density is None:
                    tot_mag = first_float(data.get("total_mag"), data.get("mag"))
                    vol = pmg_structure_volume(structure)
                    if tot_mag is not None and vol > 1e-6:
                        mag_density = tot_mag / vol

                functional = _detect_alexandria_functional(jf.name, cse)
                formula_raw = str(data.get("formula") or data.get("pretty_formula") or "")

                yield RawCrystalInput(
                    source="alexandria",
                    source_record_id=rec_id,
                    upstream_commit_or_version=ALEXANDRIA_UPSTREAM_VERSION,
                    sha256=sha256_json(cse or raw_obj),
                    license="CC-BY-4.0",
                    redistributable=True,
                    method="dft",
                    functional=functional,
                    format="pmg_dict",
                    payload=structure if isinstance(structure, dict) else {},
                    formula_raw=formula_raw,
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                    e_tot_raw_eV_per_atom=e_tot_pa,
                    e_form_raw_eV_per_atom=e_form,
                    band_gap_eV=gap,
                    mag_density=mag_density,
                )

    # 2. Curated alex_mp_20.zip / CSV shards (skip mp-* and mvc-* rows owned by mp2020)
    csv_or_zips = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and (p.name.lower().endswith(".zip") or _is_csv_file(p))
    )
    for archive in csv_or_zips:
        for fallback_tag, row in _iter_csv_rows_from_zip_or_file(archive):
            cif_text = row.get("cif")
            if cif_text is None:
                continue
            mid = (row.get("material_id") or row.get("mat_id") or row.get("cif_id") or row.get("id") or "").strip()
            if not mid:
                mid = fallback_tag
            mid_lower = mid.lower()
            if mid_lower.startswith("mp-") or mid_lower.startswith("mvc-"):
                continue

            row_func = (row.get("functional") or "").strip()
            if row_func in ("PBE", "PBEsol", "SCAN", "r2SCAN"):
                func = row_func
            else:
                func = _detect_alexandria_functional(archive.name, {"functional": row_func})

            yield RawCrystalInput(
                source="alexandria",
                source_record_id=mid,
                upstream_commit_or_version=ALEXANDRIA_UPSTREAM_VERSION,
                sha256=sha256_text(cif_text),
                license="CC-BY-4.0",
                redistributable=True,
                method="dft",
                functional=func,
                format="cif",
                payload=cif_text,
                formula_raw=(
                    row.get("pretty_formula")
                    or row.get("formula")
                    or row.get("reduced_formula")
                    or row.get("chemical_system")
                    or ""
                ).strip(),
                temperature_K=0.0,
                pressure_GPa=0.0,
                e_tot_raw_eV_per_atom=first_float(row.get("energy_per_atom"), row.get("dft_energy_per_atom")),
                e_form_raw_eV_per_atom=first_float(
                    row.get("formation_energy_per_atom"),
                    row.get("dft_formation_energy_per_atom"),
                    row.get("e_form"),
                ),
                band_gap_eV=first_float(row.get("dft_band_gap"), row.get("band_gap"), row.get("gap")),
                mag_density=first_float(row.get("dft_mag_density"), row.get("mag_density")),
            )


# ---------------------------------------------------------------------------
# 3. GNoME Public Stable Materials Subset (CC-BY-4.0)
# ---------------------------------------------------------------------------


def _load_gnome_summary(raw_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load GNoME ``stable_materials_summary.csv`` indexed by ``MaterialId`` and unique ``Reduced Formula``."""
    by_id: dict[str, dict[str, Any]] = {}
    formula_candidates: dict[str, dict[str, Any]] = {}
    formula_counts: dict[str, int] = {}

    for p in sorted(raw_dir.iterdir()):
        if not p.is_file() or not _is_csv_file(p):
            continue
        # Skip CSVs that are actually inline-CIF shards without summary header
        with open_compressed_text(p) as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                continue
            norm_cols = [col.strip().lower() for col in reader.fieldnames]
            has_mat_id = any(col in ("materialid", "material id", "material_id", "id") for col in norm_cols)
            if not has_mat_id or ("cif" in norm_cols and "summary" not in p.name.lower()):
                continue
            for row in reader:
                mid = (
                    row.get("MaterialId")
                    or row.get("Material Id")
                    or row.get("material_id")
                    or row.get("materialid")
                    or row.get("id")
                    or ""
                ).strip()
                if not mid:
                    continue
                nsites = first_float(row.get("NSites"), row.get("nsites"), row.get("num_sites"))
                corr_e = first_float(row.get("Corrected Energy"), row.get("corrected_energy"))
                e_pa = first_float(row.get("Corrected Energy Per Atom"), row.get("energy_per_atom"))
                if e_pa is None and corr_e is not None and nsites is not None and nsites > 0.0:
                    e_pa = corr_e / nsites
                reduced_formula = (row.get("Reduced Formula") or row.get("reduced_formula") or "").strip()
                formula_raw = (
                    reduced_formula or row.get("Composition") or row.get("pretty_formula") or ""
                ).strip()
                entry = {
                    "material_id": mid,
                    "formula_raw": formula_raw,
                    "e_tot_pa": e_pa,
                    "corr_e_total": corr_e,
                    "e_form_pa": first_float(
                        row.get("Formation Energy Per Atom"),
                        row.get("formation_energy_per_atom"),
                    ),
                    "band_gap": first_float(row.get("Bandgap"), row.get("band_gap")),
                }
                by_id[mid.lower()] = entry
                if reduced_formula:
                    rf_key = reduced_formula.lower()
                    formula_counts[rf_key] = formula_counts.get(rf_key, 0) + 1
                    formula_candidates[rf_key] = entry

    by_unique_formula = {
        rf_key: entry for rf_key, entry in formula_candidates.items() if formula_counts.get(rf_key) == 1
    }
    return by_id, by_unique_formula


def iter_gnome_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream GNoME CIFs directly from ``by_id.zip`` / ``by_reduced_formula.zip`` joined with summary CSV."""
    if not raw_dir.exists():
        return

    summary_by_id, summary_by_formula = _load_gnome_summary(raw_dir)

    def _lookup_gnome_meta(key: str, formula_hint: str = "") -> dict[str, Any]:
        k_low = key.strip().lower()
        meta = summary_by_id.get(k_low)
        if meta is not None:
            return meta
        meta = summary_by_formula.get(k_low)
        if meta is not None:
            return meta
        if formula_hint:
            return summary_by_formula.get(formula_hint.strip().lower(), {})
        return {}

    def _make_gnome_record(stem: str, cif_bytes: bytes) -> RawCrystalInput:
        cif_text = cif_bytes.decode("utf-8", errors="replace")
        cif_meta = extract_cif_metadata(cif_text, fallback_id=stem)
        meta = _lookup_gnome_meta(stem, cif_meta["formula_raw"])
        rec_id = str(meta.get("material_id") or stem)
        formula_raw = str(meta.get("formula_raw") or cif_meta["formula_raw"] or "")
        return RawCrystalInput(
            source="gnome",
            source_record_id=rec_id,
            upstream_commit_or_version=GNOME_UPSTREAM_VERSION,
            sha256=sha256_bytes(cif_bytes),
            license="CC-BY-4.0",
            redistributable=True,
            method="dft",
            functional="PBE+U",
            format="cif",
            payload=cif_text,
            formula_raw=formula_raw,
            temperature_K=0.0,
            pressure_GPa=0.0,
            e_tot_raw_eV_per_atom=meta.get("e_tot_pa"),
            e_form_raw_eV_per_atom=meta.get("e_form_pa"),
            band_gap_eV=meta.get("band_gap"),
        )

    # 1. Stream CIFs directly from .zip archives without unpacking to disk
    for zpath in sorted(raw_dir.glob("*.zip")):
        with zipfile.ZipFile(zpath, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                bname = Path(info.filename).name
                if bname.startswith("._") or not bname.lower().endswith(".cif"):
                    continue
                stem = Path(bname).stem
                yield _make_gnome_record(stem, zf.read(info))

    # 2. Support flat .cif / .CIF files in raw_dir
    flat_cifs = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.name.lower().endswith(".cif") and not p.name.startswith("._")
    )
    for cpath in flat_cifs:
        yield _make_gnome_record(cpath.stem, cpath.read_bytes())

    # 3. Support CSV shards containing an inline 'cif' column
    for cpath in sorted(raw_dir.iterdir()):
        if not cpath.is_file() or not _is_csv_file(cpath):
            continue
        with open_compressed_text(cpath) as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "cif" not in [f.strip().lower() for f in reader.fieldnames]:
                continue
            for idx, row in enumerate(reader):
                cif_text = row.get("cif") or row.get("CIF")
                if cif_text is None:
                    continue
                mid = (
                    row.get("MaterialId")
                    or row.get("Material Id")
                    or row.get("material_id")
                    or row.get("id")
                    or f"{cpath.stem}:{idx}"
                ).strip()
                rf_hint = (row.get("Reduced Formula") or row.get("pretty_formula") or "").strip()
                meta = _lookup_gnome_meta(mid, rf_hint)
                yield RawCrystalInput(
                    source="gnome",
                    source_record_id=mid,
                    upstream_commit_or_version=GNOME_UPSTREAM_VERSION,
                    sha256=sha256_text(cif_text),
                    license="CC-BY-4.0",
                    redistributable=True,
                    method="dft",
                    functional="PBE+U",
                    format="cif",
                    payload=cif_text,
                    formula_raw=(
                        row.get("Reduced Formula")
                        or row.get("pretty_formula")
                        or meta.get("formula_raw")
                        or ""
                    ).strip(),
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                    e_tot_raw_eV_per_atom=first_float(row.get("energy_per_atom"), meta.get("e_tot_pa")),
                    e_form_raw_eV_per_atom=first_float(
                        row.get("Formation Energy Per Atom"),
                        row.get("formation_energy_per_atom"),
                        meta.get("e_form_pa"),
                    ),
                    band_gap_eV=first_float(row.get("Bandgap"), row.get("band_gap"), meta.get("band_gap")),
                )


# ---------------------------------------------------------------------------
# 4. WBM Elemental Substitution Dataset (Academic-Open / Matbench-Discovery)
# ---------------------------------------------------------------------------


def _load_wbm_summary(raw_dir: Path) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for p in sorted(raw_dir.iterdir()):
        if not p.is_file() or not _is_csv_file(p) or "summary" not in p.name.lower():
            continue
        with open_compressed_text(p) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                mid = (
                    row.get("material_id") or row.get("id") or row.get("") or row.get("Unnamed: 0") or ""
                ).strip()
                if not mid:
                    continue
                summary[mid] = {
                    "formula": (
                        row.get("formula") or row.get("formula_from_cse") or row.get("pretty_formula") or ""
                    ).strip(),
                    "uncorrected_energy": opt_float(row.get("uncorrected_energy")),
                    "energy_per_atom": first_float(
                        row.get("energy_per_atom"), row.get("uncorrected_energy_per_atom")
                    ),
                    "e_form_pa": first_float(
                        row.get("e_form_per_atom_mp2020_corrected"),
                        row.get("formation_energy_per_atom"),
                        row.get("e_form_per_atom_uncorrected"),
                    ),
                    "band_gap": first_float(
                        row.get("bandgap_pbe"),
                        row.get("band_gap_pbe"),
                        row.get("band_gap"),
                    ),
                }
    return summary


def _extract_wbm_step_flags(rec_id: str, cse: dict[str, Any], wrapper: dict[str, Any]) -> list[str]:
    m = _WBM_STEP_RE.match(rec_id)
    if m:
        return [f"wbm_step_{m.group(1)}"]
    data = cse.get("data") if isinstance(cse.get("data"), dict) else {}
    step = cse.get("wbm_step") or data.get("wbm_step") or wrapper.get("wbm_step") or wrapper.get("step")
    if step is not None and str(step).strip() in ("1", "2", "3", "4", "5"):
        return [f"wbm_step_{str(step).strip()}"]
    return []


def iter_wbm_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream WBM ``ComputedStructureEntries`` (dict/pandas-split/list/CSV) with ``wbm_step_1..5`` provenance."""
    if not raw_dir.exists():
        return

    summary_map = _load_wbm_summary(raw_dir)

    for jf in sorted(p for p in raw_dir.iterdir() if p.is_file() and _is_json_file(p)):
        with open_compressed_text(jf) as fp:
            for idx, (outer_key, raw_obj) in enumerate(iter_json_stream(fp)):
                rec_id, cse, wrapper = _unwrap_cse_dict(outer_key, raw_obj)
                if not rec_id:
                    rec_id = f"{jf.stem}:{idx}"
                structure = cse.get("structure") or wrapper.get("structure")
                n_atoms = count_pmg_atoms(structure)
                smeta = summary_map.get(rec_id, {})
                data = cse.get("data") if isinstance(cse.get("data"), dict) else {}

                raw_energy = first_float(cse.get("energy"), smeta.get("uncorrected_energy"))
                if raw_energy is not None and n_atoms > 0.0:
                    e_tot_pa: float | None = raw_energy / n_atoms
                else:
                    e_tot_pa = first_float(smeta.get("energy_per_atom"), cse.get("energy_per_atom"))

                e_form = first_float(
                    smeta.get("e_form_pa"),
                    cse.get("e_form_per_atom_mp2020_corrected"),
                    data.get("e_form_per_atom_mp2020_corrected"),
                    wrapper.get("e_form_per_atom_mp2020_corrected"),
                    cse.get("formation_energy_per_atom"),
                    data.get("e_form"),
                )
                gap = first_float(
                    smeta.get("band_gap"),
                    cse.get("bandgap_pbe"),
                    cse.get("band_gap"),
                    data.get("bandgap_pbe"),
                    data.get("band_gap"),
                    wrapper.get("bandgap_pbe"),
                    wrapper.get("band_gap_pbe"),
                    wrapper.get("band_gap"),
                )
                formula_raw = str(
                    smeta.get("formula")
                    or wrapper.get("formula_from_cse")
                    or cse.get("formula_from_cse")
                    or wrapper.get("formula")
                    or data.get("formula_from_cse")
                    or data.get("formula")
                    or ""
                )

                yield RawCrystalInput(
                    source="wbm",
                    source_record_id=rec_id,
                    upstream_commit_or_version=WBM_UPSTREAM_VERSION,
                    sha256=sha256_json(cse or raw_obj),
                    license="Academic-Open (Matbench-Discovery)",
                    redistributable=True,
                    method="dft",
                    functional="PBE+U",
                    format="pmg_dict",
                    payload=structure if isinstance(structure, dict) else {},
                    formula_raw=formula_raw,
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                    e_tot_raw_eV_per_atom=e_tot_pa,
                    e_form_raw_eV_per_atom=e_form,
                    band_gap_eV=gap,
                    extra_flags=_extract_wbm_step_flags(rec_id, cse, wrapper),
                )

    # Also support CSV shards with inline 'cif' column
    for cpath in sorted(raw_dir.iterdir()):
        if not cpath.is_file() or not _is_csv_file(cpath) or "summary" in cpath.name.lower():
            continue
        for fallback_tag, row in _iter_csv_rows_from_zip_or_file(cpath):
            cif_text = row.get("cif")
            if cif_text is None:
                continue
            rec_id = (row.get("material_id") or row.get("id") or fallback_tag).strip()
            smeta = summary_map.get(rec_id, {})
            yield RawCrystalInput(
                source="wbm",
                source_record_id=rec_id,
                upstream_commit_or_version=WBM_UPSTREAM_VERSION,
                sha256=sha256_text(cif_text),
                license="Academic-Open (Matbench-Discovery)",
                redistributable=True,
                method="dft",
                functional="PBE+U",
                format="cif",
                payload=cif_text,
                formula_raw=(
                    row.get("formula")
                    or row.get("formula_from_cse")
                    or row.get("pretty_formula")
                    or smeta.get("formula")
                    or ""
                ).strip(),
                temperature_K=0.0,
                pressure_GPa=0.0,
                e_tot_raw_eV_per_atom=first_float(row.get("energy_per_atom"), smeta.get("energy_per_atom")),
                e_form_raw_eV_per_atom=first_float(
                    row.get("e_form_per_atom_mp2020_corrected"),
                    row.get("formation_energy_per_atom"),
                    smeta.get("e_form_pa"),
                ),
                band_gap_eV=first_float(
                    row.get("bandgap_pbe"),
                    row.get("band_gap_pbe"),
                    row.get("band_gap"),
                    smeta.get("band_gap"),
                ),
                extra_flags=_extract_wbm_step_flags(rec_id, {}, row),
            )


# ---------------------------------------------------------------------------
# 5. NIST JARVIS-DFT 3D (CC0-1.0, OptB88vdW + TBmBJ)
# ---------------------------------------------------------------------------


def _jarvis_record_to_raw_input(rec: dict[str, Any], fallback_id: str) -> RawCrystalInput:
    jid = str(rec.get("jid") or rec.get("id") or fallback_id).strip()
    atoms = rec.get("atoms") if isinstance(rec.get("atoms"), dict) else {}
    lat = atoms.get("lattice_mat")
    coords = atoms.get("coords")
    elements = atoms.get("elements")
    is_cart = bool(atoms.get("cartesian", False))

    if isinstance(lat, list) and isinstance(coords, list) and isinstance(elements, list):
        if is_cart:
            abc = cartesian_to_fractional(lat, coords)
            cart = coords
        else:
            abc = coords
            cart = None
        site_species = [[(str(el), 1.0)] for el in elements]
        pmg_payload = build_pmg_dict(lat, abc, site_species, cart_coords=cart)
        vol = lattice_volume(lat)
    elif isinstance(rec.get("structure"), dict):
        pmg_payload = rec["structure"]
        vol = pmg_structure_volume(pmg_payload)
    else:
        pmg_payload = {}
        vol = 0.0

    extra_flags: list[str] = []
    mbj_gap = opt_float(rec.get("mbj_bandgap"))
    if mbj_gap is not None:
        band_gap: float | None = mbj_gap
        extra_flags.append("bandgap_tbmbj")
    else:
        band_gap = first_float(rec.get("optb88vdw_bandgap"), rec.get("band_gap"))

    # Note: In NIST JARVIS jdft_3d, optb88vdw_total_energy is already reported in eV/atom.
    e_tot_pa = first_float(rec.get("optb88vdw_total_energy"), rec.get("energy_per_atom"))
    e_form_pa = first_float(rec.get("formation_energy_peratom"), rec.get("formation_energy_per_atom"))

    mag_density: float | None = None
    magmom = first_float(rec.get("magmom_oszicar"), rec.get("magmom_outcar"))
    if magmom is not None and vol > 1e-6:
        mag_density = magmom / vol

    return RawCrystalInput(
        source="jarvis_dft",
        source_record_id=jid,
        upstream_commit_or_version=JARVIS_UPSTREAM_VERSION,
        sha256=sha256_json(rec),
        license="CC0-1.0",
        redistributable=True,
        method="dft",
        functional="OptB88vdW",
        format="pmg_dict",
        payload=pmg_payload,
        formula_raw=str(rec.get("formula") or ""),
        temperature_K=0.0,
        pressure_GPa=0.0,
        e_tot_raw_eV_per_atom=e_tot_pa,
        e_form_raw_eV_per_atom=e_form_pa,
        band_gap_eV=band_gap,
        mag_density=mag_density,
        extra_flags=extra_flags,
    )


def iter_jarvis_dft_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream NIST JARVIS-DFT ``jdft_3d.json.zip`` or JSON/JSONL files in O(1) memory."""
    if not raw_dir.exists():
        return

    for zpath in sorted(raw_dir.glob("*.zip")):
        with zipfile.ZipFile(zpath, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or Path(info.filename).name.startswith("._"):
                    continue
                if not info.filename.lower().endswith((".json", ".jsonl")):
                    continue
                with zf.open(info, "r") as raw_fp:
                    text_fp = io.TextIOWrapper(raw_fp, encoding="utf-8", errors="replace")
                    for idx, (outer_key, item) in enumerate(iter_json_stream(text_fp)):
                        if isinstance(item, dict):
                            yield _jarvis_record_to_raw_input(item, outer_key or f"{zpath.stem}:{idx}")

    for jf in sorted(p for p in raw_dir.iterdir() if p.is_file() and _is_json_file(p)):
        with open_compressed_text(jf) as fp:
            for idx, (outer_key, item) in enumerate(iter_json_stream(fp)):
                if isinstance(item, dict):
                    yield _jarvis_record_to_raw_input(item, outer_key or f"{jf.stem}:{idx}")


# ---------------------------------------------------------------------------
# 6. Materials Cloud MC3D (CC-BY-4.0, PBEsol / PBE + OPTIMADE live fetcher)
# ---------------------------------------------------------------------------


def fetch_mc3d_optimade(
    raw_dir: Path,
    max_records: int | None = None,
    page_limit: int = 500,
    timeout: float = 120.0,
    base_url: str = MC3D_OPTIMADE_DEFAULT_URL,
    *,
    max_retries: int = 2,
    retry_backoff: float = 0.05,
) -> Path:
    """Paginate MC3D OPTIMADE v1 ``/structures`` endpoint into ``mc3d_optimade.jsonl.gz`` with transient retries."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "mc3d_optimade.jsonl.gz"
    tmp = dest.with_suffix(".gz.part")

    sep = "&" if "?" in base_url else "?"
    next_url: str | None = f"{base_url}{sep}page_limit={page_limit}" if "page_limit=" not in base_url else base_url
    written = 0

    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as out_fh:
            while next_url:
                page: dict[str, Any] | None = None
                last_err: Exception | None = None
                for attempt in range(max_retries + 1):
                    try:
                        req = urllib.request.Request(
                            next_url,
                            headers={"User-Agent": "chemdb/0.2", "Accept": "application/json"},
                        )
                        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                            page = json.loads(resp.read().decode("utf-8", errors="replace"))
                        break
                    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                        last_err = exc
                        if isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                            raise
                        if attempt >= max_retries:
                            raise
                        if retry_backoff > 0:
                            time.sleep(retry_backoff * (attempt + 1))

                if page is None:
                    if last_err is not None:
                        raise last_err
                    break

                data_list = page.get("data") or []
                if not isinstance(data_list, list) or not data_list:
                    break
                for entry in data_list:
                    out_fh.write(json.dumps(entry, separators=(",", ":"), ensure_ascii=False) + "\n")
                    written += 1
                    if max_records is not None and written >= max_records:
                        next_url = None
                        break
                else:
                    links = page.get("links") if isinstance(page.get("links"), dict) else {}
                    nxt = links.get("next")
                    if isinstance(nxt, dict):
                        next_url = nxt.get("href")
                    elif isinstance(nxt, str) and nxt.strip():
                        next_url = nxt.strip()
                    else:
                        next_url = None
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    tmp.replace(dest)
    return dest


def _mc3d_custom_fetcher(target_dir: Path, force: bool, timeout: float) -> list[Path]:
    dest = target_dir / "mc3d_optimade.jsonl.gz"
    if not force and dest.exists():
        return [dest]
    env_max = os.environ.get("CHEMDB_MC3D_MAX_RECORDS", "").strip()
    max_records = int(env_max) if env_max else None
    return [fetch_mc3d_optimade(target_dir, max_records=max_records, timeout=timeout)]


def _detect_mc3d_functional(hint: str) -> str:
    low = hint.lower()
    if "pbe" in low and "pbesol" not in low:
        return "PBE"
    return "PBEsol"


def iter_mc3d_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream MC3D CIF tarballs/zips/files and OPTIMADE ``.jsonl[.gz]`` / ``.json[.gz]`` pages."""
    if not raw_dir.exists():
        return

    # 1. Tarballs (.tar.gz, .tgz, .tar)
    for tpath in sorted(raw_dir.iterdir()):
        if not tpath.is_file():
            continue
        lname = tpath.name.lower()
        if not (lname.endswith(".tar.gz") or lname.endswith(".tgz") or lname.endswith(".tar")):
            continue
        func = _detect_mc3d_functional(tpath.name)
        with tarfile.open(tpath, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                bname = Path(member.name).name
                if bname.startswith("._") or not bname.lower().endswith(".cif"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                cif_bytes = fobj.read()
                cif_text = cif_bytes.decode("utf-8", errors="replace")
                meta = extract_cif_metadata(cif_text, fallback_id=Path(bname).stem)
                yield RawCrystalInput(
                    source="mc3d",
                    source_record_id=meta["record_id"],
                    upstream_commit_or_version=MC3D_UPSTREAM_VERSION,
                    sha256=sha256_bytes(cif_bytes),
                    license="CC-BY-4.0",
                    redistributable=True,
                    method="dft",
                    functional=func,
                    format="cif",
                    payload=cif_text,
                    formula_raw=meta["formula_raw"],
                    doi=meta["doi"],
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                )

    # 2. Zip archives of CIFs
    for zpath in sorted(raw_dir.glob("*.zip")):
        func = _detect_mc3d_functional(zpath.name)
        with zipfile.ZipFile(zpath, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                bname = Path(info.filename).name
                if bname.startswith("._") or not bname.lower().endswith(".cif"):
                    continue
                cif_bytes = zf.read(info)
                cif_text = cif_bytes.decode("utf-8", errors="replace")
                meta = extract_cif_metadata(cif_text, fallback_id=Path(bname).stem)
                yield RawCrystalInput(
                    source="mc3d",
                    source_record_id=meta["record_id"],
                    upstream_commit_or_version=MC3D_UPSTREAM_VERSION,
                    sha256=sha256_bytes(cif_bytes),
                    license="CC-BY-4.0",
                    redistributable=True,
                    method="dft",
                    functional=func,
                    format="cif",
                    payload=cif_text,
                    formula_raw=meta["formula_raw"],
                    doi=meta["doi"],
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                )

    # 3. Flat .cif files
    for cpath in sorted(raw_dir.glob("*.cif")):
        if cpath.name.startswith("._"):
            continue
        cif_bytes = cpath.read_bytes()
        cif_text = cif_bytes.decode("utf-8", errors="replace")
        meta = extract_cif_metadata(cif_text, fallback_id=cpath.stem)
        yield RawCrystalInput(
            source="mc3d",
            source_record_id=meta["record_id"],
            upstream_commit_or_version=MC3D_UPSTREAM_VERSION,
            sha256=sha256_bytes(cif_bytes),
            license="CC-BY-4.0",
            redistributable=True,
            method="dft",
            functional=_detect_mc3d_functional(cpath.name),
            format="cif",
            payload=cif_text,
            formula_raw=meta["formula_raw"],
            doi=meta["doi"],
            temperature_K=0.0,
            pressure_GPa=0.0,
        )

    # 4. OPTIMADE JSONL / JSON pages
    for jf in sorted(p for p in raw_dir.iterdir() if p.is_file() and _is_json_file(p)):
        func = _detect_mc3d_functional(jf.name)
        with open_compressed_text(jf) as fp:
            for idx, (outer_key, item) in enumerate(iter_json_stream(fp)):
                if not isinstance(item, dict):
                    continue
                attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else item
                rec_id = str(
                    attrs.get("_mcloud_mc3d_id") or item.get("id") or outer_key or f"{jf.stem}:{idx}"
                ).strip()
                if "cif" in attrs and isinstance(attrs["cif"], str):
                    payload: Any = attrs["cif"]
                    fmt = "cif"
                    formula_raw = str(attrs.get("chemical_formula_descriptive") or attrs.get("formula") or "")
                elif "structure" in item and isinstance(item["structure"], dict):
                    payload = item["structure"]
                    fmt = "pmg_dict"
                    formula_raw = str(item.get("formula") or "")
                else:
                    payload, formula_raw = optimade_to_pmg_dict(attrs)
                    fmt = "pmg_dict"

                n_atoms = count_pmg_atoms(payload) if fmt == "pmg_dict" else 0.0
                if n_atoms <= 0.0:
                    nsites_attr = opt_float(attrs.get("nsites"))
                    if nsites_attr is not None and nsites_attr > 0.0:
                        n_atoms = nsites_attr

                e_tot_pa = first_float(
                    attrs.get("_mcloud_total_energy_per_atom"),
                    attrs.get("energy_per_atom"),
                    attrs.get("_mc3d_energy_per_atom"),
                )
                if e_tot_pa is None:
                    tot_e = first_float(
                        attrs.get("_mcloud_total_energy"),
                        attrs.get("total_energy"),
                        attrs.get("_mc3d_total_energy"),
                        item.get("energy"),
                    )
                    if tot_e is not None and n_atoms > 0.0:
                        e_tot_pa = tot_e / n_atoms

                mag_density = first_float(attrs.get("mag_density"), attrs.get("_mcloud_mag_density"))
                if mag_density is None:
                    raw_mag = first_float(
                        attrs.get("_mcloud_total_magnetization"),
                        attrs.get("_mc3d_total_magnetization"),
                        attrs.get("total_magnetization"),
                    )
                    vol = (
                        pmg_structure_volume(payload)
                        if fmt == "pmg_dict"
                        else lattice_volume(attrs.get("lattice_vectors"))
                    )
                    if raw_mag is not None and vol > 1e-6:
                        mag_density = abs(raw_mag) / vol

                yield RawCrystalInput(
                    source="mc3d",
                    source_record_id=rec_id,
                    upstream_commit_or_version=MC3D_UPSTREAM_VERSION,
                    sha256=sha256_json(item),
                    license="CC-BY-4.0",
                    redistributable=True,
                    method="dft",
                    functional=func,
                    format=fmt,
                    payload=payload,
                    formula_raw=formula_raw,
                    temperature_K=0.0,
                    pressure_GPa=0.0,
                    e_tot_raw_eV_per_atom=e_tot_pa,
                    e_form_raw_eV_per_atom=first_float(
                        attrs.get("_mcloud_formation_energy_per_atom"),
                        attrs.get("formation_energy_per_atom"),
                        attrs.get("_mc3d_formation_energy_per_atom"),
                    ),
                    band_gap_eV=first_float(
                        attrs.get("_mcloud_band_gap"),
                        attrs.get("band_gap"),
                        attrs.get("_mc3d_band_gap"),
                    ),
                    mag_density=mag_density,
                )


# ---------------------------------------------------------------------------
# Registered Tier-1 CrystalSource Definitions
# ---------------------------------------------------------------------------

MP2020_SOURCE = CrystalSource(
    name="mp2020",
    tier="tier1_equilibrium",
    title="Materials Project MP2020 Computed Structure Entries",
    homepage="https://next-gen.materialsproject.org",
    license="CC-BY-4.0",
    citation="Jain et al., APL Mater. 1, 011002 (2013); Kingsbury et al., PRM 6, 043801 (2022)",
    doi="10.1063/1.4812323",
    upstream_version=MP2020_UPSTREAM_VERSION,
    redistributable=True,
    files=(
        RemoteFile(
            url="https://ndownloader.figshare.com/files/40344436",
            filename="2023-02-07-mp-computed-structure-entries.json.gz",
            sha256="553d6272f049a8f4ec26e503b89751e2616dd3af53d086545f6ea00f317a361f",
        ),
        RemoteFile(
            url="https://ndownloader.figshare.com/files/49083124",
            filename="2023-01-10-mp-energies.csv.gz",
            sha256="046814c1c556e0e5c9531df00650c56cb197b2c01ba22695a46efcfb4876a4a8",
        ),
    ),
    iter_records=iter_mp2020_records,
    notes="Global thermodynamic zero-point reference defining MP2020Compatibility +U and anion shifts.",
)

ALEXANDRIA_SOURCE = CrystalSource(
    name="alexandria",
    tier="tier1_equilibrium",
    title="Alexandria Open Inorganic Crystal Database (PBE / PBEsol / SCAN)",
    homepage="https://alexandria.icams.rub.de",
    license="CC-BY-4.0",
    citation="Schmidt et al., Adv. Mater. 35, 2210788 (2023); Sci. Data 9, 64 (2022)",
    doi="10.1002/adma.202210788",
    upstream_version=ALEXANDRIA_UPSTREAM_VERSION,
    redistributable=True,
    files=get_alexandria_shard_files(ALEXANDRIA_DEFAULT_PBE_SHARDS),
    iter_records=iter_alexandria_records,
    notes="Pins Bochum ICAMS .json.bz2 PBE/PBEsol DFT shards (configurable up to 45 PBE shards) and alex_mp_20.zip.",
)

GNOME_SOURCE = CrystalSource(
    name="gnome",
    tier="tier1_equilibrium",
    title="GNoME Public Stable Materials Subset",
    homepage="https://github.com/google-deepmind/materials_discovery",
    license="CC-BY-4.0",
    citation="Merchant et al., Nature 624, 80-85 (2023)",
    doi="10.1038/s41586-023-06735-9",
    upstream_version=GNOME_UPSTREAM_VERSION,
    redistributable=True,
    files=(
        RemoteFile(
            url="https://storage.googleapis.com/gdm_materials_discovery/gnome_data/stable_materials_summary.csv",
            filename="stable_materials_summary.csv",
            sha256="c37bffb9dd6c51d38d259a2d340ecf796194729f656d474828512390db1ff0c9",
        ),
        RemoteFile(
            url="https://storage.googleapis.com/gdm_materials_discovery/gnome_data/by_id.zip",
            filename="by_id.zip",
            sha256="2020b4a5012c526184be1e3771b69a658d9ab8359fb721fdfbcbc722cbaba397",
        ),
    ),
    iter_records=iter_gnome_records,
    notes="Streams 554k CIFs from by_id.zip (or by_reduced_formula.zip) joined with stable_materials_summary.csv.",
)

WBM_SOURCE = CrystalSource(
    name="wbm",
    tier="tier1_equilibrium",
    title="Wang-Botti-Marques Elemental Substitution Crystal Dataset",
    homepage="https://matbench-discovery.materialsproject.org",
    license="Academic-Open (Matbench-Discovery)",
    citation="Wang, Botti & Marques, npj Comput. Mater. 7, 12 (2021)",
    doi="10.1038/s41524-020-00481-6",
    upstream_version=WBM_UPSTREAM_VERSION,
    redistributable=True,
    files=(
        RemoteFile(
            url="https://ndownloader.figshare.com/files/40344463",
            filename="2022-10-19-wbm-computed-structure-entries.json.bz2",
            sha256="478f676e07c877109b638c2588a1dabf71f8872109a0d132fc99ad4d7bf351a6",
        ),
        RemoteFile(
            url="https://ndownloader.figshare.com/files/44225498",
            filename="2023-12-13-wbm-summary.csv.gz",
            sha256="ff19e59d74115de9762fbc868c9f35900ae099c18f23e9c89d10589af1418225",
        ),
    ),
    iter_records=iter_wbm_records,
    notes="Preserves wbm_step_1..5 elemental substitution provenance flags.",
)

JARVIS_DFT_SOURCE = CrystalSource(
    name="jarvis_dft",
    tier="tier1_equilibrium",
    title="NIST JARVIS-DFT 3D Inorganic Materials Database",
    homepage="https://jarvis.nist.gov",
    license="CC0-1.0",
    citation="Choudhary et al., npj Comput. Mater. 6, 173 (2020)",
    doi="10.1038/s41524-020-00440-1",
    upstream_version=JARVIS_UPSTREAM_VERSION,
    redistributable=True,
    files=(
        RemoteFile(
            url="https://ndownloader.figshare.com/files/38521619",
            filename="jdft_3d-12-12-2022.json.zip",
            sha256="d4c64660e9e1fa45c82bd8868a96ec10162195eed69636445972c05550d8d0d6",
        ),
    ),
    iter_records=iter_jarvis_dft_records,
    notes="OptB88vdW dispersion-corrected structures and TBmBJ band gaps.",
)

MC3D_SOURCE = CrystalSource(
    name="mc3d",
    tier="tier1_equilibrium",
    title="Materials Cloud 3D Crystal Structure Database",
    homepage="https://www.materialscloud.org/discover/mc3d",
    license="CC-BY-4.0",
    citation="Huber et al., Materials Cloud Archive 2022.38 (2022)",
    doi="10.24435/materialscloud:rw-t0",
    upstream_version=MC3D_UPSTREAM_VERSION,
    redistributable=True,
    files=(),
    iter_records=iter_mc3d_records,
    notes="Quantum ESPRESSO SSSP PBEsol/PBE relaxations via CIF archive or OPTIMADE v1 pagination.",
    custom_fetcher=_mc3d_custom_fetcher,
)

TIER1_OPEN_SOURCES: tuple[CrystalSource, ...] = (
    MP2020_SOURCE,
    ALEXANDRIA_SOURCE,
    GNOME_SOURCE,
    WBM_SOURCE,
    JARVIS_DFT_SOURCE,
    MC3D_SOURCE,
)
