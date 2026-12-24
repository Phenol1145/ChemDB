"""Tier-2 COD experimental disordered connector (CC0-1.0) & local restricted adapters."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import tarfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from chemdb.crystal.sources.base import (
    CrystalSource,
    build_pmg_dict,
    cartesian_to_fractional,
    extract_cif_metadata,
    first_float,
    iter_json_stream,
    lattice_params_to_matrix,
    lattice_volume,
    open_compressed_text,
    opt_float,
    optimade_to_pmg_dict,
    sha256_bytes,
    sha256_json,
    sha256_text,
)
from chemdb.crystal.types import RawCrystalInput

COD_UPSTREAM_VERSION = "cod-cc0-2026"
COD_QUERY_DEFAULT_URL = "https://www.crystallography.net/cod/result.php"
COD_OPTIMADE_DEFAULT_URL = "https://www.crystallography.net/cod/optimade/v1/structures"


def _is_poscar_filename(name: str) -> bool:
    bname = Path(name).name
    low = bname.lower()
    return (
        low.endswith(".vasp")
        or low.endswith(".poscar")
        or low.startswith("poscar")
        or low.startswith("contcar")
    )


def _is_cif_filename(name: str) -> bool:
    bname = Path(name).name
    return not bname.startswith("._") and bname.lower().endswith(".cif")


def _is_json_filename(name: str) -> bool:
    bname = Path(name).name.lower()
    if bname == "manifest.json":
        return False
    return any(
        bname.endswith(ext)
        for ext in (".json", ".json.gz", ".json.bz2", ".jsonl", ".jsonl.gz", ".jsonl.bz2")
    )


def _is_csv_filename(name: str) -> bool:
    low = Path(name).name.lower()
    return low.endswith(".csv") or low.endswith(".csv.gz") or low.endswith(".csv.bz2")


def iter_local_cif_archive(
    path: Path,
    source_name: str,
    license_name: str = "Proprietary",
    redistributable: bool = False,
    filter_organic_molecular: bool = False,
    upstream_version: str = "local",
    *,
    method: str = "exp_xrd",
    functional: str = "exp",
) -> Iterator[RawCrystalInput]:
    """Stream ``RawCrystalInput`` from a local directory, CIF/POSCAR, zip/tarball, JSONL, or CSV."""
    target = Path(path)
    if not target.exists():
        return

    if target.is_dir():
        candidates = sorted(
            p
            for p in target.rglob("*")
            if p.is_file()
            and not p.name.startswith("._")
            and p.name != ".DS_Store"
            and p.name.lower() != "manifest.json"
        )
        for child in candidates:
            yield from _iter_single_local_file(
                child,
                source_name=source_name,
                license_name=license_name,
                redistributable=redistributable,
                filter_organic_molecular=filter_organic_molecular,
                upstream_version=upstream_version,
                method=method,
                functional=functional,
            )
    else:
        yield from _iter_single_local_file(
            target,
            source_name=source_name,
            license_name=license_name,
            redistributable=redistributable,
            filter_organic_molecular=filter_organic_molecular,
            upstream_version=upstream_version,
            method=method,
            functional=functional,
        )


def _iter_single_local_file(
    file_path: Path,
    *,
    source_name: str,
    license_name: str,
    redistributable: bool,
    filter_organic_molecular: bool,
    upstream_version: str,
    method: str,
    functional: str,
) -> Iterator[RawCrystalInput]:
    lname = file_path.name.lower()

    if _is_cif_filename(file_path.name):
        raw_bytes = file_path.read_bytes()
        yield _build_cif_raw_input(
            raw_bytes,
            fallback_id=file_path.stem,
            source_name=source_name,
            license_name=license_name,
            redistributable=redistributable,
            filter_organic_molecular=filter_organic_molecular,
            upstream_version=upstream_version,
            method=method,
            functional=functional,
        )
        return

    if _is_poscar_filename(file_path.name):
        raw_bytes = file_path.read_bytes()
        poscar_text = raw_bytes.decode("utf-8", errors="replace")
        rec_id = file_path.stem if file_path.suffix else file_path.name
        yield RawCrystalInput(
            source=source_name,
            source_record_id=rec_id,
            upstream_commit_or_version=upstream_version,
            sha256=sha256_bytes(raw_bytes),
            license=license_name,
            redistributable=redistributable,
            method=method,
            functional=functional,
            format="poscar",
            payload=poscar_text,
            temperature_K=0.0 if method == "dft" else None,
            pressure_GPa=0.0 if method == "dft" else None,
            filter_organic_molecular=filter_organic_molecular,
        )
        return

    if lname.endswith(".zip"):
        with zipfile.ZipFile(file_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or Path(info.filename).name.startswith("._"):
                    continue
                if _is_cif_filename(info.filename):
                    raw_bytes = zf.read(info)
                    yield _build_cif_raw_input(
                        raw_bytes,
                        fallback_id=Path(info.filename).stem,
                        source_name=source_name,
                        license_name=license_name,
                        redistributable=redistributable,
                        filter_organic_molecular=filter_organic_molecular,
                        upstream_version=upstream_version,
                        method=method,
                        functional=functional,
                    )
                elif _is_poscar_filename(info.filename):
                    raw_bytes = zf.read(info)
                    bname = Path(info.filename)
                    rec_id = bname.stem if bname.suffix else bname.name
                    yield RawCrystalInput(
                        source=source_name,
                        source_record_id=rec_id,
                        upstream_commit_or_version=upstream_version,
                        sha256=sha256_bytes(raw_bytes),
                        license=license_name,
                        redistributable=redistributable,
                        method=method,
                        functional=functional,
                        format="poscar",
                        payload=raw_bytes.decode("utf-8", errors="replace"),
                        temperature_K=0.0 if method == "dft" else None,
                        pressure_GPa=0.0 if method == "dft" else None,
                        filter_organic_molecular=filter_organic_molecular,
                    )
                elif _is_csv_filename(info.filename):
                    with zf.open(info, "r") as raw_fp:
                        text_fp = io.TextIOWrapper(raw_fp, encoding="utf-8", errors="replace", newline="")
                        yield from _iter_generic_csv_stream(
                            text_fp,
                            stem=Path(info.filename).stem,
                            source_name=source_name,
                            license_name=license_name,
                            redistributable=redistributable,
                            filter_organic_molecular=filter_organic_molecular,
                            upstream_version=upstream_version,
                            method=method,
                            functional=functional,
                        )
        return

    if lname.endswith(".tar.gz") or lname.endswith(".tgz") or lname.endswith(".tar"):
        with tarfile.open(file_path, "r:*") as tf:
            for member in tf:
                if not member.isfile() or Path(member.name).name.startswith("._"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                if _is_cif_filename(member.name):
                    raw_bytes = fobj.read()
                    yield _build_cif_raw_input(
                        raw_bytes,
                        fallback_id=Path(member.name).stem,
                        source_name=source_name,
                        license_name=license_name,
                        redistributable=redistributable,
                        filter_organic_molecular=filter_organic_molecular,
                        upstream_version=upstream_version,
                        method=method,
                        functional=functional,
                    )
                elif _is_poscar_filename(member.name):
                    raw_bytes = fobj.read()
                    bname = Path(member.name)
                    rec_id = bname.stem if bname.suffix else bname.name
                    yield RawCrystalInput(
                        source=source_name,
                        source_record_id=rec_id,
                        upstream_commit_or_version=upstream_version,
                        sha256=sha256_bytes(raw_bytes),
                        license=license_name,
                        redistributable=redistributable,
                        method=method,
                        functional=functional,
                        format="poscar",
                        payload=raw_bytes.decode("utf-8", errors="replace"),
                        temperature_K=0.0 if method == "dft" else None,
                        pressure_GPa=0.0 if method == "dft" else None,
                        filter_organic_molecular=filter_organic_molecular,
                    )
        return

    if _is_json_filename(file_path.name):
        with open_compressed_text(file_path) as fp:
            for idx, (outer_key, item) in enumerate(iter_json_stream(fp)):
                if not isinstance(item, dict):
                    continue
                yield _generic_json_to_raw_input(
                    item,
                    fallback_id=outer_key or f"{file_path.stem}:{idx}",
                    source_name=source_name,
                    license_name=license_name,
                    redistributable=redistributable,
                    filter_organic_molecular=filter_organic_molecular,
                    upstream_version=upstream_version,
                    method=method,
                    functional=functional,
                )
        return

    if _is_csv_filename(file_path.name):
        with open_compressed_text(file_path) as fp:
            yield from _iter_generic_csv_stream(
                fp,
                stem=file_path.stem,
                source_name=source_name,
                license_name=license_name,
                redistributable=redistributable,
                filter_organic_molecular=filter_organic_molecular,
                upstream_version=upstream_version,
                method=method,
                functional=functional,
            )


def _build_cif_raw_input(
    raw_bytes: bytes,
    *,
    fallback_id: str,
    source_name: str,
    license_name: str,
    redistributable: bool,
    filter_organic_molecular: bool,
    upstream_version: str,
    method: str,
    functional: str,
) -> RawCrystalInput:
    cif_text = raw_bytes.decode("utf-8", errors="replace")
    meta = extract_cif_metadata(cif_text, fallback_id=fallback_id)
    return RawCrystalInput(
        source=source_name,
        source_record_id=meta["record_id"],
        upstream_commit_or_version=upstream_version,
        sha256=sha256_bytes(raw_bytes),
        license=license_name,
        redistributable=redistributable,
        method=method,
        functional=functional,
        format="cif",
        payload=cif_text,
        formula_raw=meta["formula_raw"],
        doi=meta["doi"],
        temperature_K=0.0 if method == "dft" else meta["temperature_K"],
        pressure_GPa=0.0 if method == "dft" else meta["pressure_GPa"],
        filter_organic_molecular=filter_organic_molecular,
    )


def _generic_json_to_raw_input(
    item: dict[str, Any],
    *,
    fallback_id: str,
    source_name: str,
    license_name: str,
    redistributable: bool,
    filter_organic_molecular: bool,
    upstream_version: str,
    method: str,
    functional: str,
) -> RawCrystalInput:
    rec_id = str(
        item.get("id")
        or item.get("entry_id")
        or item.get("material_id")
        or item.get("auid")
        or item.get("cod_id")
        or fallback_id
    ).strip()

    formula_raw = str(item.get("formula") or item.get("pretty_formula") or item.get("name") or "")
    doi = str(item["doi"]).strip() if item.get("doi") else None
    temp_K = opt_float(item.get("temperature_K"))
    press_GPa = opt_float(item.get("pressure_GPa"))

    if isinstance(item.get("cif"), str):
        fmt = "cif"
        payload: Any = item["cif"]
        cif_meta = extract_cif_metadata(payload, fallback_id=rec_id)
        formula_raw = formula_raw or cif_meta["formula_raw"]
        doi = doi or cif_meta["doi"]
        temp_K = temp_K if temp_K is not None else cif_meta["temperature_K"]
        press_GPa = press_GPa if press_GPa is not None else cif_meta["pressure_GPa"]
    elif isinstance(item.get("poscar"), str):
        fmt = "poscar"
        payload = item["poscar"]
    elif isinstance(item.get("structure"), dict):
        fmt = "pmg_dict"
        payload = item["structure"]
    elif isinstance(item.get("attributes"), dict) or "lattice_vectors" in item:
        attrs = item["attributes"] if isinstance(item.get("attributes"), dict) else item
        payload, opt_formula = optimade_to_pmg_dict(attrs)
        fmt = "pmg_dict"
        formula_raw = formula_raw or opt_formula
    else:
        fmt = "pmg_dict"
        payload = item

    if method == "dft":
        if temp_K is None:
            temp_K = 0.0
        if press_GPa is None:
            press_GPa = 0.0

    return RawCrystalInput(
        source=source_name,
        source_record_id=rec_id,
        upstream_commit_or_version=upstream_version,
        sha256=sha256_json(item),
        license=license_name,
        redistributable=redistributable,
        method=str(item.get("method") or method),
        functional=str(item.get("functional") or functional),
        format=fmt,
        payload=payload,
        formula_raw=formula_raw,
        doi=doi,
        temperature_K=temp_K,
        pressure_GPa=press_GPa,
        e_tot_raw_eV_per_atom=first_float(item.get("energy_per_atom"), item.get("e_tot_raw_eV_per_atom")),
        e_form_raw_eV_per_atom=first_float(
            item.get("formation_energy_per_atom"),
            item.get("delta_e"),
            item.get("e_form_raw_eV_per_atom"),
        ),
        band_gap_eV=first_float(item.get("band_gap"), item.get("band_gap_eV")),
        mag_density=opt_float(item.get("mag_density")),
        dft_converged=bool(item.get("converged", item.get("dft_converged", True))),
        filter_organic_molecular=filter_organic_molecular,
    )


def _iter_generic_csv_stream(
    fp: Any,
    *,
    stem: str,
    source_name: str,
    license_name: str,
    redistributable: bool,
    filter_organic_molecular: bool,
    upstream_version: str,
    method: str,
    functional: str,
) -> Iterator[RawCrystalInput]:
    reader = csv.DictReader(fp)
    for idx, row in enumerate(reader):
        rec_id = (
            row.get("id")
            or row.get("material_id")
            or row.get("entry_id")
            or row.get("auid")
            or f"{stem}:{idx}"
        ).strip()
        if row.get("cif"):
            cif_text = row["cif"]
            meta = extract_cif_metadata(cif_text, fallback_id=rec_id)
            row_temp = first_float(row.get("temperature_K"), meta["temperature_K"])
            row_press = first_float(row.get("pressure_GPa"), meta["pressure_GPa"])
            yield RawCrystalInput(
                source=source_name,
                source_record_id=meta["record_id"] if rec_id.startswith(f"{stem}:") else rec_id,
                upstream_commit_or_version=upstream_version,
                sha256=sha256_text(cif_text),
                license=license_name,
                redistributable=redistributable,
                method=method,
                functional=functional,
                format="cif",
                payload=cif_text,
                formula_raw=(row.get("formula") or row.get("pretty_formula") or meta["formula_raw"] or "").strip(),
                doi=(row.get("doi") or meta["doi"] or None),
                temperature_K=0.0 if method == "dft" else row_temp,
                pressure_GPa=0.0 if method == "dft" else row_press,
                e_tot_raw_eV_per_atom=first_float(row.get("energy_per_atom"), row.get("energy_pa")),
                e_form_raw_eV_per_atom=first_float(row.get("formation_energy_per_atom"), row.get("delta_e")),
                band_gap_eV=opt_float(row.get("band_gap")),
                filter_organic_molecular=filter_organic_molecular,
            )
        elif row.get("poscar"):
            poscar_text = row["poscar"]
            yield RawCrystalInput(
                source=source_name,
                source_record_id=rec_id,
                upstream_commit_or_version=upstream_version,
                sha256=sha256_text(poscar_text),
                license=license_name,
                redistributable=redistributable,
                method=method,
                functional=functional,
                format="poscar",
                payload=poscar_text,
                formula_raw=(row.get("formula") or "").strip(),
                temperature_K=0.0 if method == "dft" else opt_float(row.get("temperature_K")),
                pressure_GPa=0.0 if method == "dft" else opt_float(row.get("pressure_GPa")),
                e_tot_raw_eV_per_atom=first_float(row.get("energy_per_atom"), row.get("energy_pa")),
                e_form_raw_eV_per_atom=first_float(row.get("formation_energy_per_atom"), row.get("delta_e")),
                band_gap_eV=opt_float(row.get("band_gap")),
                filter_organic_molecular=filter_organic_molecular,
            )


# ---------------------------------------------------------------------------
# 1. Crystallography Open Database (COD) — Tier-2 Disordered Experimental CC0-1.0
# ---------------------------------------------------------------------------


def fetch_cod_inorganic_sample(
    raw_dir: Path,
    max_records: int = 5000,
    query_params: dict[str, str] | None = None,
    timeout: float = 120.0,
    query_url: str = COD_QUERY_DEFAULT_URL,
) -> Path:
    """Query COD public ``result.php?format=urls`` for inorganic/disordered CIFs and pack into ``cod_inorganic.zip``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "cod_inorganic.zip"
    tmp = dest.with_suffix(".zip.part")

    params = {"format": "urls", "strictmax": "8", "notel1": "H"}
    if query_params:
        params.update(query_params)
    full_query_url = f"{query_url}?{urllib.parse.urlencode(params)}"

    req = urllib.request.Request(full_query_url, headers={"User-Agent": "chemdb/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        url_lines = [
            line.strip()
            for line in resp.read().decode("utf-8", errors="replace").splitlines()
            if line.strip().endswith(".cif")
        ]

    selected_urls = url_lines[:max_records]
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cif_url in selected_urls:
            cod_stem = Path(urllib.parse.urlparse(cif_url).path).stem
            cif_req = urllib.request.Request(cif_url, headers={"User-Agent": "chemdb/0.2"})
            with urllib.request.urlopen(cif_req, timeout=timeout) as cif_resp:  # noqa: S310
                cif_bytes = cif_resp.read()
            zf.writestr(f"{cod_stem}.cif", cif_bytes)

    tmp.replace(dest)
    return dest


def _cod_custom_fetcher(target_dir: Path, force: bool, timeout: float) -> list[Path]:
    dest = target_dir / "cod_inorganic.zip"
    if not force and dest.exists():
        return [dest]
    return [fetch_cod_inorganic_sample(target_dir, timeout=timeout)]


def iter_cod_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Stream experimental diffraction CIFs and OPTIMADE records from COD with ``filter_organic_molecular=True``."""
    yield from iter_local_cif_archive(
        raw_dir,
        source_name="cod",
        license_name="CC0-1.0",
        redistributable=True,
        filter_organic_molecular=True,
        upstream_version=COD_UPSTREAM_VERSION,
        method="exp_xrd",
        functional="exp",
    )


# ---------------------------------------------------------------------------
# 2. OQMD Local Restricted Adapter (redistributable=False)
# ---------------------------------------------------------------------------


def _parse_oqmd_rest_sites(
    unit_cell: list[list[float]],
    sites_raw: list[Any],
) -> dict[str, Any]:
    """Parse OQMD REST API ``unit_cell`` + ``["Sr @ 0.0 0.0 0.0", ...]`` site strings into ``pmg_dict``."""
    frac_coords: list[list[float]] = []
    site_species: list[list[tuple[str, float]]] = []
    for item in sites_raw:
        if isinstance(item, str) and "@" in item:
            elem_part, coord_part = item.split("@", 1)
            elem = elem_part.strip()
            parts = [float(x) for x in coord_part.strip().split()[:3]]
            if len(parts) == 3:
                frac_coords.append(parts)
                site_species.append([(elem, 1.0)])
        elif isinstance(item, dict):
            abc = item.get("abc") or item.get("coords") or [0.0, 0.0, 0.0]
            frac_coords.append([float(v) for v in abc[:3]])
            sp = item.get("species")
            if isinstance(sp, list):
                site_species.append(
                    [(str(s.get("element", "")), float(s.get("occu", 1.0))) for s in sp if isinstance(s, dict)]
                )
            else:
                site_species.append([(str(item.get("element") or sp or ""), 1.0)])
    return build_pmg_dict(unit_cell, frac_coords, site_species)


def _iter_oqmd_sqlite(db_path: Path) -> Iterator[RawCrystalInput]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        target_table = next((t for t in ("entries", "structures", "formations", "calculations") if t in tables), None)
        if target_table is None:
            return

        cur = conn.execute(f"SELECT * FROM {target_table}")  # noqa: S608 - validated table name from sqlite_master
        col_names = {desc[0] for desc in cur.description}

        has_atoms_table = "atoms" in tables
        for idx, row in enumerate(cur):
            row_dict = dict(row)
            rec_id = str(
                row_dict.get("entry_id")
                or row_dict.get("id")
                or row_dict.get("structure_id")
                or f"{db_path.stem}:{idx}"
            )
            formula_raw = str(row_dict.get("formula") or row_dict.get("name") or row_dict.get("composition_id") or "")
            e_form = opt_float(row_dict.get("delta_e") if "delta_e" in col_names else row_dict.get("formation_energy"))
            e_tot = opt_float(
                row_dict.get("energy_pa") if "energy_pa" in col_names else row_dict.get("energy_per_atom")
            )
            gap = opt_float(row_dict.get("band_gap"))
            converged = bool(row_dict.get("converged", 1))

            if "cif" in col_names and row_dict.get("cif"):
                fmt = "cif"
                payload: Any = str(row_dict["cif"])
                digest = sha256_text(payload)
            elif "poscar" in col_names and row_dict.get("poscar"):
                fmt = "poscar"
                payload = str(row_dict["poscar"])
                digest = sha256_text(payload)
            elif "structure" in col_names and row_dict.get("structure"):
                raw_s = row_dict["structure"]
                payload = json.loads(raw_s) if isinstance(raw_s, str) else raw_s
                fmt = "pmg_dict"
                digest = sha256_json(payload)
            elif {"x1", "x2", "x3", "y1", "y2", "y3", "z1", "z2", "z3"} <= col_names and has_atoms_table:
                lat = [
                    [float(row_dict["x1"]), float(row_dict["x2"]), float(row_dict["x3"])],
                    [float(row_dict["y1"]), float(row_dict["y2"]), float(row_dict["y3"])],
                    [float(row_dict["z1"]), float(row_dict["z2"]), float(row_dict["z3"])],
                ]
                sid = row_dict.get("structure_id") or row_dict.get("id")
                atom_rows = conn.execute(
                    "SELECT element, x, y, z, occupancy FROM atoms WHERE structure_id = ?",
                    (sid,),
                ).fetchall()
                fracs = [[float(ar["x"]), float(ar["y"]), float(ar["z"])] for ar in atom_rows]
                sps = [[(str(ar["element"]), float(ar["occupancy"] or 1.0))] for ar in atom_rows]
                payload = build_pmg_dict(lat, fracs, sps)
                fmt = "pmg_dict"
                digest = sha256_json(payload)
            else:
                fmt = "pmg_dict"
                payload = {}
                digest = sha256_json(row_dict)

            yield RawCrystalInput(
                source="oqmd",
                source_record_id=rec_id,
                upstream_commit_or_version="oqmd-v1.6-local",
                sha256=digest,
                license="OQMD-Terms",
                redistributable=False,
                method="dft",
                functional="PBE",
                format=fmt,
                payload=payload,
                formula_raw=formula_raw,
                temperature_K=0.0,
                pressure_GPa=0.0,
                e_tot_raw_eV_per_atom=e_tot,
                e_form_raw_eV_per_atom=e_form,
                band_gap_eV=gap,
                dft_converged=converged,
            )
    finally:
        conn.close()


def iter_oqmd_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Read local OQMD SQLite (``oqmd.db``), OQMD REST JSONL/JSON, or CSV dumps (``redistributable=False``)."""
    if not raw_dir.exists():
        return

    for p in sorted(raw_dir.iterdir()):
        if not p.is_file() or p.name.startswith("._"):
            continue
        low = p.name.lower()
        if low.endswith((".db", ".sqlite", ".sqlite3")):
            yield from _iter_oqmd_sqlite(p)
        elif _is_json_filename(p.name):
            with open_compressed_text(p) as fp:
                for idx, (outer_key, item) in enumerate(iter_json_stream(fp)):
                    if not isinstance(item, dict):
                        continue
                    if isinstance(item.get("unit_cell"), list) and isinstance(item.get("sites"), list):
                        pmg_payload = _parse_oqmd_rest_sites(item["unit_cell"], item["sites"])
                        rec_id = str(item.get("entry_id") or item.get("id") or outer_key or f"{p.stem}:{idx}")
                        yield RawCrystalInput(
                            source="oqmd",
                            source_record_id=rec_id,
                            upstream_commit_or_version="oqmd-v1.6-local",
                            sha256=sha256_json(item),
                            license="OQMD-Terms",
                            redistributable=False,
                            method="dft",
                            functional="PBE",
                            format="pmg_dict",
                            payload=pmg_payload,
                            formula_raw=str(item.get("name") or item.get("formula") or ""),
                            temperature_K=0.0,
                            pressure_GPa=0.0,
                            e_tot_raw_eV_per_atom=first_float(item.get("total_energy"), item.get("energy_pa")),
                            e_form_raw_eV_per_atom=first_float(
                                item.get("delta_e"),
                                item.get("formation_energy_per_atom"),
                            ),
                            band_gap_eV=opt_float(item.get("band_gap")),
                            dft_converged=bool(item.get("converged", True)),
                        )
                    else:
                        yield _generic_json_to_raw_input(
                            item,
                            fallback_id=outer_key or f"{p.stem}:{idx}",
                            source_name="oqmd",
                            license_name="OQMD-Terms",
                            redistributable=False,
                            filter_organic_molecular=False,
                            upstream_version="oqmd-v1.6-local",
                            method="dft",
                            functional="PBE",
                        )
        elif (
            _is_csv_filename(p.name)
            or _is_cif_filename(p.name)
            or _is_poscar_filename(p.name)
            or low.endswith(".zip")
        ):
            yield from _iter_single_local_file(
                p,
                source_name="oqmd",
                license_name="OQMD-Terms",
                redistributable=False,
                filter_organic_molecular=False,
                upstream_version="oqmd-v1.6-local",
                method="dft",
                functional="PBE",
            )


# ---------------------------------------------------------------------------
# 3. AFLOW Local Restricted Adapter (redistributable=False)
# ---------------------------------------------------------------------------


def _aflux_to_raw_input(item: dict[str, Any], fallback_id: str) -> RawCrystalInput:
    auid = str(item.get("auid") or item.get("aurl") or item.get("id") or fallback_id).strip()
    geom = item.get("geometry")
    if isinstance(geom, str):
        geom = [float(x) for x in geom.split(",") if x.strip()]

    raw_species = item.get("species") or []
    if isinstance(raw_species, str):
        raw_species = [s.strip() for s in raw_species.split(",") if s.strip()]

    pos_frac = item.get("positions_fractional")
    pos_cart = item.get("positions_cartesian")

    lat_mat = (
        lattice_params_to_matrix(*(float(v) for v in geom[:6]))
        if isinstance(geom, list) and len(geom) == 6
        else item.get("lattice_vectors")
    )

    if isinstance(lat_mat, list) and isinstance(pos_frac, list):
        n_sites = len(pos_frac)
        sp_list = (
            [[(str(raw_species[i]), 1.0)] for i in range(n_sites)]
            if len(raw_species) == n_sites
            else [[(str(raw_species[0] if raw_species else "X"), 1.0)] for _ in range(n_sites)]
        )
        pmg_payload = build_pmg_dict(lat_mat, pos_frac, sp_list)
        vol = lattice_volume(lat_mat)
    elif isinstance(lat_mat, list) and isinstance(pos_cart, list):
        abc = cartesian_to_fractional(lat_mat, pos_cart)
        n_sites = len(abc)
        sp_list = (
            [[(str(raw_species[i]), 1.0)] for i in range(n_sites)]
            if len(raw_species) == n_sites
            else [[(str(raw_species[0] if raw_species else "X"), 1.0)] for _ in range(n_sites)]
        )
        pmg_payload = build_pmg_dict(lat_mat, abc, sp_list, cart_coords=pos_cart)
        vol = lattice_volume(lat_mat)
    else:
        return _generic_json_to_raw_input(
            item,
            fallback_id=auid,
            source_name="aflow",
            license_name="AFLOW-Terms",
            redistributable=False,
            filter_organic_molecular=False,
            upstream_version="aflow-local",
            method="dft",
            functional="PBE",
        )

    dft_type = str(item.get("dft_type") or "")
    functional = "PBE+U" if "+U" in dft_type.upper() or item.get("ldau_TLUJ") else "PBE"

    mag_density = opt_float(item.get("spin_atom"))
    spin_cell = opt_float(item.get("spin_cell"))
    if spin_cell is not None and vol > 1e-6:
        mag_density = spin_cell / vol

    return RawCrystalInput(
        source="aflow",
        source_record_id=auid,
        upstream_commit_or_version="aflow-local",
        sha256=sha256_json(item),
        license="AFLOW-Terms",
        redistributable=False,
        method="dft",
        functional=functional,
        format="pmg_dict",
        payload=pmg_payload,
        formula_raw=str(item.get("compound") or item.get("formula") or ""),
        temperature_K=0.0,
        pressure_GPa=0.0,
        e_tot_raw_eV_per_atom=first_float(item.get("enthalpy_atom"), item.get("energy_atom")),
        e_form_raw_eV_per_atom=first_float(
            item.get("enthalpy_formation_atom"),
            item.get("formation_energy_per_atom"),
        ),
        band_gap_eV=first_float(item.get("Egap"), item.get("band_gap")),
        mag_density=mag_density,
    )


def iter_aflow_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    """Read local AFLUX / OPTIMADE JSONL caches or POSCAR/CIF caches (``redistributable=False``)."""
    if not raw_dir.exists():
        return

    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("._") or p.name == ".DS_Store":
            continue
        if _is_json_filename(p.name):
            with open_compressed_text(p) as fp:
                for idx, (outer_key, item) in enumerate(iter_json_stream(fp)):
                    if isinstance(item, dict):
                        yield _aflux_to_raw_input(item, outer_key or f"{p.stem}:{idx}")
        elif (
            _is_poscar_filename(p.name)
            or _is_cif_filename(p.name)
            or _is_csv_filename(p.name)
            or p.name.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar"))
        ):
            yield from _iter_single_local_file(
                p,
                source_name="aflow",
                license_name="AFLOW-Terms",
                redistributable=False,
                filter_organic_molecular=False,
                upstream_version="aflow-local",
                method="dft",
                functional="PBE",
            )


# ---------------------------------------------------------------------------
# 4. ICSD & PCD Proprietary Local CIF Adapters (redistributable=False)
# ---------------------------------------------------------------------------


def iter_icsd_local_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    yield from iter_local_cif_archive(
        raw_dir,
        source_name="icsd_local",
        license_name="Proprietary",
        redistributable=False,
        filter_organic_molecular=False,
        upstream_version="icsd-local",
        method="exp_xrd",
        functional="exp",
    )


def iter_pcd_local_records(raw_dir: Path) -> Iterator[RawCrystalInput]:
    yield from iter_local_cif_archive(
        raw_dir,
        source_name="pcd_local",
        license_name="Proprietary",
        redistributable=False,
        filter_organic_molecular=False,
        upstream_version="pcd-local",
        method="exp_xrd",
        functional="exp",
    )


# ---------------------------------------------------------------------------
# Registered Tier-2 & Local CrystalSource Definitions
# ---------------------------------------------------------------------------

COD_SOURCE = CrystalSource(
    name="cod",
    tier="tier2_exp_disordered",
    title="Crystallography Open Database (Experimental Diffraction & Disordered Crystals)",
    homepage="https://www.crystallography.net/cod/",
    license="CC0-1.0",
    citation="Grazulis et al., Nucleic Acids Res. 40, D420-D427 (2012); J. Appl. Cryst. 42, 726-729 (2009)",
    doi="10.1093/nar/gkr900",
    upstream_version=COD_UPSTREAM_VERSION,
    redistributable=True,
    files=(),
    iter_records=iter_cod_records,
    notes="CC0 experimental XRD/neutron CIFs with fractional occupancies and 0D C-H organic filtering.",
    custom_fetcher=_cod_custom_fetcher,
)

OQMD_SOURCE = CrystalSource(
    name="oqmd",
    tier="tier1_equilibrium",
    title="Open Quantum Materials Database (Local-Only Build Adapter)",
    homepage="https://oqmd.org",
    license="OQMD-Terms",
    citation="Kirklin et al., npj Comput. Mater. 1, 15010 (2015); Saal et al., JOM 65, 1501-1509 (2013)",
    doi="10.1038/npjcompumats.2015.10",
    upstream_version="oqmd-v1.6-local",
    redistributable=False,
    files=(),
    iter_records=iter_oqmd_records,
    notes="Local-only adapter (redistributable=False). Reads local SQLite oqmd.db, JSONL, or CSV.",
)

AFLOW_SOURCE = CrystalSource(
    name="aflow",
    tier="tier1_equilibrium",
    title="AFLOW Inorganic & Prototype Encyclopedia (Local-Only Build Adapter)",
    homepage="https://aflowlib.org",
    license="AFLOW-Terms",
    citation="Curtarolo et al., Comput. Mater. Sci. 58, 218-226 (2012)",
    doi="10.1016/j.commatsci.2012.02.005",
    upstream_version="aflow-local",
    redistributable=False,
    files=(),
    iter_records=iter_aflow_records,
    notes="Local-only adapter (redistributable=False). Reads local AFLUX/OPTIMADE JSONL or POSCAR caches.",
)

ICSD_LOCAL_SOURCE = CrystalSource(
    name="icsd_local",
    tier="tier2_exp_disordered",
    title="FIZ Karlsruhe ICSD Local Private CIF Adapter",
    homepage="https://icsd.products.fiz-karlsruhe.de",
    license="Proprietary",
    citation="Zagorac et al., J. Appl. Cryst. 52, 918-925 (2019)",
    doi="10.1107/S160057671900997X",
    upstream_version="icsd-local",
    redistributable=False,
    files=(),
    iter_records=iter_icsd_local_records,
    notes="Local-only proprietary CIF adapter (redistributable=False); never packaged or redistributed.",
)

PCD_LOCAL_SOURCE = CrystalSource(
    name="pcd_local",
    tier="tier2_exp_disordered",
    title="Pearson's Crystal Data / Pauling File Local Private CIF Adapter",
    homepage="https://www.crystalimpact.com/pcd/",
    license="Proprietary",
    citation="Villars & Cenzual, Pearson's Crystal Data: Crystal Structure Database for Inorganic Compounds",
    doi="",
    upstream_version="pcd-local",
    redistributable=False,
    files=(),
    iter_records=iter_pcd_local_records,
    notes="Local-only proprietary CIF adapter (redistributable=False); never packaged or redistributed.",
)

TIER2_AND_LOCAL_SOURCES: tuple[CrystalSource, ...] = (
    COD_SOURCE,
    OQMD_SOURCE,
    AFLOW_SOURCE,
    ICSD_LOCAL_SOURCE,
    PCD_LOCAL_SOURCE,
)
