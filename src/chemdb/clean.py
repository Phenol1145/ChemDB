"""Standardization and cleaning: staged source rows → canonical records.

Every input row ends up in exactly one of two tables:

* ``measurements`` — accepted rows, possibly carrying informational flags;
* ``rejects`` — rows that failed a hard rule, with a machine-readable reason.

Nothing is dropped silently.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import pandas as pd

from .formula import FormulaError, parse_formula
from .schema import COLUMNS, PROPERTIES, STAGED_COLUMNS
from .units import (
    ROOM_TEMPERATURE_K,
    ROOM_TEMPERATURE_TOKENS,
    UnitError,
    conductivity_to_s_per_cm,
    energy_to_ev,
    is_room_temperature,
    temperature_to_kelvin,
)
from .values import parse_value

MOBILE_IONS = ("Li", "Na", "K", "Mg", "Ca", "Zn", "Ag", "Al", "Cu", "H", "F")
TEMPERATURE_RANGE_K = (0.0, 2500.0)

REJECT_COLUMNS = ["source", "source_record_id", "formula_raw", "property", "value_raw", "reason", "detail"]

_DOI_PREFIX = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def normalize_doi(raw: object) -> str:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    s = _DOI_PREFIX.sub("", str(raw).strip()).strip().rstrip(".").lower()
    return s if s.startswith("10.") else ""


def normalize_space_group(raw: object) -> str:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return ""
    return re.sub(r"\s+", "", str(raw))


def _record_id(source: str, source_record_id: str, prop: str) -> str:
    return hashlib.sha1(f"{source}|{source_record_id}|{prop}".encode()).hexdigest()[:12]


def _text(v: object) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v).strip()


def _convert(prop: str, value: float, unit: str) -> float:
    canonical = PROPERTIES[prop].unit
    if canonical == "S/cm":
        return conductivity_to_s_per_cm(value, unit or "S/cm")
    if canonical == "eV":
        return energy_to_ev(value, unit or "eV")
    raise UnitError(f"no converter for {canonical}")


def _infer_mobile_ion(elements: list[str]) -> str:
    for ion in MOBILE_IONS:
        if ion in elements:
            return ion
    return ""


def _phase_state(hint: str, family: str, space_group: str) -> str:
    h = (hint or "").lower()
    if h in {"crystalline", "amorphous"}:
        return h
    if "glass" in family.lower() or "amorphous" in family.lower():
        return "amorphous"
    if space_group:
        return "crystalline"
    return "unknown"


def standardize(staged: pd.DataFrame, source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a staged table from a loader into (measurements, rejects)."""
    missing = [c for c in STAGED_COLUMNS if c not in staged.columns]
    if missing:
        raise ValueError(f"staged table from {source!r} lacks columns {missing}")

    accepted: list[dict] = []
    rejects: list[dict] = []

    def reject(row: dict, reason: str, detail: str = "") -> None:
        rejects.append({
            "source": source,
            "source_record_id": _text(row["source_record_id"]),
            "formula_raw": _text(row["formula_raw"]),
            "property": _text(row["property"]),
            "value_raw": _text(row["value_raw"]),
            "reason": reason,
            "detail": detail,
        })

    for row in staged.to_dict(orient="records"):
        flags: list[str] = []
        prop = _text(row["property"])
        if prop not in PROPERTIES:
            reject(row, "unknown_property", prop)
            continue
        spec = PROPERTIES[prop]

        # --- formula -------------------------------------------------------
        parsed = None
        err = ""
        for candidate, alt in ((row["formula_raw"], False), (row["formula_alt"], True)):
            if not _text(candidate):
                continue
            try:
                parsed = parse_formula(candidate)
                if alt:
                    flags.append("formula_from_alt_column")
                break
            except FormulaError as exc:
                err = err or str(exc)
        if parsed is None:
            reject(row, "formula_parse_error", err or "empty formula")
            continue
        if parsed.whitespace_fixed:
            flags.append("formula_whitespace_fixed")
        if parsed.quotes_stripped:
            flags.append("formula_quotes_stripped")

        # --- value ---------------------------------------------------------
        pv = parse_value(row["value_raw"])
        if pv.is_missing:
            reject(row, "missing_value" if not _text(row["value_raw"]) else "unparseable_value",
                   _text(row["value_raw"]))
            continue
        if pv.censor:
            flags.append({"<": "censored_upper", ">": "censored_lower", "~": "approximate"}[pv.censor])
        try:
            value = _convert(prop, pv.value, _text(row["unit"]))
        except UnitError as exc:
            reject(row, "unknown_unit", str(exc))
            continue
        if spec.log_scale and value <= 0:
            reject(row, "nonpositive_value", repr(value))
            continue
        if not (spec.min_value <= value <= spec.max_value):
            reject(row, "value_out_of_range", f"{value:g} {spec.unit}")
            continue

        # --- temperature ---------------------------------------------------
        t_raw = _text(row["temperature_raw"])
        if not t_raw or t_raw.lower() in ROOM_TEMPERATURE_TOKENS:
            temperature_k = ROOM_TEMPERATURE_K
            flags.append("temperature_assumed_rt")
        else:
            tv = parse_value(t_raw)
            if tv.is_missing:
                reject(row, "unparseable_temperature", t_raw)
                continue
            try:
                temperature_k = temperature_to_kelvin(tv.value, _text(row["temperature_unit"]) or "K")
            except UnitError as exc:
                reject(row, "unknown_unit", str(exc))
                continue
            lo, hi = TEMPERATURE_RANGE_K
            if not (lo < temperature_k <= hi):
                reject(row, "temperature_out_of_range", f"{temperature_k:g} K")
                continue

        # --- metadata ------------------------------------------------------
        doi = normalize_doi(row["doi"])
        if not doi:
            flags.append("missing_doi")
        mobile_ion = _text(row["mobile_ion"]) or _infer_mobile_ion(parsed.elements)
        if mobile_ion and mobile_ion not in parsed.amounts:
            flags.append("mobile_ion_absent")
        family = _text(row["material_family"])
        space_group = normalize_space_group(row["space_group"])
        phase = _phase_state(_text(row["phase_hint"]), family, space_group)
        sg_num = pd.to_numeric(_text(row["space_group_number"]) or None, errors="coerce")
        if pd.notna(sg_num) and not (1 <= sg_num <= 230):
            flags.append("invalid_space_group_number")
            sg_num = float("nan")

        srid = _text(row["source_record_id"])
        accepted.append({
            "record_id": _record_id(source, srid, prop),
            "source": source,
            "source_record_id": srid,
            "formula_raw": _text(row["formula_raw"]),
            "formula": parsed.reduced,
            "formula_key": parsed.key,
            "chemsys": parsed.chemsys,
            "n_elements": len(parsed.amounts),
            "mobile_ion": mobile_ion,
            "property": prop,
            "value": value,
            "unit": spec.unit,
            "log10_value": math.log10(value) if spec.log_scale else float("nan"),
            "censor": pv.censor or "",
            "temperature_K": round(temperature_k, 2),
            "is_room_temperature": is_room_temperature(temperature_k),
            "material_family": family,
            "phase_state": phase,
            "space_group": space_group,
            "space_group_number": int(sg_num) if pd.notna(sg_num) else pd.NA,
            "structure_ref": _text(row["structure_ref"]),
            "external_ids": _text(row["external_ids"]),
            "doi": doi,
            "flags": flags,
            "notes": _text(row["notes"]),
        })

    measurements = pd.DataFrame(accepted, columns=list(COLUMNS))
    rejects_df = pd.DataFrame(rejects, columns=REJECT_COLUMNS)
    measurements, dup_rejects = _drop_exact_duplicates(measurements)
    measurements = _disambiguate_record_ids(measurements)
    measurements["flags"] = measurements["flags"].map(lambda fl: ";".join(sorted(set(fl))))
    if not dup_rejects.empty:
        rejects_df = pd.concat([rejects_df, dup_rejects], ignore_index=True)
    return measurements.reset_index(drop=True), rejects_df


def _drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove rows identical in (source, formula_key, property, T, value, censor, doi)."""
    if df.empty:
        return df, pd.DataFrame(columns=REJECT_COLUMNS)
    keys = ["source", "formula_key", "property", "temperature_K", "value", "censor", "doi"]
    dup_mask = df.duplicated(subset=keys, keep="first")
    dups = df.loc[dup_mask]
    first_ids = df.loc[~dup_mask].set_index(keys)["source_record_id"]
    rejects = pd.DataFrame({
        "source": dups["source"],
        "source_record_id": dups["source_record_id"],
        "formula_raw": dups["formula_raw"],
        "property": dups["property"],
        "value_raw": dups["value"].map(lambda v: f"{v:g}"),
        "reason": "exact_duplicate",
        "detail": [f"duplicate of {first_ids.get(tuple(r[k] for k in keys), '?')}"
                   for _, r in dups.iterrows()],
    }, columns=REJECT_COLUMNS)
    return df.loc[~dup_mask].copy(), rejects


def _disambiguate_record_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Sources sometimes reuse row ids; suffix collisions deterministically."""
    if df.empty or not df["record_id"].duplicated().any():
        return df
    seen: Counter[str] = Counter()
    new_ids = []
    for rid in df["record_id"]:
        seen[rid] += 1
        new_ids.append(rid if seen[rid] == 1 else f"{rid}-{seen[rid]}")
    df = df.copy()
    df["record_id"] = new_ids
    df["flags"] = [
        fl + (["source_id_collision"] if "-" in rid else []) for fl, rid in zip(df["flags"], new_ids, strict=True)
    ]
    return df
