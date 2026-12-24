"""Cross-source 3D polymorph consensus aggregation and conflict exposure (ChemDB v0.2.0)."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from .types import SOURCE_PRIORITY, StandardizedCrystal

_SOURCE_PRIORITY_RANK: dict[str, int] = {src: idx for idx, src in enumerate(SOURCE_PRIORITY)}

_DOI_PREFIXES: tuple[str, ...] = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)


def canonical_sort_key(rec: StandardizedCrystal) -> tuple[int, int, str, int, float, str]:
    """Deterministic ordering key for selecting the canonical polymorph representative.

    Priority order:
      1. ``SOURCE_PRIORITY`` rank (known sources first; unknown sources ordered alphabetically after).
      2. Lowest ``e_form_mp2020_cal_eV_per_atom``, falling back to ``e_form_raw_eV_per_atom``
         (finite DFT energies precede missing/experimental ``None`` energies).
      3. ``record_id`` ascending.
    """
    rank = _SOURCE_PRIORITY_RANK.get(rec.source)
    if rank is not None:
        src_tier, src_rank, src_alpha = 0, rank, ""
    else:
        src_tier, src_rank, src_alpha = 1, len(SOURCE_PRIORITY), rec.source

    e_val = (
        rec.e_form_mp2020_cal_eV_per_atom
        if rec.e_form_mp2020_cal_eV_per_atom is not None
        else rec.e_form_raw_eV_per_atom
    )
    if e_val is not None and not math.isnan(e_val):
        e_missing, e_num = 0, float(e_val)
    else:
        e_missing, e_num = 1, float("inf")

    return (src_tier, src_rank, src_alpha, e_missing, e_num, rec.record_id)


def select_canonical_representative(group: Sequence[StandardizedCrystal]) -> StandardizedCrystal:
    """Select the deterministic canonical representative crystal from a polymorph group."""
    if not group:
        raise ValueError("Cannot select canonical representative from an empty crystal group.")
    return min(group, key=canonical_sort_key)


def _normalize_doi(doi: str | None) -> str | None:
    """Normalize a raw DOI string to lowercase bare identifier, returning ``None`` if empty."""
    if doi is None:
        return None
    cleaned = doi.strip().lower()
    if not cleaned:
        return None
    for prefix in _DOI_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break
    return cleaned or None


def build_structure_consensus(
    records: Sequence[StandardizedCrystal],
    energy_conflict_meV: float = 50.0,
    volume_conflict_pct: float = 6.0,
) -> list[dict[str, Any]]:
    """Aggregate Tier-1/Tier-2 standardized crystals by ``structure_key`` into consensus rows.

    Exposes cross-database thermodynamic and volumetric spreads rather than silently averaging
    them away, setting ``conflict_flag = True`` whenever ``e_form_span_meV > energy_conflict_meV``
    or ``volume_span_pct > volume_conflict_pct``.
    """
    groups: dict[str, list[StandardizedCrystal]] = defaultdict(list)
    for rec in records:
        if rec.structure_tier == "tier3_trajectory":
            raise ValueError(
                f"Tier-3 trajectory record {rec.record_id!r} (tier3_trajectory) must not enter structure_consensus."
            )
        if not rec.structure_key or not rec.structure_key.strip():
            raise ValueError(
                f"Record {rec.record_id!r} has an empty structure_key; run Stage 4 deduplication first."
            )
        groups[rec.structure_key].append(rec)

    rows: list[dict[str, Any]] = []
    for skey in sorted(groups.keys()):
        grp = groups[skey]
        rep = select_canonical_representative(grp)

        sources = sorted({r.source for r in grp})
        source_record_ids = sorted(f"{r.source}:{r.source_record_id}" for r in grp)
        dois = sorted({norm_doi for r in grp if (norm_doi := _normalize_doi(r.doi)) is not None})

        energies: list[float] = []
        hulls: list[float] = []
        vols: list[float] = []
        for r in grp:
            e_val = (
                r.e_form_mp2020_cal_eV_per_atom
                if r.e_form_mp2020_cal_eV_per_atom is not None
                else r.e_form_raw_eV_per_atom
            )
            if e_val is not None and not math.isnan(e_val):
                energies.append(float(e_val))
            if r.e_above_hull_mp2020_eV_per_atom is not None and not math.isnan(r.e_above_hull_mp2020_eV_per_atom):
                hulls.append(float(r.e_above_hull_mp2020_eV_per_atom))
            vols.append(float(r.volume_A3))

        if energies:
            e_form_min: float | None = min(energies)
            e_form_max: float | None = max(energies)
            e_form_median: float | None = float(statistics.median(energies))
            e_form_span_meV: float | None = float(1000.0 * (e_form_max - e_form_min))
        else:
            e_form_min = None
            e_form_max = None
            e_form_median = None
            e_form_span_meV = None

        e_above_hull_min: float | None = min(hulls) if hulls else None

        vmin = min(vols)
        vmax = max(vols)
        vmedian = float(statistics.median(vols))
        volume_span_pct = float(100.0 * (vmax - vmin) / vmedian) if vmedian > 0.0 else 0.0

        conflict_flag = bool(
            (e_form_span_meV is not None and e_form_span_meV > energy_conflict_meV)
            or (volume_span_pct > volume_conflict_pct)
        )

        rows.append(
            {
                "structure_key": skey,
                "chemsys": rep.chemsys,
                "formula_key_6dp": rep.formula_key_6dp,
                "sg_number": int(rep.sg_number),
                "wyckoff_signature": rep.wyckoff_signature,
                "num_sites_prim": int(rep.num_sites_prim),
                "n_records": len(grp),
                "n_sources": len(sources),
                "n_dois": len(dois),
                "sources": sources,
                "source_record_ids": source_record_ids,
                "dois": dois,
                "e_form_min": e_form_min,
                "e_form_max": e_form_max,
                "e_form_median": e_form_median,
                "e_form_span_meV": e_form_span_meV,
                "e_above_hull_min": e_above_hull_min,
                "volume_min_A3": vmin,
                "volume_max_A3": vmax,
                "volume_span_pct": volume_span_pct,
                "conflict_flag": conflict_flag,
                "canonical_representative_id": rep.record_id,
            }
        )

    return rows
