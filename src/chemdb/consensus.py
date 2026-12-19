"""Cross-source consensus: merge measurements of the same compound/property/condition."""

from __future__ import annotations

import math

import pandas as pd

from .schema import CONSENSUS_COLUMNS, PROPERTIES


def temperature_bucket(temperature_k: float, is_rt: bool) -> str:
    """Room-temperature values share one ``"RT"`` bucket; others round to 1 K."""
    return "RT" if is_rt else f"{int(round(temperature_k))}K"


def build_consensus(measurements: pd.DataFrame, conflict_threshold: float = 1.0) -> pd.DataFrame:
    """Aggregate measurements by (formula_key, property, temperature bucket, glass?).

    Amorphous (glass) rows are never merged with crystalline/unknown rows of
    the same composition: 75Li2S·25P2S5 glass and crystalline Li3PS4 share a
    ``formula_key`` but are different materials.

    For log-scale properties the median is taken in log10 space. Censored
    values (``<1e-10``) are ignored when at least one uncensored value exists.
    ``n_dois`` counts distinct original papers; it is the better measure of
    independent evidence because curated datasets often re-use each other's
    entries (OBELiX includes rows from the Liverpool and Laskowski datasets).

    A group is flagged ``conflict`` when uncensored values span more than
    ``conflict_threshold`` (orders of magnitude for log-scale properties,
    native units otherwise).
    """
    if measurements.empty:
        return pd.DataFrame(columns=CONSENSUS_COLUMNS)

    df = measurements.copy()
    df["temperature_bucket"] = [
        temperature_bucket(t, bool(rt))
        for t, rt in zip(df["temperature_K"], df["is_room_temperature"], strict=True)
    ]
    df["_amorphous"] = df["phase_state"] == "amorphous"
    rows = []
    for (key, prop, bucket, amorphous), g in df.groupby(
        ["formula_key", "property", "temperature_bucket", "_amorphous"], sort=True
    ):
        spec = PROPERTIES[prop]
        uncensored = g[g["censor"].isin(["", "~"])]
        used = uncensored if not uncensored.empty else g
        vals = used["value"].astype(float)
        scale = vals.map(math.log10) if spec.log_scale else vals
        median = float(scale.median())
        lo, hi = float(scale.min()), float(scale.max())
        spread = hi - lo
        rows.append({
            "formula_key": key,
            "formula": g["formula"].mode().iloc[0],
            "chemsys": g["chemsys"].iloc[0],
            "mobile_ion": g["mobile_ion"].mode().iloc[0] if g["mobile_ion"].astype(bool).any() else "",
            "property": prop,
            "unit": spec.unit,
            "temperature_bucket": bucket,
            "phase_state": "amorphous" if amorphous else (
                "crystalline" if (g["phase_state"] == "crystalline").any() else "unknown"),
            "value_median": 10 ** median if spec.log_scale else median,
            "log10_median": median if spec.log_scale else float("nan"),
            "log10_min": lo if spec.log_scale else float("nan"),
            "log10_max": hi if spec.log_scale else float("nan"),
            "log10_spread": spread if spec.log_scale else float("nan"),
            "n_measurements": len(g),
            "n_sources": g["source"].nunique(),
            "n_dois": len({d for d in g["doi"] if d}),
            "sources": ";".join(sorted(g["source"].unique())),
            "censored_only": uncensored.empty,
            "conflict": bool(len(used) > 1 and spread > conflict_threshold),
            "dois": ";".join(sorted({d for d in g["doi"] if d})),
            "record_ids": ";".join(g["record_id"]),
        })
    return pd.DataFrame(rows, columns=CONSENSUS_COLUMNS)
