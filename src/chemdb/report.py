"""Markdown quality-control report for a build."""

from __future__ import annotations

from collections import Counter

import pandas as pd


def _table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_report(measurements: pd.DataFrame, rejects: pd.DataFrame, consensus: pd.DataFrame,
                  staged_counts: dict[str, int]) -> str:
    lines = ["# ChemDB build report", ""]

    lines += ["## Sources", ""]
    rows = []
    for src, n_in in staged_counts.items():
        n_ok = int((measurements["source"] == src).sum()) if not measurements.empty else 0
        n_rej = int((rejects["source"] == src).sum()) if not rejects.empty else 0
        rows.append([src, n_in, n_ok, n_rej, f"{(n_ok / n_in * 100) if n_in else 0:.1f}%"])
    lines += [_table(["source", "staged rows", "accepted", "rejected", "acceptance"], rows), ""]

    lines += ["## Rejections by reason", ""]
    if rejects.empty:
        lines += ["No rejected rows.", ""]
    else:
        rc = rejects.groupby(["source", "reason"]).size().reset_index(name="n")
        lines += [_table(["source", "reason", "rows"], rc.values.tolist()), ""]

    lines += ["## Quality flags on accepted rows", ""]
    flag_counts: Counter[str] = Counter()
    for f in measurements.get("flags", []):
        flag_counts.update(x for x in str(f).split(";") if x)
    if flag_counts:
        lines += [_table(["flag", "rows"], [[k, v] for k, v in flag_counts.most_common()]), ""]
    else:
        lines += ["No flags.", ""]

    if not measurements.empty:
        lines += ["## Coverage", ""]
        cov = [
            ["accepted measurements", len(measurements)],
            ["unique compositions (formula_key)", measurements["formula_key"].nunique()],
            ["room-temperature measurements", int(measurements["is_room_temperature"].sum())],
            ["amorphous / glass rows", int((measurements["phase_state"] == "amorphous").sum())],
            ["rows with structure_ref", int((measurements["structure_ref"] != "").sum())],
        ]
        lines += [_table(["metric", "value"], cov), ""]

    lines += ["## Consensus", ""]
    if consensus.empty:
        lines += ["No consensus groups.", ""]
    else:
        multi = consensus[consensus["n_measurements"] > 1]
        cross = consensus[consensus["n_sources"] > 1]
        conflicts = consensus[consensus["conflict"]].sort_values("log10_spread", ascending=False)
        lines += [_table(["metric", "value"], [
            ["consensus groups", len(consensus)],
            ["groups with >1 measurement", len(multi)],
            ["groups covered by >1 source", len(cross)],
            ["conflicting groups (spread > threshold)", len(conflicts)],
        ]), ""]
        if not conflicts.empty:
            lines += ["### Largest conflicts", ""]
            top = conflicts.head(15)
            lines += [_table(
                ["formula", "phase", "property", "T", "log10 min", "log10 max", "n", "papers", "sources"],
                [[r.formula, r.phase_state, r.property, r.temperature_bucket, f"{r.log10_min:.2f}",
                  f"{r.log10_max:.2f}", r.n_measurements, r.n_dois, r.sources] for r in top.itertuples()],
            ), ""]
    return "\n".join(lines)
