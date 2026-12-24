"""Quality-control Markdown report generator for the ChemDB v0.2.0 Crystal Structure Layer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .calibration import QUALITY_GATE_MAE_MEV
from .types import SPLIT_IDS, CrystalReject, StandardizedCrystal

_SPLIT_ID_TO_NAME: dict[int, str] = {v: k for k, v in SPLIT_IDS.items()}


def render_crystal_report(
    structures: Sequence[StandardizedCrystal],
    rejects: Sequence[CrystalReject],
    consensus_rows: Sequence[Mapping[str, Any]],
    raw_counts: Mapping[str, int],
    calibration_stats: Mapping[str, Mapping[str, Any]],
    csr_stats: Mapping[str, int] | None = None,
) -> str:
    """Render a deterministic Markdown QC report summarizing all 5 cleaning stages."""
    total_raw = sum(int(v) for v in raw_counts.values())
    total_acc = len(structures)
    total_rej = len(rejects)

    acc_by_source = Counter(r.source for r in structures)
    rej_by_source = Counter(r.source for r in rejects)
    rej_by_code = Counter(r.reject_code for r in rejects)
    tier_counts = Counter(r.structure_tier for r in structures)
    split_counts = Counter(r.split_id for r in structures)

    n_disordered_sub = sum(1 for r in structures if r.has_substitutional_disorder)
    n_disordered_vac = sum(1 for r in structures if r.has_vacancy_disorder)
    n_conflicts = sum(1 for row in consensus_rows if row.get("conflict_flag"))

    lines: list[str] = [
        "# ChemDB v0.2.0 Crystal & Disordered Structure Quality-Control Report",
        "",
        "## 1. Row Conservation & Per-Source Summary",
        "",
        f"- **Raw ingested records**: `{total_raw:,}`",
        f"- **Accepted standardized structures**: `{total_acc:,}`",
        f"- **Rejected records (`structure_rejects.csv`)**: `{total_rej:,}`",
        f"- **Conservation check (`accepted + rejected == raw`)**: `{total_acc + total_rej == total_raw}`",
        f"- **Unique 3D polymorph groups (`structure_consensus.parquet`)**: `{len(consensus_rows):,}`",
        f"- **Cross-source thermodynamic/volumetric conflicts flagged**: `{n_conflicts:,}`",
        f"- **Substitutional disordered records**: `{n_disordered_sub:,}`",
        f"- **Vacancy-disordered records**: `{n_disordered_vac:,}`",
        "",
        "| Source | Raw | Accepted | Rejected | Acceptance Rate |",
        "|---|---:|---:|---:|---:|",
    ]

    for src in sorted(raw_counts):
        raw_n = int(raw_counts[src])
        acc_n = acc_by_source.get(src, 0)
        rej_n = rej_by_source.get(src, 0)
        rate = (100.0 * acc_n / raw_n) if raw_n > 0 else 0.0
        lines.append(f"| `{src}` | {raw_n:,} | {acc_n:,} | {rej_n:,} | {rate:.2f}% |")

    lines.extend(
        [
            "",
            "## 2. Stage-1 Deterministic Reject Code Breakdown",
            "",
            "| Reject Code | Count |",
            "|---|---:|",
        ]
    )
    if rej_by_code:
        for code, cnt in sorted(rej_by_code.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{code}` | {cnt:,} |")
    else:
        lines.append("| *(none)* | 0 |")

    lines.extend(
        [
            "",
            "## 3. Stage-3 `MP2020` Thermodynamic Calibration Diagnostics",
            "",
            "| Channel | Mode | Anchors | Val Anchors | Full MAE (meV/at) | Val MAE (meV/at) | Gate (`<= 15 meV`) |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    gate_warnings: list[str] = []
    for ch in sorted(calibration_stats):
        st = calibration_stats[ch]
        f_mae = st.get("full_anchor_mae_meV")
        v_mae = st.get("val_anchor_mae_meV")
        f_str = "N/A" if f_mae is None else f"{float(f_mae):.2f}"
        v_str = "N/A" if v_mae is None else f"{float(v_mae):.2f}"
        ok = bool(st.get("quality_gate_passed", True))
        status_str = "PASS" if ok else "WARN"
        if not ok:
            gate_warnings.append(
                f"Channel `{ch}` anchor MAE exceeded `{QUALITY_GATE_MAE_MEV:.1f} meV/atom` (full={f_str}, val={v_str})."
            )
        lines.append(
            f"| `{ch}` | `{st.get('energy_mode')}` | {int(st.get('n_anchors', 0)):,} | "
            f"{int(st.get('n_val_anchors', 0)):,} | {f_str} | {v_str} | {status_str} |"
        )

    if gate_warnings:
        lines.append("")
        for w in gate_warnings:
            lines.append(f"> **QC Warning**: {w}")

    lines.extend(
        [
            "",
            "## 4. Structure Tiers & Zero-Leakage S.U.N. Splits",
            "",
            "| Tier | Count |",
            "|---|---:|",
        ]
    )
    for tier_name, cnt in sorted(tier_counts.items()):
        lines.append(f"| `{tier_name}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "| Split ID | Split Name | Records |",
            "|---:|---|---:|",
        ]
    )
    for sid in sorted(_SPLIT_ID_TO_NAME):
        lines.append(f"| `{sid}` | `{_SPLIT_ID_TO_NAME[sid]}` | {split_counts.get(sid, 0):,} |")

    if csr_stats is not None:
        lines.extend(
            [
                "",
                "## 5. Zero-Copy `export_csr_v4.pt` Compilation Summary",
                "",
                f"- **Exported crystals (`M`)**: `{csr_stats.get('num_crystals', 0):,}`",
                f"- **Total primitive sites (`S_tot`)**: `{csr_stats.get('num_sites', 0):,}`",
                f"- **Total non-zero occupancy entries (`K_tot`)**: `{csr_stats.get('num_occupancies', 0):,}`",
            ]
        )

    return "\n".join(lines)
