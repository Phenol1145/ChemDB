"""Stage 3.1 — Cross-Database MP2020 Huber Chemical-Potential & Hubbard-+U Calibrator."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.optimize
import scipy.sparse
import scipy.sparse.linalg

from chemdb.crystal.types import StandardizedCrystal

REFERENCE_SOURCE: str = "mp2020"

# MP2020Compatibility Hubbard-+U transition metals: V(23), Cr(24), Mn(25), Fe(26), Co(27), Ni(28), Mo(42), W(74)
HUBBARD_U_TMS: tuple[int, ...] = (23, 24, 25, 26, 27, 28, 42, 74)
HUBBARD_U_ANIONS: frozenset[int] = frozenset({8, 9})  # O(8), F(9)
MAG_DENSITY_TOL: float = 0.02
QUALITY_GATE_MAE_MEV: float = 15.0


def channel_key_for_record(rec: StandardizedCrystal) -> str:
    """Canonical DFT calibration channel key ``'{source}::{functional}'``."""
    return f"{rec.source}::{rec.functional}"


def extract_elemental_fractions(rec: StandardizedCrystal) -> dict[int, float]:
    """Extract physical elemental molar fractions ``c_Z`` (``Z in 1..118``, ``sum == 1.0``), ignoring ``z=0``."""
    counts: dict[int, float] = {}
    total = 0.0
    for site in rec.site_species_occ:
        for z, occ in site:
            if 1 <= z <= 118 and occ > 0.0:
                counts[z] = counts.get(z, 0.0) + float(occ)
                total += float(occ)
    if total <= 0.0:
        raise ValueError(f"Record {rec.record_id!r} has zero physical atomic occupancy")
    inv_total = 1.0 / total
    return {z: amt * inv_total for z, amt in counts.items()}


def _anchor_group_key(rec: StandardizedCrystal) -> str:
    if rec.structure_key:
        return f"sk::{rec.structure_key}"
    return f"fb::{rec.formula_key_6dp}::{rec.sg_number}"


@dataclass
class ChannelCalibration:
    """Fitted Huber calibration parameters and anchor validation diagnostics for one DFT channel."""

    channel: str
    source: str
    functional: str
    energy_mode: str  # "e_form_shift" | "e_tot_ref"
    element_params: dict[int, float] = field(default_factory=dict)
    hubbard_u_shifts: dict[int, float] = field(default_factory=dict)
    n_anchors: int = 0
    n_val_anchors: int = 0
    full_anchor_mae_meV: float | None = None
    val_anchor_mae_meV: float | None = None
    quality_gate_passed: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "source": self.source,
            "functional": self.functional,
            "energy_mode": self.energy_mode,
            "element_params": {str(z): float(v) for z, v in sorted(self.element_params.items())},
            "hubbard_u_shifts": {str(m): float(v) for m, v in sorted(self.hubbard_u_shifts.items())},
            "n_anchors": int(self.n_anchors),
            "n_val_anchors": int(self.n_val_anchors),
            "full_anchor_mae_meV": None if self.full_anchor_mae_meV is None else float(self.full_anchor_mae_meV),
            "val_anchor_mae_meV": None if self.val_anchor_mae_meV is None else float(self.val_anchor_mae_meV),
            "quality_gate_passed": bool(self.quality_gate_passed),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ChannelCalibration:
        elem_raw = payload.get("element_params", {})
        u_raw = payload.get("hubbard_u_shifts", {})
        assert isinstance(elem_raw, dict)
        assert isinstance(u_raw, dict)
        full_mae = payload.get("full_anchor_mae_meV")
        val_mae = payload.get("val_anchor_mae_meV")
        return cls(
            channel=str(payload["channel"]),
            source=str(payload["source"]),
            functional=str(payload["functional"]),
            energy_mode=str(payload["energy_mode"]),
            element_params={int(k): float(v) for k, v in elem_raw.items()},
            hubbard_u_shifts={int(k): float(v) for k, v in u_raw.items()},
            n_anchors=int(payload.get("n_anchors", 0)),  # type: ignore[arg-type]
            n_val_anchors=int(payload.get("n_val_anchors", 0)),  # type: ignore[arg-type]
            full_anchor_mae_meV=None if full_mae is None else float(full_mae),  # type: ignore[arg-type]
            val_anchor_mae_meV=None if val_mae is None else float(val_mae),  # type: ignore[arg-type]
            quality_gate_passed=bool(payload.get("quality_gate_passed", True)),
        )


@dataclass
class CalibrationModel:
    """Serializable cross-database MP2020 thermodynamic calibration model."""

    huber_delta: float = 0.03
    prior_reg: float = 1e-4
    reference_source: str = REFERENCE_SOURCE
    version: str = "0.2.0"
    channels: dict[str, ChannelCalibration] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "reference_source": self.reference_source,
            "huber_delta": float(self.huber_delta),
            "prior_reg": float(self.prior_reg),
            "channels": {k: v.to_dict() for k, v in sorted(self.channels.items())},
        }

    def save_json(self, path: Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: Path) -> CalibrationModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_channels = payload.get("channels", {})
        channels = {str(k): ChannelCalibration.from_dict(v) for k, v in raw_channels.items()}
        return cls(
            huber_delta=float(payload.get("huber_delta", 0.03)),
            prior_reg=float(payload.get("prior_reg", 1e-4)),
            reference_source=str(payload.get("reference_source", REFERENCE_SOURCE)),
            version=str(payload.get("version", "0.2.0")),
            channels=channels,
        )


def _predict_energy(
    comp: dict[int, float],
    raw_energy: float,
    element_params: dict[int, float],
    hubbard_u_shifts: dict[int, float],
) -> float:
    has_o_or_f = (8 in comp) or (9 in comp)
    elem_shift = sum(c_z * element_params.get(z, 0.0) for z, c_z in comp.items())
    u_shift = 0.0
    if has_o_or_f:
        for m in HUBBARD_U_TMS:
            c_m = comp.get(m, 0.0)
            if c_m > 0.0:
                u_shift += c_m * hubbard_u_shifts.get(m, 0.0)
    return float(raw_energy - elem_shift + u_shift)


def _fit_active_huber(
    anchors: list[tuple[dict[int, float], float, float]],
    base_elem_priors: dict[int, float],
    huber_delta: float,
    prior_reg: float,
) -> tuple[dict[int, float], dict[int, float]]:
    """Solve sparse active-column FP64 Huber regression with L2 prior regularization."""
    elem_params = dict(base_elem_priors)
    u_params = {m: 0.0 for m in HUBBARD_U_TMS}
    if not anchors:
        return elem_params, u_params

    active_elems_set: set[int] = set()
    active_u_set: set[int] = set()
    for comp, _, _ in anchors:
        active_elems_set.update(comp.keys())
        if (8 in comp) or (9 in comp):
            for m in HUBBARD_U_TMS:
                if m in comp:
                    active_u_set.add(m)

    active_elems = sorted(active_elems_set)
    active_u = sorted(active_u_set)
    elem_col = {z: idx for idx, z in enumerate(active_elems)}
    u_col = {m: len(active_elems) + idx for idx, m in enumerate(active_u)}
    n_active = len(active_elems) + len(active_u)
    n_obs = len(anchors)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    offsets = np.empty(n_obs, dtype=np.float64)

    for row_idx, (comp, raw_e, mp_e) in enumerate(anchors):
        offsets[row_idx] = raw_e - mp_e
        has_o_or_f = (8 in comp) or (9 in comp)
        for z, c_z in comp.items():
            rows.append(row_idx)
            cols.append(elem_col[z])
            vals.append(-c_z)
        if has_o_or_f:
            for m in active_u:
                c_m = comp.get(m, 0.0)
                if c_m > 0.0:
                    rows.append(row_idx)
                    cols.append(u_col[m])
                    vals.append(c_m)

    design = scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(n_obs, n_active), dtype=np.float64)
    prior_vec = np.zeros(n_active, dtype=np.float64)
    for z, col_idx in elem_col.items():
        prior_vec[col_idx] = base_elem_priors.get(z, 0.0)

    reg_scale = math.sqrt(max(0.0, float(prior_reg)))
    if reg_scale > 0.0:
        reg_eye = scipy.sparse.eye(n_active, format="csr", dtype=np.float64) * reg_scale
        jac_mat = scipy.sparse.vstack([design, reg_eye], format="csr")
        lsqr_rhs = np.concatenate([-offsets, reg_scale * prior_vec])
    else:
        jac_mat = design
        lsqr_rhs = -offsets

    # Sparse ridge least-squares warm-start places x0 inside the quadratic basin even when
    # deep semicore e_tot_ref potentials (~ -3750 eV/atom) have no pure-element prior (prior=0).
    x0_warm = scipy.sparse.linalg.lsqr(jac_mat, lsqr_rhs)[0]
    if not np.all(np.isfinite(x0_warm)):
        x0_warm = prior_vec.copy()

    def residuals(theta: np.ndarray) -> np.ndarray:
        data_res = design @ theta + offsets
        if reg_scale > 0.0:
            reg_res = reg_scale * (theta - prior_vec)
            return np.concatenate([data_res, reg_res])
        return data_res

    def jacobian(_theta: np.ndarray) -> scipy.sparse.csr_matrix:
        # Must return a copy: scipy.optimize.least_squares mutates J in-place for robust losses!
        return jac_mat.copy()

    sol = scipy.optimize.least_squares(
        residuals,
        x0=x0_warm,
        jac=jacobian,
        method="trf",
        loss="huber",
        f_scale=float(huber_delta),
    )

    for z, col_idx in elem_col.items():
        elem_params[z] = float(sol.x[col_idx])
    for m, col_idx in u_col.items():
        u_params[m] = float(sol.x[col_idx])
    return elem_params, u_params


def _split_train_val_anchors(
    anchors: list[tuple[dict[int, float], float, float]],
    seed: int = 2026,
) -> tuple[list[tuple[dict[int, float], float, float]], list[tuple[dict[int, float], float, float]]]:
    """Deterministically hold out 10% validation anchors while preserving active feature support."""
    n_total = len(anchors)
    n_val = max(1, int(round(0.10 * n_total)))
    indices = list(range(n_total))
    random.Random(seed).shuffle(indices)

    feat_counts: dict[tuple[str, int], int] = {}
    anchor_feats: list[list[tuple[str, int]]] = []
    for comp, _, _ in anchors:
        feats: list[tuple[str, int]] = [("e", z) for z in comp]
        if (8 in comp) or (9 in comp):
            feats.extend(("u", m) for m in HUBBARD_U_TMS if m in comp)
        anchor_feats.append(feats)
        for f in feats:
            feat_counts[f] = feat_counts.get(f, 0) + 1

    val_set: set[int] = set()
    for idx in indices:
        if len(val_set) >= n_val:
            break
        if all(feat_counts[f] > 1 for f in anchor_feats[idx]):
            val_set.add(idx)
            for f in anchor_feats[idx]:
                feat_counts[f] -= 1

    if len(val_set) < n_val:
        for idx in indices:
            if len(val_set) >= n_val:
                break
            if idx not in val_set:
                val_set.add(idx)

    train_anchors = [anchors[i] for i in range(n_total) if i not in val_set]
    val_anchors = [anchors[i] for i in range(n_total) if i in val_set]
    return train_anchors, val_anchors


def fit_mp2020_calibration(
    records: list[StandardizedCrystal],
    huber_delta: float = 0.03,
    prior_reg: float = 1e-4,
) -> CalibrationModel:
    """Fit cross-database Huber chemical-potential & Hubbard-+U shifts anchored to ``mp2020``."""
    mp_anchors_by_key: dict[str, list[StandardizedCrystal]] = {}
    channel_records: dict[str, list[StandardizedCrystal]] = {}

    for rec in records:
        if rec.method != "dft":
            continue
        if rec.source == REFERENCE_SOURCE:
            if rec.is_stoichiometric and rec.e_form_raw_eV_per_atom is not None:
                key = _anchor_group_key(rec)
                mp_anchors_by_key.setdefault(key, []).append(rec)
        else:
            ch = channel_key_for_record(rec)
            channel_records.setdefault(ch, []).append(rec)

    for mp_list in mp_anchors_by_key.values():
        mp_list.sort(key=lambda r: (float(r.e_form_raw_eV_per_atom or 0.0), r.record_id))

    channels_out: dict[str, ChannelCalibration] = {}

    for ch in sorted(channel_records):
        ch_recs = channel_records[ch]
        source_name = ch_recs[0].source
        functional_name = ch_recs[0].functional

        has_e_form = any(r.e_form_raw_eV_per_atom is not None for r in ch_recs)
        missing_e_form_with_etot = any(
            r.e_form_raw_eV_per_atom is None and r.e_tot_raw_eV_per_atom is not None for r in ch_recs
        )
        all_have_etot = all(
            r.e_tot_raw_eV_per_atom is not None
            for r in ch_recs
            if (r.e_form_raw_eV_per_atom is not None or r.e_tot_raw_eV_per_atom is not None)
        )

        if has_e_form and not (missing_e_form_with_etot and all_have_etot):
            energy_mode = "e_form_shift"
        else:
            energy_mode = "e_tot_ref"

        base_priors: dict[int, float] = {}
        pure_mins: dict[int, float] = {}
        if energy_mode == "e_form_shift":
            for rec in ch_recs:
                comp = extract_elemental_fractions(rec)
                for z in comp:
                    base_priors.setdefault(z, 0.0)
        else:
            # Mode B (e_tot_ref): only populate base_priors for elements with pure-element references!
            # Never assign 0.0 to unanchored elements (deep semicore pseudopotentials are ~ -3750 eV/atom).
            for rec in ch_recs:
                if rec.e_tot_raw_eV_per_atom is None:
                    continue
                comp = extract_elemental_fractions(rec)
                if len(comp) == 1:
                    z_only = next(iter(comp))
                    val = float(rec.e_tot_raw_eV_per_atom)
                    if z_only not in pure_mins or val < pure_mins[z_only]:
                        pure_mins[z_only] = val
            base_priors = dict(pure_mins)

        # Extract ordered anchor pairs against mp2020
        raw_pairs: list[tuple[str, str, dict[int, float], float, float]] = []
        for rec in ch_recs:
            if not rec.is_stoichiometric:
                continue
            raw_val = rec.e_form_raw_eV_per_atom if energy_mode == "e_form_shift" else rec.e_tot_raw_eV_per_atom
            if raw_val is None:
                continue
            key = _anchor_group_key(rec)
            mp_cands = mp_anchors_by_key.get(key)
            if not mp_cands:
                continue

            compatible_mp: StandardizedCrystal | None = None
            for mp_rec in mp_cands:
                if (
                    rec.mag_density is not None
                    and mp_rec.mag_density is not None
                    and abs(rec.mag_density - mp_rec.mag_density) > MAG_DENSITY_TOL
                ):
                    continue
                compatible_mp = mp_rec
                break

            if compatible_mp is not None and compatible_mp.e_form_raw_eV_per_atom is not None:
                comp = extract_elemental_fractions(rec)
                raw_pairs.append(
                    (key, rec.record_id, comp, float(raw_val), float(compatible_mp.e_form_raw_eV_per_atom))
                )

        raw_pairs.sort(key=lambda item: (item[0], item[1]))
        anchors = [(comp, raw_e, mp_e) for _, _, comp, raw_e, mp_e in raw_pairs]
        n_anchors = len(anchors)

        val_mae_meV: float | None = None
        n_val_anchors = 0
        if n_anchors >= 20:
            train_sub, val_sub = _split_train_val_anchors(anchors, seed=2026)
            n_val_anchors = len(val_sub)
            tr_elem, tr_u = _fit_active_huber(train_sub, base_priors, huber_delta=huber_delta, prior_reg=prior_reg)
            val_errs = [
                abs(_predict_energy(comp, raw_e, tr_elem, tr_u) - mp_e) for comp, raw_e, mp_e in val_sub
            ]
            val_mae_meV = float(np.mean(val_errs) * 1000.0)

        full_elem, full_u = _fit_active_huber(anchors, base_priors, huber_delta=huber_delta, prior_reg=prior_reg)
        if energy_mode == "e_tot_ref":
            active_elems = {z for comp, _, _ in anchors for z in comp}
            full_elem = {z: val for z, val in full_elem.items() if (z in active_elems) or (z in pure_mins)}
        full_mae_meV: float | None = None
        if n_anchors > 0:
            full_errs = [
                abs(_predict_energy(comp, raw_e, full_elem, full_u) - mp_e) for comp, raw_e, mp_e in anchors
            ]
            full_mae_meV = float(np.mean(full_errs) * 1000.0)

        gate_metric = val_mae_meV if val_mae_meV is not None else full_mae_meV
        gate_ok = True if gate_metric is None else (gate_metric <= QUALITY_GATE_MAE_MEV)

        channels_out[ch] = ChannelCalibration(
            channel=ch,
            source=source_name,
            functional=functional_name,
            energy_mode=energy_mode,
            element_params=full_elem,
            hubbard_u_shifts=full_u,
            n_anchors=n_anchors,
            n_val_anchors=n_val_anchors,
            full_anchor_mae_meV=full_mae_meV,
            val_anchor_mae_meV=val_mae_meV,
            quality_gate_passed=gate_ok,
        )

    return CalibrationModel(
        huber_delta=float(huber_delta),
        prior_reg=float(prior_reg),
        channels=channels_out,
    )


def apply_mp2020_calibration(
    records: list[StandardizedCrystal],
    model: CalibrationModel,
) -> dict[str, dict[str, object]]:
    """Apply fitted MP2020 calibration in-place; leave non-DFT experimental rows as ``None``."""
    stats: dict[str, dict[str, object]] = {}

    for ch, ch_cal in model.channels.items():
        stats[ch] = {
            "energy_mode": ch_cal.energy_mode,
            "n_calibrated": 0,
            "n_skipped": 0,
            "n_anchors": ch_cal.n_anchors,
            "n_val_anchors": ch_cal.n_val_anchors,
            "full_anchor_mae_meV": ch_cal.full_anchor_mae_meV,
            "val_anchor_mae_meV": ch_cal.val_anchor_mae_meV,
            "quality_gate_passed": ch_cal.quality_gate_passed,
        }

    for rec in records:
        if rec.method != "dft":
            rec.e_form_mp2020_cal_eV_per_atom = None
            continue

        if rec.source == model.reference_source:
            ref_entry = stats.setdefault(
                model.reference_source,
                {
                    "energy_mode": "reference",
                    "n_calibrated": 0,
                    "n_skipped": 0,
                    "n_anchors": 0,
                    "n_val_anchors": 0,
                    "full_anchor_mae_meV": 0.0,
                    "val_anchor_mae_meV": 0.0,
                    "quality_gate_passed": True,
                },
            )
            if rec.e_form_raw_eV_per_atom is not None:
                rec.e_form_mp2020_cal_eV_per_atom = float(rec.e_form_raw_eV_per_atom)
                ref_entry["n_calibrated"] = int(ref_entry["n_calibrated"]) + 1  # type: ignore[arg-type]
            else:
                rec.e_form_mp2020_cal_eV_per_atom = None
                ref_entry["n_skipped"] = int(ref_entry["n_skipped"]) + 1  # type: ignore[arg-type]
            continue

        ch = channel_key_for_record(rec)
        ch_cal = model.channels.get(ch)
        ch_entry = stats.setdefault(
            ch,
            {
                "energy_mode": "unseen_passthrough",
                "n_calibrated": 0,
                "n_skipped": 0,
                "n_anchors": 0,
                "n_val_anchors": 0,
                "full_anchor_mae_meV": None,
                "val_anchor_mae_meV": None,
                "quality_gate_passed": True,
            },
        )

        if ch_cal is None:
            if rec.e_form_raw_eV_per_atom is not None:
                rec.e_form_mp2020_cal_eV_per_atom = float(rec.e_form_raw_eV_per_atom)
                ch_entry["n_calibrated"] = int(ch_entry["n_calibrated"]) + 1  # type: ignore[arg-type]
            else:
                rec.e_form_mp2020_cal_eV_per_atom = None
                ch_entry["n_skipped"] = int(ch_entry["n_skipped"]) + 1  # type: ignore[arg-type]
            continue

        raw_val = rec.e_form_raw_eV_per_atom if ch_cal.energy_mode == "e_form_shift" else rec.e_tot_raw_eV_per_atom
        if raw_val is None:
            rec.e_form_mp2020_cal_eV_per_atom = None
            ch_entry["n_skipped"] = int(ch_entry["n_skipped"]) + 1  # type: ignore[arg-type]
            continue

        comp = extract_elemental_fractions(rec)
        if ch_cal.energy_mode == "e_tot_ref" and any(
            z not in ch_cal.element_params for z, c_z in comp.items() if c_z > 0.0
        ):
            rec.e_form_mp2020_cal_eV_per_atom = None
            ch_entry["n_skipped"] = int(ch_entry["n_skipped"]) + 1  # type: ignore[arg-type]
            continue

        pred_e = _predict_energy(
            comp,
            float(raw_val),
            ch_cal.element_params,
            ch_cal.hubbard_u_shifts,
        )
        if ch_cal.energy_mode == "e_tot_ref" and (not math.isfinite(pred_e) or abs(pred_e) > 25.0):
            rec.e_form_mp2020_cal_eV_per_atom = None
            ch_entry["n_skipped"] = int(ch_entry["n_skipped"]) + 1  # type: ignore[arg-type]
            continue

        rec.e_form_mp2020_cal_eV_per_atom = pred_e
        ch_entry["n_calibrated"] = int(ch_entry["n_calibrated"]) + 1  # type: ignore[arg-type]

    return stats
