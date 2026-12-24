"""Multi-format disordered & ordered crystal parser (CIF, POSCAR, pmg_dict, lattice_sites)."""

from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from typing import Any

import numpy as np
import spglib

from chemdb.crystal.types import (
    SYMBOL_TO_Z,
    Z_TO_SYMBOL,
    ParsedCrystal,
    RawCrystalInput,
)
from chemdb.formula import formula_key as make_formula_key
from chemdb.formula import reduced_formula

_CIF_TOKEN_RE = re.compile(r"'(?:[^']|'(?!\s|$))*'(?=\s|$)|\"(?:[^\"]|\"(?!\s|$))*\"(?=\s|$)|\S+")
_DOI_EXTRACT_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>]+)", re.IGNORECASE)
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_TYPE_SYMBOL_RE = re.compile(
    r"^([A-Z][a-z]?)\s*(?:\d+(?:\.\d+)?\s*[+-]|[+-]\s*\d+(?:\.\d+)?|[+-]|0)?$"
)
_LABEL_SYMBOL_RE = re.compile(r"^([A-Z][a-z]?)(?:[0-9_+-].*)?$")
_SYMOP_TERM_RE = re.compile(
    r"([+-]?)\s*(?:(\d+(?:/\d+|\.\d+)?|\.\d+)\s*\*?\s*([xyz])|([xyz])|(\d+/\d+|\d+\.\d*|\.\d+|\d+))"
)

_SHIFTS_27: np.ndarray = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)


class CrystalParseError(ValueError):
    """Structured parse/validation failure carrying deterministic Stage-1 ``reject_code``."""

    def __init__(self, reject_code: str, detail: str) -> None:
        self.reject_code = reject_code
        self.detail = detail
        super().__init__(f"{reject_code}: {detail}")


def _unquote(tok: str) -> str:
    s = tok.strip()
    if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
        return s[1:-1].strip()
    return s


def _is_cif_missing(val: str | None) -> bool:
    if val is None:
        return True
    s = _unquote(val).strip()
    return s in ("", "?", ".")


def _clean_cif_float(raw_tok: str, field_name: str = "number") -> float:
    s = _unquote(raw_tok)
    s = re.sub(r"\([^)]*\)", "", s).strip()
    try:
        val = float(s)
    except ValueError as exc:
        raise CrystalParseError("unparseable_structure", f"invalid {field_name}: {raw_tok!r}") from exc
    if not math.isfinite(val):
        raise CrystalParseError("unparseable_structure", f"non-finite {field_name}: {raw_tok!r}")
    return val


def _parse_optional_unit_float(raw_tok: str | None, unit_suffix_re: str) -> float | None:
    if _is_cif_missing(raw_tok):
        return None
    assert raw_tok is not None
    s = _unquote(raw_tok)
    s = re.sub(unit_suffix_re, "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\([^)]*\)", "", s).strip()
    if not s or s in ("?", "."):
        return None
    m = re.match(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", s)
    if not m:
        return None
    val = float(m.group(0))
    return val if math.isfinite(val) else None


def normalize_doi(raw_doi: str | None) -> str | None:
    """Normalize DOI to lowercase ``10.xxxx/...`` without URL prefix."""
    if _is_cif_missing(raw_doi):
        return None
    assert raw_doi is not None
    s = _unquote(raw_doi).strip()
    s = _DOI_PREFIX_RE.sub("", s).strip()
    m = _DOI_EXTRACT_RE.search(s)
    if not m:
        return None
    cleaned = m.group(1).rstrip(".,;)]}")
    return cleaned.lower() if cleaned else None


def _resolve_species_z(raw_sym: str, *, from_label: bool = False) -> int:
    s = _unquote(raw_sym).strip()
    if not s or s in ("?", "."):
        raise CrystalParseError("unparseable_structure", f"missing or unknown atom symbol {raw_sym!r}")
    pattern = _LABEL_SYMBOL_RE if from_label else _TYPE_SYMBOL_RE
    m = pattern.match(s)
    if not m:
        # Try strict type symbol regex as fallback on label (e.g. 'Ba2+')
        m = _TYPE_SYMBOL_RE.match(s)
    if not m:
        raise CrystalParseError("unparseable_structure", f"unrecognized species symbol {raw_sym!r}")
    el = m.group(1)
    z = SYMBOL_TO_Z.get(el)
    if z is None or z < 1 or z > 118:
        raise CrystalParseError("unparseable_structure", f"unknown IUPAC element symbol {raw_sym!r}")
    return z


def _parse_symop_xyz(expr: str) -> tuple[np.ndarray, np.ndarray]:
    cleaned = _unquote(expr).lower().replace(" ", "")
    parts = cleaned.split(",")
    if len(parts) != 3:
        raise CrystalParseError("unparseable_structure", f"invalid symmetry operator {expr!r}")

    rot = np.zeros((3, 3), dtype=np.float64)
    trans = np.zeros((3,), dtype=np.float64)
    var_map = {"x": 0, "y": 1, "z": 2}

    for axis, part in enumerate(parts):
        if not part:
            raise CrystalParseError("unparseable_structure", f"empty component in symop {expr!r}")
        pos = 0
        for m in _SYMOP_TERM_RE.finditer(part):
            if m.start() != pos:
                raise CrystalParseError("unparseable_structure", f"unparseable symop {expr!r}")
            pos = m.end()
            sign = -1.0 if m.group(1) == "-" else 1.0
            if m.group(3) is not None:
                coef_str, var_ch = m.group(2), m.group(3)
                coef = float(Fraction(coef_str)) if "/" in coef_str else float(coef_str)
                rot[axis, var_map[var_ch]] += sign * coef
            elif m.group(4) is not None:
                rot[axis, var_map[m.group(4)]] += sign
            elif m.group(5) is not None:
                c_str = m.group(5)
                c_val = float(Fraction(c_str)) if "/" in c_str else float(c_str)
                trans[axis] += sign * c_val
        if pos != len(part):
            raise CrystalParseError("unparseable_structure", f"unparseable symop {expr!r}")

    if not np.all(np.isfinite(rot)) or abs(float(np.linalg.det(rot))) < 1e-6:
        raise CrystalParseError("unparseable_structure", f"singular rotation in symop {expr!r}")
    return rot, trans % 1.0


def _lattice_params_to_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise CrystalParseError("non_spd_lattice", f"non-positive cell lengths ({a}, {b}, {c})")
    if not (0.0 < alpha < 180.0 and 0.0 < beta < 180.0 and 0.0 < gamma < 180.0):
        raise CrystalParseError("non_spd_lattice", f"invalid cell angles ({alpha}, {beta}, {gamma})")
    ar, br, gr = math.radians(alpha), math.radians(beta), math.radians(gamma)
    cos_a, cos_b, cos_g = math.cos(ar), math.cos(br), math.cos(gr)
    sin_g = math.sin(gr)
    if sin_g <= 1e-8:
        raise CrystalParseError("non_spd_lattice", f"degenerate gamma angle {gamma}")
    vol_factor_sq = 1.0 - cos_a * cos_a - cos_b * cos_b - cos_g * cos_g + 2.0 * cos_a * cos_b * cos_g
    if vol_factor_sq <= 1e-10:
        raise CrystalParseError("non_spd_lattice", f"angles violate SPD metric ({alpha}, {beta}, {gamma})")
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = c * c - cx * cx - cy * cy
    if cz_sq <= 1e-12:
        raise CrystalParseError("non_spd_lattice", "degenerate c-axis projection")
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * cos_g, b * sin_g, 0.0],
            [cx, cy, math.sqrt(cz_sq)],
        ],
        dtype=np.float64,
    )


def validate_spd_lattice(lattice_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Verify ``G = L @ L.T`` is finite SPD with ``det(G) > 1.0`` and ``cond(G) <= 1e4`` (raw & Niggli).

    Returns ``(L_float64, L_niggli_float64)``.
    """
    if lattice_np.shape != (3, 3) or not np.all(np.isfinite(lattice_np)):
        raise CrystalParseError("non_spd_lattice", "lattice is not finite 3x3")
    gram = lattice_np @ lattice_np.T
    gram = 0.5 * (gram + gram.T)
    eigvals = np.linalg.eigvalsh(gram)
    if float(eigvals[0]) <= 1e-10:
        raise CrystalParseError("non_spd_lattice", f"non-SPD Gram matrix (min eigval={eigvals[0]:.3e})")
    det_g = float(np.linalg.det(gram))
    if not math.isfinite(det_g) or det_g <= 1.0:
        raise CrystalParseError("non_spd_lattice", f"det(G)={det_g:.4f} <= 1.0 A^6 (V <= 1.0 A^3)")
    raw_cond = float(eigvals[-1] / eigvals[0])
    if not math.isfinite(raw_cond) or raw_cond > 1e4:
        raise CrystalParseError("non_spd_lattice", f"raw cond(G)={raw_cond:.2e} > 1e4")

    niggli_lat = spglib.niggli_reduce(np.ascontiguousarray(lattice_np, dtype=np.float64))
    if niggli_lat is None or not np.all(np.isfinite(niggli_lat)):
        raise CrystalParseError("non_spd_lattice", "spglib Niggli reduction failed on ill-conditioned lattice")
    g_niggli = niggli_lat @ niggli_lat.T
    g_niggli = 0.5 * (g_niggli + g_niggli.T)
    eig_n = np.linalg.eigvalsh(g_niggli)
    if float(eig_n[0]) <= 1e-10:
        raise CrystalParseError("non_spd_lattice", "Niggli-reduced Gram matrix is non-SPD")
    niggli_cond = float(eig_n[-1] / eig_n[0])
    if not math.isfinite(niggli_cond) or niggli_cond > 1e4:
        raise CrystalParseError("non_spd_lattice", f"Niggli cond(G)={niggli_cond:.2e} > 1e4")
    return lattice_np.astype(np.float64), np.asarray(niggli_lat, dtype=np.float64)


def _niggli_basis_transform(lattice_np: np.ndarray, niggli_lat: np.ndarray) -> np.ndarray:
    """Return inverse unimodular matrix ``U_inv`` such that ``f_niggli = (f @ U_inv) % 1.0``."""
    u_mat = np.round(niggli_lat @ np.linalg.inv(lattice_np))
    if abs(abs(float(np.linalg.det(u_mat))) - 1.0) > 1e-3:
        return np.eye(3, dtype=np.float64)
    return np.linalg.inv(u_mat)


def _min_pbc_dist_to_set(
    f_cand_niggli: np.ndarray,
    existing_niggli: list[np.ndarray],
    niggli_lat: np.ndarray,
) -> tuple[float, int]:
    """Exact 27-image PBC Euclidean distance from ``f_cand_niggli`` to ``existing_niggli``."""
    arr = np.asarray(existing_niggli, dtype=np.float64)  # (M, 3)
    diff = f_cand_niggli[None, :] - arr  # (M, 3)
    diff = diff - np.round(diff)
    shifted = diff[:, None, :] + _SHIFTS_27[None, :, :]  # (M, 27, 3)
    cart = shifted @ niggli_lat  # (M, 27, 3)
    d2 = np.sum(cart * cart, axis=-1).min(axis=-1)  # (M,)
    idx = int(np.argmin(d2))
    return math.sqrt(max(float(d2[idx]), 0.0)), idx


def _tokenize_cif(cif_str: str) -> tuple[dict[str, str], list[tuple[list[str], list[list[str]]]]]:
    """Tokenize first non-empty CIF data block into ``(kv_tags, loops)``."""
    lines = cif_str.splitlines()
    tokens: list[str] = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        raw_ln = lines[i]
        if raw_ln.startswith(";"):
            block_lines = [raw_ln[1:]]
            i += 1
            while i < n_lines and not lines[i].startswith(";"):
                block_lines.append(lines[i])
                i += 1
            if i >= n_lines:
                raise CrystalParseError("unparseable_structure", "unterminated CIF semicolon text block")
            tokens.append("'" + "\n".join(block_lines) + "'")
            i += 1
            continue
        # Strip comments outside quotes (respecting CIF 1.1 whitespace-delimited quote boundaries)
        in_sq = False
        in_dq = False
        cut = len(raw_ln)
        ln_len = len(raw_ln)
        for idx, ch in enumerate(raw_ln):
            if ch == "'" and not in_dq:
                if not in_sq:
                    if idx == 0 or raw_ln[idx - 1].isspace():
                        in_sq = True
                elif idx + 1 == ln_len or raw_ln[idx + 1].isspace():
                    in_sq = False
            elif ch == '"' and not in_sq:
                if not in_dq:
                    if idx == 0 or raw_ln[idx - 1].isspace():
                        in_dq = True
                elif idx + 1 == ln_len or raw_ln[idx + 1].isspace():
                    in_dq = False
            elif ch == "#" and not in_sq and not in_dq:
                cut = idx
                break
        clean_ln = raw_ln[:cut].strip()
        if clean_ln:
            tokens.extend(_CIF_TOKEN_RE.findall(clean_ln))
        i += 1

    kv: dict[str, str] = {}
    loops: list[tuple[list[str], list[list[str]]]] = []
    t_idx = 0
    n_tok = len(tokens)
    seen_data_block = False

    while t_idx < n_tok:
        tok = tokens[t_idx]
        low = tok.lower()
        if low.startswith("data_"):
            if seen_data_block and (kv or loops):
                break
            seen_data_block = True
            t_idx += 1
            continue
        if low == "loop_":
            t_idx += 1
            headers: list[str] = []
            while t_idx < n_tok and tokens[t_idx].startswith("_"):
                headers.append(tokens[t_idx].lower())
                t_idx += 1
            if not headers:
                raise CrystalParseError("unparseable_structure", "CIF loop_ has no header tags")
            body: list[str] = []
            while t_idx < n_tok:
                nxt = tokens[t_idx]
                nxt_low = nxt.lower()
                if (
                    nxt.startswith("_")
                    or nxt_low == "loop_"
                    or nxt_low.startswith(("data_", "save_", "global_", "stop_"))
                ):
                    break
                body.append(nxt)
                t_idx += 1
            if len(body) % len(headers) != 0:
                raise CrystalParseError(
                    "unparseable_structure",
                    f"CIF loop_ token count {len(body)} not divisible by {len(headers)} columns",
                )
            ncols = len(headers)
            rows = [body[k : k + ncols] for k in range(0, len(body), ncols)]
            loops.append((headers, rows))
            continue
        if tok.startswith("_"):
            if t_idx + 1 >= n_tok:
                raise CrystalParseError("unparseable_structure", f"dangling CIF tag {tok}")
            kv[tok.lower()] = tokens[t_idx + 1]
            t_idx += 2
            continue
        t_idx += 1

    return kv, loops


def _get_kv(kv: dict[str, str], *keys: str) -> str | None:
    for k in keys:
        if k in kv:
            return kv[k]
    return None


def _parse_cif_payload(
    raw: RawCrystalInput,
) -> tuple[
    np.ndarray,
    list[tuple[np.ndarray, dict[int, float]]],
    list[tuple[np.ndarray, np.ndarray]],
    str,
    float | None,
    float | None,
    str | None,
    list[str],
    int | None,
    str | None,
]:
    if not isinstance(raw.payload, str) or not raw.payload.strip():
        raise CrystalParseError("unparseable_structure", "CIF payload must be a non-empty string")
    kv, loops = _tokenize_cif(raw.payload)
    if not kv and not loops:
        raise CrystalParseError("unparseable_structure", "empty CIF content")

    cell_vals: dict[str, float] = {}
    for key, alt in (
        ("a", ("_cell_length_a", "_cell.length_a")),
        ("b", ("_cell_length_b", "_cell.length_b")),
        ("c", ("_cell_length_c", "_cell.length_c")),
        ("alpha", ("_cell_angle_alpha", "_cell.angle_alpha")),
        ("beta", ("_cell_angle_beta", "_cell.angle_beta")),
        ("gamma", ("_cell_angle_gamma", "_cell.angle_gamma")),
    ):
        v_str = _get_kv(kv, *alt)
        if _is_cif_missing(v_str):
            raise CrystalParseError("unparseable_structure", f"missing CIF cell parameter {alt[0]}")
        assert v_str is not None
        cell_vals[key] = _clean_cif_float(v_str, alt[0])

    symop_tags = {
        "_space_group_symop_operation_xyz",
        "_symmetry_equiv_pos_as_xyz",
        "_space_group_symop.operation_xyz",
        "_symmetry_equiv_pos.as_xyz",
    }
    symops: list[tuple[np.ndarray, np.ndarray]] = []
    atom_rows_raw: list[tuple[np.ndarray, dict[int, float]]] = []

    for headers, rows in loops:
        sym_col = next((i for i, h in enumerate(headers) if h in symop_tags), None)
        if sym_col is not None:
            for r in rows:
                rot, tr = _parse_symop_xyz(r[sym_col])
                if not any(
                    np.allclose(rot, pr, atol=1e-6)
                    and np.all(np.abs((tr - pt) - np.round(tr - pt)) < 1e-5)
                    for pr, pt in symops
                ):
                    symops.append((rot, tr))
            continue

        fx_col = next((i for i, h in enumerate(headers) if h in ("_atom_site_fract_x", "_atom_site.fract_x")), None)
        fy_col = next((i for i, h in enumerate(headers) if h in ("_atom_site_fract_y", "_atom_site.fract_y")), None)
        fz_col = next((i for i, h in enumerate(headers) if h in ("_atom_site_fract_z", "_atom_site.fract_z")), None)
        if fx_col is not None and fy_col is not None and fz_col is not None:
            ts_col = next(
                (i for i, h in enumerate(headers) if h in ("_atom_site_type_symbol", "_atom_site.type_symbol")),
                None,
            )
            lb_col = next(
                (i for i, h in enumerate(headers) if h in ("_atom_site_label", "_atom_site.label")),
                None,
            )
            occ_col = next(
                (i for i, h in enumerate(headers) if h in ("_atom_site_occupancy", "_atom_site.occupancy")),
                None,
            )
            if ts_col is None and lb_col is None:
                raise CrystalParseError("unparseable_structure", "CIF _atom_site loop missing type_symbol and label")
            for r in rows:
                if ts_col is not None and not _is_cif_missing(r[ts_col]):
                    z = _resolve_species_z(r[ts_col], from_label=False)
                elif lb_col is not None and not _is_cif_missing(r[lb_col]):
                    z = _resolve_species_z(r[lb_col], from_label=True)
                else:
                    raise CrystalParseError("unparseable_structure", "CIF atom row missing valid species symbol")

                fx = _clean_cif_float(r[fx_col], "_atom_site_fract_x") % 1.0
                fy = _clean_cif_float(r[fy_col], "_atom_site_fract_y") % 1.0
                fz = _clean_cif_float(r[fz_col], "_atom_site_fract_z") % 1.0
                occ = 1.0
                if occ_col is not None and not _is_cif_missing(r[occ_col]):
                    occ = _clean_cif_float(r[occ_col], "_atom_site_occupancy")
                atom_rows_raw.append((np.array([fx, fy, fz], dtype=np.float64), {z: occ}))

    if not atom_rows_raw:
        raise CrystalParseError("unparseable_structure", "no atoms found in CIF _atom_site loop")

    if not symops:
        symops = [(np.eye(3, dtype=np.float64), np.zeros((3,), dtype=np.float64))]
    else:
        # Ensure identity operator is placed first if present so representatives match input coordinates
        symops.sort(
            key=lambda rt: 0 if (np.allclose(rt[0], np.eye(3), atol=1e-6) and np.linalg.norm(rt[1]) < 1e-6) else 1
        )

    lattice_np = _lattice_params_to_matrix(
        cell_vals["a"],
        cell_vals["b"],
        cell_vals["c"],
        cell_vals["alpha"],
        cell_vals["beta"],
        cell_vals["gamma"],
    )

    flags: list[str] = []
    temp_k = raw.temperature_K
    if temp_k is None:
        temp_k = _parse_optional_unit_float(
            _get_kv(kv, "_diffrn_ambient_temperature", "_diffrn.ambient_temperature"),
            r"\s*(?:K|kelvin)\b.*$",
        )
    if temp_k is None and raw.method != "dft":
        flags.append("ambient_temperature_missing")

    press_gpa = raw.pressure_GPa
    if press_gpa is None:
        p_kpa = _parse_optional_unit_float(
            _get_kv(kv, "_diffrn_ambient_pressure", "_diffrn.ambient_pressure"),
            r"\s*kpa\b.*$",
        )
        if p_kpa is not None:
            press_gpa = p_kpa * 1e-6

    doi = normalize_doi(raw.doi)
    if doi is None:
        doi = normalize_doi(_get_kv(kv, "_journal_paper_doi", "_journal.paper_doi", "_citation_doi"))
    if doi is None:
        doi = normalize_doi(_get_kv(kv, "_publ_section_references", "_publ.section_references"))
    if doi is None and raw.method != "dft":
        flags.append("missing_doi")

    formula_raw = raw.formula_raw.strip()
    if not formula_raw:
        f_cif = _get_kv(
            kv,
            "_chemical_formula_sum",
            "_chemical_formula.sum",
            "_chemical_formula_structural",
            "_chemical_formula_moiety",
        )
        if not _is_cif_missing(f_cif):
            assert f_cif is not None
            formula_raw = _unquote(f_cif)

    declared_sg_num: int | None = None
    sg_num_raw = _get_kv(kv, "_space_group_it_number", "_symmetry_int_tables_number", "_space_group.it_number")
    if not _is_cif_missing(sg_num_raw):
        assert sg_num_raw is not None
        try:
            n_val = int(round(_clean_cif_float(sg_num_raw, "space_group_number")))
            if 1 <= n_val <= 230:
                declared_sg_num = n_val
        except CrystalParseError:
            declared_sg_num = None

    declared_sg_sym: str | None = None
    sg_sym_raw = _get_kv(
        kv,
        "_space_group_name_h-m_alt",
        "_symmetry_space_group_name_h-m",
        "_space_group.name_h-m_alt",
    )
    if not _is_cif_missing(sg_sym_raw):
        assert sg_sym_raw is not None
        declared_sg_sym = _unquote(sg_sym_raw)

    return (
        lattice_np,
        atom_rows_raw,
        symops,
        formula_raw,
        temp_k,
        press_gpa,
        doi,
        flags,
        declared_sg_num,
        declared_sg_sym,
    )


def _parse_poscar_payload(
    raw: RawCrystalInput,
) -> tuple[np.ndarray, list[tuple[np.ndarray, dict[int, float]]], str]:
    if not isinstance(raw.payload, str) or not raw.payload.strip():
        raise CrystalParseError("unparseable_structure", "POSCAR payload must be a non-empty string")
    lines = [ln.strip() for ln in raw.payload.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) < 8:
        raise CrystalParseError("unparseable_structure", "POSCAR has fewer than 8 lines")

    comment = lines[0]
    try:
        scale = float(lines[1].split()[0])
    except (ValueError, IndexError) as exc:
        raise CrystalParseError("unparseable_structure", f"invalid POSCAR scale line {lines[1]!r}") from exc
    if not math.isfinite(scale):
        raise CrystalParseError("unparseable_structure", "non-finite POSCAR scale")

    lat_rows: list[list[float]] = []
    for k in range(2, 5):
        parts = lines[k].split()
        if len(parts) < 3:
            raise CrystalParseError("unparseable_structure", f"invalid POSCAR lattice vector {lines[k]!r}")
        try:
            vec = [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError as exc:
            raise CrystalParseError("unparseable_structure", f"non-numeric POSCAR lattice {lines[k]!r}") from exc
        if not all(math.isfinite(v) for v in vec):
            raise CrystalParseError("unparseable_structure", "non-finite POSCAR lattice component")
        lat_rows.append(vec)

    lat_raw = np.array(lat_rows, dtype=np.float64)
    elem_tokens = lines[5].split()
    if not elem_tokens or any(tok.lstrip("+-").isdigit() for tok in elem_tokens):
        raise CrystalParseError("unparseable_structure", "POSCAR missing VASP5 element symbols line")
    zs = [_resolve_species_z(sym, from_label=False) for sym in elem_tokens]

    count_tokens = lines[6].split()
    if len(count_tokens) != len(zs):
        raise CrystalParseError("unparseable_structure", "POSCAR element symbol and count lengths mismatch")
    try:
        counts = [int(c) for c in count_tokens]
    except ValueError as exc:
        raise CrystalParseError("unparseable_structure", f"invalid POSCAR atom counts {lines[6]!r}") from exc
    if any(c < 0 for c in counts) or sum(counts) <= 0:
        raise CrystalParseError("unparseable_structure", "POSCAR total atom count <= 0")

    line_idx = 7
    if lines[line_idx][:1].lower() == "s":
        line_idx += 1
        if line_idx >= len(lines):
            raise CrystalParseError("unparseable_structure", "POSCAR truncated after Selective dynamics")

    mode_ch = lines[line_idx][:1].lower()
    if mode_ch not in ("d", "c", "k"):
        raise CrystalParseError("unparseable_structure", f"unknown POSCAR coordinate mode {lines[line_idx]!r}")
    is_cartesian = mode_ch in ("c", "k")
    line_idx += 1

    total_atoms = sum(counts)
    if line_idx + total_atoms > len(lines):
        raise CrystalParseError("unparseable_structure", "POSCAR has fewer coordinate rows than declared counts")

    raw_coords: list[list[float]] = []
    for k in range(total_atoms):
        parts = lines[line_idx + k].split()
        if len(parts) < 3:
            raise CrystalParseError("unparseable_structure", f"short POSCAR coordinate line {lines[line_idx + k]!r}")
        try:
            xyz = [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError as exc:
            raise CrystalParseError("unparseable_structure", "non-numeric POSCAR coordinate") from exc
        if not all(math.isfinite(v) for v in xyz):
            raise CrystalParseError("unparseable_structure", "non-finite POSCAR coordinate")
        raw_coords.append(xyz)

    if scale == 0.0:
        raise CrystalParseError("non_spd_lattice", "POSCAR scale factor is zero")
    if scale < 0.0:
        raw_vol = abs(float(np.linalg.det(lat_raw)))
        if raw_vol <= 1e-12:
            raise CrystalParseError("non_spd_lattice", "singular POSCAR lattice with negative volume scale")
        eff_scale = (-scale / raw_vol) ** (1.0 / 3.0)
    else:
        eff_scale = scale
    lattice_np = lat_raw * eff_scale

    coords_np = np.array(raw_coords, dtype=np.float64)
    if is_cartesian:
        det_lat = abs(float(np.linalg.det(lattice_np)))
        if det_lat <= 1e-12:
            raise CrystalParseError("non_spd_lattice", "singular POSCAR lattice for Cartesian conversion")
        cart_scaled = coords_np * (eff_scale if scale > 0.0 else 1.0)
        frac_np = (cart_scaled @ np.linalg.inv(lattice_np)) % 1.0
    else:
        frac_np = coords_np % 1.0

    site_rows: list[tuple[np.ndarray, dict[int, float]]] = []
    ptr = 0
    for z, cnt in zip(zs, counts, strict=True):
        for _ in range(cnt):
            site_rows.append((frac_np[ptr], {z: 1.0}))
            ptr += 1

    formula_raw = raw.formula_raw.strip() or comment
    return lattice_np, site_rows, formula_raw


def _coerce_mapping_payload(payload: object, fmt_name: str) -> dict[str, Any]:
    if isinstance(payload, str):
        try:
            loaded = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise CrystalParseError("unparseable_structure", f"invalid JSON for {fmt_name}") from exc
        if not isinstance(loaded, dict):
            raise CrystalParseError("unparseable_structure", f"{fmt_name} JSON root must be an object")
        return loaded
    if isinstance(payload, dict):
        return payload
    raise CrystalParseError("unparseable_structure", f"{fmt_name} payload must be a dict or JSON string")


def _extract_matrix_3x3(mat_obj: Any, fmt_name: str) -> np.ndarray:
    try:
        arr = np.asarray(mat_obj, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CrystalParseError("unparseable_structure", f"invalid lattice matrix in {fmt_name}") from exc
    if arr.shape != (3, 3):
        raise CrystalParseError("unparseable_structure", f"{fmt_name} lattice must have shape (3, 3)")
    if not np.all(np.isfinite(arr)):
        raise CrystalParseError("unparseable_structure", f"{fmt_name} lattice contains NaN/Inf")
    return arr


def _parse_pmg_dict_payload(
    raw: RawCrystalInput,
) -> tuple[np.ndarray, list[tuple[np.ndarray, dict[int, float]]]]:
    data = _coerce_mapping_payload(raw.payload, "pmg_dict")
    if "structure" in data and isinstance(data["structure"], dict):
        data = data["structure"]
    lat_block = data.get("lattice")
    if not isinstance(lat_block, dict) or "matrix" not in lat_block:
        raise CrystalParseError("unparseable_structure", "pmg_dict missing lattice['matrix']")
    lattice_np = _extract_matrix_3x3(lat_block["matrix"], "pmg_dict")

    sites = data.get("sites")
    if not isinstance(sites, list) or not sites:
        raise CrystalParseError("unparseable_structure", "pmg_dict has empty or missing 'sites'")

    rows: list[tuple[np.ndarray, dict[int, float]]] = []
    inv_lat: np.ndarray | None = None
    for idx, site in enumerate(sites):
        if not isinstance(site, dict):
            raise CrystalParseError("unparseable_structure", f"pmg_dict site {idx} is not a dict")
        if "abc" in site:
            try:
                abc = np.asarray(site["abc"], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise CrystalParseError("unparseable_structure", f"invalid abc at site {idx}") from exc
            if abc.shape != (3,) or not np.all(np.isfinite(abc)):
                raise CrystalParseError("unparseable_structure", f"non-finite abc at site {idx}")
            f_vec = abc % 1.0
        elif "xyz" in site:
            try:
                xyz = np.asarray(site["xyz"], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise CrystalParseError("unparseable_structure", f"invalid xyz at site {idx}") from exc
            if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
                raise CrystalParseError("unparseable_structure", f"non-finite xyz at site {idx}")
            if inv_lat is None:
                if abs(float(np.linalg.det(lattice_np))) <= 1e-12:
                    raise CrystalParseError("non_spd_lattice", "singular lattice in pmg_dict")
                inv_lat = np.linalg.inv(lattice_np)
            f_vec = (xyz @ inv_lat) % 1.0
        else:
            raise CrystalParseError("unparseable_structure", f"pmg_dict site {idx} missing 'abc'")

        sp_list = site.get("species")
        if not isinstance(sp_list, list) or not sp_list:
            raise CrystalParseError("unparseable_structure", f"pmg_dict site {idx} missing 'species'")
        sp_dict: dict[int, float] = {}
        for sp in sp_list:
            if not isinstance(sp, dict) or "element" not in sp:
                raise CrystalParseError("unparseable_structure", f"invalid species entry at site {idx}")
            z = _resolve_species_z(str(sp["element"]), from_label=False)
            try:
                occu = float(sp.get("occu", 1.0))
            except (TypeError, ValueError) as exc:
                raise CrystalParseError("unparseable_structure", f"invalid occu at site {idx}") from exc
            if not math.isfinite(occu):
                raise CrystalParseError("unparseable_structure", f"non-finite occu at site {idx}")
            sp_dict[z] = sp_dict.get(z, 0.0) + occu
        rows.append((f_vec, sp_dict))

    return lattice_np, rows


def _parse_lattice_sites_payload(
    raw: RawCrystalInput,
) -> tuple[np.ndarray, list[tuple[np.ndarray, dict[int, float]]]]:
    data = _coerce_mapping_payload(raw.payload, "lattice_sites")
    if "lattice" not in data:
        raise CrystalParseError("unparseable_structure", "lattice_sites missing 'lattice'")
    lattice_np = _extract_matrix_3x3(data["lattice"], "lattice_sites")

    sites = data.get("sites")
    if not isinstance(sites, list) or not sites:
        raise CrystalParseError("unparseable_structure", "lattice_sites has empty or missing 'sites'")

    rows: list[tuple[np.ndarray, dict[int, float]]] = []
    for idx, site in enumerate(sites):
        if not isinstance(site, dict) or "abc" not in site or "species" not in site:
            raise CrystalParseError("unparseable_structure", f"lattice_sites site {idx} missing 'abc' or 'species'")
        try:
            abc = np.asarray(site["abc"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CrystalParseError("unparseable_structure", f"invalid abc at site {idx}") from exc
        if abc.shape != (3,) or not np.all(np.isfinite(abc)):
            raise CrystalParseError("unparseable_structure", f"non-finite abc at site {idx}")

        sp_raw = site["species"]
        items: list[tuple[Any, Any]]
        if isinstance(sp_raw, dict):
            items = list(sp_raw.items())
        elif isinstance(sp_raw, list):
            try:
                items = [(pair[0], pair[1]) for pair in sp_raw]
            except (TypeError, IndexError) as exc:
                raise CrystalParseError("unparseable_structure", f"invalid species list at site {idx}") from exc
        else:
            raise CrystalParseError("unparseable_structure", f"invalid species container at site {idx}")
        if not items:
            raise CrystalParseError("unparseable_structure", f"empty species at site {idx}")

        sp_dict: dict[int, float] = {}
        for k_el, v_occ in items:
            if isinstance(k_el, (int, np.integer)):
                z = int(k_el)
            elif isinstance(k_el, str) and k_el.strip().isdigit():
                z = int(k_el.strip())
            elif isinstance(k_el, str):
                z = 0 if k_el.strip() == "Vac" else _resolve_species_z(k_el, from_label=False)
            else:
                raise CrystalParseError("unparseable_structure", f"invalid species key {k_el!r}")
            if z < 0 or z > 118:
                raise CrystalParseError("unparseable_structure", f"atomic number out of range 0..118: {z}")
            try:
                occ = float(v_occ)
            except (TypeError, ValueError) as exc:
                raise CrystalParseError("unparseable_structure", f"invalid occupancy {v_occ!r}") from exc
            if not math.isfinite(occ):
                raise CrystalParseError("unparseable_structure", f"non-finite occupancy at site {idx}")
            if z == 0:
                if occ < -1e-4:
                    raise CrystalParseError("occupancy_overfull", f"negative vacancy occupancy {occ:.6f}")
                continue
            sp_dict[z] = sp_dict.get(z, 0.0) + occ
        rows.append((abc % 1.0, sp_dict))

    return lattice_np, rows


def compute_composition_and_disorder_metrics(
    site_species_occ: list[list[tuple[int, float]]],
) -> dict[str, Any]:
    """Compute canonical composition keys, disorder flags, and ideal sublattice configurational entropy."""
    n_sites = len(site_species_occ)
    elem_totals: dict[str, float] = {}
    is_stoich = True
    has_sub_disorder = False
    has_vac_disorder = False
    min_site_occ = 1.0
    entropy_sum = 0.0

    for occ_list in site_species_occ:
        phys_count = 0
        phys_sum = 0.0
        vac_prob = 0.0
        for z, p in occ_list:
            if p > 1e-12:
                entropy_sum -= p * math.log(p)
            if z == 0:
                vac_prob += p
            else:
                phys_sum += p
                if p > 1e-6:
                    phys_count += 1
                    sym = Z_TO_SYMBOL[z]
                    elem_totals[sym] = elem_totals.get(sym, 0.0) + p
            if min(abs(p), abs(p - 1.0)) > 1e-5:
                is_stoich = False
        if phys_count >= 2:
            has_sub_disorder = True
        if 1e-6 < vac_prob < 1.0 - 1e-6 or phys_sum < 1.0 - 1e-6:
            has_vac_disorder = True
            is_stoich = False
        min_site_occ = min(min_site_occ, phys_sum)

    if not elem_totals:
        raise CrystalParseError("occupancy_overfull", "no physical element occupancy in unit cell")

    chemsys_els = sorted(elem_totals.keys())
    return {
        "formula": reduced_formula(elem_totals),
        "formula_key": make_formula_key(elem_totals, digits=4),
        "formula_key_6dp": make_formula_key(elem_totals, digits=6),
        "chemsys": "-".join(chemsys_els),
        "n_elements": len(chemsys_els),
        "is_stoichiometric": is_stoich,
        "has_substitutional_disorder": has_sub_disorder,
        "has_vacancy_disorder": has_vac_disorder,
        "min_site_total_occupancy": float(min_site_occ),
        "config_entropy_kB_per_site": float(entropy_sum / max(n_sites, 1)),
    }


def parse_raw_crystal(raw: RawCrystalInput) -> ParsedCrystal:
    """Parse ``RawCrystalInput`` into ``ParsedCrystal`` with SPD check, orbit expansion & split-site merge."""
    fmt = (raw.format or "").strip().lower()
    symops: list[tuple[np.ndarray, np.ndarray]] = [
        (np.eye(3, dtype=np.float64), np.zeros((3,), dtype=np.float64))
    ]
    flags: list[str] = list(raw.extra_flags)
    temp_k = raw.temperature_K
    press_gpa = raw.pressure_GPa
    doi = normalize_doi(raw.doi)
    formula_raw = raw.formula_raw.strip()
    declared_sg_num: int | None = None
    declared_sg_sym: str | None = None

    if fmt == "cif":
        (
            lattice_np,
            raw_rows,
            symops,
            formula_raw,
            temp_k,
            press_gpa,
            doi,
            cif_flags,
            declared_sg_num,
            declared_sg_sym,
        ) = _parse_cif_payload(raw)
        for fl in cif_flags:
            if fl not in flags:
                flags.append(fl)
    elif fmt == "poscar":
        lattice_np, raw_rows, formula_raw = _parse_poscar_payload(raw)
    elif fmt == "pmg_dict":
        lattice_np, raw_rows = _parse_pmg_dict_payload(raw)
    elif fmt == "lattice_sites":
        lattice_np, raw_rows = _parse_lattice_sites_payload(raw)
    else:
        raise CrystalParseError("unparseable_structure", f"unsupported crystal format {raw.format!r}")

    # Stage-1 #3: Lattice SPD & Niggli condition number check
    lattice_np, niggli_lat = validate_spd_lattice(lattice_np)
    u_inv = _niggli_basis_transform(lattice_np, niggli_lat)

    # Check individual negative species occupancies before merging
    for r_idx, (_, sp_dict) in enumerate(raw_rows):
        for z, occ in sp_dict.items():
            if occ < -1e-4:
                raise CrystalParseError(
                    "occupancy_overfull",
                    f"negative occupancy {occ:.6f} for Z={z} on input row {r_idx}",
                )

    # Expand asymmetric-unit sites under symmetry loop (deduplicating intra-row self-orbit images
    # within 2e-2 A and snapping 3-4dp rounded special positions via wrapped torus mean)
    expanded_sites: list[tuple[np.ndarray, np.ndarray, dict[int, float]]] = []
    has_sym_expansion = len(symops) > 1
    for f_in, sp_dict in raw_rows:
        clean_sp = {z: max(0.0, occ) for z, occ in sp_dict.items()}
        if not has_sym_expansion:
            f_wrapped = f_in % 1.0
            f_wrapped = np.where(f_wrapped >= 1.0 - 1e-15, 0.0, f_wrapped)
            expanded_sites.append((f_wrapped, (f_wrapped @ u_inv) % 1.0, dict(clean_sp)))
            continue

        orbit_anchors: list[np.ndarray] = []
        orbit_deltas: list[list[np.ndarray]] = []
        orbit_means: list[np.ndarray] = []
        orbit_niggli: list[np.ndarray] = []
        for rot, tr in symops:
            f_img = (rot @ f_in + tr) % 1.0
            f_img = np.where(f_img >= 1.0 - 1e-15, 0.0, f_img)
            f_nig = (f_img @ u_inv) % 1.0
            if orbit_niggli:
                min_d, hit_idx = _min_pbc_dist_to_set(f_nig, orbit_niggli, niggli_lat)
                if min_d <= 2e-2:
                    anchor = orbit_anchors[hit_idx]
                    d_wrap = (f_img - anchor) - np.round(f_img - anchor)
                    orbit_deltas[hit_idx].append(d_wrap)
                    f_mean = (anchor + np.mean(orbit_deltas[hit_idx], axis=0)) % 1.0
                    f_mean = np.where(f_mean >= 1.0 - 1e-15, 0.0, f_mean)
                    orbit_means[hit_idx] = f_mean
                    orbit_niggli[hit_idx] = (f_mean @ u_inv) % 1.0
                    continue
            orbit_anchors.append(f_img)
            orbit_deltas.append([np.zeros((3,), dtype=np.float64)])
            orbit_means.append(f_img)
            orbit_niggli.append(f_nig)

        for f_mean, f_nig in zip(orbit_means, orbit_niggli, strict=True):
            expanded_sites.append((f_mean, f_nig, dict(clean_sp)))

    # Co-incident split-site PBC merge across distinct _atom_site rows within 1e-3 A
    merged_fracs: list[np.ndarray] = []
    merged_niggli: list[np.ndarray] = []
    merged_species: list[dict[int, float]] = []
    split_merged = False

    for f_orig, f_nig, sp_dict in expanded_sites:
        if merged_niggli:
            min_d, m_idx = _min_pbc_dist_to_set(f_nig, merged_niggli, niggli_lat)
            if min_d <= 1e-3:
                split_merged = True
                target = merged_species[m_idx]
                for z, occ in sp_dict.items():
                    target[z] = target.get(z, 0.0) + occ
                continue
        merged_fracs.append(f_orig)
        merged_niggli.append(f_nig)
        merged_species.append(dict(sp_dict))

    if split_merged and "split_site_merged" not in flags:
        flags.append("split_site_merged")

    # Stage-1 #4: Occupancy validation, [1.0, 1.005] renormalization & explicit z=0 vacancy completion
    total_cell_occ = sum(sum(occ for z, occ in sp.items() if z >= 1) for sp in merged_species)
    if total_cell_occ <= 1e-9 or not merged_species:
        raise CrystalParseError("occupancy_overfull", f"total cell physical occupancy={total_cell_occ:.6f} <= 0")

    site_species_occ: list[list[tuple[int, float]]] = []
    renormalized_any = False
    for s_idx, sp in enumerate(merged_species):
        o_i = sum(occ for z, occ in sp.items() if z >= 1 and occ > 0.0)
        if o_i > 1.005:
            raise CrystalParseError(
                "occupancy_overfull",
                f"merged site {s_idx} physical occupancy {o_i:.6f} > 1.005",
            )
        if o_i <= 1e-8:
            raise CrystalParseError(
                "occupancy_overfull",
                f"merged site {s_idx} has non-positive occupancy {o_i:.6f}",
            )
        if o_i > 1.0 + 1e-6:
            renormalized_any = True
            occ_entries = [(z, float(occ / o_i)) for z, occ in sp.items() if z >= 1 and occ > 1e-9]
        else:
            occ_entries = [(z, float(occ)) for z, occ in sp.items() if z >= 1 and occ > 1e-9]
            o_clean = sum(p for _, p in occ_entries)
            if o_clean < 1.0 - 1e-6:
                occ_entries.append((0, float(1.0 - o_clean)))
            elif abs(o_clean - 1.0) > 0.0:
                occ_entries = [(z, float(p / o_clean)) for z, p in occ_entries]

        occ_entries.sort(key=lambda zp: -zp[0])
        site_species_occ.append(occ_entries)

    if renormalized_any and "occupancy_renormalized" not in flags:
        flags.append("occupancy_renormalized")

    metrics = compute_composition_and_disorder_metrics(site_species_occ)
    if not formula_raw:
        formula_raw = metrics["formula"]

    lat_tuple = (
        (float(lattice_np[0, 0]), float(lattice_np[0, 1]), float(lattice_np[0, 2])),
        (float(lattice_np[1, 0]), float(lattice_np[1, 1]), float(lattice_np[1, 2])),
        (float(lattice_np[2, 0]), float(lattice_np[2, 1]), float(lattice_np[2, 2])),
    )
    frac_list = [(float(f[0]), float(f[1]), float(f[2])) for f in merged_fracs]

    parsed = ParsedCrystal(
        lattice=lat_tuple,
        frac_coords=frac_list,
        site_species_occ=site_species_occ,
        formula_raw=formula_raw,
        formula=metrics["formula"],
        formula_key=metrics["formula_key"],
        formula_key_6dp=metrics["formula_key_6dp"],
        chemsys=metrics["chemsys"],
        n_elements=metrics["n_elements"],
        is_stoichiometric=metrics["is_stoichiometric"],
        has_substitutional_disorder=metrics["has_substitutional_disorder"],
        has_vacancy_disorder=metrics["has_vacancy_disorder"],
        min_site_total_occupancy=metrics["min_site_total_occupancy"],
        config_entropy_kB_per_site=metrics["config_entropy_kB_per_site"],
        temperature_K=temp_k,
        pressure_GPa=press_gpa,
        doi=doi,
        flags=flags,
    )
    # Attach transient CIF-declared space group hints for Stage-2 subgroup demotion audit
    parsed._declared_sg_number = declared_sg_num  # type: ignore[attr-defined]
    parsed._declared_sg_symbol = declared_sg_sym  # type: ignore[attr-defined]
    return parsed
