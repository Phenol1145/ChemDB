"""Crystal source registry types, chunked downloader, and streaming archive/JSON helpers."""

from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import json
import math
import re
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from chemdb.crystal.types import RawCrystalInput
from chemdb.sources.base import ChecksumError, RemoteFile

# Allow multi-megabyte CIF fields inside CSV shards (mp_20 / alex_mp_20 / local dumps)
try:
    csv.field_size_limit(max(csv.field_size_limit(), 1 << 28))
except OverflowError:  # pragma: no cover - 32-bit C long fallback
    csv.field_size_limit(1 << 26)

DOWNLOAD_CHUNK_BYTES: int = 1 << 20  # 1 MB streaming chunks

_SINGLE_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "@module",
        "@class",
        "entry_id",
        "material_id",
        "mat_id",
        "jid",
        "auid",
        "id",
        "type",
        "structure",
        "atoms",
        "lattice",
        "unit_cell",
        "sites",
        "cif",
        "poscar",
        "attributes",
        "parameters",
        "composition",
        "energy",
        "delta_e",
        "formation_energy_peratom",
        "enthalpy_formation_atom",
        "geometry",
    }
)

_PANDAS_META_COLUMN_KEYS: frozenset[str] = frozenset(
    {
        "material_id",
        "mat_id",
        "entry_id",
        "formula_from_cse",
        "formula",
        "pretty_formula",
        "reduced_formula",
        "id",
        "jid",
        "band_gap",
        "bandgap_pbe",
        "band_gap_pbe",
        "e_form_per_atom_mp2020_corrected",
    }
)
_PANDAS_HEAVY_ENTRY_KEYS: frozenset[str] = frozenset({"entry", "computed_structure_entry", "cse", "structure"})
_PANDAS_SKIP_HEAVY_KEYS: frozenset[str] = frozenset({"initial_structure"})


@dataclass(frozen=True)
class CrystalSource:
    """Registered Tier-1, Tier-2, or Local-only upstream crystal structure dataset."""

    name: str
    tier: str  # "tier1_equilibrium" | "tier2_exp_disordered"
    title: str
    homepage: str
    license: str
    citation: str
    doi: str
    upstream_version: str
    redistributable: bool
    files: tuple[RemoteFile, ...]
    iter_records: Callable[[Path], Iterator[RawCrystalInput]]
    notes: str = ""
    custom_fetcher: Callable[[Path, bool, float], list[Path]] | None = None

    def raw_dir(self, root: Path) -> Path:
        return Path(root) / "crystal" / self.name


def sha256_file_chunked(path: Path, chunk_size: int = DOWNLOAD_CHUNK_BYTES) -> str:
    """Compute SHA-256 of a file using 1 MB streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_json(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fetch_crystal_source(
    source: CrystalSource,
    raw_root: Path,
    force: bool = False,
    timeout: float = 120.0,
) -> list[Path]:
    """Stream ``source.files`` in 1 MB chunks to ``.part`` files, verify SHA-256, and write ``MANIFEST.json``."""
    target = source.raw_dir(raw_root)
    target.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    manifest_entries: list[dict[str, Any]] = []

    if not source.files and source.custom_fetcher is not None:
        fetched_paths = source.custom_fetcher(target, force, timeout)
        for p in fetched_paths:
            digest = sha256_file_chunked(p)
            manifest_entries.append(
                {
                    "filename": p.name,
                    "url": source.homepage,
                    "sha256": digest,
                    "upstream_version": source.upstream_version,
                    "license": source.license,
                    "redistributable": source.redistributable,
                }
            )
            paths.append(p)
    else:
        for rf in source.files:
            dest = target / rf.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            if force or not dest.exists():
                tmp = dest.with_suffix(dest.suffix + ".part")
                req = urllib.request.Request(rf.url, headers={"User-Agent": "chemdb/0.2"})
                hasher = hashlib.sha256()
                bytes_written = 0
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out_fh:  # noqa: S310
                        status_raw = getattr(resp, "status", 200)
                        status = 200 if status_raw is None else int(status_raw)
                        resp_headers = getattr(resp, "headers", None)
                        waf_action: Any = None
                        if isinstance(resp_headers, dict):
                            waf_action = {str(k).lower(): v for k, v in resp_headers.items()}.get("x-amzn-waf-action")
                        elif resp_headers is not None and hasattr(resp_headers, "get"):
                            waf_action = resp_headers.get("x-amzn-waf-action")
                        if status not in (200, 206) or waf_action:
                            raise RuntimeError(
                                f"Upstream HTTP/WAF challenge error for {rf.url}: status={status}"
                            )
                        while True:
                            chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                            if not chunk:
                                break
                            bytes_written += len(chunk)
                            hasher.update(chunk)
                            out_fh.write(chunk)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise

                if bytes_written == 0:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"Downloaded empty 0-byte file from {rf.url}")

                digest = hasher.hexdigest()
                if rf.sha256 and digest != rf.sha256:
                    tmp.unlink(missing_ok=True)
                    raise ChecksumError(
                        f"{source.name}/{rf.filename}: sha256 {digest} != expected {rf.sha256}. "
                        "Upstream archive changed; verify integrity before updating the pin."
                    )
                tmp.replace(dest)
            else:
                digest = sha256_file_chunked(dest)
                if rf.sha256 and digest != rf.sha256:
                    raise ChecksumError(
                        f"{source.name}/{rf.filename}: existing file sha256 {digest} != expected {rf.sha256}."
                    )

            manifest_entries.append(
                {
                    "filename": rf.filename,
                    "url": rf.url,
                    "sha256": digest,
                    "upstream_version": source.upstream_version,
                    "license": source.license,
                    "redistributable": source.redistributable,
                }
            )
            paths.append(dest)

    manifest_payload = {
        "source": source.name,
        "tier": source.tier,
        "upstream_version": source.upstream_version,
        "license": source.license,
        "redistributable": source.redistributable,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": manifest_entries,
    }
    (target / "MANIFEST.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return paths


@contextmanager
def open_compressed_text(path: Path) -> Iterator[TextIO]:
    """Open plain, ``.gz``, or ``.bz2`` text file lazily."""
    lower = path.name.lower()
    if lower.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            yield fh
    elif lower.endswith(".bz2"):
        with bz2.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            yield fh
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            yield fh


class _JsonChunkReader:
    """Incremental C-backed ``json.JSONDecoder.raw_decode`` chunk stream."""

    def __init__(self, fp: TextIO, chunk_size: int = DOWNLOAD_CHUNK_BYTES) -> None:
        self._fp = fp
        self._chunk_size = chunk_size
        self._decoder = json.JSONDecoder()
        self.buf = ""
        self.pos = 0
        self.eof = False

    def _fill(self) -> bool:
        if self.eof:
            return False
        chunk = self._fp.read(self._chunk_size)
        if not chunk:
            self.eof = True
            return False
        if self.pos > 0:
            self.buf = self.buf[self.pos :] + chunk
            self.pos = 0
        else:
            self.buf += chunk
        return True

    def _compact(self) -> None:
        if self.pos >= (1 << 19):
            self.buf = self.buf[self.pos :]
            self.pos = 0

    def skip_ws(self) -> str:
        while True:
            n = len(self.buf)
            while self.pos < n and self.buf[self.pos] in " \t\r\n":
                self.pos += 1
            if self.pos < n:
                return self.buf[self.pos]
            if not self._fill():
                return ""

    def consume_char(self, expected: str) -> None:
        ch = self.skip_ws()
        if ch != expected:
            raise ValueError(f"Expected JSON token {expected!r}, got {ch!r}")
        self.pos += 1
        self._compact()

    def decode_value(self) -> Any:
        if not self.skip_ws():
            raise EOFError("Unexpected EOF while decoding JSON stream")
        while True:
            try:
                val, next_pos = self._decoder.raw_decode(self.buf, self.pos)
                if next_pos == len(self.buf) and not self.eof and self._fill():
                    continue
                self.pos = next_pos
                self._compact()
                return val
            except json.JSONDecodeError:
                if self.eof or not self._fill():
                    raise

    def iter_array_items(self) -> Iterator[Any]:
        self.consume_char("[")
        if self.skip_ws() == "]":
            self.consume_char("]")
            return
        while True:
            yield self.decode_value()
            sep = self.skip_ws()
            if sep == ",":
                self.consume_char(",")
                if self.skip_ws() == "]":  # tolerate trailing comma
                    self.consume_char("]")
                    return
            elif sep == "]":
                self.consume_char("]")
                return
            else:
                raise ValueError(f"Unexpected token {sep!r} inside JSON array")

    def iter_object_pairs(self, first_key: str | None = None) -> Iterator[tuple[str, Any]]:
        if first_key is None:
            self.consume_char("{")
            if self.skip_ws() == "}":
                self.consume_char("}")
                return
            key = str(self.decode_value())
            self.consume_char(":")
        else:
            key = first_key

        while True:
            val = self.decode_value()
            yield key, val
            sep = self.skip_ws()
            if sep == ",":
                self.consume_char(",")
                if self.skip_ws() == "}":
                    self.consume_char("}")
                    return
                key = str(self.decode_value())
                self.consume_char(":")
            elif sep == "}":
                self.consume_char("}")
                return
            else:
                raise ValueError(f"Unexpected token {sep!r} inside JSON object")


def iter_json_stream(fp: TextIO, chunk_size: int = DOWNLOAD_CHUNK_BYTES) -> Iterator[tuple[str | None, Any]]:
    """Lazily yield ``(optional_key, record)`` from JSON arrays, JSONL, Alexandria/OPTIMADE, or pandas JSON."""
    reader = _JsonChunkReader(fp, chunk_size=chunk_size)
    first = reader.skip_ws()
    if not first:
        return

    if first == "[":
        for item in reader.iter_array_items():
            yield None, item
        return

    if first != "{":
        raise ValueError(f"Unsupported top-level JSON token {first!r}")

    # Outer loop supports JSONL (multiple top-level {...} objects separated by whitespace)
    is_first_top_object = True
    while reader.skip_ws() == "{":
        reader.consume_char("{")
        if reader.skip_ws() == "}":
            reader.consume_char("}")
            is_first_top_object = False
            continue

        key1 = str(reader.decode_value())
        reader.consume_char(":")
        val_ch = reader.skip_ws()

        # Case 1: Alexandria {"entries": [ ... ]}
        if is_first_top_object and key1 == "entries" and val_ch == "[":
            for item in reader.iter_array_items():
                yield None, item
            _drain_remaining_object_fields(reader)
            return

        # Case 2: OPTIMADE page {"links": ..., "data": [...]} or pandas orient="split"
        if is_first_top_object and key1 in ("columns", "index", "data", "links", "meta", "errors"):
            meta_fields: dict[str, Any] = {}
            pending_split_rows: list[list[Any]] = []
            saw_data_array = False

            cur_key: str | None = key1
            while cur_key is not None:
                if cur_key == "data" and reader.skip_ws() == "[":
                    saw_data_array = True
                    columns = meta_fields.get("columns")
                    index = meta_fields.get("index")
                    for idx, elem in enumerate(reader.iter_array_items()):
                        if isinstance(elem, dict):
                            rec_id = str(elem["id"]) if "id" in elem and elem["id"] is not None else None
                            yield rec_id, elem
                        elif isinstance(elem, list):
                            if isinstance(columns, list):
                                row_id = str(index[idx]) if isinstance(index, list) and idx < len(index) else None
                                yield row_id, dict(zip(columns, elem, strict=False))
                            else:
                                pending_split_rows.append(elem)
                        else:
                            yield None, elem
                else:
                    meta_fields[cur_key] = reader.decode_value()

                sep = reader.skip_ws()
                if sep == ",":
                    reader.consume_char(",")
                    if reader.skip_ws() == "}":
                        reader.consume_char("}")
                        cur_key = None
                    else:
                        cur_key = str(reader.decode_value())
                        reader.consume_char(":")
                elif sep == "}":
                    reader.consume_char("}")
                    cur_key = None
                else:
                    raise ValueError(f"Unexpected token {sep!r} in container JSON object")

            if pending_split_rows and isinstance(meta_fields.get("columns"), list):
                cols = meta_fields["columns"]
                idx_list = meta_fields.get("index")
                for idx, row in enumerate(pending_split_rows):
                    row_id = str(idx_list[idx]) if isinstance(idx_list, list) and idx < len(idx_list) else None
                    yield row_id, dict(zip(cols, row, strict=False))

            if saw_data_array:
                return
            # Not a container page (e.g. an OPTIMADE JSONL record starting with "links")
            rec_id = str(meta_fields["id"]) if "id" in meta_fields and meta_fields["id"] is not None else None
            yield rec_id, meta_fields
            is_first_top_object = False
            continue

        # Case 3: multi-column or single-column pandas orient="columns"
        # e.g. {"material_id": {"0": "mp-23155"}, "entry": {"0": {...}}}
        # or {"material_id": {"0": "wbm-1-1"}, "formula_from_cse": {"0": "Ac6 U2"}, "computed_structure_entry": ...}
        if (
            is_first_top_object
            and val_ch == "{"
            and (key1 in _PANDAS_META_COLUMN_KEYS or key1 in ("entry", "computed_structure_entry", "cse"))
        ):
            meta_cols: dict[str, dict[str, Any]] = {}
            yielded_heavy = False
            cur_col: str | None = key1

            while cur_col is not None:
                col_val_ch = reader.skip_ws()
                if cur_col in _PANDAS_HEAVY_ENTRY_KEYS and col_val_ch == "{":
                    yielded_heavy = True
                    for row_key, entry_val in reader.iter_object_pairs():
                        if isinstance(entry_val, dict):
                            entry_obj = dict(entry_val)
                            entry_obj["_row_key"] = row_key
                            for mcol, mdict in meta_cols.items():
                                if row_key in mdict and mdict[row_key] is not None:
                                    entry_obj.setdefault(mcol, mdict[row_key])
                            out_id = str(
                                meta_cols.get("material_id", {}).get(row_key)
                                or entry_obj.get("material_id")
                                or row_key
                            )
                            yield out_id, entry_obj
                        else:
                            out_id = str(meta_cols.get("material_id", {}).get(row_key) or row_key)
                            yield out_id, entry_val
                    _drain_remaining_object_fields(reader)
                    return

                if cur_col in _PANDAS_SKIP_HEAVY_KEYS:
                    _skip_json_value(reader)
                elif col_val_ch == "{":
                    parsed_col = reader.decode_value()
                    if isinstance(parsed_col, dict):
                        meta_cols[cur_col] = {str(k): v for k, v in parsed_col.items()}
                else:
                    _skip_json_value(reader)

                sep = reader.skip_ws()
                if sep == ",":
                    reader.consume_char(",")
                    if reader.skip_ws() == "}":
                        reader.consume_char("}")
                        cur_col = None
                    else:
                        cur_col = str(reader.decode_value())
                        reader.consume_char(":")
                elif sep == "}":
                    reader.consume_char("}")
                    cur_col = None
                else:
                    raise ValueError(f"Unexpected token {sep!r} in pandas orient='columns' JSON object")

            if not yielded_heavy and meta_cols:
                first_col = next(iter(meta_cols.values()))
                for row_key in first_col:
                    row_obj: dict[str, Any] = {mcol: mdict.get(row_key) for mcol, mdict in meta_cols.items()}
                    row_obj["_row_key"] = row_key
                    yield str(row_obj.get("material_id") or row_key), row_obj
            return

        # Case 4: Dict-of-dicts keyed by material ID {"mp-5229": {...}, ...}
        if is_first_top_object and val_ch == "{" and key1 not in _SINGLE_RECORD_KEYS:
            yield from reader.iter_object_pairs(first_key=key1)
            return

        # Case 5: Single JSON record (or one object in a JSONL stream)
        record_obj = dict(reader.iter_object_pairs(first_key=key1))
        yield None, record_obj
        is_first_top_object = False


def _skip_json_value(reader: _JsonChunkReader) -> None:
    ch = reader.skip_ws()
    if ch == "{":
        for _, _ in reader.iter_object_pairs():
            pass
    elif ch == "[":
        for _ in reader.iter_array_items():
            pass
    else:
        _ = reader.decode_value()


def _drain_remaining_object_fields(reader: _JsonChunkReader) -> None:
    while True:
        sep = reader.skip_ws()
        if sep == "}":
            reader.consume_char("}")
            return
        if sep == ",":
            reader.consume_char(",")
            if reader.skip_ws() == "}":
                reader.consume_char("}")
                return
            _ = reader.decode_value()
            reader.consume_char(":")
            _skip_json_value(reader)
        else:
            raise ValueError(f"Unexpected token {sep!r} while draining JSON object")


def opt_float(val: Any) -> float | None:
    """Parse optional numeric metadata value, returning ``None`` for missing/NA markers."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int | float):
        fval = float(val)
        return None if math.isnan(fval) or math.isinf(fval) else fval
    text = str(val).strip()
    if not text or text.lower() in ("na", "n/a", "none", "null", "nan", "?", "."):
        return None
    try:
        fval = float(text)
    except ValueError:
        return None
    return None if math.isnan(fval) or math.isinf(fval) else fval


def first_float(*vals: Any) -> float | None:
    """Return the first value that parses as a valid finite float (strictly preserving ``0.0``)."""
    for v in vals:
        parsed = opt_float(v)
        if parsed is not None:
            return parsed
    return None


def count_pmg_atoms(structure: Any) -> float:
    """Count total real occupancy atoms inside a pymatgen ``Structure`` dict."""
    if not isinstance(structure, dict):
        return 0.0
    sites = structure.get("sites")
    if not isinstance(sites, list):
        return 0.0
    total = 0.0
    for site in sites:
        if not isinstance(site, dict):
            continue
        species = site.get("species")
        if isinstance(species, list):
            for sp in species:
                if isinstance(sp, dict):
                    occ = opt_float(sp.get("occu", 1.0))
                    total += occ if occ is not None else 1.0
                else:
                    total += 1.0
        elif species is not None:
            total += 1.0
    return total


def lattice_volume(lattice_matrix: Any) -> float:
    """Return ``|det(L)|`` in Å^3 for a 3x3 lattice matrix, or 0.0 if malformed."""
    try:
        arr = np.asarray(lattice_matrix, dtype=np.float64)
        if arr.shape != (3, 3):
            return 0.0
        det = float(np.linalg.det(arr))
        return abs(det) if math.isfinite(det) else 0.0
    except (TypeError, ValueError):
        return 0.0


def pmg_structure_volume(structure: Any) -> float:
    if not isinstance(structure, dict):
        return 0.0
    lat = structure.get("lattice")
    if isinstance(lat, dict):
        if "volume" in lat and opt_float(lat["volume"]) is not None:
            return abs(float(lat["volume"]))
        return lattice_volume(lat.get("matrix"))
    return lattice_volume(lat)


def cartesian_to_fractional(
    lattice_matrix: Sequence[Sequence[float]],
    cart_coords: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Convert Cartesian site coordinates to fractional coordinates (safe on singular matrices)."""
    lat = np.asarray(lattice_matrix, dtype=np.float64)
    xyz = np.asarray(cart_coords, dtype=np.float64)
    if xyz.size == 0:
        return []
    try:
        inv_lat = np.linalg.inv(lat)
    except np.linalg.LinAlgError:
        inv_lat = np.linalg.pinv(lat)
    frac = xyz @ inv_lat
    return frac.tolist()


def fractional_to_cartesian(
    lattice_matrix: Sequence[Sequence[float]],
    frac_coords: Sequence[Sequence[float]],
) -> list[list[float]]:
    lat = np.asarray(lattice_matrix, dtype=np.float64)
    abc = np.asarray(frac_coords, dtype=np.float64)
    if abc.size == 0:
        return []
    return (abc @ lat).tolist()


def lattice_params_to_matrix(
    a: float,
    b: float,
    c: float,
    alpha_deg: float,
    beta_deg: float,
    gamma_deg: float,
) -> list[list[float]]:
    """Convert ``(a, b, c, alpha, beta, gamma)`` to a 3x3 row-vector lattice matrix."""
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    cos_a, cos_b, cos_g = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sin_g = math.sin(gamma)
    if abs(sin_g) < 1e-12:
        return [[a, 0.0, 0.0], [b * cos_g, 0.0, 0.0], [c * cos_b, 0.0, 0.0]]
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = max(0.0, c * c - cx * cx - cy * cy)
    cz = math.sqrt(cz_sq)
    return [
        [float(a), 0.0, 0.0],
        [float(b * cos_g), float(b * sin_g), 0.0],
        [float(cx), float(cy), float(cz)],
    ]


def build_pmg_dict(
    lattice_matrix: Sequence[Sequence[float]],
    frac_coords: Sequence[Sequence[float]],
    site_species: Sequence[Sequence[tuple[str, float]]],
    cart_coords: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Construct a canonical pymatgen ``Structure`` dict supporting fractional site occupancies."""
    lat_list = [[float(v) for v in row] for row in lattice_matrix]
    xyz_list = (
        [[float(v) for v in row] for row in cart_coords]
        if cart_coords is not None
        else fractional_to_cartesian(lat_list, frac_coords)
    )
    sites: list[dict[str, Any]] = []
    for abc, xyz, sp_list in zip(frac_coords, xyz_list, site_species, strict=False):
        sites.append(
            {
                "species": [{"element": str(sym), "occu": float(occ)} for sym, occ in sp_list],
                "abc": [float(v) for v in abc],
                "xyz": [float(v) for v in xyz],
            }
        )
    return {
        "@module": "pymatgen.core.structure",
        "@class": "Structure",
        "lattice": {"matrix": lat_list},
        "sites": sites,
    }


def optimade_to_pmg_dict(attributes: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Convert OPTIMADE v1 ``attributes`` (including solid-solution & vacancy ``species``) to ``pmg_dict``."""
    formula = str(
        attributes.get("chemical_formula_descriptive")
        or attributes.get("chemical_formula_reduced")
        or attributes.get("chemical_formula_anonymous")
        or ""
    )
    lattice_vectors = attributes.get("lattice_vectors")
    cart_positions = attributes.get("cartesian_site_positions")
    species_at_sites = attributes.get("species_at_sites")
    if (
        not isinstance(lattice_vectors, list)
        or not isinstance(cart_positions, list)
        or not isinstance(species_at_sites, list)
    ):
        return {}, formula

    species_lookup: dict[str, list[tuple[str, float]]] = {}
    raw_species = attributes.get("species")
    if isinstance(raw_species, list):
        for sp in raw_species:
            if not isinstance(sp, dict):
                continue
            name = str(sp.get("name", ""))
            syms = sp.get("chemical_symbols") or []
            concs = sp.get("concentration") or [1.0] * len(syms)
            parsed_pairs: list[tuple[str, float]] = []
            for sym, conc in zip(syms, concs, strict=False):
                sym_str = str(sym).strip()
                if sym_str.lower() in ("vacancy", "vac"):
                    # Omit structural vacancy so real element occupancies sum to < 1.0
                    continue
                parsed_pairs.append((sym_str, float(conc)))
            species_lookup[name] = parsed_pairs

    frac_positions = cartesian_to_fractional(lattice_vectors, cart_positions)
    site_species: list[list[tuple[str, float]]] = []
    for label in species_at_sites:
        lbl = str(label)
        if lbl in species_lookup:
            site_species.append(species_lookup[lbl])
        else:
            site_species.append([(lbl, 1.0)])

    return build_pmg_dict(lattice_vectors, frac_positions, site_species, cart_coords=cart_positions), formula


_CIF_NUM_ESD_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\(\d+\))?$")
_CIF_TAG_PATTERNS: dict[str, re.Pattern[str]] = {
    "cod_id": re.compile(r"(?m)^\s*_cod_database_code\s+['\"]?([^\s'\"]+)['\"]?"),
    "formula_sum": re.compile(r"(?m)^\s*_chemical_formula_sum\s+(?:'([^']*)'|\"([^\"]*)\"|([^\s#]+))"),
    "formula_struct": re.compile(
        r"(?m)^\s*_chemical_formula_structural\s+(?:'([^']*)'|\"([^\"]*)\"|([^\s#]+))"
    ),
    "doi": re.compile(r"(?m)^\s*_journal_paper_doi\s+(?:'([^']*)'|\"([^\"]*)\"|([^\s#]+))"),
    "temp": re.compile(r"(?m)^\s*_diffrn_ambient_temperature\s+['\"]?([^\s'\"#]+)['\"]?"),
    "pressure": re.compile(r"(?m)^\s*_diffrn_ambient_pressure\s+['\"]?([^\s'\"#]+)['\"]?"),
}


def _strip_esd_float(raw_token: str | None) -> float | None:
    if not raw_token:
        return None
    token = raw_token.strip()
    if token in ("?", "."):
        return None
    m = _CIF_NUM_ESD_RE.match(token)
    if m:
        return opt_float(m.group(1))
    # Handle units like '298K' or '25C'
    if token.upper().endswith("K"):
        m_k = _CIF_NUM_ESD_RE.match(token[:-1].strip())
        if m_k:
            return opt_float(m_k.group(1))
    return opt_float(token)


def extract_cif_metadata(cif_text: str, fallback_id: str = "") -> dict[str, Any]:
    """Extract lightweight provenance, formula, temperature (K), and pressure (kPa -> GPa) from CIF."""
    cod_m = _CIF_TAG_PATTERNS["cod_id"].search(cif_text)
    record_id = cod_m.group(1).strip() if cod_m else fallback_id

    formula_raw = ""
    for fkey in ("formula_sum", "formula_struct"):
        fm = _CIF_TAG_PATTERNS[fkey].search(cif_text)
        if fm:
            val = next((g for g in fm.groups() if g is not None), "").strip()
            if val and val not in ("?", "."):
                formula_raw = val
                break

    doi: str | None = None
    dm = _CIF_TAG_PATTERNS["doi"].search(cif_text)
    if dm:
        dval = next((g for g in dm.groups() if g is not None), "").strip()
        if dval and dval not in ("?", "."):
            doi = dval

    temp_K: float | None = None
    tm = _CIF_TAG_PATTERNS["temp"].search(cif_text)
    if tm:
        raw_t = tm.group(1).strip()
        if raw_t.upper().endswith("C") and not raw_t.upper().endswith("K"):
            c_val = _strip_esd_float(raw_t[:-1])
            if c_val is not None:
                temp_K = c_val + 273.15
        else:
            temp_K = _strip_esd_float(raw_t)

    # IUCr CIF standard _diffrn_ambient_pressure is in kPa -> 1e-6 GPa
    pressure_GPa: float | None = None
    pm = _CIF_TAG_PATTERNS["pressure"].search(cif_text)
    if pm:
        p_kpa = _strip_esd_float(pm.group(1))
        if p_kpa is not None:
            pressure_GPa = p_kpa * 1e-6

    return {
        "record_id": record_id or fallback_id,
        "formula_raw": formula_raw,
        "doi": doi,
        "temperature_K": temp_K,
        "pressure_GPa": pressure_GPa,
    }
