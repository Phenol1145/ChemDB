"""Unit normalization for the properties ChemDB knows about."""

from __future__ import annotations

import re

ROOM_TEMPERATURE_K = 298.15
RT_WINDOW_K = (288.15, 308.15)  # 15–35 °C, same window as the Liverpool Ionics paper

_CONDUCTIVITY_TO_S_PER_CM = {
    "s/cm": 1.0,
    "ms/cm": 1e-3,
    "us/cm": 1e-6,
    "µs/cm": 1e-6,
    "μs/cm": 1e-6,
    "s/m": 1e-2,
    "ms/m": 1e-5,
}

_ENERGY_TO_EV = {
    "ev": 1.0,
    "mev": 1e-3,
    "kj/mol": 1.0 / 96.48533212,
    "kcal/mol": 1.0 / 23.0605478,
    "j/mol": 1.0 / 96485.33212,
}


class UnitError(ValueError):
    """Raised for units that ChemDB cannot convert."""


def _norm(unit: str) -> str:
    u = unit.strip().lower().replace(" ", "").replace("·", "")
    u = re.sub(r"cm\^?-1|cm⁻¹", "/cm", u)
    u = re.sub(r"m\^?-1(?!\w)|m⁻¹", "/m", u)
    u = u.replace("mol^-1", "/mol").replace("mol-1", "/mol")
    u = u.replace("//", "/")
    if u.startswith("s/") or "s/" in u:
        u = u.replace("siemens", "s")
    return u


def conductivity_to_s_per_cm(value: float, unit: str | None) -> float:
    key = _norm(unit or "S/cm")
    if key not in _CONDUCTIVITY_TO_S_PER_CM:
        raise UnitError(f"unknown conductivity unit {unit!r}")
    return value * _CONDUCTIVITY_TO_S_PER_CM[key]


def energy_to_ev(value: float, unit: str | None) -> float:
    key = _norm(unit or "eV")
    if key not in _ENERGY_TO_EV:
        raise UnitError(f"unknown energy unit {unit!r}")
    return value * _ENERGY_TO_EV[key]


def temperature_to_kelvin(value: float, unit: str | None) -> float:
    u = (unit or "K").strip().lower().replace("°", "").replace("deg", "")
    if u in {"k", "kelvin"}:
        return value
    if u in {"c", "celsius"}:
        return value + 273.15
    if u in {"f", "fahrenheit"}:
        return (value - 32.0) * 5.0 / 9.0 + 273.15
    raise UnitError(f"unknown temperature unit {unit!r}")


def is_room_temperature(temperature_k: float) -> bool:
    lo, hi = RT_WINDOW_K
    return lo <= temperature_k <= hi


ROOM_TEMPERATURE_TOKENS = frozenset({"rt", "r.t.", "roomtemperature", "room temperature", "ambient", "25c"})
