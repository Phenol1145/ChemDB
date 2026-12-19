import math

import pytest

from chemdb.units import (
    UnitError,
    conductivity_to_s_per_cm,
    energy_to_ev,
    is_room_temperature,
    temperature_to_kelvin,
)
from chemdb.values import parse_value


@pytest.mark.parametrize(
    "raw, value, censor",
    [
        ("1.58489e-06", 1.58489e-06, None),
        ("<1E-10", 1e-10, "<"),
        ("≤ 1e-8", 1e-8, "<"),
        (">1e-3", 1e-3, ">"),
        ("~2.5e-4", 2.5e-4, "~"),
        ("1.2×10^-4", 1.2e-4, None),
        ("1.2 x 10-4", 1.2e-4, None),
        ("3.4 × 10⁻³", 3.4e-3, None),
        ("3.4 ± 0.2", 3.4, None),
        ("−0.5", -0.5, None),
        (7, 7.0, None),
    ],
)
def test_parse_value(raw, value, censor):
    pv = parse_value(raw)
    assert pv.value == pytest.approx(value)
    assert pv.censor == censor


@pytest.mark.parametrize("raw", [None, "", "  ", "nan", "N/A", "-", float("nan"), "abc"])
def test_parse_value_missing(raw):
    assert parse_value(raw).value is None


@pytest.mark.parametrize(
    "unit, factor",
    [("S/cm", 1), ("S cm-1", 1), ("S cm^-1", 1), ("mS/cm", 1e-3), ("mS cm-1", 1e-3),
     ("S/m", 1e-2), ("S m-1", 1e-2), ("µS/cm", 1e-6), (None, 1)],
)
def test_conductivity_units(unit, factor):
    assert conductivity_to_s_per_cm(2.0, unit) == pytest.approx(2.0 * factor)


def test_energy_units():
    assert energy_to_ev(96.48533212, "kJ/mol") == pytest.approx(1.0)
    assert energy_to_ev(250, "meV") == pytest.approx(0.25)
    assert energy_to_ev(23.0605478, "kcal mol-1") == pytest.approx(1.0)


def test_temperature_units():
    assert temperature_to_kelvin(25, "C") == pytest.approx(298.15)
    assert temperature_to_kelvin(25, "°C") == pytest.approx(298.15)
    assert temperature_to_kelvin(300, "K") == 300
    assert temperature_to_kelvin(77, "F") == pytest.approx(298.15)
    assert is_room_temperature(298.15) and not is_room_temperature(273.15)


def test_unknown_units_raise():
    with pytest.raises(UnitError):
        conductivity_to_s_per_cm(1.0, "ohm")
    with pytest.raises(UnitError):
        temperature_to_kelvin(1.0, "R")
    assert math.isfinite(energy_to_ev(1.0, "eV"))
