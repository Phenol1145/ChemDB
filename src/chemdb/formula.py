"""Chemical formula parsing and normalization.

The parser is dependency-free and deliberately strict: anything it cannot
interpret unambiguously raises :class:`FormulaError` so that the cleaning
pipeline can route the record to the rejects table instead of guessing.

Supported syntax
----------------
* element symbols with integer or decimal amounts: ``Li7La3Zr2O12``, ``Li0.33La0.55TiO3``
* nested groups with ``()``, ``[]`` or ``{}``: ``Li1.3Al0.3Ti1.7(PO4)3``
* adduct / hydrate separators ``·``, ``•``, ``*`` with optional leading
  coefficients: ``LiCl·2H2O``, ``0.75Li2S*0.25P2S5``
* whitespace anywhere (``"Li0.022 La0.117 Ti0.208 O0.626"``)
* stray wrapping quotes left over from CSV export (``'"(Li2S)0.75 (P2S5)0.25"'``)
* mixture notation, summed per formula unit: ``(Li2O)50 (Al2O3)2 (P2O5)48``
* unicode subscript digits (``Li₂ZrCl₆``)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import gcd

ELEMENTS: frozenset[str] = frozenset(
    """
    H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
    Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
    Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg
    Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg
    Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og D
    """.split()
)

_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ADDUCT_SEP = re.compile(r"[·•*]")
_NUMBER = re.compile(r"\d*\.\d+|\d+\.?")
_LEADING_COEF = re.compile(r"^(\d*\.\d+|\d+)(?=[A-Z(\[{])")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_QUOTES = frozenset("\"'“”‘’")
_TOL = 1e-6


class FormulaError(ValueError):
    """Raised when a formula string cannot be parsed unambiguously."""


@dataclass(frozen=True)
class ParsedFormula:
    """Result of parsing a formula string."""

    raw: str
    amounts: dict[str, float]
    whitespace_fixed: bool
    quotes_stripped: bool = False

    @property
    def elements(self) -> list[str]:
        return sorted(self.amounts)

    @property
    def chemsys(self) -> str:
        return "-".join(self.elements)

    @property
    def reduced(self) -> str:
        return reduced_formula(self.amounts)

    @property
    def key(self) -> str:
        return formula_key(self.amounts)


def _read_number(s: str, i: int) -> tuple[float | None, int]:
    m = _NUMBER.match(s, i)
    if not m:
        return None, i
    return float(m.group(0)), m.end()


def _add(target: dict[str, float], source: dict[str, float], mult: float = 1.0) -> None:
    for el, n in source.items():
        target[el] = target.get(el, 0.0) + n * mult


def _parse_segment(seg: str) -> dict[str, float]:
    coef = 1.0
    m = _LEADING_COEF.match(seg)
    if m:
        coef = float(m.group(1))
        seg = seg[m.end():]
    if not seg:
        raise FormulaError("empty formula segment")

    stack: list[dict[str, float]] = [{}]
    closers: list[str] = []
    i = 0
    while i < len(seg):
        ch = seg[i]
        if ch in _OPEN_TO_CLOSE:
            stack.append({})
            closers.append(_OPEN_TO_CLOSE[ch])
            i += 1
        elif ch in ")]}":
            if not closers or closers[-1] != ch:
                raise FormulaError(f"unbalanced bracket {ch!r} at position {i}")
            closers.pop()
            group = stack.pop()
            if not group:
                raise FormulaError("empty bracket group")
            num, i = _read_number(seg, i + 1)
            _add(stack[-1], group, 1.0 if num is None else num)
        elif ch.isupper():
            sym = seg[i]
            if i + 1 < len(seg) and seg[i + 1].islower():
                sym = seg[i : i + 2]
            if sym not in ELEMENTS:
                raise FormulaError(f"unknown element symbol {sym!r}")
            num, i = _read_number(seg, i + len(sym))
            _add(stack[-1], {sym: 1.0 if num is None else num})
        else:
            raise FormulaError(f"unexpected character {ch!r} at position {i}")
    if closers:
        raise FormulaError("unclosed bracket")
    result = stack[0]
    return {el: n * coef for el, n in result.items()}


def parse_formula(raw: object) -> ParsedFormula:
    """Parse ``raw`` into element amounts.

    Raises:
        FormulaError: if the string is empty, contains unknown symbols,
            unbalanced brackets or non-positive amounts.
    """
    if raw is None:
        raise FormulaError("formula is missing")
    text = str(raw).translate(_SUBSCRIPTS)
    stripped = text.strip()
    quotes_stripped = False
    while len(stripped) >= 2 and stripped[0] in _QUOTES and stripped[-1] in _QUOTES:
        stripped = stripped[1:-1].strip()
        quotes_stripped = True
    compact = re.sub(r"\s+", "", stripped)
    if not compact or compact.lower() == "nan":
        raise FormulaError("formula is empty")
    whitespace_fixed = compact != stripped

    amounts: dict[str, float] = {}
    for seg in _ADDUCT_SEP.split(compact):
        _add(amounts, _parse_segment(seg))

    amounts = {el: n for el, n in amounts.items() if abs(n) > _TOL}
    if not amounts:
        raise FormulaError("formula has no atoms")
    if any(n < 0 for n in amounts.values()):
        raise FormulaError("negative amount")
    return ParsedFormula(raw=str(raw), amounts=amounts, whitespace_fixed=whitespace_fixed,
                         quotes_stripped=quotes_stripped)


def _fmt(x: float) -> str:
    if abs(x - round(x)) < _TOL:
        n = int(round(x))
        return "" if n == 1 else str(n)
    return f"{x:.6g}"


def _display_order(amounts: dict[str, float]) -> list[str]:
    """Order elements for display: alkali/alkaline-earth carriers first, then
    remaining cations alphabetically, then common anion formers."""
    anions = ["N", "P", "As", "Sb", "C", "Si", "B", "O", "S", "Se", "Te", "F", "Cl", "Br", "I", "H"]
    carriers = ["H", "Li", "Na", "K", "Rb", "Cs", "Ag", "Cu", "Mg", "Ca", "Zn"]
    els = list(amounts)
    first = [e for e in carriers if e in amounts and e != "H"]
    last = [e for e in anions if e in amounts]
    middle = sorted(e for e in els if e not in first and e not in last)
    return first + middle + last


def reduced_formula(amounts: dict[str, float]) -> str:
    """Return a human-readable reduced formula.

    Integer compositions are divided by their GCD (``Li16Fe8Ti8P24O96`` →
    ``Li2FeTiP3O12``); fractional compositions are kept as given.
    """
    vals = list(amounts.values())
    if all(abs(v - round(v)) < _TOL for v in vals):
        g = 0
        for v in vals:
            g = gcd(g, int(round(v)))
        g = max(g, 1)
        amounts = {el: round(v) / g for el, v in amounts.items()}
    return "".join(f"{el}{_fmt(amounts[el])}" for el in _display_order(amounts))


def formula_key(amounts: dict[str, float], digits: int = 4) -> str:
    """Scale-invariant identity key based on atomic fractions.

    ``Li7.0Bi1.0O6.0`` and ``Li7BiO6`` share a key, as do
    ``Li16Fe8Ti8P24O96`` and ``Li2FeTi(PO4)3``.
    """
    total = sum(amounts.values())
    return "".join(f"{el}{round(amounts[el] / total, digits):g}" for el in sorted(amounts))
