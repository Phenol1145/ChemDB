"""Parsing of messy numeric literals found in literature-derived tables."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_CENSOR_PREFIXES = (
    ("<=", "<"),
    (">=", ">"),
    ("≤", "<"),
    ("≥", ">"),
    ("<", "<"),
    (">", ">"),
    ("~", "~"),
    ("≈", "~"),
)
_SCI_TIMES = re.compile(r"^([+-]?\d*\.?\d+)(?:x|\*)10\^?\(?([+-]?\d+)\)?$", re.IGNORECASE)
_TRANSLATE = str.maketrans({"−": "-", "–": "-", "—": "-", "×": "x", "·": "x", "⁻": "-"})
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


@dataclass(frozen=True)
class ParsedValue:
    value: float | None
    censor: str | None  # "<", ">", "~" or None
    raw: object

    @property
    def is_missing(self) -> bool:
        return self.value is None


def _is_blank(raw: object) -> bool:
    if raw is None:
        return True
    if isinstance(raw, float) and math.isnan(raw):
        return True
    s = str(raw).strip().lower()
    return s in {"", "nan", "none", "null", "n/a", "na", "-", "--", "?"}


def parse_value(raw: object) -> ParsedValue:
    """Parse numbers such as ``"<1E-10"``, ``"1.2×10^-4"``, ``"3.4 ± 0.2"``.

    Returns a :class:`ParsedValue` whose ``value`` is ``None`` when the input is
    blank or unparseable. ``censor`` records inequality qualifiers, which
    the cleaning pipeline keeps as a flag instead of silently dropping.
    """
    if _is_blank(raw):
        return ParsedValue(None, None, raw)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return ParsedValue(float(raw), None, raw)

    s = str(raw).translate(_TRANSLATE).translate(_SUPERSCRIPTS)
    s = re.sub(r"\s+", "", s)
    censor = None
    for prefix, tag in _CENSOR_PREFIXES:
        if s.startswith(prefix):
            censor = tag
            s = s[len(prefix):]
            break
    if "±" in s:
        s = s.split("±", 1)[0]
    if "+/-" in s:
        s = s.split("+/-", 1)[0]

    m = _SCI_TIMES.match(s)
    if m:
        return ParsedValue(float(m.group(1)) * 10 ** int(m.group(2)), censor, raw)
    try:
        return ParsedValue(float(s), censor, raw)
    except ValueError:
        return ParsedValue(None, censor, raw)
