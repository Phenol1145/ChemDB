import pytest

from chemdb.formula import FormulaError, formula_key, parse_formula


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Li7La3Zr2O12", {"Li": 7, "La": 3, "Zr": 2, "O": 12}),
        ("Li1.3Al0.3Ti1.7(PO4)3", {"Li": 1.3, "Al": 0.3, "Ti": 1.7, "P": 3, "O": 12}),
        ("Li2[Zr(Cl2)3]", {"Li": 2, "Zr": 1, "Cl": 6}),
        ("LiCl·2H2O", {"Li": 1, "Cl": 1, "H": 4, "O": 2}),
        ("0.75Li2S*0.25P2S5", {"Li": 1.5, "S": 2.0, "P": 0.5}),
        ("(YPO4)0.8(Li3PO4)0.2", {"Y": 0.8, "P": 1.0, "O": 4.0, "Li": 0.6}),
        ("Li₂ZrCl₆", {"Li": 2, "Zr": 1, "Cl": 6}),
        ("Li2.4OH0.6Cl", {"Li": 2.4, "O": 1, "H": 0.6, "Cl": 1}),
        ('"(Li2S)0.75 (P2S5)0.25"', {"Li": 1.5, "S": 2.0, "P": 0.5}),
        ("(Li2O)50 (Al2O3)2 (P2O5)48", {"Li": 100, "O": 296, "Al": 4, "P": 96}),
        ("((Li2S)0.6 (SiS2)0.4 )95 (Li4SiO4)5", {"Li": 134, "S": 133, "Si": 43, "O": 20}),
    ],
)
def test_parse_amounts(raw, expected):
    parsed = parse_formula(raw)
    assert parsed.amounts.keys() == expected.keys()
    for el, n in expected.items():
        assert parsed.amounts[el] == pytest.approx(n)


def test_whitespace_is_flagged_and_removed():
    parsed = parse_formula(" Li0.022 La0.117 Ti0.208 O0.626 ")
    assert parsed.whitespace_fixed
    assert set(parsed.amounts) == {"Li", "La", "Ti", "O"}
    assert not parse_formula("  Li3YCl6  ").whitespace_fixed  # outer whitespace only


def test_quotes_are_stripped_and_flagged():
    parsed = parse_formula('"(LiCl)0.5 (P2O5)0.5"')
    assert parsed.quotes_stripped and parsed.whitespace_fixed
    assert not parse_formula("LiCl").quotes_stripped


@pytest.mark.parametrize("raw", ["", "   ", None, "nan", "Xx2O", "Li2(PO4", "Li2PO4)", "Li3[YCl6)", "li3ycl6", "Li-3"])
def test_invalid_formulas_raise(raw):
    with pytest.raises(FormulaError):
        parse_formula(raw)


@pytest.mark.parametrize(
    "a, b",
    [
        ("Li7.0Bi1.0O6.0", "Li7BiO6"),
        ("Li16.0Fe8.0Ti8.0P24.0O96.0", "Li2FeTi(PO4)3"),
        ("Li6PS5Cl", "Li12P2S10Cl2"),
        ("Li0.33La0.55TiO3", "Li0.33 La0.55 Ti O3"),
    ],
)
def test_formula_key_is_scale_invariant(a, b):
    assert parse_formula(a).key == parse_formula(b).key


def test_formula_key_distinguishes_compositions():
    assert parse_formula("Li3YCl6").key != parse_formula("Li3YBr6").key
    assert formula_key({"Li": 1, "Cl": 1}) != formula_key({"Li": 2, "Cl": 1})


def test_reduced_formula():
    assert parse_formula("Li16.0Fe8.0Ti8.0P24.0O96.0").reduced == "Li2FeTiP3O12"
    assert parse_formula("Li7.0Bi1.0O6.0").reduced == "Li7BiO6"
    assert parse_formula("Li3YCl6").reduced == "Li3YCl6"
    assert parse_formula("Li1.3Al0.3Ti1.7(PO4)3").reduced == "Li1.3Al0.3Ti1.7P3O12"
    assert parse_formula("Li2ZrCl6").chemsys == "Cl-Li-Zr"
