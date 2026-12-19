from pathlib import Path

import pandas as pd
import pytest

from chemdb.clean import normalize_doi, standardize
from chemdb.consensus import build_consensus
from chemdb.pipeline import run_sources
from chemdb.schema import STAGED_COLUMNS, validate
from chemdb.sources import get_source

FIXTURES = Path(__file__).parent / "fixtures"


def staged(**overrides):
    row = {c: "" for c in STAGED_COLUMNS}
    row.update({"source_record_id": "1", "formula_raw": "Li3YCl6", "property": "ionic_conductivity",
                "value_raw": "5e-4", "unit": "S/cm", "temperature_raw": "25", "temperature_unit": "C",
                "doi": "10.1000/x"})
    row.update(overrides)
    return row


def run(rows):
    return standardize(pd.DataFrame(rows, columns=STAGED_COLUMNS), "t")


def test_accepted_row_is_canonical():
    m, r = run([staged(unit="mS/cm", value_raw="0.5")])
    assert r.empty
    validate(m)
    row = m.iloc[0]
    assert row["value"] == pytest.approx(5e-4)
    assert row["log10_value"] == pytest.approx(-3.30103, abs=1e-5)
    assert row["temperature_K"] == pytest.approx(298.15)
    assert bool(row["is_room_temperature"])
    assert row["mobile_ion"] == "Li"  # inferred
    assert row["flags"] == ""


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"formula_raw": "Xx3"}, "formula_parse_error"),
        ({"value_raw": ""}, "missing_value"),
        ({"value_raw": "n.d."}, "unparseable_value"),
        ({"value_raw": "0"}, "nonpositive_value"),
        ({"value_raw": "50"}, "value_out_of_range"),
        ({"unit": "ohm"}, "unknown_unit"),
        ({"temperature_raw": "-300"}, "temperature_out_of_range"),
        ({"property": "band_gap"}, "unknown_property"),
    ],
)
def test_hard_rules_reject(override, reason):
    m, r = run([staged(**override)])
    assert m.empty
    assert r.iloc[0]["reason"] == reason


def test_soft_flags():
    m, _ = run([staged(value_raw="<1e-10", temperature_raw="RT", doi="", formula_raw=" Li3 Y Cl6",
                       mobile_ion="Na")])
    flags = set(m.iloc[0]["flags"].split(";"))
    assert flags == {"censored_upper", "temperature_assumed_rt", "missing_doi", "formula_whitespace_fixed",
                     "mobile_ion_absent"}
    assert m.iloc[0]["censor"] == "<"


def test_formula_alt_fallback():
    m, _ = run([staged(formula_raw="Li3Y??Cl6", formula_alt="Li3YCl6")])
    assert "formula_from_alt_column" in m.iloc[0]["flags"]


def test_exact_duplicates_are_rejected_not_lost():
    m, r = run([staged(source_record_id="1"), staged(source_record_id="2")])
    assert len(m) == 1
    assert r.iloc[0]["reason"] == "exact_duplicate"
    assert "duplicate of 1" in r.iloc[0]["detail"]


def test_record_id_collisions_are_suffixed():
    m, _ = run([staged(source_record_id="1"), staged(source_record_id="1", value_raw="6e-4")])
    assert m["record_id"].is_unique
    assert "source_id_collision" in m.iloc[1]["flags"]


def test_doi_normalization():
    assert normalize_doi("https://doi.org/10.1000/ABC.") == "10.1000/abc"
    assert normalize_doi("doi: 10.1/x") == "10.1/x"
    assert normalize_doi("not a doi") == ""
    assert normalize_doi(float("nan")) == ""


def test_consensus_conflict_and_censoring():
    rows = [
        staged(source_record_id="a", value_raw="1e-3"),
        staged(source_record_id="b", value_raw="1e-5", temperature_raw="22"),
        staged(source_record_id="c", value_raw="<1e-10"),
        staged(source_record_id="d", value_raw="1e-4", temperature_raw="200"),
    ]
    m, _ = run(rows)
    c = build_consensus(m).set_index("temperature_bucket")
    rt = c.loc["RT"]
    assert rt["n_measurements"] == 3
    assert rt["n_dois"] == 1  # all rows cite the same paper
    assert rt["log10_median"] == pytest.approx(-4.0)  # censored value ignored
    assert bool(rt["conflict"])  # spread of 2 orders of magnitude
    assert not bool(rt["censored_only"])
    assert c.loc["473K"]["n_measurements"] == 1


def test_consensus_never_merges_glass_with_crystal():
    m, _ = run([
        staged(source_record_id="g", formula_raw="(Li2S)0.75 (P2S5)0.25", phase_hint="amorphous", value_raw="3e-4"),
        staged(source_record_id="x", formula_raw="Li3PS4", space_group="Pnma", value_raw="3e-7"),
    ])
    assert m["formula_key"].nunique() == 1
    c = build_consensus(m)
    assert sorted(c["phase_state"]) == ["amorphous", "crystalline"]
    assert not c["conflict"].any()


def test_builtin_loaders_on_fixtures():
    sources = [get_source("obelix"), get_source("liion")]
    res = run_sources(sources, FIXTURES, do_fetch=False)
    m, r, c = res.measurements, res.rejects, res.consensus
    validate(m)

    ob = m[m["source"] == "obelix"]
    # t01 contributes 3 properties, jqc/47i/t02 one each; t03 is rejected
    assert len(ob) == 6
    assert set(ob["property"]) == {"ionic_conductivity", "ionic_conductivity_total", "ionic_conductivity_bulk"}
    assert ob.set_index("source_record_id").loc["jqc", "space_group"] == "P-1"
    assert ob.set_index("source_record_id").loc["jqc", "external_ids"] == "icsd:155950;laskowski:3"
    assert ob.set_index("source_record_id").loc["jqc", "structure_ref"] == "obelix:jqc"
    assert (r[r["source"] == "obelix"]["reason"] == "formula_parse_error").sum() == 1

    li = m[m["source"] == "liion"]
    assert len(li) == 5
    reasons = sorted(r[r["source"] == "liion"]["reason"])
    assert reasons == ["exact_duplicate", "nonpositive_value", "temperature_out_of_range", "unparseable_value"]
    glass = li[li["formula_raw"] == "0.75Li2S*0.25P2S5"].iloc[0]
    assert glass["phase_state"] == "amorphous"
    hot = li[li["source_record_id"] == "3"].iloc[0]
    assert hot["temperature_K"] == pytest.approx(573.15) and not hot["is_room_temperature"]

    # LATP appears in both sources at RT and disagrees by >1 order of magnitude
    latp = c[(c["formula"] == "Li1.3Al0.3Ti1.7P3O12") & (c["property"] == "ionic_conductivity")]
    assert len(latp) == 1
    assert latp.iloc[0]["n_sources"] == 2 and bool(latp.iloc[0]["conflict"])
    assert latp.iloc[0]["n_dois"] == 2  # test.2 shared by both sources, plus test.9
    assert "## Rejections by reason" in res.report
