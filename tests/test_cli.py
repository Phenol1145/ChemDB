import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from chemdb.cli import main
from chemdb.sources import REGISTRY, fetch

FIXTURES = Path(__file__).parent / "fixtures"


def test_sources_command(capsys):
    assert main(["sources"]) == 0
    out = capsys.readouterr().out
    assert "obelix" in out and "liion" in out


def test_build_offline(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURES / "obelix", raw / "obelix")
    shutil.copytree(FIXTURES / "liion", raw / "liion")
    out = tmp_path / "out"
    assert main(["build", "--no-fetch", "--raw-dir", str(raw), "--out-dir", str(out)]) == 0
    for name in ("measurements.csv", "rejects.csv", "consensus.csv", "report.md", "build_info.json"):
        assert (out / name).exists(), name
    info = json.loads((out / "build_info.json").read_text())
    assert {s["name"] for s in info["sources"]} == {"obelix", "liion"}
    assert pd.read_csv(out / "measurements.csv")["record_id"].is_unique


def test_ingest_user_csv(tmp_path):
    out = tmp_path / "user"
    rc = main(["ingest", str(FIXTURES / "user" / "activation.csv"), "--mapping",
               str(FIXTURES / "user" / "activation_mapping.json"), "--name", "lab", "--out-dir", str(out)])
    assert rc == 0
    m = pd.read_csv(out / "measurements.csv")
    r = pd.read_csv(out / "rejects.csv")
    assert set(m["source_record_id"]) == {"A1", "A2"}
    assert m.set_index("source_record_id").loc["A2", "value"] == pytest.approx(0.40006, abs=1e-4)
    assert sorted(r["reason"]) == ["formula_parse_error", "missing_value"]


@pytest.mark.network
@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_fetch_checksums(tmp_path, name):
    paths = fetch(REGISTRY[name], tmp_path)
    assert all(p.stat().st_size > 0 for p in paths)
