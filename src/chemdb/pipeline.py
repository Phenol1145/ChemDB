"""End-to-end build: fetch → load → standardize → consensus → write."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__
from .clean import REJECT_COLUMNS, standardize
from .consensus import build_consensus
from .report import render_report
from .schema import COLUMNS, validate
from .sources import REGISTRY, Source, fetch, get_source, sha256_file


@dataclass
class BuildResult:
    measurements: pd.DataFrame
    rejects: pd.DataFrame
    consensus: pd.DataFrame
    report: str
    staged_counts: dict[str, int]


def run_sources(sources: list[Source], raw_root: Path, do_fetch: bool = True,
                conflict_threshold: float = 1.0) -> BuildResult:
    measurements, rejects, counts = [], [], {}
    for src in sources:
        if do_fetch:
            fetch(src, raw_root)
        staged = src.loader(src.raw_dir(raw_root))
        counts[src.name] = len(staged)
        m, r = standardize(staged, src.name)
        measurements.append(m)
        rejects.append(r)
    return combine(measurements, rejects, counts, conflict_threshold)


def combine(measurements: list[pd.DataFrame], rejects: list[pd.DataFrame], counts: dict[str, int],
            conflict_threshold: float = 1.0) -> BuildResult:
    m_frames = [m for m in measurements if not m.empty]
    r_frames = [r for r in rejects if not r.empty]
    m = pd.concat(m_frames, ignore_index=True) if m_frames else pd.DataFrame(columns=list(COLUMNS))
    r = pd.concat(r_frames, ignore_index=True) if r_frames else pd.DataFrame(columns=REJECT_COLUMNS)
    validate(m)
    c = build_consensus(m, conflict_threshold=conflict_threshold)
    report = render_report(m, r, c, counts)
    return BuildResult(m, r, c, report, counts)


def write_outputs(result: BuildResult, out_dir: Path, sources: list[Source], raw_root: Path | None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.measurements.to_csv(out_dir / "measurements.csv", index=False)
    result.rejects.to_csv(out_dir / "rejects.csv", index=False)
    result.consensus.to_csv(out_dir / "consensus.csv", index=False)
    (out_dir / "report.md").write_text(result.report + "\n")
    info = {
        "chemdb_version": __version__,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "sources": [],
        "rows": {"measurements": len(result.measurements), "rejects": len(result.rejects),
                 "consensus": len(result.consensus)},
    }
    for src in sources:
        entry = {"name": src.name, "license": src.license, "doi": src.doi, "citation": src.citation,
                 "redistributable": src.redistributable, "files": []}
        if raw_root is not None:
            for rf in src.files:
                p = src.raw_dir(raw_root) / rf.filename
                if p.exists():
                    entry["files"].append({"filename": rf.filename, "url": rf.url, "sha256": sha256_file(p)})
        info["sources"].append(entry)
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def build(source_names: list[str] | None, raw_root: Path, out_dir: Path, do_fetch: bool = True,
          conflict_threshold: float = 1.0) -> BuildResult:
    sources = [get_source(n) for n in (source_names or sorted(REGISTRY))]
    result = run_sources(sources, raw_root, do_fetch=do_fetch, conflict_threshold=conflict_threshold)
    write_outputs(result, out_dir, sources, raw_root)
    return result
