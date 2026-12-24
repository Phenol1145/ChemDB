"""ChemDB v0.2.0 Crystal Structure Layer upstream source registry and connectors."""

from __future__ import annotations

from chemdb.crystal.sources.base import CrystalSource, fetch_crystal_source
from chemdb.crystal.sources.tier1 import TIER1_OPEN_SOURCES, fetch_mc3d_optimade
from chemdb.crystal.sources.tier2_and_local import (
    TIER2_AND_LOCAL_SOURCES,
    fetch_cod_inorganic_sample,
    iter_local_cif_archive,
)

OPEN_MASTER_SOURCES: tuple[str, ...] = (
    "mp2020",
    "alexandria",
    "gnome",
    "wbm",
    "jarvis_dft",
    "mc3d",
    "cod",
)

LOCAL_RESTRICTED_SOURCES: tuple[str, ...] = (
    "oqmd",
    "aflow",
    "icsd_local",
    "pcd_local",
)

CRYSTAL_REGISTRY: dict[str, CrystalSource] = {
    src.name: src for src in (*TIER1_OPEN_SOURCES, *TIER2_AND_LOCAL_SOURCES)
}


def get_crystal_source(name: str) -> CrystalSource:
    """Look up a registered :class:`CrystalSource` by name."""
    try:
        return CRYSTAL_REGISTRY[name]
    except KeyError as exc:
        valid = ", ".join(CRYSTAL_REGISTRY)
        raise KeyError(f"Unknown crystal source {name!r}. Valid sources: {valid}") from exc


__all__ = [
    "CRYSTAL_REGISTRY",
    "LOCAL_RESTRICTED_SOURCES",
    "OPEN_MASTER_SOURCES",
    "CrystalSource",
    "fetch_cod_inorganic_sample",
    "fetch_crystal_source",
    "fetch_mc3d_optimade",
    "get_crystal_source",
    "iter_local_cif_archive",
]
