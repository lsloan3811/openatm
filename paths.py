"""Data locations (``data/`` next to these modules).

    data/clim/   built site climatologies (<site>_igra.npz, <site>_era5.npz)
    data/igra/   raw IGRA2 station downloads (inputs to ``openatm igra-build``)
    data/merra2/ per-site MERRA-2 monthly columns (inputs to ``openatm merra2-build``)

data/clim/*.npz is in git via Git LFS (run ``git lfs pull`` if the files are
pointers) and in the release wheel; the raw downloads are git-ignored and regenerable.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CLIM_DIR = DATA_DIR / "clim"
IGRA_DIR = DATA_DIR / "igra"
MERRA2_DIR = DATA_DIR / "merra2"


def resolve_climatology(name: str | os.PathLike) -> Path:
    """An existing file path is returned as is. Otherwise a bare name is looked up in
    ``CLIM_DIR``: "spaceport" -> spaceport_igra.npz, "blackrock_era5" -> blackrock_era5.npz."""
    p = Path(name)
    if p.exists():
        return p
    stem = p.name[:-4] if p.name.endswith(".npz") else p.name
    for cand in (CLIM_DIR / f"{stem}.npz", CLIM_DIR / f"{stem}_igra.npz"):
        if cand.exists():
            return cand
    have = sorted(f.stem for f in CLIM_DIR.glob("*.npz")) if CLIM_DIR.exists() else []
    raise FileNotFoundError(f"climatology {str(name)!r} not found as a path or in {CLIM_DIR} "
                            f"(available: {have}); build one with `openatm igra-build --site <site>`")


def list_climatologies() -> list[str]:
    return sorted(f.stem for f in CLIM_DIR.glob("*.npz")) if CLIM_DIR.exists() else []
