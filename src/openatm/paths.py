"""Where openatm keeps its data, and how a climatology name becomes a file.

Data directory
--------------
Built climatologies are read from, and new ones written to, one data directory::

    <data>/clim/     built site climatologies (<site>_igra.npz, <site>_merra2.npz, ...)
    <data>/igra/     raw IGRA2 station downloads (inputs to ``openatm igra-build``)
    <data>/merra2/   raw MERRA-2 monthly columns (inputs to ``openatm merra2-build``)

The directory is chosen once, at import:

1. ``$OPENATM_DATA``, if set;
2. the repository's ``data/`` folder, when openatm runs from a source checkout
   (the climatologies are stored there with Git LFS);
3. otherwise a per-user cache folder: ``%LOCALAPPDATA%\\openatm`` on Windows,
   ``~/Library/Caches/openatm`` on macOS, ``$XDG_CACHE_HOME/openatm`` or
   ``~/.cache/openatm`` elsewhere.

Downloads
---------
The pip package holds code only: PyPI does not accept files over 100 MB, and
the climatologies are 14-330 MB each. The published ones (``PUBLISHED``) are
downloaded on first use from the project's GitHub release ``data-v1`` (or from
``$OPENATM_DATA_URL``), checked against their SHA-256 hashes, and kept in
``<data>/clim``. Set ``OPENATM_OFFLINE=1`` to turn downloading off.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .exceptions import ClimatologyNotFoundError, DataDownloadError


def _default_data_dir() -> Path:
    env = os.environ.get("OPENATM_DATA")
    if env:
        return Path(env).expanduser().resolve()
    repo = Path(__file__).resolve().parents[2]  # src/openatm/paths.py -> repository root
    if (repo / "pyproject.toml").is_file() and (repo / "data").is_dir():
        return repo / "data"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "openatm"


DATA_DIR = _default_data_dir()
CLIM_DIR = DATA_DIR / "clim"
IGRA_DIR = DATA_DIR / "igra"
MERRA2_DIR = DATA_DIR / "merra2"

DATA_RELEASE = "data-v1"
DATA_URL = os.environ.get(
    "OPENATM_DATA_URL", f"https://github.com/lsloan3811/openatm/releases/download/{DATA_RELEASE}/"
)

#: Climatologies that can be downloaded: file name -> {"bytes": size, "sha256": hash}.
PUBLISHED: dict[str, dict] = json.loads((Path(__file__).with_name("data_manifest.json")).read_text("utf-8"))

_LFS_POINTER = b"version https://git-lfs"


# ---------------------------------------------------------------------------
# Name lookup
# ---------------------------------------------------------------------------

def _candidates(name: str) -> list[str]:
    """File names a bare climatology name may refer to: "far" -> far.npz, far_igra.npz."""
    stem = name[:-4] if name.endswith(".npz") else name
    return [f"{stem}.npz", f"{stem}_igra.npz"]


def _check_not_lfs_pointer(path: Path) -> Path:
    if path.stat().st_size < 1024:
        with open(path, "rb") as f:
            if f.read(len(_LFS_POINTER)) == _LFS_POINTER:
                raise ClimatologyNotFoundError(
                    f"{path} is a Git LFS pointer, not the data: run `git lfs pull` in the repository, "
                    f"or delete the file and let openatm download it"
                )
    return path


def resolve_climatology(name: str | os.PathLike, download: bool = True) -> Path:
    """Find the file a climatology name refers to, downloading it if needed.

    Parameters
    ----------
    name:
        An existing ``.npz`` path, or a bare name looked up in ``CLIM_DIR``:
        ``"spaceport"`` finds ``spaceport_igra.npz``, ``"far_merra2"`` finds
        ``far_merra2.npz``.
    download:
        If the name is a published climatology that is not on disk yet,
        download it (unless ``OPENATM_OFFLINE`` is set).

    Returns
    -------
    pathlib.Path
        The climatology file.

    Raises
    ------
    ClimatologyNotFoundError
        The name is neither a file, nor in ``CLIM_DIR``, nor published.
    DataDownloadError
        The download failed or the file did not match its published hash.
    """
    p = Path(name)
    if p.is_file():
        return _check_not_lfs_pointer(p)
    candidates = _candidates(p.name)
    for fname in candidates:
        if (CLIM_DIR / fname).is_file():
            return _check_not_lfs_pointer(CLIM_DIR / fname)
    published = [f for f in candidates if f in PUBLISHED]
    if published and download and not os.environ.get("OPENATM_OFFLINE"):
        return download_climatology(published[0])
    if published:
        raise ClimatologyNotFoundError(
            f"climatology {published[0][:-4]!r} is not in {CLIM_DIR} and downloading is off "
            f"(OPENATM_OFFLINE): run `openatm data download {published[0][:-4]}` when online"
        )
    raise ClimatologyNotFoundError(
        f"climatology {str(name)!r} was not found as a path or in {CLIM_DIR}. "
        f"On disk: {list_climatologies()}. Downloadable: {published_climatologies()}. "
        f"Build one with `openatm igra-build --site <site>`."
    )


def list_climatologies() -> list[str]:
    """Names of the climatologies on disk in ``CLIM_DIR``, e.g. ``["far_igra", "far_merra2"]``."""
    return sorted(f.stem for f in CLIM_DIR.glob("*.npz")) if CLIM_DIR.exists() else []


def published_climatologies() -> list[str]:
    """Names of the climatologies that can be downloaded."""
    return sorted(f[:-4] for f in PUBLISHED)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download_climatology(name: str, force: bool = False, quiet: bool = False) -> Path:
    """Download one published climatology into ``CLIM_DIR`` and verify it.

    Parameters
    ----------
    name:
        A published name, with or without ``.npz``: ``"far_igra"``,
        ``"spaceport_merra2"``, or a site name such as ``"far"`` for its
        radiosonde climatology. See :func:`published_climatologies`.
    force:
        Download again even if the file is already there.
    quiet:
        Do not print progress to stderr.

    Returns
    -------
    pathlib.Path
        The downloaded file.
    """
    fname = next((f for f in _candidates(name) if f in PUBLISHED), None)
    if fname is None:
        raise ClimatologyNotFoundError(f"{name!r} is not a published climatology; choose from {published_climatologies()}")
    entry = PUBLISHED[fname]
    dest = CLIM_DIR / fname
    if dest.is_file() and not force and dest.stat().st_size == entry["bytes"]:
        return dest
    CLIM_DIR.mkdir(parents=True, exist_ok=True)
    url = DATA_URL.rstrip("/") + "/" + fname
    part = dest.with_name(dest.name + ".part")
    say = (lambda msg, end="\n": None) if quiet else (lambda msg, end="\n": print(msg, end=end, file=sys.stderr, flush=True))
    say(f"openatm: downloading {fname} ({entry['bytes'] / 1e6:.0f} MB) to {CLIM_DIR}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "openatm"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total, done, shown = entry["bytes"], 0, -1
            for block in iter(lambda: r.read(1 << 20), b""):
                f.write(block)
                done += len(block)
                pct = int(100 * done / total)
                if pct // 10 != shown:
                    shown = pct // 10
                    say(f"\r  {pct:3d}%", end="")
            say("")
    except (urllib.error.URLError, OSError) as e:
        part.unlink(missing_ok=True)
        raise DataDownloadError(
            f"could not download {url}: {e}. Check your connection, set OPENATM_DATA_URL to a mirror, "
            f"or copy {fname} into {CLIM_DIR} yourself"
        ) from e
    digest = _sha256(part)
    if digest != entry["sha256"]:
        part.unlink(missing_ok=True)
        raise DataDownloadError(f"{fname}: SHA-256 {digest} does not match the published {entry['sha256']}")
    os.replace(part, dest)
    return dest


def data_manifest(clim_dir: str | os.PathLike | None = None) -> dict[str, dict]:
    """Size and SHA-256 of every ``.npz`` in ``clim_dir`` (default ``CLIM_DIR``).

    For maintainers: after rebuilding climatologies, write this to
    ``src/openatm/data_manifest.json`` (``openatm data manifest``) and upload the
    files to a new data release.
    """
    d = Path(clim_dir) if clim_dir is not None else CLIM_DIR
    return {f.name: {"bytes": f.stat().st_size, "sha256": _sha256(f)} for f in sorted(d.glob("*.npz"))}
