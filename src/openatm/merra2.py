"""Site climatology from NASA MERRA-2 (the GEOS-5 reanalysis, GMAO).

Compared with ERA5's pressure levels (to 1 hPa, ~48 km, 4x daily), MERRA-2's
reach 0.1 hPa (~64 km) and come 8x daily, so the climatology carries measured
means and dispersions through the stratopause into the lower mesosphere.
Above ~5 hPa MERRA-2 assimilates Aura MLS temperatures from August 2004;
before that the upper levels have a known discontinuity, hence the default
2005 start.

Steps
-----
1. One-time: a free NASA Earthdata account (https://urs.earthdata.nasa.gov),
   with the "NASA GESDISC DATA ARCHIVE" application approved under
   Applications -> Authorized Apps. Then either put
   ``machine urs.earthdata.nasa.gov login <user> password <pass>`` in
   ``~/.netrc`` (Windows: ``%USERPROFILE%\\_netrc``), or generate a token on
   the Earthdata profile page and set the ``EARTHDATA_TOKEN`` environment variable.
2. ``pip install "openatm[merra2]"`` (requests, netCDF4).
3. ``openatm merra2-download --site far``   (-> data/merra2/far/, resumable)
4. ``openatm merra2-build --site far``      (-> data/clim/far_merra2.npz)

Only the 2x2 grid columns around the pad are fetched (Earthdata Cloud OPeNDAP,
a few kB per day instead of ~1 GB global files) and stored as one small .npz
per month. The profile processing is shared with era5.py.
"""

from __future__ import annotations

import calendar
import glob
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .climatology import SiteClimatology
from .constants import G0
from .era5 import default_alt_grid, process_arrays
from .exceptions import EarthdataAuthError  # noqa: F401  (raised below; re-exported for old imports)
from .thermo import dewpoint_from_vapor_pressure, vapor_pressure_from_q

# ---------------------------------------------------------------------------
# Collections and grid
# ---------------------------------------------------------------------------

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
OPENDAP = "https://opendap.earthdata.nasa.gov/collections/{cid}/granules/{gid}.dap.nc4"
# MERRA-2 collections (version 5.12.4) and their CMR concept ids
PL = dict(short="M2I3NPASM", cid="C1276812879-GES_DISC", times="[0:1:7]")  # 3-hourly, 42 pressure levels
SFC = dict(short="M2I1NXASM", cid="C1276812820-GES_DISC", times="[0:3:21]")  # hourly -> every 3rd hour
PL_VARS = ("H", "T", "U", "V", "QV", "OMEGA")
PL_2D = ("PHIS", "PS")
SFC_VARS = ("T2M", "QV2M", "U10M", "V10M")
NLEV = 42  # pressure levels
HOURS = np.arange(0, 24, 3)
# fixed MERRA-2 grid: 0.5 deg latitude from -90, 0.625 deg longitude from -180
LAT0, DLAT, NLAT = -90.0, 0.5, 361
LON0, DLON, NLON = -180.0, 0.625, 576
DEFAULT_TOP_M = 70000.0
DEFAULT_BLEND_KM = (50.0, 60.0)
_FILL = 1e14  # MERRA-2 marks below-ground pressure levels with 1e15


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

_local = threading.local()
_NC_LOCK = threading.Lock()  # the HDF5 library under netCDF4 is not thread-safe

_AUTH_HELP = (
    "Check that ~/_netrc (or ~/.netrc) has "
    "'machine urs.earthdata.nasa.gov login <user> password <pass>', or EARTHDATA_TOKEN is set, and "
    "that 'NASA GESDISC DATA ARCHIVE' is approved under Applications -> Authorized Apps "
    "in your Earthdata profile."
)


def _session():
    """A per-thread HTTP session with the Earthdata credentials."""
    import requests

    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()  # trust_env: picks up ~/.netrc or ~/_netrc for urs.earthdata.nasa.gov
        token = os.environ.get("EARTHDATA_TOKEN")
        if token:
            session.headers["Authorization"] = f"Bearer {token}"
        session.headers["User-Agent"] = "openatm/0.1"
        _local.session = session
    return session


def _box(lat, lon):
    """Indices (i0, j0) of the grid cell whose 2x2 corners surround (lat, lon)."""
    i0 = int(np.floor((lat - LAT0) / DLAT))
    j0 = int(np.floor((lon - LON0) / DLON))
    if not (0 <= i0 < NLAT - 1 and 0 <= j0 < NLON - 1):
        raise ValueError(f"site at {lat}, {lon} is outside the supported MERRA-2 range")
    return i0, j0


def granules(collection, year, month, timeout=120):
    """``{day: granule id}`` for one month of a MERRA-2 collection, from the public CMR catalogue.

    The id carries the production stream (MERRA2_100/200/300/400/401), which
    varies by year and was reprocessed for a few months, so it is looked up
    rather than guessed.
    """
    last_day = calendar.monthrange(year, month)[1]
    params = {
        "short_name": collection["short"],
        "version": "5.12.4",
        "page_size": 100,
        "temporal": f"{year:04d}-{month:02d}-01T00:00:00Z,{year:04d}-{month:02d}-{last_day:02d}T23:59:59Z",
    }
    response = _session().get(CMR_GRANULES, params=params, timeout=timeout)
    response.raise_for_status()
    by_day = {}
    for entry in response.json()["feed"]["entry"]:
        date = re.search(r"\.(\d{4})(\d{2})(\d{2})\.nc4$", entry["title"])
        if date and int(date[1]) == year and int(date[2]) == month:
            by_day[int(date[3])] = entry["title"]
    return by_day


def _is_auth_failure(status_code, body) -> bool:
    """True for 401/403, or a login page served with a non-5xx status.

    A 5xx error page is HTML too, so it does not count.
    """
    if status_code in (401, 403):
        return True
    looks_like_login = b"urs.earthdata.nasa.gov" in body[:5000] or b"<html" in body[:200].lower()
    return status_code < 500 and looks_like_login


def _fetch(collection, gid, ce, retries=5, timeout=180) -> bytes:
    """One OPeNDAP subset as netCDF4 bytes. Thread-safe: HTTP only, no netCDF calls."""
    import requests

    url = OPENDAP.format(cid=collection["cid"], gid=gid.replace(":", "%3A"))
    for attempt in range(retries):
        try:
            response = _session().get(url, params={"dap4.ce": ce}, timeout=timeout)
        except requests.RequestException as err:
            last_error = err
        else:
            body = response.content
            if response.status_code == 200 and body[:4] == b"\x89HDF":
                return body
            if _is_auth_failure(response.status_code, body):
                raise EarthdataAuthError(f"Earthdata login failed (HTTP {response.status_code}) for {url}. {_AUTH_HELP}")
            last_error = RuntimeError(f"HTTP {response.status_code}: {body[:300]!r}")
            if response.status_code < 500 and response.status_code != 429:
                break
        time.sleep(min(60, 3 * 2**attempt))
    raise RuntimeError(f"OPeNDAP request failed after {retries} tries: {url}?dap4.ce={ce}") from last_error


def _read(body: bytes, names) -> dict:
    """Arrays from an in-memory netCDF4 file (below-ground fill values become NaN)."""
    import netCDF4

    with _NC_LOCK:
        with netCDF4.Dataset(f"mem-{threading.get_ident()}.nc4", memory=body) as ds:
            return {name: _arr(ds, name) for name in names}


def _arr(ds, name):
    values = np.ma.filled(np.ma.asarray(ds.variables[name][:], dtype=float), np.nan)
    return np.where(np.abs(values) > _FILL, np.nan, values)


def _bilinear(a, wy, wx):
    """Interpolate the last two (lat, lon) axes of a 2x2 block to the site."""
    return (
        (1 - wy) * (1 - wx) * a[..., 0, 0]
        + (1 - wy) * wx * a[..., 0, 1]
        + wy * (1 - wx) * a[..., 1, 0]
        + wy * wx * a[..., 1, 1]
    )


def fetch_day(lat, lon, pl_gid, sfc_gid):
    """One day (8 times) of the site column, interpolated to (lat, lon).

    Returns
    -------
    dict
        The MERRA-2 variables (:data:`PL_VARS`, :data:`PL_2D`,
        :data:`SFC_VARS`) and ``lev`` [hPa].
    """
    i0, j0 = _box(lat, lon)
    cell = f"[{i0}:1:{i0 + 1}][{j0}:1:{j0 + 1}]"
    pl_constraints = (
        [f"/{name}{PL['times']}[0:1:{NLEV - 1}]{cell}" for name in PL_VARS]
        + [f"/{name}{PL['times']}{cell}" for name in PL_2D]
        + [f"/lat[{i0}:1:{i0 + 1}]", f"/lon[{j0}:1:{j0 + 1}]", f"/lev[0:1:{NLEV - 1}]"]
    )
    sfc_constraints = [f"/{name}{SFC['times']}{cell}" for name in SFC_VARS]
    pl = _read(_fetch(PL, pl_gid, ";".join(pl_constraints)), PL_VARS + PL_2D + ("lat", "lon", "lev"))
    sf = _read(_fetch(SFC, sfc_gid, ";".join(sfc_constraints)), SFC_VARS)

    cell_lats, cell_lons = pl["lat"], pl["lon"]
    expected_lats = LAT0 + DLAT * np.array([i0, i0 + 1])
    expected_lons = LON0 + DLON * np.array([j0, j0 + 1])
    if not (np.allclose(cell_lats, expected_lats) and np.allclose(cell_lons, expected_lons)):
        raise RuntimeError(f"unexpected MERRA-2 grid: lat {cell_lats}, lon {cell_lons}")
    wy = (lat - cell_lats[0]) / (cell_lats[1] - cell_lats[0])
    wx = (lon - cell_lons[0]) / (cell_lons[1] - cell_lons[0])
    out = {name: _bilinear(pl[name], wy, wx) for name in PL_VARS + PL_2D}
    out.update({name: _bilinear(sf[name], wy, wx) for name in SFC_VARS})
    out["lev"] = pl["lev"]
    if out["T"].shape != (len(HOURS), NLEV) or out["T2M"].shape != (len(HOURS),):
        raise RuntimeError(f"unexpected MERRA-2 subset shapes {out['T'].shape}, {out['T2M'].shape}")
    return out


def download(site, out_dir, years, months=range(1, 13), workers=16, progress=True):
    """Fetch the site column into ``out_dir``, one ``merra2_YYYY_MM.npz`` per month.

    Resumable: finished months are skipped, and a month is written only when
    all its days arrived (a rerun retries the rest).

    Parameters
    ----------
    site:
        The :class:`~openatm.sites.Site`.
    out_dir:
        Download directory.
    years, months:
        The months to fetch.
    workers:
        Parallel requests.
    progress:
        Print one line per month.
    """
    os.makedirs(out_dir, exist_ok=True)
    for year in years:
        for month in months:
            path = os.path.join(out_dir, f"merra2_{year}_{month:02d}.npz")
            if os.path.exists(path):
                continue
            pl_granules, sfc_granules = granules(PL, year, month), granules(SFC, year, month)
            days = sorted(set(pl_granules) & set(sfc_granules))
            if not days:
                print(f"MERRA-2 {year}-{month:02d}: no granules listed, skipped", flush=True)
                continue

            started = time.time()

            def fetch(day):
                return fetch_day(site.lat, site.lon, pl_granules[day], sfc_granules[day])

            with ThreadPoolExecutor(max_workers=workers) as executor:
                columns = list(executor.map(fetch, days))
            times = np.concatenate(
                [np.datetime64(f"{year:04d}-{month:02d}-{day:02d}T00", "h") + HOURS.astype("timedelta64[h]") for day in days]
            )

            def joined(name):
                return np.concatenate([column[name] for column in columns]).astype(np.float32)

            partial = path + ".part.npz"
            np.savez_compressed(
                partial,
                times=times.astype("int64"),
                plev_hpa=columns[0]["lev"],
                lat=site.lat,
                lon=site.lon,
                phi=joined("H") * np.float32(G0),
                T=joined("T"),
                u=joined("U"),
                v=joined("V"),
                q=joined("QV"),
                omega=joined("OMEGA"),
                phis=joined("PHIS"),
                sp=joined("PS"),
                t2m=joined("T2M"),
                qv2m=joined("QV2M"),
                u10=joined("U10M"),
                v10=joined("V10M"),
            )
            os.replace(partial, path)
            if progress:
                missing = sorted(set(range(1, calendar.monthrange(year, month)[1] + 1)) - set(days))
                note = f" (not listed: {missing})" if missing else ""
                print(f"MERRA-2 {year}-{month:02d}: {len(days)} days in {time.time() - started:.0f} s{note}", flush=True)


# ---------------------------------------------------------------------------
# Building the climatology
# ---------------------------------------------------------------------------

def process_month(path, site, alt_grid):
    """Profiles from one monthly file of :func:`download` (see :func:`openatm.era5.process_arrays`)."""
    stored = np.load(path)
    times = stored["times"].astype("datetime64[h]")
    sp = stored["sp"].astype(float)
    qv2m = np.clip(stored["qv2m"].astype(float), 1e-7, None)
    d2m = dewpoint_from_vapor_pressure(vapor_pressure_from_q(qv2m, sp))

    def values(name):
        return stored[name].astype(float)

    return process_arrays(
        times,
        values("plev_hpa"),
        values("phi"),
        values("T"),
        values("u"),
        values("v"),
        values("q"),
        values("omega"),
        sp,
        values("t2m"),
        d2m,
        values("u10"),
        values("v10"),
        values("phis"),
        site.lat,
        alt_grid,
    )


def build_climatology(
    in_dir,
    site,
    alt_grid=None,
    top_m=DEFAULT_TOP_M,
    blend_km=DEFAULT_BLEND_KM,
    progress=True,
) -> SiteClimatology:
    """A site climatology from the monthly files of :func:`download`.

    Parameters
    ----------
    in_dir:
        Directory with ``merra2_YYYY_MM.npz`` files.
    site:
        The :class:`~openatm.sites.Site`.
    alt_grid:
        Altitude grid [m MSL]; default from the pad elevation to ``top_m``.
    top_m:
        Top of the default grid [m].
    blend_km:
        Stored in the climatology and used by :class:`~openatm.Atmosphere` as
        its default climatology-to-MSIS blend (MERRA-2 is used to ~60 km,
        rather than the 35-45 km default for sondes and ERA5).
    progress:
        Print progress.
    """
    alt_grid = default_alt_grid(site.elevation_m, top_m) if alt_grid is None else np.asarray(alt_grid)
    # finished months only: not a "...npz.part.npz" being written by a running download
    files = sorted(
        path
        for path in glob.glob(os.path.join(in_dir, "merra2_*_*.npz"))
        if re.fullmatch(r"merra2_\d{4}_\d{2}\.npz", os.path.basename(path))
    )
    if not files:
        raise FileNotFoundError(f"no merra2_YYYY_MM.npz files in {in_dir}")

    profiles, profile_times = defaultdict(list), defaultdict(list)
    for n_done, path in enumerate(files, start=1):
        months, hours, month_profiles = process_month(path, site, alt_grid)
        with np.load(path) as stored:
            valid_times = stored["times"].astype("datetime64[h]")
        for month in np.unique(months):
            for hour in np.unique(hours):
                in_bin = (months == month) & (hours == hour)
                if in_bin.any():
                    profiles[(int(month), int(hour))].append(month_profiles[in_bin])
                    profile_times[(int(month), int(hour))].append(valid_times[in_bin])
        if progress and n_done % 24 == 0:
            print(f"  {n_done}/{len(files)} months processed", flush=True)

    samples = {key: np.concatenate(values) for key, values in profiles.items()}
    years = sorted({int(os.path.basename(path).split("_")[1]) for path in files})
    with np.load(files[0]) as first:
        data_lat, data_lon = float(first["lat"]), float(first["lon"])
    meta = dict(
        source="MERRA-2 (GEOS-5.12.4) inst3_3d_asm_Np + inst1_2d_asm_Nx",
        site=site.name,
        lat=data_lat,
        lon=data_lon,
        files=len(files),
        years=f"{years[0]}-{years[-1]}",
        profiles=int(sum(values.shape[0] for values in samples.values())),
        blend_km=[float(b) for b in blend_km],
    )
    if abs(data_lat - site.lat) > 0.01 or abs(data_lon - site.lon) > 0.01:
        print(f"  note: data were downloaded for {data_lat}, {data_lon}, site is {site.lat}, {site.lon}", flush=True)
    times = {key: np.concatenate(values) for key, values in profile_times.items()}
    hours = np.array(sorted({hour for _, hour in samples}))
    return SiteClimatology(alt_grid, hours, samples, meta, times)
