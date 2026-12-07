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
2. ``openatm merra2-download --site far``   (-> data/merra2/far/, resumable)
3. ``openatm merra2-build --site far``      (-> data/clim/far_merra2.npz)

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
from .thermo import dewpoint_from_vapor_pressure, vapor_pressure_from_q

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
OPENDAP = "https://opendap.earthdata.nasa.gov/collections/{cid}/granules/{gid}.dap.nc4"
# MERRA-2 collections (version 5.12.4) and their CMR concept ids
PL = dict(short="M2I3NPASM", cid="C1276812879-GES_DISC", times="[0:1:7]")  # 3-hourly, 42 pressure levels
SFC = dict(short="M2I1NXASM", cid="C1276812820-GES_DISC", times="[0:3:21]")  # hourly -> every 3rd hour
PL_VARS = ("H", "T", "U", "V", "QV", "OMEGA")
PL_2D = ("PHIS", "PS")
SFC_VARS = ("T2M", "QV2M", "U10M", "V10M")
NLEV = 42
HOURS = np.arange(0, 24, 3)
# fixed MERRA-2 grid: 0.5 deg latitude from -90, 0.625 deg longitude from -180
LAT0, DLAT, NLAT = -90.0, 0.5, 361
LON0, DLON, NLON = -180.0, 0.625, 576
DEFAULT_TOP_M = 70000.0
DEFAULT_BLEND_KM = (50.0, 60.0)
_FILL = 1e14  # MERRA-2 marks below-ground pressure levels with 1e15


class EarthdataAuthError(RuntimeError):
    pass


# ---------------------------------------------------------------------------- download
_local = threading.local()


def _session():
    import requests

    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()  # trust_env: picks up ~/.netrc or ~/_netrc for urs.earthdata.nasa.gov
        token = os.environ.get("EARTHDATA_TOKEN")
        if token:
            s.headers["Authorization"] = f"Bearer {token}"
        s.headers["User-Agent"] = "openatm/0.1"
        _local.session = s
    return s


def _box(lat, lon):
    """Indices (i0, j0) of the grid cell whose 2x2 corners surround (lat, lon)."""
    i0 = int(np.floor((lat - LAT0) / DLAT))
    j0 = int(np.floor((lon - LON0) / DLON))
    if not (0 <= i0 < NLAT - 1 and 0 <= j0 < NLON - 1):
        raise ValueError(f"site at {lat}, {lon} is outside the supported MERRA-2 range")
    return i0, j0


def granules(collection, year, month, timeout=120):
    """{day: granule id} for one month of a MERRA-2 collection, from the public CMR catalogue.

    The id carries the production stream (MERRA2_100/200/300/400/401), which
    varies by year and was reprocessed for a few months, so it is looked up
    rather than guessed.
    """
    last = calendar.monthrange(year, month)[1]
    params = {"short_name": collection["short"], "version": "5.12.4", "page_size": 100,
              "temporal": f"{year:04d}-{month:02d}-01T00:00:00Z,{year:04d}-{month:02d}-{last:02d}T23:59:59Z"}
    r = _session().get(CMR_GRANULES, params=params, timeout=timeout)
    r.raise_for_status()
    out = {}
    for e in r.json()["feed"]["entry"]:
        m = re.search(r"\.(\d{4})(\d{2})(\d{2})\.nc4$", e["title"])
        if m and int(m[1]) == year and int(m[2]) == month:
            out[int(m[3])] = e["title"]
    return out


def _fetch(collection, gid, ce, retries=5, timeout=180) -> bytes:
    """One OPeNDAP subset (netCDF4 bytes). Thread-safe: HTTP only, no netCDF calls."""
    import requests

    url = OPENDAP.format(cid=collection["cid"], gid=gid.replace(":", "%3A"))
    for attempt in range(retries):
        try:
            r = _session().get(url, params={"dap4.ce": ce}, timeout=timeout)
        except requests.RequestException as err:
            last = err
        else:
            body = r.content
            if r.status_code == 200 and body[:4] == b"\x89HDF":
                return body
            # a 5xx error page is HTML too: only 401/403, or a login page served as 200, mean bad credentials
            if r.status_code in (401, 403) or (r.status_code < 500 and (
                    b"urs.earthdata.nasa.gov" in body[:5000] or b"<html" in body[:200].lower())):
                raise EarthdataAuthError(
                    f"Earthdata login failed (HTTP {r.status_code}) for {url}. Check that ~/_netrc (or ~/.netrc) has "
                    "'machine urs.earthdata.nasa.gov login <user> password <pass>', or EARTHDATA_TOKEN is set, and "
                    "that 'NASA GESDISC DATA ARCHIVE' is approved under Applications -> Authorized Apps "
                    "in your Earthdata profile.")
            last = RuntimeError(f"HTTP {r.status_code}: {body[:300]!r}")
            if r.status_code < 500 and r.status_code != 429:
                break
        time.sleep(min(60, 3 * 2**attempt))
    raise RuntimeError(f"OPeNDAP request failed after {retries} tries: {url}?dap4.ce={ce}") from last


_NC_LOCK = threading.Lock()  # the HDF5 library under netCDF4 is not thread-safe


def _read(body: bytes, names) -> dict:
    """Arrays from an in-memory netCDF4 file (below-ground fill -> NaN)."""
    import netCDF4

    with _NC_LOCK:
        with netCDF4.Dataset(f"mem-{threading.get_ident()}.nc4", memory=body) as ds:
            return {n: _arr(ds, n) for n in names}


def _arr(ds, name):
    a = np.ma.filled(np.ma.asarray(ds.variables[name][:], dtype=float), np.nan)
    return np.where(np.abs(a) > _FILL, np.nan, a)


def _bilinear(a, wy, wx):
    """Interpolate the last two (lat, lon) axes of a 2x2 block to the site."""
    return ((1 - wy) * (1 - wx) * a[..., 0, 0] + (1 - wy) * wx * a[..., 0, 1]
            + wy * (1 - wx) * a[..., 1, 0] + wy * wx * a[..., 1, 1])


def fetch_day(lat, lon, pl_gid, sfc_gid):
    """One day (8 times) of the site column: dict of arrays, already interpolated to (lat, lon)."""
    i0, j0 = _box(lat, lon)
    ij = f"[{i0}:1:{i0 + 1}][{j0}:1:{j0 + 1}]"
    pl_ce = ";".join([f"/{v}{PL['times']}[0:1:{NLEV - 1}]{ij}" for v in PL_VARS]
                     + [f"/{v}{PL['times']}{ij}" for v in PL_2D]
                     + [f"/lat[{i0}:1:{i0 + 1}]", f"/lon[{j0}:1:{j0 + 1}]", f"/lev[0:1:{NLEV - 1}]"])
    sfc_ce = ";".join([f"/{v}{SFC['times']}{ij}" for v in SFC_VARS])
    pl = _read(_fetch(PL, pl_gid, pl_ce), PL_VARS + PL_2D + ("lat", "lon", "lev"))
    sf = _read(_fetch(SFC, sfc_gid, sfc_ce), SFC_VARS)
    lat2, lon2 = pl["lat"], pl["lon"]
    if not (np.allclose(lat2, LAT0 + DLAT * np.array([i0, i0 + 1]))
            and np.allclose(lon2, LON0 + DLON * np.array([j0, j0 + 1]))):
        raise RuntimeError(f"unexpected MERRA-2 grid: lat {lat2}, lon {lon2}")
    wy, wx = (lat - lat2[0]) / (lat2[1] - lat2[0]), (lon - lon2[0]) / (lon2[1] - lon2[0])
    out = {v: _bilinear(pl[v], wy, wx) for v in PL_VARS + PL_2D}
    out.update({v: _bilinear(sf[v], wy, wx) for v in SFC_VARS})
    out["lev"] = pl["lev"]
    if out["T"].shape != (len(HOURS), NLEV) or out["T2M"].shape != (len(HOURS),):
        raise RuntimeError(f"unexpected MERRA-2 subset shapes {out['T'].shape}, {out['T2M'].shape}")
    return out


def download(site, out_dir, years, months=range(1, 13), workers=16, progress=True):
    """Fetch the site column, one ``merra2_YYYY_MM.npz`` per month in ``out_dir``.

    Resumable: finished months are skipped, and a month is written only when
    all its days arrived (a rerun retries the rest).
    """
    os.makedirs(out_dir, exist_ok=True)
    for y in years:
        for m in months:
            path = os.path.join(out_dir, f"merra2_{y}_{m:02d}.npz")
            if os.path.exists(path):
                continue
            pl_g, sf_g = granules(PL, y, m), granules(SFC, y, m)
            days = sorted(set(pl_g) & set(sf_g))
            if not days:
                print(f"MERRA-2 {y}-{m:02d}: no granules listed, skipped", flush=True)
                continue
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=workers) as ex:
                cols = list(ex.map(lambda d: fetch_day(site.lat, site.lon, pl_g[d], sf_g[d]), days))
            times = np.concatenate([np.datetime64(f"{y:04d}-{m:02d}-{d:02d}T00", "h") + HOURS.astype("timedelta64[h]")
                                    for d in days])
            cat = lambda k: np.concatenate([c[k] for c in cols]).astype(np.float32)  # noqa: E731
            tmp = path + ".part.npz"
            np.savez_compressed(
                tmp, times=times.astype("int64"), plev_hpa=cols[0]["lev"], lat=site.lat, lon=site.lon,
                phi=cat("H") * np.float32(G0), T=cat("T"), u=cat("U"), v=cat("V"), q=cat("QV"), omega=cat("OMEGA"),
                phis=cat("PHIS"), sp=cat("PS"), t2m=cat("T2M"), qv2m=cat("QV2M"), u10=cat("U10M"), v10=cat("V10M"),
            )
            os.replace(tmp, path)
            if progress:
                missing = sorted(set(range(1, calendar.monthrange(y, m)[1] + 1)) - set(days))
                print(f"MERRA-2 {y}-{m:02d}: {len(days)} days in {time.time() - t0:.0f} s"
                      + (f" (not listed: {missing})" if missing else ""), flush=True)


# ---------------------------------------------------------------------------- build
def process_month(path, site, alt_grid):
    z = np.load(path)
    times = z["times"].astype("datetime64[h]")
    sp = z["sp"].astype(float)
    d2m = dewpoint_from_vapor_pressure(vapor_pressure_from_q(np.clip(z["qv2m"].astype(float), 1e-7, None), sp))
    A = lambda k: z[k].astype(float)  # noqa: E731
    return process_arrays(times, A("plev_hpa"), A("phi"), A("T"), A("u"), A("v"), A("q"), A("omega"),
                          sp, A("t2m"), d2m, A("u10"), A("v10"), A("phis"), site.lat, alt_grid)


def build_climatology(in_dir, site, alt_grid=None, top_m=DEFAULT_TOP_M, blend_km=DEFAULT_BLEND_KM,
                      progress=True) -> SiteClimatology:
    """Climatology from the monthly files of :func:`download`.

    ``blend_km`` is stored in the climatology and used by :class:`Atmosphere`
    as its default climatology -> MSIS blend (MERRA-2 is used to ~60 km
    rather than the 35-45 km default for sondes / ERA5).
    """
    alt_grid = default_alt_grid(site.elevation_m, top_m) if alt_grid is None else np.asarray(alt_grid)
    # finished months only: not a "...npz.part.npz" being written by a running download
    files = sorted(f for f in glob.glob(os.path.join(in_dir, "merra2_*_*.npz"))
                   if re.fullmatch(r"merra2_\d{4}_\d{2}\.npz", os.path.basename(f)))
    if not files:
        raise FileNotFoundError(f"no merra2_YYYY_MM.npz files in {in_dir}")
    acc, tacc = defaultdict(list), defaultdict(list)
    for k, f in enumerate(files):
        months, hours, prof = process_month(f, site, alt_grid)
        with np.load(f) as z:
            t = z["times"].astype("datetime64[h]")
        for mm in np.unique(months):
            for h in np.unique(hours):
                sel = (months == mm) & (hours == h)
                if sel.any():
                    acc[(int(mm), int(h))].append(prof[sel])
                    tacc[(int(mm), int(h))].append(t[sel])
        if progress and (k + 1) % 24 == 0:
            print(f"  {k + 1}/{len(files)} months processed", flush=True)
    samples = {kk: np.concatenate(v) for kk, v in acc.items()}
    years = sorted({int(os.path.basename(f).split("_")[1]) for f in files})
    with np.load(files[0]) as z0:
        src_lat, src_lon = float(z0["lat"]), float(z0["lon"])
    meta = dict(source="MERRA-2 (GEOS-5.12.4) inst3_3d_asm_Np + inst1_2d_asm_Nx", site=site.name,
                lat=src_lat, lon=src_lon, files=len(files), years=f"{years[0]}-{years[-1]}",
                profiles=int(sum(v.shape[0] for v in samples.values())), blend_km=[float(b) for b in blend_km])
    if abs(src_lat - site.lat) > 0.01 or abs(src_lon - site.lon) > 0.01:
        print(f"  note: data were downloaded for {src_lat}, {src_lon}, site is {site.lat}, {site.lon}", flush=True)
    times = {kk: np.concatenate(v) for kk, v in tacc.items()}
    return SiteClimatology(alt_grid, np.array(sorted({h for _, h in samples})), samples, meta, times)
