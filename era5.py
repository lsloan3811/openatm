"""Build a :class:`SiteClimatology` from ERA5 reanalysis.

Steps
-----
1. One-time: create a free Copernicus CDS account, accept the ERA5 licence,
   and put your key in ``~/.cdsapirc`` (see https://cds.climate.copernicus.eu/how-to-api).
2. ``uv sync --extra era5``  (cdsapi, xarray, netCDF4)
3. ``openatm era5-download --out-dir era5_blackrock --years 1995-2024``
4. ``openatm era5-build --in-dir era5_blackrock --out blackrock_clim.npz``

ERA5 pressure levels reach 1 hPa (~48 km). Above that the model blends to
MSIS. The processing core (:func:`process_arrays`) is pure numpy.
"""

from __future__ import annotations

import glob
import os
from collections import defaultdict

import numpy as np

from .climatology import CLIM_VARS, SiteClimatology
from .constants import G0, R_UNIVERSAL
from .geodesy import geometric_from_geopotential, normal_gravity
from .thermo import moist_molar_mass, q_from_vapor_pressure, vapor_pressure_from_dewpoint

PRESSURE_LEVELS = [
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450,
    500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000,
]
PL_VARS = ["geopotential", "temperature", "u_component_of_wind", "v_component_of_wind",
           "specific_humidity", "vertical_velocity"]
SFC_VARS = ["surface_pressure", "2m_temperature", "2m_dewpoint_temperature",
            "10m_u_component_of_wind", "10m_v_component_of_wind", "geopotential"]


def default_alt_grid(ground_m, top_m=48000.0):
    """50 m spacing in the lowest 3 km, 250 m to 20 km, 500 m above."""
    g = float(ground_m)
    a = np.arange(g, g + 3000.0, 50.0)
    b = np.arange(a[-1] + 250.0, 20000.0, 250.0)
    c = np.arange(max(b[-1], a[-1]) + 500.0, top_m + 1, 500.0)
    return np.concatenate([a, b, c])


# ---------------------------------------------------------------------------- download
def download(site, out_dir, years, months=range(1, 13), hours=(0, 6, 12, 18), pad_deg=0.25):
    """Download ERA5 pressure-level and single-level data around ``site``."""
    import cdsapi  # optional dependency

    os.makedirs(out_dir, exist_ok=True)
    c = cdsapi.Client()
    area = [site.lat + pad_deg, site.lon - pad_deg, site.lat - pad_deg, site.lon + pad_deg]
    common = {
        "product_type": ["reanalysis"],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in hours],
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    for y in years:
        for m in months:
            pl = os.path.join(out_dir, f"pl_{y}_{m:02d}.nc")
            sf = os.path.join(out_dir, f"sfc_{y}_{m:02d}.nc")
            if not os.path.exists(pl):
                print(f"ERA5 pressure levels {y}-{m:02d}", flush=True)
                _retrieve_split(
                    c, "reanalysis-era5-pressure-levels",
                    {**common, "variable": PL_VARS, "pressure_level": [str(p) for p in PRESSURE_LEVELS],
                     "year": [str(y)], "month": [f"{m:02d}"]},
                    pl,
                )
            if not os.path.exists(sf):
                print(f"ERA5 single levels   {y}-{m:02d}", flush=True)
                _retrieve_split(
                    c, "reanalysis-era5-single-levels",
                    {**common, "variable": SFC_VARS, "year": [str(y)], "month": [f"{m:02d}"]},
                    sf,
                )


def _is_too_large(err) -> bool:
    msg = str(err).lower()
    return "cost limits" in msg or "too large" in msg


def _retrieve_split(client, dataset, request, path, depth=0):
    """Retrieve ``request`` to ``path``; if the CDS rejects it as too large,
    split it (by variable first, then by day ranges), fetch the parts and merge.

    Writes to a temporary name and renames at the end, so an interrupted run
    never leaves a partial file that a restart would mistake for complete.
    """
    tmp = path + ".part"
    try:
        client.retrieve(dataset, request, tmp)
        os.replace(tmp, path)
        return
    except Exception as err:  # noqa: BLE001 - cdsapi raises requests.HTTPError
        if os.path.exists(tmp):
            os.remove(tmp)
        if not _is_too_large(err) or depth > 6:
            raise
    if len(request["variable"]) > 1:
        key = "variable"
    elif len(request["day"]) > 1:
        key = "day"
    else:
        raise RuntimeError(f"single-variable, single-day request still too large: {request}")
    vals = request[key]
    halves = [vals[: len(vals) // 2], vals[len(vals) // 2:]]
    parts = []
    for i, h in enumerate(halves):
        p = f"{path}.s{depth}{i}.nc"
        _retrieve_split(client, dataset, {**request, key: h}, p, depth + 1)
        parts.append(p)
    _merge_netcdf(parts, path)


def _merge_netcdf(parts, path):
    import xarray as xr

    dss = [xr.open_dataset(p) for p in parts]
    try:
        merged = xr.merge(dss, compat="no_conflicts", join="outer").load()
    finally:
        for d in dss:
            d.close()
    tmp = path + ".part"
    merged.to_netcdf(tmp)
    os.replace(tmp, path)
    for p in parts:
        os.remove(p)


# ---------------------------------------------------------------------------- core
def process_arrays(
    times,  # (nt,) datetime64
    plev_hpa,  # (nl,)
    phi,  # (nt, nl) geopotential m2/s2
    T,  # (nt, nl) K
    u,
    v,
    q,  # (nt, nl) kg/kg
    omega,  # (nt, nl) Pa/s
    sp,  # (nt,) Pa
    t2m,
    d2m,
    u10,
    v10,
    phi_sfc,  # scalar or (nt,) surface geopotential
    lat: float,
    alt_grid,  # (nz,) m
):
    """Convert single-column ERA5 data to profiles on ``alt_grid``.

    Returns (months (nt,), hours (nt,), profiles (nt, nz, nvar) in CLIM_VARS order).
    Grid points below the ERA5 surface are extrapolated with a 6.5 K/km lapse and
    hydrostatic pressure; points above the top level are NaN.
    """
    alt_grid = np.asarray(alt_grid, dtype=float)
    plev = np.asarray(plev_hpa, dtype=float) * 100.0
    nt = len(times)
    nz = alt_grid.size
    out = np.full((nt, nz, len(CLIM_VARS)), np.nan, dtype=np.float32)

    z_lev = geometric_from_geopotential(np.asarray(phi, dtype=float), lat)
    z_sfc_all = geometric_from_geopotential(np.broadcast_to(np.asarray(phi_sfc, dtype=float), (nt,)), lat)
    q_sfc_all = q_from_vapor_pressure(vapor_pressure_from_dewpoint(d2m), sp)

    for i in range(nt):
        # levels above the ground; MERRA-2 also leaves below-ground levels undefined (NaN)
        above = (plev < sp[i]) & np.isfinite(phi[i]) & np.isfinite(T[i]) & np.isfinite(u[i]) & np.isfinite(v[i])
        zl = z_lev[i, above]
        order = np.argsort(zl)
        zl = zl[order]
        Tl = T[i, above][order]
        ql = np.clip(np.nan_to_num(q[i, above][order]), 0, None)
        ul, vl = u[i, above][order], v[i, above][order]
        pl = plev[above][order]
        rhol = pl * moist_molar_mass(ql) / (R_UNIVERSAL * Tl)
        wl = -np.nan_to_num(omega[i, above][order]) / (rhol * normal_gravity(lat, zl))

        zs = z_sfc_all[i]
        Ts, qs = t2m[i], q_sfc_all[i]
        keep = zl > zs + 10.0
        zcol = np.concatenate([[zs + 2.0], zl[keep]])
        Tcol = np.concatenate([[Ts], Tl[keep]])
        qcol = np.concatenate([[qs], ql[keep]])
        pcol = np.concatenate([[sp[i]], pl[keep]])
        ucol = np.concatenate([[u10[i]], ul[keep]])
        vcol = np.concatenate([[v10[i]], vl[keep]])
        wcol = np.concatenate([[0.0], wl[keep]])

        inside = (alt_grid >= zcol[0]) & (alt_grid <= zcol[-1])
        zg = alt_grid[inside]
        Tg = np.interp(zg, zcol, Tcol)
        lnpg = np.interp(zg, zcol, np.log(pcol))
        qg = np.interp(zg, zcol, qcol)
        ug, vg, wg = (np.interp(zg, zcol, c) for c in (ucol, vcol, wcol))

        below = alt_grid < zcol[0]
        zb = alt_grid[below]
        if zb.size:
            dz = zb - zcol[0]  # negative
            Tb = Tcol[0] - 0.0065 * dz
            M0 = moist_molar_mass(qcol[0])
            lnpb = np.log(pcol[0]) + (G0 * M0 / (R_UNIVERSAL * 0.0065)) * np.log(Tb / Tcol[0])
            zg = np.concatenate([zb, zg])
            Tg = np.concatenate([Tb, Tg])
            lnpg = np.concatenate([lnpb, lnpg])
            qg = np.concatenate([np.full(zb.size, qcol[0]), qg])
            ug = np.concatenate([np.full(zb.size, ucol[0]), ug])
            vg = np.concatenate([np.full(zb.size, vcol[0]), vg])
            wg = np.concatenate([np.zeros(zb.size), wg])
        sel = below | inside
        lnrhog = lnpg + np.log(moist_molar_mass(qg)) - np.log(R_UNIVERSAL * Tg)
        out[i, sel] = np.column_stack([Tg, lnpg, lnrhog, ug, vg, wg, qg])

    t = np.asarray(times).astype("datetime64[h]")
    months = (t.astype("datetime64[M]").astype(int) % 12) + 1
    hours = (t - t.astype("datetime64[D]")).astype(int)
    return months, hours, out


def _pick(ds, names):
    for n in names:
        if n in ds.variables or n in ds.dims:
            return n
    raise KeyError(f"none of {names} in dataset")


def process_files(pl_path, sfc_path, site, alt_grid):
    """(months, hours, profiles, times) for one pair of downloaded ERA5 files."""
    import xarray as xr

    with xr.open_dataset(pl_path) as pl, xr.open_dataset(sfc_path) as sf:
        tdim = _pick(pl, ["valid_time", "time"])
        ldim = _pick(pl, ["pressure_level", "level", "isobaricInhPa"])
        kw = dict(latitude=site.lat, longitude=site.lon % 360 if pl.longitude.max() > 180 else site.lon)
        pl = pl.interp(**kw)
        sf = sf.interp(**kw)
        stdim = _pick(sf, ["valid_time", "time"])
        sf = sf.sel({stdim: pl[tdim].values})
        pl = pl.transpose(tdim, ldim)
        A = lambda ds, k: np.asarray(ds[k].values, dtype=float)  # noqa: E731
        times = pl[tdim].values
        return (*process_arrays(
            times, A(pl, ldim), A(pl, "z"), A(pl, "t"), A(pl, "u"), A(pl, "v"), A(pl, "q"), A(pl, "w"),
            A(sf, "sp"), A(sf, "t2m"), A(sf, "d2m"), A(sf, "u10"), A(sf, "v10"), A(sf, "z"), site.lat, alt_grid,
        ), np.asarray(times).astype("datetime64[h]"))


def build_climatology(in_dir, site, alt_grid=None, source="ERA5") -> SiteClimatology:
    alt_grid = default_alt_grid(site.elevation_m) if alt_grid is None else np.asarray(alt_grid)
    acc, tacc = defaultdict(list), defaultdict(list)
    files = sorted(glob.glob(os.path.join(in_dir, "pl_*.nc")))
    if not files:
        raise FileNotFoundError(f"no pl_*.nc files in {in_dir}")
    for pl in files:
        sfc = pl.replace(os.sep + "pl_", os.sep + "sfc_").replace("/pl_", "/sfc_")
        months, hours, prof, t = process_files(pl, sfc, site, alt_grid)
        for m in np.unique(months):
            for h in np.unique(hours):
                sel = (months == m) & (hours == h)
                if sel.any():
                    acc[(int(m), int(h))].append(prof[sel])
                    tacc[(int(m), int(h))].append(t[sel])
    samples = {k: np.concatenate(v) for k, v in acc.items()}
    hours = np.array(sorted({h for _, h in samples}))
    meta = dict(source=source, site=site.name, lat=site.lat, lon=site.lon, files=len(files))
    times = {k: np.concatenate(v) for k, v in tacc.items()}
    return SiteClimatology(alt_grid, hours, samples, meta, times)
