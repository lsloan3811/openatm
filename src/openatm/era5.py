"""Site climatologies from ERA5 reanalysis.

Steps
-----
1. One-time: create a free Copernicus CDS account, accept the ERA5 licence,
   and put your key in ``~/.cdsapirc`` (see https://cds.climate.copernicus.eu/how-to-api).
2. ``pip install "openatm[era5]"`` (cdsapi, xarray, netCDF4).
3. ``openatm era5-download --out-dir era5_blackrock --years 1995-2024``
4. ``openatm era5-build --in-dir era5_blackrock --out blackrock_clim.npz``

ERA5 pressure levels reach 1 hPa (~48 km); above that the model blends to
MSIS. The processing core (:func:`process_arrays`) is pure numpy and is
shared with :mod:`openatm.merra2`.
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
]  # hPa
PL_VARS = [
    "geopotential",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
    "vertical_velocity",
]
SFC_VARS = [
    "surface_pressure",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "geopotential",
]

_LAPSE_RATE = 0.0065  # K/m, used below the lowest level


def default_alt_grid(ground_m, top_m=48000.0):
    """The default climatology altitude grid [m MSL].

    50 m spacing in the lowest 3 km above ``ground_m``, 250 m up to 20 km and
    500 m above, to ``top_m``.
    """
    ground = float(ground_m)
    lowest = np.arange(ground, ground + 3000.0, 50.0)
    middle = np.arange(lowest[-1] + 250.0, 20000.0, 250.0)
    upper = np.arange(max(middle[-1], lowest[-1]) + 500.0, top_m + 1, 500.0)
    return np.concatenate([lowest, middle, upper])


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download(site, out_dir, years, months=range(1, 13), hours=(0, 6, 12, 18), pad_deg=0.25):
    """Download ERA5 pressure-level and single-level data around ``site``.

    One pair of files per month (``pl_YYYY_MM.nc`` and ``sfc_YYYY_MM.nc``) is
    written to ``out_dir``; existing files are skipped.

    Parameters
    ----------
    site:
        The :class:`~openatm.sites.Site`.
    out_dir:
        Download directory.
    years, months:
        The months to fetch.
    hours:
        UTC hours.
    pad_deg:
        Half-size of the box around the site [deg].
    """
    import cdsapi  # optional dependency

    os.makedirs(out_dir, exist_ok=True)
    client = cdsapi.Client()
    area = [site.lat + pad_deg, site.lon - pad_deg, site.lat - pad_deg, site.lon + pad_deg]
    common = {
        "product_type": ["reanalysis"],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in hours],
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    for year in years:
        for month in months:
            period = {"year": [str(year)], "month": [f"{month:02d}"]}
            pressure_file = os.path.join(out_dir, f"pl_{year}_{month:02d}.nc")
            surface_file = os.path.join(out_dir, f"sfc_{year}_{month:02d}.nc")
            if not os.path.exists(pressure_file):
                print(f"ERA5 pressure levels {year}-{month:02d}", flush=True)
                levels = [str(p) for p in PRESSURE_LEVELS]
                request = {**common, "variable": PL_VARS, "pressure_level": levels, **period}
                _retrieve_split(client, "reanalysis-era5-pressure-levels", request, pressure_file)
            if not os.path.exists(surface_file):
                print(f"ERA5 single levels   {year}-{month:02d}", flush=True)
                request = {**common, "variable": SFC_VARS, **period}
                _retrieve_split(client, "reanalysis-era5-single-levels", request, surface_file)


def _is_too_large(err) -> bool:
    message = str(err).lower()
    return "cost limits" in message or "too large" in message


def _retrieve_split(client, dataset, request, path, depth=0):
    """Retrieve ``request`` to ``path``, splitting it if the CDS rejects it as too large.

    The request is split by variable first, then by day ranges; the parts are
    fetched and merged. Downloads go to a temporary name that is renamed at
    the end, so an interrupted run never leaves a partial file that a restart
    would mistake for a complete one.
    """
    partial = path + ".part"
    try:
        client.retrieve(dataset, request, partial)
        os.replace(partial, path)
        return
    except Exception as err:  # noqa: BLE001 - cdsapi raises requests.HTTPError
        if os.path.exists(partial):
            os.remove(partial)
        if not _is_too_large(err) or depth > 6:
            raise

    if len(request["variable"]) > 1:
        split_key = "variable"
    elif len(request["day"]) > 1:
        split_key = "day"
    else:
        raise RuntimeError(f"single-variable, single-day request still too large: {request}")
    values = request[split_key]
    halves = [values[: len(values) // 2], values[len(values) // 2 :]]
    parts = []
    for i, half in enumerate(halves):
        part_path = f"{path}.s{depth}{i}.nc"
        _retrieve_split(client, dataset, {**request, split_key: half}, part_path, depth + 1)
        parts.append(part_path)
    _merge_netcdf(parts, path)


def _merge_netcdf(parts, path):
    """Merge NetCDF files into ``path`` and delete the parts."""
    import xarray as xr

    datasets = [xr.open_dataset(part) for part in parts]
    try:
        merged = xr.merge(datasets, compat="no_conflicts", join="outer").load()
    finally:
        for dataset in datasets:
            dataset.close()
    partial = path + ".part"
    merged.to_netcdf(partial)
    os.replace(partial, path)
    for part in parts:
        os.remove(part)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def process_arrays(
    times,
    plev_hpa,
    phi,
    T,
    u,
    v,
    q,
    omega,
    sp,
    t2m,
    d2m,
    u10,
    v10,
    phi_sfc,
    lat: float,
    alt_grid,
):
    """Convert single-column reanalysis data to profiles on ``alt_grid``.

    Grid points below the reanalysis surface are extrapolated with a 6.5 K/km
    lapse rate and hydrostatic pressure; points above the top level are NaN.
    Levels that are NaN (e.g. MERRA-2 below the ground) are skipped.

    Parameters
    ----------
    times:
        (nt,) datetime64 valid times.
    plev_hpa:
        (nl,) pressure levels [hPa].
    phi:
        (nt, nl) geopotential [m^2/s^2].
    T, u, v, q, omega:
        (nt, nl) temperature [K], east and north wind [m/s], specific humidity
        [kg/kg] and pressure vertical velocity [Pa/s].
    sp, t2m, d2m, u10, v10:
        (nt,) surface pressure [Pa], 2 m temperature and dewpoint [K], and
        10 m wind [m/s].
    phi_sfc:
        Surface geopotential [m^2/s^2], scalar or (nt,).
    lat:
        Latitude [deg].
    alt_grid:
        (nz,) altitude grid [m MSL].

    Returns
    -------
    tuple
        ``(months (nt,), hours (nt,), profiles (nt, nz, nvar))`` with the
        variables in :data:`CLIM_VARS` order.
    """
    alt_grid = np.asarray(alt_grid, dtype=float)
    plev = np.asarray(plev_hpa, dtype=float) * 100.0
    nt = len(times)
    out = np.full((nt, alt_grid.size, len(CLIM_VARS)), np.nan, dtype=np.float32)

    level_alt = geometric_from_geopotential(np.asarray(phi, dtype=float), lat)
    surface_alt = geometric_from_geopotential(np.broadcast_to(np.asarray(phi_sfc, dtype=float), (nt,)), lat)
    surface_q = q_from_vapor_pressure(vapor_pressure_from_dewpoint(d2m), sp)

    for i in range(nt):
        # levels above the ground (MERRA-2 also leaves below-ground levels undefined: NaN)
        valid = np.isfinite(phi[i]) & np.isfinite(T[i]) & np.isfinite(u[i]) & np.isfinite(v[i])
        above = (plev < sp[i]) & valid
        z_levels = level_alt[i, above]
        order = np.argsort(z_levels)
        z_levels = z_levels[order]
        T_levels = T[i, above][order]
        q_levels = np.clip(np.nan_to_num(q[i, above][order]), 0, None)
        u_levels, v_levels = u[i, above][order], v[i, above][order]
        p_levels = plev[above][order]
        rho_levels = p_levels * moist_molar_mass(q_levels) / (R_UNIVERSAL * T_levels)
        w_levels = -np.nan_to_num(omega[i, above][order]) / (rho_levels * normal_gravity(lat, z_levels))

        # the column: the surface values at 2 m, then the levels more than 10 m above the ground
        ground = surface_alt[i]
        keep = z_levels > ground + 10.0
        z_column = np.concatenate([[ground + 2.0], z_levels[keep]])
        T_column = np.concatenate([[t2m[i]], T_levels[keep]])
        q_column = np.concatenate([[surface_q[i]], q_levels[keep]])
        p_column = np.concatenate([[sp[i]], p_levels[keep]])
        u_column = np.concatenate([[u10[i]], u_levels[keep]])
        v_column = np.concatenate([[v10[i]], v_levels[keep]])
        w_column = np.concatenate([[0.0], w_levels[keep]])

        inside = (alt_grid >= z_column[0]) & (alt_grid <= z_column[-1])
        z_grid = alt_grid[inside]
        T_grid = np.interp(z_grid, z_column, T_column)
        lnp_grid = np.interp(z_grid, z_column, np.log(p_column))
        q_grid = np.interp(z_grid, z_column, q_column)
        u_grid = np.interp(z_grid, z_column, u_column)
        v_grid = np.interp(z_grid, z_column, v_column)
        w_grid = np.interp(z_grid, z_column, w_column)

        below = alt_grid < z_column[0]
        z_below = alt_grid[below]
        if z_below.size:
            dz = z_below - z_column[0]  # negative
            T_below = T_column[0] - _LAPSE_RATE * dz
            M_bottom = moist_molar_mass(q_column[0])
            lnp_below = np.log(p_column[0]) + (G0 * M_bottom / (R_UNIVERSAL * _LAPSE_RATE)) * np.log(
                T_below / T_column[0]
            )
            z_grid = np.concatenate([z_below, z_grid])
            T_grid = np.concatenate([T_below, T_grid])
            lnp_grid = np.concatenate([lnp_below, lnp_grid])
            q_grid = np.concatenate([np.full(z_below.size, q_column[0]), q_grid])
            u_grid = np.concatenate([np.full(z_below.size, u_column[0]), u_grid])
            v_grid = np.concatenate([np.full(z_below.size, v_column[0]), v_grid])
            w_grid = np.concatenate([np.zeros(z_below.size), w_grid])
        filled = below | inside
        lnrho_grid = lnp_grid + np.log(moist_molar_mass(q_grid)) - np.log(R_UNIVERSAL * T_grid)
        out[i, filled] = np.column_stack([T_grid, lnp_grid, lnrho_grid, u_grid, v_grid, w_grid, q_grid])

    valid_times = np.asarray(times).astype("datetime64[h]")
    months = (valid_times.astype("datetime64[M]").astype(int) % 12) + 1
    hours = (valid_times - valid_times.astype("datetime64[D]")).astype(int)
    return months, hours, out


def _pick(ds, names):
    """The first of ``names`` that is a variable or dimension of ``ds``."""
    for name in names:
        if name in ds.variables or name in ds.dims:
            return name
    raise KeyError(f"none of {names} in dataset")


def process_files(pl_path, sfc_path, site, alt_grid):
    """Profiles from one pair of downloaded ERA5 files.

    Returns
    -------
    tuple
        ``(months, hours, profiles, times)`` (see :func:`process_arrays`).
    """
    import xarray as xr

    with xr.open_dataset(pl_path) as pl, xr.open_dataset(sfc_path) as sf:
        time_dim = _pick(pl, ["valid_time", "time"])
        level_dim = _pick(pl, ["pressure_level", "level", "isobaricInhPa"])
        lon = site.lon % 360 if pl.longitude.max() > 180 else site.lon
        pl = pl.interp(latitude=site.lat, longitude=lon)
        sf = sf.interp(latitude=site.lat, longitude=lon)
        surface_time_dim = _pick(sf, ["valid_time", "time"])
        sf = sf.sel({surface_time_dim: pl[time_dim].values})
        pl = pl.transpose(time_dim, level_dim)

        def values(ds, name):
            return np.asarray(ds[name].values, dtype=float)

        times = pl[time_dim].values
        months, hours, profiles = process_arrays(
            times,
            values(pl, level_dim),
            values(pl, "z"),
            values(pl, "t"),
            values(pl, "u"),
            values(pl, "v"),
            values(pl, "q"),
            values(pl, "w"),
            values(sf, "sp"),
            values(sf, "t2m"),
            values(sf, "d2m"),
            values(sf, "u10"),
            values(sf, "v10"),
            values(sf, "z"),
            site.lat,
            alt_grid,
        )
        return months, hours, profiles, np.asarray(times).astype("datetime64[h]")


def build_climatology(in_dir, site, alt_grid=None, source="ERA5") -> SiteClimatology:
    """A site climatology from the ERA5 files downloaded into ``in_dir``.

    Parameters
    ----------
    in_dir:
        Directory with ``pl_*.nc`` and matching ``sfc_*.nc`` files.
    site:
        The :class:`~openatm.sites.Site`.
    alt_grid:
        Altitude grid [m MSL]; default :func:`default_alt_grid`.
    source:
        Stored as ``meta["source"]``.
    """
    alt_grid = default_alt_grid(site.elevation_m) if alt_grid is None else np.asarray(alt_grid)
    profiles, profile_times = defaultdict(list), defaultdict(list)
    files = sorted(glob.glob(os.path.join(in_dir, "pl_*.nc")))
    if not files:
        raise FileNotFoundError(f"no pl_*.nc files in {in_dir}")
    for pressure_file in files:
        surface_file = pressure_file.replace(os.sep + "pl_", os.sep + "sfc_").replace("/pl_", "/sfc_")
        months, hours, month_profiles, valid_times = process_files(pressure_file, surface_file, site, alt_grid)
        for month in np.unique(months):
            for hour in np.unique(hours):
                in_bin = (months == month) & (hours == hour)
                if in_bin.any():
                    profiles[(int(month), int(hour))].append(month_profiles[in_bin])
                    profile_times[(int(month), int(hour))].append(valid_times[in_bin])
    samples = {key: np.concatenate(values) for key, values in profiles.items()}
    bin_hours = np.array(sorted({hour for _, hour in samples}))
    meta = dict(source=source, site=site.name, lat=site.lat, lon=site.lon, files=len(files))
    times = {key: np.concatenate(values) for key, values in profile_times.items()}
    return SiteClimatology(alt_grid, bin_hours, samples, meta, times)
