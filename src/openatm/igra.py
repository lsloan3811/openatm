"""Radiosonde site climatologies from NOAA IGRA v2 (Integrated Global Radiosonde Archive).

IGRA is public (no account): one zipped text file per station at
https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/
Format: https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-data-format.txt

Compared with reanalysis, sondes are direct measurements with fine vertical
resolution (real wind shear), but they are taken only at 00Z and 12Z, at a
station that may be 100+ km from the pad, and they end at balloon burst
(~30-35 km). Levels without data come out as NaN; the model falls back to its
parametric statistics wherever a variable is missing (e.g. vertical wind,
which sondes do not measure).

    openatm igra-build --site blackrock     # -> data/clim/blackrock_igra.npz
    openatm igra-build --site spaceport     # -> data/clim/spaceport_igra.npz
    openatm igra-build --site far           # Edwards AFB below, Desert Rock / Las Vegas above

The command covers the sites in sites.py. For any other site call
:func:`download` and :func:`build_climatology` (or
:func:`build_spliced_climatology`) with your own ``Site``.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np

from .climatology import CLIM_VARS, SiteClimatology, _complete_up_to, splice_profiles  # noqa: F401
from .constants import G0, R_UNIVERSAL
from .era5 import default_alt_grid
from .geodesy import geometric_from_geopotential, horizontal_distance
from .thermo import (
    moist_molar_mass,
    q_from_vapor_pressure,
    saturation_vapor_pressure,
    vapor_pressure_from_dewpoint,
)

BASE_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/"
R_DRY = R_UNIVERSAL / 0.0289644  # J/(kg K)

_VAR = {name: index for index, name in enumerate(CLIM_VARS)}

# Columns of an IGRA data line: (start, end, scale) for p [Pa], gph [m'],
# T [deg C], rh [%], dewpoint depression [K], direction [deg], speed [m/s]
_LEVEL_COLUMNS = ((9, 15, 1.0), (16, 21, 1.0), (22, 27, 0.1), (28, 33, 0.1), (34, 39, 0.1), (40, 45, 1.0), (46, 51, 0.1))


# ---------------------------------------------------------------------------
# Download and reading
# ---------------------------------------------------------------------------

def igra_id(station: str | int) -> str:
    """The IGRA station id: ``"72489"`` -> ``"USM00072489"`` (US stations); full ids pass through."""
    text = str(station)
    return text if len(text) == 11 else f"USM000{int(text):05d}"


def download(station, out_dir, timeout=300) -> str:
    """Download a station's IGRA file into ``out_dir`` (skipped if present).

    Returns
    -------
    str
        Path of the zipped data file.
    """
    station_id = igra_id(station)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{station_id}-data.txt.zip")
    if not os.path.exists(path):
        partial = path + ".part"
        url = BASE_URL + f"{station_id}-data.txt.zip"
        request = urllib.request.Request(url, headers={"User-Agent": "openatm/0.1"})
        with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        os.replace(partial, path)
    return path


def _open_text(path) -> io.TextIOBase:
    """Open an IGRA file, zipped or not, as text."""
    if str(path).lower().endswith(".zip"):
        archive = zipfile.ZipFile(path)
        return io.TextIOWrapper(archive.open(archive.namelist()[0]), encoding="ascii", errors="replace")
    return open(path, encoding="ascii", errors="replace")


def _val(field, scale=1.0):
    """One fixed-width integer field, scaled; NaN if blank or a missing-value code."""
    field = field.strip()
    if not field:
        return np.nan
    value = int(field)
    return np.nan if value in (-9999, -8888) else value * scale


def _parse_level(line):
    return [_val(line[start:end], scale) for start, end, scale in _LEVEL_COLUMNS]


def read_soundings(path, years=None):
    """Read the soundings of an IGRA file.

    Parameters
    ----------
    path:
        IGRA data file (.txt or .zip).
    years:
        Optional (first, ..., last) year range to keep.

    Yields
    ------
    dict
        ``year``, ``month``, ``day``, ``hour`` (nominal UTC), ``lat``, ``lon``,
        and level arrays ``p`` [Pa], ``gph`` [m'], ``T`` [K], ``rh`` [0-1],
        ``dpd`` [K], ``wdir`` [deg], ``wspd`` [m/s].
    """
    first_year, last_year = (years[0], years[-1]) if years is not None else (-1, 99999)
    with _open_text(path) as fh:
        line = fh.readline()
        while line:
            if not line.startswith("#"):
                line = fh.readline()
                continue
            year = int(line[13:17])
            n_levels = int(line[32:36])
            if not (first_year <= year <= last_year):
                for _ in range(n_levels):
                    fh.readline()
                line = fh.readline()
                continue

            month, day, hour = int(line[18:20]), int(line[21:23]), int(line[24:26])
            release_time = line[27:31].strip()
            lat = int(line[55:62]) / 1e4
            lon = int(line[63:71]) / 1e4
            if hour == 99:  # nominal hour missing: use the release time
                hour = int(release_time[:2]) if release_time and release_time[:2] != "99" else 99

            level_lines = [fh.readline() for _ in range(n_levels)]
            levels = np.array([_parse_level(level) for level in level_lines], dtype=float).reshape(-1, 7)
            yield dict(
                year=year,
                month=month,
                day=day,
                hour=hour,
                lat=lat,
                lon=lon,
                p=levels[:, 0],
                gph=levels[:, 1],
                T=levels[:, 2] + 273.15,
                rh=levels[:, 3] / 100.0,
                dpd=levels[:, 4],
                wdir=levels[:, 5],
                wspd=levels[:, 6],
            )
            line = fh.readline()


# ---------------------------------------------------------------------------
# One sounding on the altitude grid
# ---------------------------------------------------------------------------

def _heights_from_pressure(p, T, q, gph):
    """Geopotential height [m'] at every thermodynamic level.

    Hypsometric integration in ln p, shifted to agree with the reported
    heights (the residual is interpolated in ln p). Returns ``(heights,
    order)`` with the levels sorted by decreasing pressure, or ``(None,
    order)`` if no height was reported.
    """
    order = np.argsort(-p)
    p, T, q, gph = p[order], T[order], q[order], gph[order]
    T_virtual = T * (1 + 0.6078 * np.nan_to_num(q))
    lnp = np.log(p)
    dz = R_DRY * 0.5 * (T_virtual[1:] + T_virtual[:-1]) / G0 * (lnp[:-1] - lnp[1:])
    integrated = np.concatenate([[0.0], np.cumsum(dz)])
    reported = np.isfinite(gph)
    if not reported.any():
        return None, order
    residual = np.interp(-lnp, -lnp[reported], (gph - integrated)[reported])
    return integrated + residual, order


def _interpolate_winds(sounding, out, alt_grid, lat_for_gravity, lnp, z_gp_sorted):
    """Fill the u and v columns of ``out`` from the sounding's wind levels.

    Wind-level heights come from the reported geopotential height, or else
    from the pressure through the thermodynamic profile.
    """
    has_wind = np.isfinite(sounding["wspd"]) & np.isfinite(sounding["wdir"])
    if has_wind.sum() < 3:
        return
    wind_gph = sounding["gph"][has_wind].copy()
    wind_p = sounding["p"][has_wind]
    needs_height = ~np.isfinite(wind_gph) & np.isfinite(wind_p) & (wind_p > 0)
    wind_gph[needs_height] = np.interp(-np.log(wind_p[needs_height]), -lnp, z_gp_sorted)
    has_height = np.isfinite(wind_gph)
    wind_alt = geometric_from_geopotential(wind_gph[has_height] * G0, lat_for_gravity)
    direction = np.radians(sounding["wdir"][has_wind][has_height])
    speed = sounding["wspd"][has_wind][has_height]
    u, v = -speed * np.sin(direction), -speed * np.cos(direction)
    wind_alt, first_index = np.unique(wind_alt, return_index=True)
    u, v = u[first_index], v[first_index]
    if wind_alt.size < 3:
        return
    inside = (alt_grid >= wind_alt[0]) & (alt_grid <= wind_alt[-1])
    out[inside, _VAR["u"]] = np.interp(alt_grid[inside], wind_alt, u)
    out[inside, _VAR["v"]] = np.interp(alt_grid[inside], wind_alt, v)
    # below the lowest wind level (a pad below the station): hold the lowest wind
    below = alt_grid < wind_alt[0]
    out[below, _VAR["u"]] = u[0]
    out[below, _VAR["v"]] = v[0]


def sounding_to_profile(s: dict, alt_grid, lat_for_gravity: float):
    """One sounding interpolated onto ``alt_grid`` [m MSL, geometric].

    Parameters
    ----------
    s:
        A sounding from :func:`read_soundings`.
    alt_grid:
        Altitude grid [m MSL].
    lat_for_gravity:
        Latitude [deg] for converting geopotential to geometric height.

    Returns
    -------
    numpy.ndarray or None
        (nz, nvar) float32 in :data:`CLIM_VARS` order; NaN outside each
        variable's measured range, except that the thermodynamics are
        extrapolated below the lowest level (6.5 K/km lapse, hydrostatic) so a
        pad below the station still gets values. ``None`` if the sounding is
        unusable.
    """
    alt_grid = np.asarray(alt_grid, dtype=float)
    out = np.full((alt_grid.size, len(CLIM_VARS)), np.nan)

    # thermodynamic levels
    is_thermo = np.isfinite(s["p"]) & np.isfinite(s["T"]) & (s["p"] > 0)
    if is_thermo.sum() < 5:
        return None
    p, T = s["p"][is_thermo], s["T"][is_thermo]
    dpd, rh = s["dpd"][is_thermo], s["rh"][is_thermo]
    e_from_rh = np.where(np.isfinite(rh), rh * saturation_vapor_pressure(T), np.nan)
    e = np.where(np.isfinite(dpd), vapor_pressure_from_dewpoint(T - dpd), e_from_rh)
    q = q_from_vapor_pressure(e, p)
    z_gp, order = _heights_from_pressure(p, T, q, s["gph"][is_thermo])
    if z_gp is None:
        return None
    p, T, q = p[order], T[order], q[order]
    z = geometric_from_geopotential(z_gp * G0, lat_for_gravity)
    z_levels, first_index = np.unique(z, return_index=True)
    p, T, q = p[first_index], T[first_index], q[first_index]
    if z_levels.size < 5:
        return None

    # thermodynamics inside the sounding
    lnp = np.log(p)
    inside = (alt_grid >= z_levels[0]) & (alt_grid <= z_levels[-1])
    z_grid = alt_grid[inside]
    T_grid = np.interp(z_grid, z_levels, T)
    lnp_grid = np.interp(z_grid, z_levels, lnp)
    has_q = np.isfinite(q)
    if has_q.sum() >= 2:
        q_grid = np.interp(z_grid, z_levels[has_q], q[has_q], left=np.nan, right=np.nan)
    else:
        q_grid = np.full(z_grid.size, np.nan)
    # sondes lose humidity skill at very low T: treat missing as dry in the stratosphere
    q_grid = np.where(np.isnan(q_grid) & (z_grid > z_levels[0] + 12000), 0.0, q_grid)

    # below the lowest level: a standard lapse rate, hydrostatic
    below = alt_grid < z_levels[0]
    if below.any():
        z_below = alt_grid[below]
        T_below = T[0] - 0.0065 * (z_below - z_levels[0])
        M_bottom = moist_molar_mass(np.nan_to_num(q[0]))
        lnp_below = lnp[0] + (G0 * M_bottom / (R_UNIVERSAL * 0.0065)) * np.log(T_below / T[0])
        z_grid = np.concatenate([z_below, z_grid])
        T_grid = np.concatenate([T_below, T_grid])
        lnp_grid = np.concatenate([lnp_below, lnp_grid])
        q_grid = np.concatenate([np.full(z_below.size, q[0]), q_grid])
        inside = below | inside

    q_dry_if_missing = np.nan_to_num(q_grid)
    lnrho_grid = lnp_grid + np.log(moist_molar_mass(q_dry_if_missing)) - np.log(R_UNIVERSAL * T_grid)
    out[inside, _VAR["T"]] = T_grid
    out[inside, _VAR["lnp"]] = lnp_grid
    out[inside, _VAR["lnrho"]] = lnrho_grid
    out[inside, _VAR["q"]] = q_grid

    _interpolate_winds(s, out, alt_grid, lat_for_gravity, lnp, z_gp[first_index])
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Synoptic binning
# ---------------------------------------------------------------------------

def _synoptic_hour(h):
    """The synoptic hour, 0 or 12 UTC (nearest, circular); ``None`` if unknown."""
    if h is None or h > 23:
        return None
    return 0 if min(h, 24 - h) <= abs(h - 12) else 12


def _synoptic_time(s):
    """``(nominal 00Z/12Z time the sounding is binned to, that UTC hour)``, or ``None``.

    Same binning as :func:`_synoptic_hour`; an evening launch binned to 00Z
    belongs to the next day's 00Z.
    """
    hour = _synoptic_hour(s["hour"])
    if hour is None:
        return None
    try:
        day = np.datetime64(f"{s['year']:04d}-{s['month']:02d}-{s['day']:02d}", "h")
    except ValueError:
        return None
    if hour == 0 and s["hour"] >= 12:
        day += np.timedelta64(24, "h")
    return day + np.timedelta64(hour, "h"), hour


def _station_id(path):
    """The IGRA station id from a data file name."""
    return os.path.basename(str(path)).split("-")[0]


# ---------------------------------------------------------------------------
# Building climatologies
# ---------------------------------------------------------------------------

def build_spliced_climatology(
    lower_path,
    upper_paths,
    site,
    blend_m=(13000.0, 16000.0),
    years=range(1995, 2025),
    alt_grid=None,
    top_m=36000.0,
    progress=True,
) -> SiteClimatology:
    """A site climatology from a nearby station below and a higher-flying one above.

    For a pad whose closest sonde station rarely gets balloons above ~20 km
    (e.g. a military range), while a regular NWS station farther away does.
    Each sounding from ``lower_path`` is paired with the ``upper_paths``
    sounding of the same 00Z/12Z synoptic time (they are read in order and a
    later file wins a tie, so list a station's successor last) and the pair
    is joined with :func:`splice_profiles`. A pair is kept only if the lower
    sounding has T and wind all the way to ``blend_m[1]`` and the upper one
    across the blend band. Because both halves come from the same synoptic
    situation, bootstrap draws stay physically consistent across the join.

    Parameters
    ----------
    lower_path:
        IGRA file of the station near the pad.
    upper_paths:
        IGRA files of the station(s) used above the blend band.
    site:
        The :class:`~openatm.sites.Site`.
    blend_m:
        (bottom, top) of the blend band [m].
    years:
        Years to use.
    alt_grid:
        Altitude grid [m MSL]; default from the pad elevation to ``top_m``.
    top_m:
        Top of the default grid [m].
    progress:
        Print progress.
    """
    years = list(years)
    alt_grid = default_alt_grid(site.elevation_m, top_m) if alt_grid is None else np.asarray(alt_grid)
    band_bottom, band_top = blend_m

    # lower station: soundings complete to the top of the band, one per synoptic time
    lower, n_lower_read, station_position = {}, 0, None
    for s in read_soundings(lower_path, (years[0], years[-1])):
        n_lower_read += 1
        synoptic = _synoptic_time(s)
        if synoptic is None:
            continue
        synoptic_time, synoptic_hour = synoptic
        profile = sounding_to_profile(s, alt_grid, s["lat"])
        if profile is None or not _complete_up_to(profile, alt_grid, band_top):
            continue
        # two launches binned to one synoptic time: keep the one closest to it
        lag = abs((s["hour"] - synoptic_hour + 12) % 24 - 12)
        if synoptic_time not in lower or lag < lower[synoptic_time][3]:
            lower[synoptic_time] = (s["month"], synoptic_hour, profile, lag)
        station_position = (s["lat"], s["lon"])
    if not lower:
        raise ValueError(f"no soundings in {lower_path} reach {band_top / 1e3:.1f} km with T and wind")

    # upper station(s): soundings complete across the band at the same times
    upper, upper_positions = {}, {}
    for path in upper_paths:
        for s in read_soundings(path, (years[0], years[-1])):
            synoptic = _synoptic_time(s)
            if synoptic is None or synoptic[0] not in lower:
                continue
            profile = sounding_to_profile(s, alt_grid, s["lat"])
            if profile is None or not _complete_up_to(profile, alt_grid, band_top, band_bottom):
                continue
            upper[synoptic[0]] = profile
            upper_positions[_station_id(path)] = (s["lat"], s["lon"])
    if progress:
        print(
            f"  {len(lower)} lower soundings reach {band_top / 1e3:.1f} km, "
            f"{len(upper)} of them have an upper partner",
            flush=True,
        )

    spliced, spliced_times = defaultdict(list), defaultdict(list)
    for synoptic_time, (month, hour, profile, _lag) in sorted(lower.items()):
        if synoptic_time in upper:
            spliced[(month, hour)].append(splice_profiles(profile, upper[synoptic_time], alt_grid, site.lat, blend_m))
            spliced_times[(month, hour)].append(synoptic_time)
    if not spliced:
        raise ValueError("no lower/upper sounding pairs")
    samples = {key: np.stack(profiles) for key, profiles in spliced.items()}
    n_used = sum(values.shape[0] for values in samples.values())

    def distance_km(position):
        return round(float(horizontal_distance(site.lat, site.lon, *position)) / 1e3, 1)

    station = _station_id(lower_path)
    meta = dict(
        source=f"IGRA2 {station} spliced to {'/'.join(upper_positions)} above {band_bottom / 1e3:g}-{band_top / 1e3:g} km",
        site=site.name,
        station=station,
        station_lat=station_position[0],
        station_lon=station_position[1],
        station_distance_km=distance_km(station_position),
        upper_stations={
            name: dict(lat=position[0], lon=position[1], distance_km=distance_km(position))
            for name, position in upper_positions.items()
        },
        blend_m=[float(band_bottom), float(band_top)],
        years=f"{years[0]}-{years[-1]}",
        soundings_read=n_lower_read,
        soundings_used=n_used,
    )
    times = {key: np.array(values, dtype="datetime64[h]") for key, values in spliced_times.items()}
    hours = np.array(sorted({hour for _, hour in samples}))
    return SiteClimatology(alt_grid, hours, samples, meta, times)


def build_climatology(
    path,
    site,
    years=range(1995, 2025),
    alt_grid=None,
    min_top_m=15000.0,
    top_m=36000.0,
    progress=True,
) -> SiteClimatology:
    """A site climatology from one IGRA station.

    Parameters
    ----------
    path:
        IGRA data file.
    site:
        The :class:`~openatm.sites.Site`.
    years:
        Years to use.
    alt_grid:
        Altitude grid [m MSL]; default from the pad elevation to ``top_m``.
    min_top_m:
        Soundings whose temperature ends below this altitude [m] are skipped.
    top_m:
        Top of the default grid [m].
    progress:
        Print progress.
    """
    alt_grid = default_alt_grid(site.elevation_m, top_m) if alt_grid is None else np.asarray(alt_grid)
    profiles, profile_times = defaultdict(list), defaultdict(list)
    n_read = n_used = 0
    station_lat = station_lon = None
    for s in read_soundings(path, (years[0], years[-1])):
        n_read += 1
        synoptic = _synoptic_time(s)
        if synoptic is None:
            continue
        synoptic_time, synoptic_hour = synoptic
        profile = sounding_to_profile(s, alt_grid, s["lat"])
        if profile is None:
            continue
        has_T = np.isfinite(profile[:, _VAR["T"]])
        if not has_T.any() or alt_grid[has_T].max() < min_top_m:
            continue
        profiles[(s["month"], synoptic_hour)].append(profile)
        profile_times[(s["month"], synoptic_hour)].append(synoptic_time)
        station_lat, station_lon = s["lat"], s["lon"]
        n_used += 1
        if progress and n_used % 2000 == 0:
            print(f"  {n_used} soundings processed", flush=True)
    if not profiles:
        raise ValueError("no usable soundings")

    samples = {key: np.stack(values) for key, values in profiles.items()}
    station = _station_id(path)
    distance_km = float(horizontal_distance(site.lat, site.lon, station_lat, station_lon)) / 1e3
    meta = dict(
        source=f"IGRA2 {station}",
        site=site.name,
        station=station,
        station_lat=station_lat,
        station_lon=station_lon,
        station_distance_km=round(distance_km, 1),
        years=f"{years[0]}-{years[-1]}",
        soundings_read=n_read,
        soundings_used=n_used,
    )
    times = {key: np.array(values, dtype="datetime64[h]") for key, values in profile_times.items()}
    hours = np.array(sorted({hour for _, hour in samples}))
    return SiteClimatology(alt_grid, hours, samples, meta, times)
