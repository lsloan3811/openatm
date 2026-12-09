"""Reading measured and forecast profiles: radiosondes, rawinsondes, CSV files and arrays.

The nearest operational radiosonde to Black Rock is Reno, NV (REV, WMO 72489),
launched at 00Z and 12Z. A sonde (or a GFS/HRRR forecast profile) released
near launch time makes the best auxiliary profile.
"""

from __future__ import annotations

import re
import urllib.request

import numpy as np

from .constants import G0, R_UNIVERSAL
from .geodesy import normal_gravity
from .profile import Profile
from .thermo import (
    moist_molar_mass,
    q_from_vapor_pressure,
    saturation_vapor_pressure,
    vapor_pressure_from_dewpoint,
)

KNOT = 0.514444  # m/s


# ---------------------------------------------------------------------------
# Building a profile
# ---------------------------------------------------------------------------

def wind_components(speed, direction_from_deg):
    """East and north wind (u, v) [m/s] from a speed and the direction it blows from [deg]."""
    direction = np.radians(np.asarray(direction_from_deg, dtype=float))
    speed = np.asarray(speed, dtype=float)
    return -speed * np.sin(direction), -speed * np.cos(direction)


def hydrostatic_pressure(alt, T, p_ref, alt_ref=None, q=None, lat=0.0):
    """Pressure from integrating dp/dz = -rho g from a reference pressure.

    Parameters
    ----------
    alt:
        Increasing altitudes [m].
    T:
        Temperature [K] at ``alt``.
    p_ref:
        Pressure [Pa] at ``alt_ref``.
    alt_ref:
        Altitude of ``p_ref`` [m]; default the first altitude.
    q:
        Specific humidity [kg/kg]; default dry.
    lat:
        Latitude [deg] for gravity.

    Returns
    -------
    numpy.ndarray
        Pressure [Pa] at ``alt`` (trapezoid rule in ln p).
    """
    alt = np.asarray(alt, dtype=float)
    T = np.asarray(T, dtype=float)
    M = moist_molar_mass(np.zeros_like(T) if q is None else q)
    dlnp_dz = normal_gravity(lat, alt) * M / (R_UNIVERSAL * T)  # = -d ln p / dz
    lnp = np.concatenate([[0.0], -np.cumsum(0.5 * (dlnp_dz[1:] + dlnp_dz[:-1]) * np.diff(alt))])
    reference_alt = alt[0] if alt_ref is None else alt_ref
    lnp_at_ref = np.interp(reference_alt, alt, lnp)
    return p_ref * np.exp(lnp - lnp_at_ref)


def from_arrays(
    alt,
    T,
    p=None,
    rho=None,
    u=None,
    v=None,
    wind_speed=None,
    wind_dir_from=None,
    q=None,
    rh=None,
    dewpoint=None,
    p_ref=None,
    alt_ref=None,
    lat=0.0,
    lon=0.0,
    source="user",
) -> Profile:
    """A :class:`~openatm.Profile` from whatever a sounding or forecast provides.

    Parameters
    ----------
    alt:
        Altitudes [m MSL], in any order.
    T:
        Temperature [K].
    p, rho, p_ref, alt_ref:
        Pressure [Pa] or density [kg/m^3]; or, with neither, a reference
        pressure ``p_ref`` [Pa] at ``alt_ref`` [m] from which pressure is
        integrated hydrostatically.
    u, v, wind_speed, wind_dir_from:
        Wind as east/north components [m/s], or as a speed [m/s] and the
        direction it blows from [deg]. Without wind the profile's winds are NaN.
    q, rh, dewpoint:
        Humidity as specific humidity [kg/kg], relative humidity (0-1) or
        dewpoint [K]; default dry.
    lat, lon:
        Location [deg].
    source:
        Stored as ``meta["source"]``.
    """
    alt = np.asarray(alt, dtype=float)
    order = np.argsort(alt)
    alt = alt[order]

    def sorted_by_altitude(values):
        return None if values is None else np.asarray(values, dtype=float)[order]

    T, p, rho, u, v, q, rh, dewpoint = map(sorted_by_altitude, (T, p, rho, u, v, q, rh, dewpoint))
    wind_speed = sorted_by_altitude(wind_speed)
    wind_dir_from = sorted_by_altitude(wind_dir_from)

    if u is None and wind_speed is not None:
        u, v = wind_components(wind_speed, wind_dir_from)
    if u is None:
        u = v = np.full(alt.size, np.nan)

    is_dry = q is None and rh is None and dewpoint is None
    if p is None and rho is not None and is_dry:
        p = rho * R_UNIVERSAL * T / moist_molar_mass(np.zeros_like(T))
    if p is None:
        if p_ref is None:
            raise ValueError("need p, rho, or p_ref")
        p = hydrostatic_pressure(alt, T, p_ref, alt_ref, q, lat)

    if q is None:
        if dewpoint is not None:
            q = q_from_vapor_pressure(vapor_pressure_from_dewpoint(dewpoint), p)
        elif rh is not None:
            q = q_from_vapor_pressure(rh * saturation_vapor_pressure(T), p)
        else:
            q = np.zeros(alt.size)
    q = np.nan_to_num(np.clip(q, 0, None))
    M = moist_molar_mass(q)
    if rho is None:
        rho = p * M / (R_UNIVERSAL * T)
    return Profile(alt=alt, T=T, p=p, rho=rho, u=u, v=v, q=q, M=M, lat=lat, lon=lon, meta={"source": source})


# ---------------------------------------------------------------------------
# University of Wyoming soundings
# ---------------------------------------------------------------------------

def _fill_gaps(alt, values):
    """Fill NaNs in ``values`` in place by linear interpolation in altitude."""
    missing = ~np.isfinite(values)
    if missing.any() and (~missing).sum() >= 2:
        values[missing] = np.interp(alt[missing], alt[~missing], values[~missing])


def parse_wyoming_text(text: str, lat=0.0, lon=0.0) -> Profile:
    """Parse University of Wyoming TEXT:LIST sounding output (fixed 7-character columns).

    Wind speed is read from ``SPED`` (current format, m/s) or ``SKNT`` (older
    format, knots). Missing winds are interpolated in altitude; missing
    dewpoints are treated as dry.

    Parameters
    ----------
    text:
        The page (HTML with a ``<pre>`` block) or just the table.
    lat, lon:
        Station location [deg].
    """
    pre_block = re.search(r"<pre>(.*?)</pre>", text, re.S | re.I)
    body = pre_block.group(1) if pre_block else text
    lines = body.splitlines()
    rule_lines = [i for i, line in enumerate(lines) if line.strip().startswith("-----")]
    if len(rule_lines) < 2:
        raise ValueError("unrecognised Wyoming sounding format")
    header = lines[rule_lines[0] + 1].split()
    units = dict(zip(header, lines[rule_lines[0] + 2].split()))

    rows = []
    for line in lines[rule_lines[1] + 1 :]:
        if not line.strip() or line.strip().startswith("Station") or "<" in line:
            break
        row = []
        for j in range(len(header)):
            cell = line[7 * j : 7 * (j + 1)].strip()
            row.append(float(cell) if cell else np.nan)
        rows.append(row)
    table = np.array(rows)
    columns = {name: table[:, j] for j, name in enumerate(header)}

    valid = np.isfinite(columns["PRES"]) & np.isfinite(columns["HGHT"]) & np.isfinite(columns["TEMP"])
    alt, first_index = np.unique(columns["HGHT"][valid], return_index=True)

    def column(name):
        return columns[name][valid][first_index] if name in columns else None

    T = column("TEMP") + 273.15
    p = column("PRES") * 100.0

    dewpoint = column("DWPT")
    q = None
    if dewpoint is not None:
        dewpoint = np.where(np.isfinite(dewpoint), dewpoint + 273.15, np.nan)
        # a dewpoint missing at some altitude: assume dry there
        e = np.where(np.isfinite(dewpoint), vapor_pressure_from_dewpoint(np.nan_to_num(dewpoint, nan=150.0)), 0.0)
        q = q_from_vapor_pressure(e, p)

    speed, to_mps = column("SKNT"), KNOT
    if speed is None and "SPED" in columns:
        if units.get("SPED") != "m/s":
            raise ValueError(f"unexpected wind speed unit {units.get('SPED')!r} in Wyoming sounding")
        speed, to_mps = column("SPED"), 1.0
    direction = column("DRCT")
    u = v = None
    if speed is not None:
        u, v = wind_components(speed * to_mps, direction)
        _fill_gaps(alt, u)
        _fill_gaps(alt, v)
    return from_arrays(alt, T, p=p, u=u, v=v, q=q, lat=lat, lon=lon, source="UWyo sounding")


def fetch_wyoming(station: str | int, time, timeout=30) -> str:
    """Download a sounding from the University of Wyoming archive (needs network).

    The archive's URL scheme has changed before; if this fails, save the
    TEXT:LIST page by hand and pass it to :func:`parse_wyoming_text`.

    Parameters
    ----------
    station:
        WMO station number or identifier, e.g. 72489.
    time:
        UTC datetime or ISO string of a synoptic hour (00Z or 12Z).
    timeout:
        Network timeout [s].

    Returns
    -------
    str
        The page text.
    """
    from .msis import to_datetime64

    timestamp = str(to_datetime64(time)).replace("T", "%20")
    url = f"https://weather.uwyo.edu/wsgi/sounding?datetime={timestamp}&id={station}&src=UNKNOWN&type=TEXT:LIST"
    request = urllib.request.Request(url, headers={"User-Agent": "openatm/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def load_csv(path, lat=0.0, lon=0.0, **column_map) -> Profile:
    """Load a profile from a CSV file with a header row.

    Recognised column names (case-insensitive): ``alt`` or ``z`` [m], ``T``
    [K], ``p`` [Pa], ``rho``, ``u``, ``v``, ``speed``, ``dir``, ``q``, ``rh``
    [0-1], ``td`` [K].

    Parameters
    ----------
    path:
        CSV file.
    lat, lon:
        Location [deg].
    **column_map:
        Renames, e.g. ``T="temp_K"``.
    """
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    names = {name.lower(): name for name in data.dtype.names}
    for key, column_name in column_map.items():
        names[key.lower()] = column_name

    def get(*candidates):
        return next((data[names[key]] for key in candidates if key in names), None)

    return from_arrays(
        get("alt", "z", "alt_m"),
        get("t"),
        p=get("p"),
        rho=get("rho"),
        u=get("u"),
        v=get("v"),
        wind_speed=get("speed"),
        wind_dir_from=get("dir"),
        q=get("q"),
        rh=get("rh"),
        dewpoint=get("td"),
        lat=lat,
        lon=lon,
        source=str(path),
    )


__all__ = ["from_arrays", "parse_wyoming_text", "fetch_wyoming", "load_csv", "hydrostatic_pressure", "G0"]
