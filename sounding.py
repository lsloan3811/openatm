"""Measured / forecast profile ingestion (radiosondes, rawinsondes, CSV, arrays).

Nearest operational radiosonde to Black Rock: Reno, NV (REV), WMO 72489,
launched 00Z and 12Z. A sonde (or a GFS/HRRR forecast profile) released near
launch time makes the best auxiliary profile.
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

KNOT = 0.514444


def wind_components(speed, direction_from_deg):
    d = np.radians(np.asarray(direction_from_deg, dtype=float))
    s = np.asarray(speed, dtype=float)
    return -s * np.sin(d), -s * np.cos(d)


def hydrostatic_pressure(alt, T, p_ref, alt_ref=None, q=None, lat=0.0):
    """Integrate dp/dz = -rho g from a reference pressure (trapezoid in ln p)."""
    alt = np.asarray(alt, dtype=float)
    T = np.asarray(T, dtype=float)
    M = moist_molar_mass(np.zeros_like(T) if q is None else q)
    k = normal_gravity(lat, alt) * M / (R_UNIVERSAL * T)  # = -dlnp/dz
    lnp = np.concatenate([[0.0], -np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(alt))])
    z0 = alt[0] if alt_ref is None else alt_ref
    lnp_at_ref = np.interp(z0, alt, lnp)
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
    """Build a Profile from whatever a sounding/forecast provides.

    Needs T plus one of (p, rho, p_ref). With only p_ref, pressure is
    integrated hydrostatically from (alt_ref, p_ref).
    Humidity from q, rh (0-1), or dewpoint [K]; winds from (u, v) or speed/dir.
    """
    alt = np.asarray(alt, dtype=float)
    order = np.argsort(alt)
    alt = alt[order]
    _o = lambda a: None if a is None else np.asarray(a, dtype=float)[order]  # noqa: E731
    T, p, rho, u, v, q, rh, dewpoint = map(_o, (T, p, rho, u, v, q, rh, dewpoint))
    wind_speed, wind_dir_from = _o(wind_speed), _o(wind_dir_from)
    if u is None and wind_speed is not None:
        u, v = wind_components(wind_speed, wind_dir_from)
    if u is None:
        u = v = np.full(alt.size, np.nan)
    if p is None and rho is not None and q is None and rh is None and dewpoint is None:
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


def parse_wyoming_text(text: str, lat=0.0, lon=0.0) -> Profile:
    """Parse University of Wyoming TEXT:LIST sounding output (fixed 7-char columns).

    Wind speed is read from ``SPED`` (current format, m/s) or ``SKNT`` (older
    format, knots). Missing winds are interpolated in altitude; missing
    dewpoints are treated as dry.
    """
    m = re.search(r"<pre>(.*?)</pre>", text, re.S | re.I)
    body = m.group(1) if m else text
    lines = body.splitlines()
    dash = [i for i, ln in enumerate(lines) if ln.strip().startswith("-----")]
    if len(dash) < 2:
        raise ValueError("unrecognised Wyoming sounding format")
    header = lines[dash[0] + 1].split()
    units = dict(zip(header, lines[dash[0] + 2].split()))
    rows = []
    for ln in lines[dash[1] + 1 :]:
        if not ln.strip() or ln.strip().startswith("Station") or "<" in ln:
            break
        vals = []
        for j in range(len(header)):
            s = ln[7 * j : 7 * (j + 1)].strip()
            vals.append(float(s) if s else np.nan)
        rows.append(vals)
    a = np.array(rows)
    col = {h: a[:, j] for j, h in enumerate(header)}
    ok = np.isfinite(col["PRES"]) & np.isfinite(col["HGHT"]) & np.isfinite(col["TEMP"])
    alt, idx = np.unique(col["HGHT"][ok], return_index=True)
    g = lambda k: col[k][ok][idx] if k in col else None  # noqa: E731
    T = g("TEMP") + 273.15
    p = g("PRES") * 100.0
    Td = g("DWPT")
    Td = None if Td is None else np.where(np.isfinite(Td), Td + 273.15, np.nan)
    if Td is not None:
        # dewpoint missing at altitude -> assume dry
        e = np.where(np.isfinite(Td), vapor_pressure_from_dewpoint(np.nan_to_num(Td, nan=150.0)), 0.0)
        q = q_from_vapor_pressure(e, p)
    else:
        q = None
    spd, to_mps = g("SKNT"), KNOT
    if spd is None and "SPED" in col:
        if units.get("SPED") != "m/s":
            raise ValueError(f"unexpected wind speed unit {units.get('SPED')!r} in Wyoming sounding")
        spd, to_mps = g("SPED"), 1.0
    drc = g("DRCT")
    u = v = None
    if spd is not None:
        u, v = wind_components(spd * to_mps, drc)
        # fill missing winds by interpolation in altitude
        for arr in (u, v):
            bad = ~np.isfinite(arr)
            if bad.any() and (~bad).sum() >= 2:
                arr[bad] = np.interp(alt[bad], alt[~bad], arr[~bad])
    return from_arrays(alt, T, p=p, u=u, v=v, q=q, lat=lat, lon=lon, source="UWyo sounding")


def fetch_wyoming(station: str | int, time, timeout=30) -> str:
    """Download a sounding from the University of Wyoming archive (needs network).

    ``time`` is a UTC datetime/ISO string for a synoptic hour (00Z/12Z).
    The archive's URL scheme has changed before; if this fails, download the
    TEXT:LIST page manually and pass it to :func:`parse_wyoming_text`.
    """
    from .msis import to_datetime64

    t = str(to_datetime64(time)).replace("T", "%20")
    url = f"https://weather.uwyo.edu/wsgi/sounding?datetime={t}&id={station}&src=UNKNOWN&type=TEXT:LIST"
    req = urllib.request.Request(url, headers={"User-Agent": "openatm/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def load_csv(path, lat=0.0, lon=0.0, **column_map) -> Profile:
    """Load a CSV with a header row. Recognised column names (case-insensitive):
    alt|z [m], T [K], p [Pa], rho, u, v, speed, dir, q, rh [0-1], td [K].
    Use ``column_map`` (e.g. T='temp_K') to rename."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    names = {n.lower(): n for n in data.dtype.names}
    for k, v in column_map.items():
        names[k.lower()] = v
    get = lambda *ks: next((data[names[k]] for k in ks if k in names), None)  # noqa: E731
    return from_arrays(
        get("alt", "z", "alt_m"), get("t"), p=get("p"), rho=get("rho"), u=get("u"), v=get("v"),
        wind_speed=get("speed"), wind_dir_from=get("dir"), q=get("q"), rh=get("rh"), dewpoint=get("td"),
        lat=lat, lon=lon, source=str(path),
    )


__all__ = ["from_arrays", "parse_wyoming_text", "fetch_wyoming", "load_csv", "hydrostatic_pressure", "G0"]
