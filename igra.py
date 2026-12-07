"""Radiosonde site climatology from NOAA IGRA v2 (Integrated Global Radiosonde Archive).

IGRA is public (no account): one zipped text file per station at
https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/
Format: https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-data-format.txt

Compared with ERA5, sondes are direct measurements with fine vertical
resolution (real wind shear), but are taken only at 00Z/12Z, at a station
that may be 100+ km from the pad, and end at balloon burst (~30-35 km).
Levels without any data come out as NaN; the model falls back to its
parametric statistics wherever a variable is missing (e.g. vertical wind,
which sondes do not measure).

    openatm igra-build --site blackrock     # -> data/clim/blackrock_igra.npz
    openatm igra-build --site spaceport     # -> data/clim/spaceport_igra.npz
    openatm igra-build --site far           # Edwards AFB below, Desert Rock / Las Vegas above

The command covers the sites in sites.py. For any other site call
:func:`download` and :func:`build_climatology` (or :func:`build_spliced_climatology`)
with your own ``Site``.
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
R_DRY = R_UNIVERSAL / 0.0289644


def igra_id(station: str | int) -> str:
    """'72489' -> 'USM00072489' (US stations); full IGRA ids pass through."""
    s = str(station)
    return s if len(s) == 11 else f"USM000{int(s):05d}"


def download(station, out_dir, timeout=300) -> str:
    sid = igra_id(station)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{sid}-data.txt.zip")
    if not os.path.exists(path):
        tmp = path + ".part"
        req = urllib.request.Request(BASE_URL + f"{sid}-data.txt.zip", headers={"User-Agent": "openatm/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, path)
    return path


def _open_text(path) -> io.TextIOBase:
    if str(path).lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        return io.TextIOWrapper(z.open(z.namelist()[0]), encoding="ascii", errors="replace")
    return open(path, encoding="ascii", errors="replace")


def _val(s, scale=1.0):
    s = s.strip()
    if not s:
        return np.nan
    v = int(s)
    return np.nan if v in (-9999, -8888) else v * scale


def read_soundings(path, years=None):
    """Yield dicts: time (datetime64[m]), hour (nominal UTC), lat, lon, and level
    arrays p [Pa], gph [m'], T [K], rh [0-1], dpd [K], wdir [deg], wspd [m/s]."""
    y0, y1 = (years[0], years[-1]) if years is not None else (-1, 99999)
    with _open_text(path) as fh:
        line = fh.readline()
        while line:
            if not line.startswith("#"):
                line = fh.readline()
                continue
            year = int(line[13:17])
            n = int(line[32:36])
            if not (y0 <= year <= y1):
                for _ in range(n):
                    fh.readline()
                line = fh.readline()
                continue
            month, day, hour = int(line[18:20]), int(line[21:23]), int(line[24:26])
            rel = line[27:31].strip()
            lat = int(line[55:62]) / 1e4
            lon = int(line[63:71]) / 1e4
            if hour == 99:  # nominal hour missing: use the release time
                hh = int(rel[:2]) if rel and rel[:2] != "99" else 99
                hour = hh
            lv = [fh.readline() for _ in range(n)]
            arr = np.array(
                [[_val(ln[9:15]), _val(ln[16:21]), _val(ln[22:27], 0.1), _val(ln[28:33], 0.1),
                  _val(ln[34:39], 0.1), _val(ln[40:45]), _val(ln[46:51], 0.1)] for ln in lv],
                dtype=float,
            ).reshape(-1, 7)
            yield dict(
                year=year, month=month, day=day, hour=hour, lat=lat, lon=lon,
                p=arr[:, 0], gph=arr[:, 1], T=arr[:, 2] + 273.15, rh=arr[:, 3] / 100.0, dpd=arr[:, 4],
                wdir=arr[:, 5], wspd=arr[:, 6],
            )
            line = fh.readline()


def _heights_from_pressure(p, T, q, gph):
    """Geopotential height at every thermo level: hypsometric integration in ln p,
    shifted to agree with the reported heights (residual interpolated in ln p)."""
    order = np.argsort(-p)
    p, T, q, gph = p[order], T[order], q[order], gph[order]
    Tv = T * (1 + 0.6078 * np.nan_to_num(q))
    lnp = np.log(p)
    dz = R_DRY * 0.5 * (Tv[1:] + Tv[:-1]) / G0 * (lnp[:-1] - lnp[1:])
    zh = np.concatenate([[0.0], np.cumsum(dz)])
    known = np.isfinite(gph)
    if not known.any():
        return None, order
    resid = np.interp(-lnp, -lnp[known], (gph - zh)[known])
    return zh + resid, order


def sounding_to_profile(s: dict, alt_grid, lat_for_gravity: float):
    """Interpolate one sounding onto ``alt_grid`` (m MSL, geometric).

    Returns (nz, nvar) in CLIM_VARS order; NaN outside each variable's
    measured range, except that thermodynamics are extrapolated below the
    lowest level (6.5 K/km lapse, hydrostatic) so a pad below the station
    still gets values. Returns None if the sounding is unusable.
    """
    alt_grid = np.asarray(alt_grid, dtype=float)
    nz = alt_grid.size
    out = np.full((nz, len(CLIM_VARS)), np.nan)

    th = np.isfinite(s["p"]) & np.isfinite(s["T"]) & (s["p"] > 0)
    if th.sum() < 5:
        return None
    p, T = s["p"][th], s["T"][th]
    dpd, rh = s["dpd"][th], s["rh"][th]
    e = np.where(np.isfinite(dpd), vapor_pressure_from_dewpoint(T - dpd),
                 np.where(np.isfinite(rh), rh * saturation_vapor_pressure(T), np.nan))
    q = q_from_vapor_pressure(e, p)
    z_gp, order = _heights_from_pressure(p, T, q, s["gph"][th])
    if z_gp is None:
        return None
    p, T, q = p[order], T[order], q[order]
    z = geometric_from_geopotential(z_gp * G0, lat_for_gravity)
    zs, idx = np.unique(z, return_index=True)
    p, T, q = p[idx], T[idx], q[idx]
    if zs.size < 5:
        return None

    lnp = np.log(p)
    inside = (alt_grid >= zs[0]) & (alt_grid <= zs[-1])
    zg = alt_grid[inside]
    Tg = np.interp(zg, zs, T)
    lnpg = np.interp(zg, zs, lnp)
    qok = np.isfinite(q)
    qg = np.interp(zg, zs[qok], q[qok], left=np.nan, right=np.nan) if qok.sum() >= 2 else np.full(zg.size, np.nan)
    # sondes lose humidity skill at very low T: treat missing as dry in the stratosphere
    qg = np.where(np.isnan(qg) & (zg > zs[0] + 12000), 0.0, qg)

    below = alt_grid < zs[0]
    if below.any():
        zb = alt_grid[below]
        Tb = T[0] - 0.0065 * (zb - zs[0])
        M0 = moist_molar_mass(np.nan_to_num(q[0]))
        lnpb = lnp[0] + (G0 * M0 / (R_UNIVERSAL * 0.0065)) * np.log(Tb / T[0])
        zg = np.concatenate([zb, zg])
        Tg = np.concatenate([Tb, Tg])
        lnpg = np.concatenate([lnpb, lnpg])
        qg = np.concatenate([np.full(zb.size, q[0]), qg])
        inside = below | inside
    qd = np.nan_to_num(qg)
    lnrhog = lnpg + np.log(moist_molar_mass(qd)) - np.log(R_UNIVERSAL * Tg)
    iv = CLIM_VARS.index
    out[inside, iv("T")] = Tg
    out[inside, iv("lnp")] = lnpg
    out[inside, iv("lnrho")] = lnrhog
    out[inside, iv("q")] = qg

    # winds: height from reported GPH, else from pressure via the thermo profile
    wv = np.isfinite(s["wspd"]) & np.isfinite(s["wdir"])
    if wv.sum() >= 3:
        zw_gp = s["gph"][wv].copy()
        pw = s["p"][wv]
        need = ~np.isfinite(zw_gp) & np.isfinite(pw) & (pw > 0)
        zw_gp[need] = np.interp(-np.log(pw[need]), -lnp, z_gp[idx])
        okw = np.isfinite(zw_gp)
        zw = geometric_from_geopotential(zw_gp[okw] * G0, lat_for_gravity)
        d = np.radians(s["wdir"][wv][okw])
        sp = s["wspd"][wv][okw]
        u, v = -sp * np.sin(d), -sp * np.cos(d)
        zw, k = np.unique(zw, return_index=True)
        u, v = u[k], v[k]
        if zw.size >= 3:
            inw = (alt_grid >= zw[0]) & (alt_grid <= zw[-1])
            out[inw, iv("u")] = np.interp(alt_grid[inw], zw, u)
            out[inw, iv("v")] = np.interp(alt_grid[inw], zw, v)
            # below the lowest wind level (pad below station): hold the lowest wind
            bw = alt_grid < zw[0]
            out[bw, iv("u")], out[bw, iv("v")] = u[0], v[0]
    return out.astype(np.float32)


def _synoptic_hour(h):
    """Bin to 0 or 12 UTC (nearest, circular); None if unknown."""
    if h is None or h > 23:
        return None
    return 0 if min(h, 24 - h) <= abs(h - 12) else 12


def _synoptic_time(s):
    """(nominal 00/12Z time the sounding is binned to, that UTC hour), or None.

    Same binning as :func:`_synoptic_hour`; an evening launch binned to 00Z
    belongs to the next day's 00Z.
    """
    h = _synoptic_hour(s["hour"])
    if h is None:
        return None
    try:
        day = np.datetime64(f"{s['year']:04d}-{s['month']:02d}-{s['day']:02d}", "h")
    except ValueError:
        return None
    if h == 0 and s["hour"] >= 12:
        day += np.timedelta64(24, "h")
    return day + np.timedelta64(h, "h"), h


def build_spliced_climatology(lower_path, upper_paths, site, blend_m=(13000.0, 16000.0), years=range(1995, 2025),
                              alt_grid=None, top_m=36000.0, progress=True) -> SiteClimatology:
    """Site climatology from a nearby station below, a higher-flying one above.

    For a pad whose closest sonde station rarely gets balloons above ~20 km
    (e.g. a military range), while a regular NWS station farther away does.
    Each sounding from ``lower_path`` is paired with the ``upper_paths``
    sounding of the same 00/12Z synoptic time (they are read in order and a
    later file wins a tie, so list a station's successor last) and the pair
    is joined with :func:`splice_profiles`. A pair is kept only if the lower
    sounding has T and wind all the way to ``blend_m[1]`` and the upper one
    across the blend band. Because both halves come from the same synoptic
    situation, bootstrap draws stay physically consistent across the join.
    """
    years = list(years)
    alt_grid = default_alt_grid(site.elevation_m, top_m) if alt_grid is None else np.asarray(alt_grid)
    z0, z1 = blend_m

    lower, n_lower_read, st = {}, 0, None
    for s in read_soundings(lower_path, (years[0], years[-1])):
        n_lower_read += 1
        key = _synoptic_time(s)
        if key is None:
            continue
        prof = sounding_to_profile(s, alt_grid, s["lat"])
        if prof is None or not _complete_up_to(prof, alt_grid, z1):
            continue
        # two launches binned to one synoptic time: keep the one closest to it
        lag = abs((s["hour"] - key[1] + 12) % 24 - 12)
        if key[0] not in lower or lag < lower[key[0]][3]:
            lower[key[0]] = (s["month"], key[1], prof, lag)
        st = (s["lat"], s["lon"])
    if not lower:
        raise ValueError(f"no soundings in {lower_path} reach {z1 / 1e3:.1f} km with T and wind")

    upper, up_st = {}, {}
    for path in upper_paths:
        for s in read_soundings(path, (years[0], years[-1])):
            key = _synoptic_time(s)
            if key is None or key[0] not in lower:
                continue
            prof = sounding_to_profile(s, alt_grid, s["lat"])
            if prof is None or not _complete_up_to(prof, alt_grid, z1, z0):
                continue
            upper[key[0]] = prof
            up_st[os.path.basename(str(path)).split("-")[0]] = (s["lat"], s["lon"])
    if progress:
        print(f"  {len(lower)} lower soundings reach {z1 / 1e3:.1f} km, {len(upper)} of them have an upper partner",
              flush=True)

    acc, tacc = defaultdict(list), defaultdict(list)
    for t, (month, h, prof, lag) in sorted(lower.items()):
        if t in upper:
            acc[(month, h)].append(splice_profiles(prof, upper[t], alt_grid, site.lat, blend_m))
            tacc[(month, h)].append(t)
    if not acc:
        raise ValueError("no lower/upper sounding pairs")
    samples = {k: np.stack(v) for k, v in acc.items()}
    n_used = sum(v.shape[0] for v in samples.values())

    km = lambda ll: round(float(horizontal_distance(site.lat, site.lon, *ll)) / 1e3, 1)  # noqa: E731
    sid = os.path.basename(str(lower_path)).split("-")[0]
    meta = dict(
        source=f"IGRA2 {sid} spliced to {'/'.join(up_st)} above {z0 / 1e3:g}-{z1 / 1e3:g} km",
        site=site.name, station=sid, station_lat=st[0], station_lon=st[1], station_distance_km=km(st),
        upper_stations={k: dict(lat=v[0], lon=v[1], distance_km=km(v)) for k, v in up_st.items()},
        blend_m=[float(z0), float(z1)], years=f"{years[0]}-{years[-1]}",
        soundings_read=n_lower_read, soundings_used=n_used,
    )
    times = {k: np.array(v, dtype="datetime64[h]") for k, v in tacc.items()}
    return SiteClimatology(alt_grid, np.array(sorted({h for _, h in samples})), samples, meta, times)


def build_climatology(path, site, years=range(1995, 2025), alt_grid=None, min_top_m=15000.0,
                      top_m=36000.0, progress=True) -> SiteClimatology:
    alt_grid = default_alt_grid(site.elevation_m, top_m) if alt_grid is None else np.asarray(alt_grid)
    acc, tacc = defaultdict(list), defaultdict(list)
    n_read = n_used = 0
    st_lat = st_lon = None
    for s in read_soundings(path, (years[0], years[-1])):
        n_read += 1
        key = _synoptic_time(s)
        if key is None:
            continue
        h = key[1]
        prof = sounding_to_profile(s, alt_grid, s["lat"])
        if prof is None:
            continue
        ok_T = np.isfinite(prof[:, CLIM_VARS.index("T")])
        if not ok_T.any() or alt_grid[ok_T].max() < min_top_m:
            continue
        acc[(s["month"], h)].append(prof)
        tacc[(s["month"], h)].append(key[0])
        st_lat, st_lon = s["lat"], s["lon"]
        n_used += 1
        if progress and n_used % 2000 == 0:
            print(f"  {n_used} soundings processed", flush=True)
    if not acc:
        raise ValueError("no usable soundings")
    samples = {k: np.stack(v) for k, v in acc.items()}
    sid = os.path.basename(str(path)).split("-")[0]
    dist_km = float(horizontal_distance(site.lat, site.lon, st_lat, st_lon)) / 1e3
    meta = dict(source=f"IGRA2 {sid}", site=site.name, station=sid, station_lat=st_lat, station_lon=st_lon,
                station_distance_km=round(dist_km, 1), years=f"{years[0]}-{years[-1]}",
                soundings_read=n_read, soundings_used=n_used)
    times = {k: np.array(v, dtype="datetime64[h]") for k, v in tacc.items()}
    return SiteClimatology(alt_grid, np.array(sorted({h for _, h in samples})), samples, meta, times)
