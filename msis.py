"""NRLMSIS 2.x wrapper (via the open-source ``pymsis`` package) + space weather.

MSIS 2.x spans the ground to the exobase. Below ~70 km it is fit to MERRA-2
reanalysis, so it is a usable (zonal/seasonal) climatology there too, but it
has no orography or site-specific boundary layer: use a site climatology
(ERA5 or radiosonde) or a sounding for the lower atmosphere when you can.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np
from pymsis import msis as _msis

from .constants import K_BOLTZMANN
from .profile import Profile
from .thermo import mixture_properties

SPECIES_ORDER = ("N2", "O2", "O", "He", "H", "Ar", "N", "O_anom", "NO")
_COLS = {"rho": 0, "N2": 1, "O2": 2, "O": 3, "He": 4, "H": 5, "Ar": 6, "N": 7, "O_anom": 8, "NO": 9, "T": 10}


def to_datetime64(t) -> np.datetime64:
    """Accept datetime / ISO string / datetime64 (interpreted as UTC)."""
    if isinstance(t, np.datetime64):
        return t.astype("datetime64[s]")
    if isinstance(t, datetime):
        if t.tzinfo is not None:
            t = t.astimezone(timezone.utc).replace(tzinfo=None)
        return np.datetime64(t, "s")
    s = str(t).strip()
    if s.endswith("Z"):
        s = s[:-1]
    return np.datetime64(s, "s")


@dataclass(frozen=True)
class SpaceWeather:
    """Solar / geomagnetic drivers for the thermosphere.

    f107  : daily 10.7 cm solar flux for the previous day [sfu]
    f107a : 81-day centred average F10.7 [sfu]
    ap    : daily Ap, or the full 7-element MSIS Ap history array
            (daily, 3hr now, 3hr -3h, -6h, -9h, avg -12..-33h, avg -36..-57h)
    """

    f107: float = 150.0
    f107a: float = 150.0
    ap: float | tuple = 15.0

    PRESETS = {
        "low": (70.0, 70.0, 4.0),
        "moderate": (150.0, 150.0, 15.0),
        "high": (250.0, 250.0, 45.0),
        "storm": (250.0, 250.0, 200.0),
    }

    @classmethod
    def preset(cls, name: str) -> "SpaceWeather":
        f, fa, ap = cls.PRESETS[name.lower()]
        return cls(f, fa, ap)

    @classmethod
    def from_date(cls, time) -> "SpaceWeather":
        """Historical indices (pymsis downloads the CelesTrak file on first use)."""
        f107, f107a, ap = _msis.get_f107_ap(np.atleast_1d(to_datetime64(time)))
        return cls(float(f107[0]), float(f107a[0]), tuple(float(x) for x in np.ravel(ap[0])))

    def ap_array(self) -> np.ndarray:
        ap = np.atleast_1d(np.asarray(self.ap, dtype=float))
        return np.full(7, ap[0]) if ap.size == 1 else ap.reshape(7)

    def dispersed(self, rng: np.random.Generator, f107_frac_sigma=0.15, ap_log_sigma=0.7):
        """Random realisation for Monte Carlo (lognormal F10.7 and Ap scatter)."""
        k = np.exp(rng.normal(0.0, f107_frac_sigma))
        kap = np.exp(rng.normal(0.0, ap_log_sigma))
        return replace(self, f107=self.f107 * k, f107a=self.f107a * np.sqrt(k), ap=tuple(self.ap_array() * kap))


def _unpack(out: np.ndarray) -> dict[str, np.ndarray]:
    out = np.asarray(out, dtype=float)
    d = {k: out[..., i] for k, i in _COLS.items()}
    species = {k: np.nan_to_num(d[k]) for k in SPECIES_ORDER}
    M, gamma, ntot = mixture_properties(species)
    d["species"] = species
    d["M"] = M.reshape(d["T"].shape)
    d["gamma"] = gamma.reshape(d["T"].shape)
    d["n"] = ntot.reshape(d["T"].shape)
    d["p"] = d["n"] * K_BOLTZMANN * d["T"]
    return d


def msis_grid(time, lats, lons, alt_m, sw: SpaceWeather = SpaceWeather(), version=2.1):
    """Evaluate on a (lon, lat, alt) grid at one time. Arrays shaped (nlon, nlat, nalt)."""
    lons, lats = np.atleast_1d(lons), np.atleast_1d(lats)
    alts = np.atleast_1d(alt_m) / 1e3
    out = _msis.calculate(
        to_datetime64(time),
        lons,
        lats,
        alts,
        f107s=[sw.f107],
        f107as=[sw.f107a],
        aps=[sw.ap_array()],
        version=version,
    )
    # pymsis squeezes singleton dimensions; restore (nlon, nlat, nalt, nvar)
    return _unpack(np.asarray(out).reshape(lons.size, lats.size, alts.size, -1))


def msis_points(times, lats, lons, alt_m, sw: SpaceWeather = SpaceWeather(), version=2.1):
    """Evaluate along a list of points (e.g. a trajectory). Arrays shaped (n,)."""
    lats = np.atleast_1d(np.asarray(lats, dtype=float))
    n = lats.size
    times = np.atleast_1d(times)
    if times.size == 1:
        times = np.full(n, to_datetime64(times[0]))
    else:
        times = np.array([to_datetime64(t) for t in times])
    lons = np.broadcast_to(np.asarray(lons, dtype=float), (n,))
    alts = np.broadcast_to(np.asarray(alt_m, dtype=float), (n,)) / 1e3
    out = _msis.calculate(
        times,
        lons,
        lats,
        alts,
        f107s=np.full(n, sw.f107),
        f107as=np.full(n, sw.f107a),
        aps=np.tile(sw.ap_array(), (n, 1)),
        version=version,
    )
    return _unpack(out.reshape(n, -1))


def msis_profile(time, lat, lon, alt_m, sw: SpaceWeather = SpaceWeather(), version=2.1) -> Profile:
    """Vertical MSIS profile (no winds) at one location/time."""
    d = msis_grid(time, [lat], [lon], alt_m, sw, version)
    sq = lambda a: np.asarray(a)[0, 0]  # noqa: E731
    return Profile(
        alt=np.asarray(alt_m, dtype=float),
        T=sq(d["T"]),
        p=sq(d["p"]),
        rho=sq(d["rho"]),
        u=0.0,
        v=0.0,
        M=sq(d["M"]),
        gamma=sq(d["gamma"]),
        species={k: sq(v) for k, v in d["species"].items()},
        lat=lat,
        lon=lon,
        meta={"source": f"NRLMSIS {version}", "space_weather": sw},
    )
