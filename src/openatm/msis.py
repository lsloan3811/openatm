"""NRLMSIS 2.x (through the open-source ``pymsis`` package) and space weather.

MSIS 2.x spans the ground to the exobase. Below ~70 km it is fit to MERRA-2
reanalysis, so it is a usable zonal and seasonal climatology there too, but it
has no orography or site-specific boundary layer: use a site climatology or a
sounding for the lower atmosphere when you can.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np
from pymsis import msis as _msis

from .constants import K_BOLTZMANN
from .exceptions import OpenAtmConfigurationError
from .profile import Profile
from .thermo import mixture_properties

SPECIES_ORDER = ("N2", "O2", "O", "He", "H", "Ar", "N", "O_anom", "NO")

# Column of each output in a pymsis result
_OUTPUT_COLUMN = {"rho": 0, "N2": 1, "O2": 2, "O": 3, "He": 4, "H": 5, "Ar": 6, "N": 7, "O_anom": 8, "NO": 9, "T": 10}


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def to_datetime64(t) -> np.datetime64:
    """A UTC ``numpy.datetime64[s]`` from a datetime, an ISO string or a datetime64.

    A timezone-aware datetime is converted to UTC; anything else is taken as UTC.
    A trailing ``Z`` on a string is accepted.
    """
    if isinstance(t, np.datetime64):
        return t.astype("datetime64[s]")
    if isinstance(t, datetime):
        if t.tzinfo is not None:
            t = t.astimezone(timezone.utc).replace(tzinfo=None)
        return np.datetime64(t, "s")
    text = str(t).strip()
    if text.endswith("Z"):
        text = text[:-1]
    return np.datetime64(text, "s")


# ---------------------------------------------------------------------------
# Space weather
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpaceWeather:
    """Solar and geomagnetic drivers of the thermosphere.

    Parameters
    ----------
    f107:
        Daily 10.7 cm solar flux for the previous day [sfu].
    f107a:
        81-day centred average of F10.7 [sfu].
    ap:
        Daily Ap, or the full 7-element MSIS Ap history (daily; 3-hourly now,
        -3 h, -6 h, -9 h; average of -12 to -33 h; average of -36 to -57 h).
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
        """A named activity level: ``"low"``, ``"moderate"``, ``"high"`` or ``"storm"``."""
        try:
            f107, f107a, ap = cls.PRESETS[name.lower()]
        except KeyError:
            raise OpenAtmConfigurationError(
                f"unknown space-weather preset {name!r}; choose from {sorted(cls.PRESETS)}"
            ) from None
        return cls(f107, f107a, ap)

    @classmethod
    def from_date(cls, time) -> "SpaceWeather":
        """The historical indices for a date (pymsis downloads the CelesTrak file on first use)."""
        f107, f107a, ap = _msis.get_f107_ap(np.atleast_1d(to_datetime64(time)))
        return cls(float(f107[0]), float(f107a[0]), tuple(float(x) for x in np.ravel(ap[0])))

    def ap_array(self) -> np.ndarray:
        """The 7-element MSIS Ap history (a single daily Ap is repeated)."""
        ap = np.atleast_1d(np.asarray(self.ap, dtype=float))
        return np.full(7, ap[0]) if ap.size == 1 else ap.reshape(7)

    def dispersed(self, rng: np.random.Generator, f107_frac_sigma=0.15, ap_log_sigma=0.7) -> "SpaceWeather":
        """A random variation for Monte Carlo: lognormal scatter of F10.7 and Ap.

        F10.7 is scaled by ``exp(N(0, f107_frac_sigma))`` and its 81-day mean by
        the square root of that; every Ap value by ``exp(N(0, ap_log_sigma))``.
        """
        f107_factor = np.exp(rng.normal(0.0, f107_frac_sigma))
        ap_factor = np.exp(rng.normal(0.0, ap_log_sigma))
        return replace(
            self,
            f107=self.f107 * f107_factor,
            f107a=self.f107a * np.sqrt(f107_factor),
            ap=tuple(self.ap_array() * ap_factor),
        )


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def _unpack(raw: np.ndarray) -> dict[str, np.ndarray]:
    """Named arrays from a pymsis result, plus M, gamma, total number density and p."""
    raw = np.asarray(raw, dtype=float)
    out = {name: raw[..., column] for name, column in _OUTPUT_COLUMN.items()}
    species = {name: np.nan_to_num(out[name]) for name in SPECIES_ORDER}
    M, gamma, total_density = mixture_properties(species)
    shape = out["T"].shape
    out["species"] = species
    out["M"] = M.reshape(shape)
    out["gamma"] = gamma.reshape(shape)
    out["n"] = total_density.reshape(shape)
    out["p"] = out["n"] * K_BOLTZMANN * out["T"]
    return out


def msis_grid(time, lats, lons, alt_m, sw: SpaceWeather = SpaceWeather(), version=2.1):
    """NRLMSIS on a (lon, lat, alt) grid at one time.

    Parameters
    ----------
    time:
        UTC time (see :func:`to_datetime64`).
    lats, lons:
        Latitudes and longitudes [deg].
    alt_m:
        Altitudes [m].
    sw:
        Space weather.
    version:
        MSIS version (2.1, 2.0 or 0 for MSISE-00).

    Returns
    -------
    dict
        Arrays shaped (nlon, nlat, nalt): ``T``, ``rho``, ``p``, ``n``, ``M``,
        ``gamma``, each species, and ``species`` (a dict of the number densities).
    """
    lons, lats = np.atleast_1d(lons), np.atleast_1d(lats)
    alts_km = np.atleast_1d(alt_m) / 1e3
    raw = _msis.calculate(
        to_datetime64(time),
        lons,
        lats,
        alts_km,
        f107s=[sw.f107],
        f107as=[sw.f107a],
        aps=[sw.ap_array()],
        version=version,
    )
    # pymsis squeezes singleton dimensions; restore (nlon, nlat, nalt, nvar)
    return _unpack(np.asarray(raw).reshape(lons.size, lats.size, alts_km.size, -1))


def msis_points(times, lats, lons, alt_m, sw: SpaceWeather = SpaceWeather(), version=2.1):
    """NRLMSIS at a list of points, e.g. along a trajectory.

    ``times`` is one time or one per point; ``lons`` and ``alt_m`` broadcast to
    the number of latitudes. Returns the same fields as :func:`msis_grid`,
    shaped (npoints,).
    """
    lats = np.atleast_1d(np.asarray(lats, dtype=float))
    n = lats.size
    times = np.atleast_1d(times)
    if times.size == 1:
        times = np.full(n, to_datetime64(times[0]))
    else:
        times = np.array([to_datetime64(t) for t in times])
    lons = np.broadcast_to(np.asarray(lons, dtype=float), (n,))
    alts_km = np.broadcast_to(np.asarray(alt_m, dtype=float), (n,)) / 1e3
    raw = _msis.calculate(
        times,
        lons,
        lats,
        alts_km,
        f107s=np.full(n, sw.f107),
        f107as=np.full(n, sw.f107a),
        aps=np.tile(sw.ap_array(), (n, 1)),
        version=version,
    )
    return _unpack(raw.reshape(n, -1))


def msis_profile(time, lat, lon, alt_m, sw: SpaceWeather = SpaceWeather(), version=2.1) -> Profile:
    """A vertical NRLMSIS profile (without winds) at one place and time.

    Parameters
    ----------
    time:
        UTC time.
    lat, lon:
        Position [deg].
    alt_m:
        Altitudes [m].
    sw:
        Space weather (default: F10.7 = 150, Ap = 15).
    version:
        MSIS version.
    """
    grid = msis_grid(time, [lat], [lon], alt_m, sw, version)

    def column(values):
        return np.asarray(values)[0, 0]

    return Profile(
        alt=np.asarray(alt_m, dtype=float),
        T=column(grid["T"]),
        p=column(grid["p"]),
        rho=column(grid["rho"]),
        u=0.0,
        v=0.0,
        M=column(grid["M"]),
        gamma=column(grid["gamma"]),
        species={name: column(values) for name, values in grid["species"].items()},
        lat=lat,
        lon=lon,
        meta={"source": f"NRLMSIS {version}", "space_weather": sw},
    )
