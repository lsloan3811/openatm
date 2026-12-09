"""Fast altitude lookup tables for use inside a 6-DOF integrator.

    AtmosphereTable  one atmosphere: ``tbl.scalar(alt)`` (floats) or ``tbl(alts)`` (arrays)
    AtmosphereStack  many atmospheres, looked up together: ``air(run, alt)`` for a
                     vectorised Monte Carlo that steps every run at once

Altitudes are metres above mean sea level (geodetic, treated as MSL), not above
the ground: the pad is at ``site.elevation_m``.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import NamedTuple

import numpy as np

from .exceptions import OpenAtmConfigurationError
from .profile import Profile

_LOG_FIELDS = ("p", "rho", "mfp")
FIELDS = ("T", "p", "rho", "a", "mu", "u", "v", "w", "M", "gamma", "q", "mfp")
SURFACE_LAYER_M = 100.0  # keep the profile's own levels this far above its base


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------


class AtmState(NamedTuple):
    """Atmospheric state at one or more points: each field is a float or an array.

    ======  ===============================  =========
    field   meaning                          unit
    ======  ===============================  =========
    T       temperature                      K
    p       pressure                         Pa
    rho     density                          kg/m^3
    a       speed of sound                   m/s
    mu      dynamic viscosity                Pa s
    u       wind toward east                 m/s
    v       wind toward north                m/s
    w       wind upward                      m/s
    M       mean molar mass                  kg/mol
    gamma   ratio of specific heats          -
    q       specific humidity                kg/kg
    mfp     mean free path                   m
    ======  ===============================  =========

    Winds are the air's velocity over the ground in east-north-up axes; see
    ``wind_enu`` and ``wind_ned``. Read fields by name (``s.rho``), not by position.

    Every field also has a descriptive alias (``s.density`` is ``s.rho``,
    ``s.speed_of_sound`` is ``s.a``, ...). The short names are the fields
    themselves; use whichever reads better.

    A field that an :class:`AtmosphereStack` was built without is ``None``.
    """

    T: float
    p: float
    rho: float
    a: float
    mu: float
    u: float
    v: float
    w: float
    M: float
    gamma: float
    q: float
    mfp: float

    # ------------------------------------------------------------------
    # Descriptive aliases
    # ------------------------------------------------------------------

    @property
    def temperature(self):
        """Temperature [K] (``T``)."""
        return self.T

    @property
    def pressure(self):
        """Pressure [Pa] (``p``)."""
        return self.p

    @property
    def density(self):
        """Density [kg/m^3] (``rho``)."""
        return self.rho

    @property
    def speed_of_sound(self):
        """Speed of sound [m/s] (``a``)."""
        return self.a

    @property
    def dynamic_viscosity(self):
        """Dynamic viscosity [Pa s] (``mu``)."""
        return self.mu

    @property
    def wind_east(self):
        """Wind toward east [m/s] (``u``)."""
        return self.u

    @property
    def wind_north(self):
        """Wind toward north [m/s] (``v``)."""
        return self.v

    @property
    def wind_up(self):
        """Wind upward [m/s] (``w``)."""
        return self.w

    @property
    def molar_mass(self):
        """Mean molar mass [kg/mol] (``M``)."""
        return self.M

    @property
    def specific_heat_ratio(self):
        """Ratio of specific heats cp/cv [-] (``gamma``)."""
        return self.gamma

    @property
    def specific_humidity(self):
        """Specific humidity [kg/kg] (``q``)."""
        return self.q

    @property
    def mean_free_path(self):
        """Mean free path [m] (``mfp``)."""
        return self.mfp

    # ------------------------------------------------------------------
    # Derived
    # ------------------------------------------------------------------

    @property
    def wind_enu(self):
        """(east, north, up) wind components [m/s]: ``(u, v, w)``."""
        return (self.u, self.v, self.w)

    @property
    def wind_ned(self):
        """(north, east, down) wind components [m/s]: ``(v, u, -w)``."""
        return (self.v, self.u, -self.w)

    @property
    def kinematic_viscosity(self):
        """mu / rho [m^2/s]."""
        return self.mu / self.rho


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _profile_fields(profile: Profile) -> dict[str, np.ndarray]:
    """The :data:`FIELDS` of a profile, on its own levels."""
    return {
        "T": profile.T,
        "p": profile.p,
        "rho": profile.rho,
        "a": profile.speed_of_sound,
        "mu": profile.viscosity,
        "u": profile.u,
        "v": profile.v,
        "w": profile.w,
        "M": profile.M,
        "gamma": profile.gamma,
        "q": profile.q,
        "mfp": profile.mean_free_path,
    }


# Limits on the top slopes: p and rho must fall with altitude, mfp must grow
_SLOPE_LIMIT = {"p": (np.minimum, -1e-6), "rho": (np.minimum, -1e-6), "mfp": (np.maximum, 1e-6)}


def _top_slopes(alt, logs):
    """Extrapolation slopes (per metre) of log p, log rho and log mfp above the top.

    They are fitted over the top ~20 km so that small-scale perturbation
    roughness does not set them.

    Parameters
    ----------
    alt:
        Altitude grid [m].
    logs:
        ``{field: log values}``, arrays shaped (..., nz).
    """
    k = int(np.clip(np.searchsorted(alt, alt[-1] - 20000.0), 0, alt.size - 2))
    slope = {name: (values[..., -1] - values[..., k]) / (alt[-1] - alt[k]) for name, values in logs.items()}
    for name, (limit, bound) in _SLOPE_LIMIT.items():
        if name in slope:
            slope[name] = limit(slope[name], bound)
    return slope


def _stored_values(name, values):
    """A field as it is stored for interpolation: log for p, rho and mfp."""
    return np.log(values) if name in _LOG_FIELDS else np.asarray(values, float)


# ---------------------------------------------------------------------------
# One atmosphere
# ---------------------------------------------------------------------------

class AtmosphereTable:
    """One atmosphere on a fine altitude grid, for fast lookup inside an integrator.

    Usually built from a model rather than directly::

        tbl = atm.mean_table()                 # the mean atmosphere
        tbl = atm.realization(seed=7).table()  # one dispersed atmosphere

        s = tbl.scalar(12_000.0)   # pure Python, a few us: AtmState of floats
        S = tbl(alt_array)         # vectorised numpy: AtmState of arrays

    Parameters
    ----------
    profile:
        The :class:`~openatm.Profile` to tabulate.
    dz:
        Level spacing [m]. Default 10 m.
    meta:
        Metadata kept on the table (default: the profile's).

    Notes
    -----
    Lookup is linear in altitude, and log-linear for p, rho and mfp. Below the
    first level values are held; above the top, p, rho and mfp follow the top
    scale height and the rest is held.

    Levels are ``dz`` apart, plus the profile's own levels in the lowest
    ``SURFACE_LAYER_M`` (100 m), where the wind changes too fast for ``dz`` to
    resolve (rail exit). Spacing is therefore NOT uniform near the ground: code
    that reads an exported table must look up by the ``alt`` column, not by
    row = alt / dz.
    """

    def __init__(self, profile: Profile, dz: float = 10.0, meta: dict | None = None):
        bottom, top = float(profile.alt[0]), float(profile.alt[-1])
        n_levels = int(math.floor((top - bottom) / dz)) + 1
        alt = bottom + dz * np.arange(n_levels)
        in_surface_layer = (profile.alt - bottom <= SURFACE_LAYER_M) & (profile.alt <= alt[-1])
        surface_levels = profile.alt[in_surface_layer]
        steps = (surface_levels - bottom) / dz
        surface_levels = surface_levels[np.abs(steps - np.round(steps)) > 1e-6]  # not already a dz level
        alt = np.sort(np.concatenate([alt, surface_levels]))
        self._init(alt, dz, _profile_fields(profile.interp(alt)), meta or dict(profile.meta))

    def _init(self, alt, dz, data, meta):
        self.alt = np.asarray(alt, dtype=float)
        self._alt_lst = self.alt.tolist()
        self.z0 = self._alt_lst[0]
        self.dz = float(dz)  # the spacing above the surface layer
        self.n = self.alt.size
        self.meta = meta
        self._arr = {name: _stored_values(name, data[name]) for name in FIELDS}
        # plain lists for the pure-Python scalar lookup
        self._lst = [self._arr[name].tolist() for name in FIELDS]
        self._islog = [name in _LOG_FIELDS for name in FIELDS]
        # top extrapolation slopes (per metre) of the log fields; the same fit as AtmosphereStack
        slope = _top_slopes(self.alt, {name: self._arr[name] for name in _LOG_FIELDS})
        self._top_slope = {name: float(value) for name, value in slope.items()}

    @classmethod
    def _from_data(cls, alt, dz, data, meta=None):
        table = cls.__new__(cls)
        table._init(alt, dz, data, meta or {})
        return table

    @property
    def top(self) -> float:
        """Highest tabulated altitude [m MSL]."""
        return self._alt_lst[-1]

    def scalar(self, alt: float) -> AtmState:
        """State at one altitude [m MSL], in pure Python (fastest for a single point).

        Returns
        -------
        AtmState
            Fields as floats.
        """
        levels = self._alt_lst
        if alt <= levels[0]:
            i, fraction = 0, 0.0
        elif alt >= levels[-1]:
            i, fraction = self.n - 2, 1.0
        else:
            i = bisect_right(levels, alt) - 1
            fraction = (alt - levels[i]) / (levels[i + 1] - levels[i])

        values = []
        for column, is_log in zip(self._lst, self._islog):
            value = column[i] + fraction * (column[i + 1] - column[i])
            values.append(math.exp(value) if is_log else value)

        if alt > levels[-1]:
            height_above_top = alt - levels[-1]
            for j, name in enumerate(FIELDS):
                if name in self._top_slope:
                    values[j] *= math.exp(self._top_slope[name] * height_above_top)
        return AtmState(*values)

    def __call__(self, alt) -> AtmState:
        """State at an array of altitudes [m MSL].

        Returns
        -------
        AtmState
            Fields as arrays shaped like ``alt``.
        """
        alt = np.asarray(alt, dtype=float)
        out = []
        for name in FIELDS:
            values = np.interp(alt, self.alt, self._arr[name])
            if name in _LOG_FIELDS:
                values = np.exp(values + self._top_slope[name] * np.maximum(alt - self.top, 0.0))
            out.append(values)
        return AtmState(*out)

    def density(self, alt):
        """Density [kg/m^3] at altitude(s) [m MSL]."""
        return self(alt).rho

    def as_dict(self) -> dict[str, np.ndarray]:
        """The table as arrays: ``alt`` and every :class:`AtmState` field."""
        columns = {"alt": self.alt}
        for name in FIELDS:
            columns[name] = np.exp(self._arr[name]) if name in _LOG_FIELDS else self._arr[name]
        return columns

    def to_csv(self, path):
        """Write the table as CSV (header: alt and the field names), e.g. for MATLAB or C++."""
        columns = self.as_dict()
        names = list(columns)
        table = np.column_stack([columns[name] for name in names])
        np.savetxt(path, table, delimiter=",", header=",".join(names), comments="", fmt="%.8e")

    def to_npz(self, path):
        """Write the table as a compressed .npz; read it back with :meth:`from_npz`."""
        np.savez_compressed(path, **self.as_dict())

    @classmethod
    def from_npz(cls, path) -> "AtmosphereTable":
        """Read a table written by :meth:`to_npz`."""
        stored = np.load(path)
        alt = stored["alt"]
        return cls._from_data(alt, alt[-1] - alt[-2], {name: stored[name] for name in FIELDS})


# ---------------------------------------------------------------------------
# Many atmospheres
# ---------------------------------------------------------------------------

class AtmosphereStack:
    """Many atmospheres on one altitude grid, looked up for all of them at once.

    For a vectorised Monte Carlo that integrates every run together::

        air = AtmosphereStack(r.profile() for r in atm.realizations(1000, seed=1))
        s = air(run, alt)   # run: row indexes, alt: m MSL (same shape) -> AtmState of arrays
        s.rho, s.a, s.wind_enu

    Parameters
    ----------
    profiles:
        Any iterable of :class:`~openatm.Profile` (a generator keeps memory
        low). They are stacked in the order given; profiles on another grid are
        interpolated onto the first one's.
    fields:
        The :class:`AtmState` fields to keep, e.g. ``("p", "rho", "a", "u", "v", "w")``.
        The others come back as ``None``. Fewer fields are faster and smaller.
    dtype:
        Storage type (default float32). Lookups return float64.

    Attributes
    ----------
    seeds:
        ``seeds[i]`` is row i's realization seed, -1 if it has none (e.g. a mean profile).
    alt:
        The common altitude grid [m MSL].

    Notes
    -----
    Lookup matches :class:`AtmosphereTable`: linear in altitude, log-linear for
    p, rho and mfp; held below the first level; above the top, p, rho and mfp
    follow each run's top scale height and the rest is held. 1000 runs with all
    fields on the default 0-200 km grid take ~100 MB.
    """

    def __init__(self, profiles, fields=FIELDS, dtype=np.float32):
        unknown = set(fields) - set(FIELDS)
        if unknown:
            raise OpenAtmConfigurationError(f"unknown fields {sorted(unknown)}; choose from {FIELDS}")
        self.fields = tuple(name for name in FIELDS if name in fields)  # AtmState order
        self.alt = None

        rows, seeds = [], []
        for profile in profiles:
            if self.alt is None:
                self.alt = np.asarray(profile.alt, dtype=float)
            elif profile.alt.shape != self.alt.shape or not np.array_equal(profile.alt, self.alt):
                profile = profile.interp(self.alt)
            values = _profile_fields(profile)
            columns = [_stored_values(name, values[name]) for name in self.fields]
            rows.append(np.stack(columns, axis=1).astype(dtype))
            seed = profile.meta.get("seed")
            seeds.append(-1 if seed is None else int(seed))
        if not rows:
            raise OpenAtmConfigurationError("AtmosphereStack needs at least one profile")

        self.data = np.stack(rows)  # (run, altitude, field)
        self.seeds = np.array(seeds, dtype=np.int64)
        log_fields = [name for name in self.fields if name in _LOG_FIELDS]
        self._log = [self.fields.index(name) for name in log_fields]
        self._slots = [self.fields.index(name) if name in self.fields else None for name in FIELDS]
        logs = {name: self.data[:, :, self.fields.index(name)].astype(float) for name in log_fields}
        slope = _top_slopes(self.alt, logs)
        if log_fields:
            self._top_slope = np.stack([slope[name] for name in log_fields], axis=1)
        else:
            self._top_slope = np.zeros((len(rows), 0))

    def __len__(self):
        """Number of runs."""
        return self.data.shape[0]

    @property
    def top(self) -> float:
        """Highest altitude of the grid [m MSL]."""
        return float(self.alt[-1])

    def __call__(self, run, alt) -> AtmState:
        """State of run(s) ``run`` at altitude(s) ``alt`` [m MSL]; the two broadcast together.

        Returns
        -------
        AtmState
            Arrays shaped like the broadcast ``run`` and ``alt``; fields the
            stack was built without are ``None``.
        """
        run, alt = np.asarray(run), np.asarray(alt, dtype=float)
        if run.shape != alt.shape:
            run, alt = np.broadcast_arrays(run, alt)
        levels = self.alt
        i = np.clip(np.searchsorted(levels, alt, side="right") - 1, 0, levels.size - 2)
        fraction = np.clip((alt - levels[i]) / (levels[i + 1] - levels[i]), 0.0, 1.0)[..., None]
        below = self.data[run, i]
        values = below + fraction * (self.data[run, i + 1] - below)  # float64
        if self._log:
            logs = values[..., self._log]
            if alt.size and alt.max() > levels[-1]:
                logs += self._top_slope[run] * np.maximum(alt - levels[-1], 0.0)[..., None]
            values[..., self._log] = np.exp(logs)
        columns = np.moveaxis(values, -1, 0)
        return AtmState(*[None if slot is None else columns[slot] for slot in self._slots])
