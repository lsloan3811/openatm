"""Fast altitude lookup tables for use inside a 6-DOF integrator."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import NamedTuple

import numpy as np

from .profile import Profile

_LOG_FIELDS = ("p", "rho", "mfp")
FIELDS = ("T", "p", "rho", "a", "mu", "u", "v", "w", "M", "gamma", "q", "mfp")
SURFACE_LAYER_M = 100.0  # keep the profile's own levels this far above its base


class AtmState(NamedTuple):
    """Atmospheric state (floats or arrays). Winds: u east, v north, w up [m/s]."""

    T: float
    p: float
    rho: float
    a: float  # speed of sound
    mu: float  # dynamic viscosity
    u: float
    v: float
    w: float
    M: float  # molar mass kg/mol
    gamma: float
    q: float  # specific humidity
    mfp: float  # mean free path

    @property
    def wind_ned(self):
        """(north, east, down) wind components."""
        return (self.v, self.u, -self.w)

    @property
    def kinematic_viscosity(self):
        return self.mu / self.rho


class AtmosphereTable:
    """Altitude table with linear (log-linear for p, rho, mfp) lookup.

    Levels are ``dz`` apart, plus the profile's own levels in the lowest
    ``SURFACE_LAYER_M``, where wind changes too fast for ``dz`` to resolve (rail
    exit). Spacing is therefore NOT uniform near the ground: code that reads an
    exported table must look up by the ``alt`` column, not by row = alt / dz.

    Below the first point values are held; above the top, p/rho/mfp are
    extrapolated with the top scale height and the rest held.

    tbl = realization.table()
    s = tbl.scalar(12000.0)   # pure-python, a few us, returns AtmState of floats
    S = tbl(alt_array)        # vectorised numpy, AtmState of arrays
    """

    def __init__(self, profile: Profile, dz: float = 10.0, meta: dict | None = None):
        z0, z1 = float(profile.alt[0]), float(profile.alt[-1])
        n = int(math.floor((z1 - z0) / dz)) + 1
        alt = z0 + dz * np.arange(n)
        near = profile.alt[(profile.alt - z0 <= SURFACE_LAYER_M) & (profile.alt <= alt[-1])]
        x = (near - z0) / dz
        near = near[np.abs(x - np.round(x)) > 1e-6]  # not already a dz level
        alt = np.sort(np.concatenate([alt, near]))
        pr = profile.interp(alt)
        data = {
            "T": pr.T, "p": pr.p, "rho": pr.rho, "a": pr.speed_of_sound, "mu": pr.viscosity,
            "u": pr.u, "v": pr.v, "w": pr.w, "M": pr.M, "gamma": pr.gamma, "q": pr.q, "mfp": pr.mean_free_path,
        }
        self._init(alt, dz, data, meta or dict(profile.meta))

    def _init(self, alt, dz, data, meta):
        self.alt = np.asarray(alt, dtype=float)
        self._alt_lst = self.alt.tolist()
        self.z0, self.dz = self._alt_lst[0], float(dz)  # dz: spacing above the surface layer
        self.n = self.alt.size
        self.meta = meta
        self._arr = {k: (np.log(data[k]) if k in _LOG_FIELDS else np.asarray(data[k], float)) for k in FIELDS}
        self._lst = [self._arr[k].tolist() for k in FIELDS]
        self._islog = [k in _LOG_FIELDS for k in FIELDS]
        # top extrapolation slopes (per metre) for log fields, fitted over the top
        # ~20 km so small-scale perturbation roughness does not set the slope
        k = int(min(max(2, 20000.0 / self.dz), self.n - 1))
        slope = {f: (self._arr[f][-1] - self._arr[f][-k]) / (self.alt[-1] - self.alt[-k]) for f in _LOG_FIELDS}
        slope["p"] = min(slope["p"], -1e-6)
        slope["rho"] = min(slope["rho"], -1e-6)
        slope["mfp"] = max(slope["mfp"], 1e-6)
        self._top_slope = slope

    @classmethod
    def _from_data(cls, alt, dz, data, meta=None):
        obj = cls.__new__(cls)
        obj._init(alt, dz, data, meta or {})
        return obj

    @property
    def top(self):
        return self._alt_lst[-1]

    def scalar(self, alt: float) -> AtmState:
        z = self._alt_lst
        if alt <= z[0]:
            i, f = 0, 0.0
        elif alt >= z[-1]:
            i, f = self.n - 2, 1.0
        else:
            i = bisect_right(z, alt) - 1
            f = (alt - z[i]) / (z[i + 1] - z[i])
        vals = []
        for lst, lg in zip(self._lst, self._islog):
            y = lst[i] + f * (lst[i + 1] - lst[i])
            vals.append(math.exp(y) if lg else y)
        if alt > z[-1]:
            extra = alt - z[-1]
            for j, k in enumerate(FIELDS):
                if k in self._top_slope:
                    vals[j] *= math.exp(self._top_slope[k] * extra)
        return AtmState(*vals)

    def __call__(self, alt) -> AtmState:
        alt = np.asarray(alt, dtype=float)
        out = []
        for k in FIELDS:
            y = np.interp(alt, self.alt, self._arr[k])
            if k in _LOG_FIELDS:
                y = np.exp(y + self._top_slope[k] * np.maximum(alt - self.top, 0.0))
            out.append(y)
        return AtmState(*out)

    def density(self, alt):
        return self(alt).rho

    def as_dict(self):
        d = {"alt": self.alt}
        for k in FIELDS:
            d[k] = np.exp(self._arr[k]) if k in _LOG_FIELDS else self._arr[k]
        return d

    def to_csv(self, path):
        d = self.as_dict()
        keys = list(d)
        np.savetxt(path, np.column_stack([d[k] for k in keys]), delimiter=",", header=",".join(keys),
                   comments="", fmt="%.8e")

    def to_npz(self, path):
        np.savez_compressed(path, **self.as_dict())

    @classmethod
    def from_npz(cls, path):
        z = np.load(path)
        alt = z["alt"]
        return cls._from_data(alt, alt[-1] - alt[-2], {k: z[k] for k in FIELDS})
