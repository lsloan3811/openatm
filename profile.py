"""The common vertical-profile container used by every source in the package."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import thermo
from .constants import R_UNIVERSAL
from .geodesy import geopotential, normal_gravity

_STATE_FIELDS = ("T", "p", "rho", "u", "v", "w", "q", "M", "gamma")


@dataclass
class Profile:
    """Atmospheric state on an altitude grid (all SI).

    alt   : geometric altitude above MSL [m], strictly increasing
    T     : kinetic temperature [K]
    p     : pressure [Pa]
    rho   : total mass density [kg/m^3]
    u,v,w : east, north, up wind [m/s]
    q     : specific humidity [kg/kg]
    M     : mean molar mass [kg/mol]
    gamma : ratio of specific heats [-]
    species : optional dict of number densities [1/m^3] (N2, O2, O, He, H, Ar, N, O_anom, NO)
    lat, lon : location [deg] the profile represents
    """

    alt: np.ndarray
    T: np.ndarray
    p: np.ndarray
    rho: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray | None = None
    q: np.ndarray | None = None
    M: np.ndarray | None = None
    gamma: np.ndarray | None = None
    species: dict[str, np.ndarray] = field(default_factory=dict)
    lat: float = 0.0
    lon: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.alt = np.asarray(self.alt, dtype=float)
        n = self.alt.size
        for name in ("T", "p", "rho", "u", "v"):
            setattr(self, name, np.broadcast_to(np.asarray(getattr(self, name), dtype=float), (n,)).copy())
        if self.w is None:
            self.w = np.zeros(n)
        if self.q is None:
            self.q = np.zeros(n)
        if self.M is None:
            self.M = thermo.moist_molar_mass(self.q)
        if self.gamma is None:
            self.gamma = np.full(n, 1.4)
        for name in ("w", "q", "M", "gamma"):
            setattr(self, name, np.broadcast_to(np.asarray(getattr(self, name), dtype=float), (n,)).copy())
        if n > 1 and np.any(np.diff(self.alt) <= 0):
            raise ValueError("Profile.alt must be strictly increasing")

    # ------------------------------------------------------------------ derived
    @property
    def speed_of_sound(self):
        return thermo.speed_of_sound(self.T, self.M, self.gamma)

    @property
    def viscosity(self):
        return thermo.viscosity_sutherland(self.T)

    @property
    def kinematic_viscosity(self):
        return self.viscosity / self.rho

    @property
    def thermal_conductivity(self):
        return thermo.thermal_conductivity(self.T)

    @property
    def mean_free_path(self):
        return thermo.mean_free_path(self.T, self.p)

    @property
    def number_density(self):
        return thermo.number_density(self.T, self.p)

    @property
    def gravity(self):
        return normal_gravity(self.lat, self.alt)

    @property
    def geopotential_height(self):
        """Geopotential height [m'] (geopotential / g0)."""
        return geopotential(self.lat, self.alt) / 9.80665

    @property
    def pressure_scale_height(self):
        return R_UNIVERSAL * self.T / (self.M * self.gravity)

    @property
    def density_scale_height(self):
        dlnrho = np.gradient(np.log(self.rho), self.alt)
        return -1.0 / dlnrho

    @property
    def vapor_pressure(self):
        return thermo.vapor_pressure_from_q(self.q, self.p)

    @property
    def relative_humidity(self):
        return self.vapor_pressure / thermo.saturation_vapor_pressure(self.T)

    @property
    def dewpoint(self):
        """Dewpoint [K]; NaN where the profile carries no moisture."""
        return np.where(self.q > 0, thermo.dewpoint_from_vapor_pressure(self.vapor_pressure), np.nan)

    @property
    def wind_speed(self):
        return np.hypot(self.u, self.v)

    @property
    def wind_direction_from(self):
        """Meteorological direction the wind blows FROM [deg, 0=N, 90=E]."""
        return np.mod(np.degrees(np.arctan2(-self.u, -self.v)), 360.0)

    # ------------------------------------------------------------------ ops
    def interp(self, alt) -> "Profile":
        """Interpolate to new altitudes (log-linear in p, rho, species)."""
        alt = np.asarray(alt, dtype=float)
        lin = {k: np.interp(alt, self.alt, getattr(self, k)) for k in ("T", "u", "v", "w", "q", "M", "gamma")}
        log = {k: np.exp(np.interp(alt, self.alt, np.log(getattr(self, k)))) for k in ("p", "rho")}
        sp = {}
        for k, val in self.species.items():
            y = np.exp(np.interp(alt, self.alt, np.log(np.maximum(np.nan_to_num(val), 1e-300))))
            sp[k] = np.where(y < 1e-200, 0.0, y)  # species absent at this altitude
        return Profile(alt=alt, species=sp, lat=self.lat, lon=self.lon, meta=dict(self.meta), **lin, **log)

    def copy(self) -> "Profile":
        return replace(
            self,
            **{k: getattr(self, k).copy() for k in ("alt",) + _STATE_FIELDS},
            species={k: v.copy() for k, v in self.species.items()},
            meta=dict(self.meta),
        )

    def to_dict(self, derived=True) -> dict[str, np.ndarray]:
        d = {"alt": self.alt}
        d.update({k: getattr(self, k) for k in _STATE_FIELDS})
        if derived:
            d.update(
                a=self.speed_of_sound,
                mu=self.viscosity,
                mfp=self.mean_free_path,
                n=self.number_density,
                g=self.gravity,
                Td=self.dewpoint,
                RH=self.relative_humidity,
            )
        d.update({f"n_{k}": v for k, v in self.species.items()})
        return d

    def to_csv(self, path, derived=True):
        d = self.to_dict(derived)
        keys = list(d)
        arr = np.column_stack([np.asarray(d[k], dtype=float) for k in keys])
        np.savetxt(path, arr, delimiter=",", header=",".join(keys), comments="", fmt="%.8e")

    def __len__(self):
        return self.alt.size
