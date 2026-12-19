"""The common vertical-profile container used by every source in the package."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import thermo
from .constants import R_UNIVERSAL
from .geodesy import geopotential, normal_gravity

_STATE_FIELDS = ("T", "p", "rho", "u", "v", "w", "q", "M", "gamma")
_LINEAR_FIELDS = ("T", "u", "v", "w", "q", "M", "gamma")  # interpolated linearly
_LOG_FIELDS = ("p", "rho")  # interpolated in log space


@dataclass
class Profile:
    """Atmospheric state on an altitude grid (all SI).

    Parameters
    ----------
    alt:
        Geometric altitude above MSL [m], strictly increasing.
    T:
        Kinetic temperature [K].
    p:
        Pressure [Pa].
    rho:
        Total mass density [kg/m^3].
    u, v, w:
        East, north and up wind [m/s] (``w`` defaults to 0).
    q:
        Specific humidity [kg/kg] (default 0).
    M:
        Mean molar mass [kg/mol] (default: moist air with ``q``).
    gamma:
        Ratio of specific heats [-] (default 1.4).
    species:
        Optional number densities [1/m^3] (N2, O2, O, He, H, Ar, N, O_anom, NO).
    lat, lon:
        Location [deg] the profile represents.
    meta:
        Free-form metadata (source, seed, time, ...).

    Scalars broadcast to the altitude grid. Derived quantities are properties: ``speed_of_sound``, ``viscosity``,
    ``mean_free_path``, ``relative_humidity``, ``wind_speed``, ... The state
    fields also have descriptive aliases: ``temperature``, ``pressure``,
    ``density``.

    Profiles come from :meth:`AtmosphereModel.mean_profile`,
    :meth:`Realization.profile`, :func:`msis_profile`, :func:`ussa76` and the
    sounding readers; build your own with ``Profile(alt=..., T=..., p=..., rho=..., u=..., v=...)``.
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

    # ------------------------------------------------------------------
    # Aliases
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

    # ------------------------------------------------------------------
    # Derived
    # ------------------------------------------------------------------

    @property
    def speed_of_sound(self):
        """Speed of sound [m/s], from T, M and gamma."""
        return thermo.speed_of_sound(self.T, self.M, self.gamma)

    @property
    def viscosity(self):
        """Dynamic viscosity [Pa s] (Sutherland)."""
        return thermo.viscosity_sutherland(self.T)

    @property
    def dynamic_viscosity(self):
        """Dynamic viscosity [Pa s]; same as ``viscosity``."""
        return self.viscosity

    @property
    def kinematic_viscosity(self):
        """mu / rho [m^2/s]."""
        return self.viscosity / self.rho

    @property
    def thermal_conductivity(self):
        """Thermal conductivity [W/(m K)]."""
        return thermo.thermal_conductivity(self.T)

    @property
    def mean_free_path(self):
        """Mean free path [m]."""
        return thermo.mean_free_path(self.T, self.p)

    @property
    def number_density(self):
        """Total number density [1/m^3]."""
        return thermo.number_density(self.T, self.p)

    @property
    def gravity(self):
        """Normal gravity [m/s^2] at the profile latitude and each altitude."""
        return normal_gravity(self.lat, self.alt)

    @property
    def geopotential_height(self):
        """Geopotential height [m'] (geopotential / g0)."""
        return geopotential(self.lat, self.alt) / 9.80665

    @property
    def pressure_scale_height(self):
        """Pressure scale height R T / (M g) [m]."""
        return R_UNIVERSAL * self.T / (self.M * self.gravity)

    @property
    def density_scale_height(self):
        """Density scale height -1 / (d ln rho / dz) [m]."""
        dlnrho_dz = np.gradient(np.log(self.rho), self.alt)
        return -1.0 / dlnrho_dz

    @property
    def vapor_pressure(self):
        """Water vapour partial pressure [Pa]."""
        return thermo.vapor_pressure_from_q(self.q, self.p)

    @property
    def relative_humidity(self):
        """Relative humidity over water (0-1)."""
        return self.vapor_pressure / thermo.saturation_vapor_pressure(self.T)

    @property
    def dewpoint(self):
        """Dewpoint [K]; NaN where the profile carries no moisture."""
        return np.where(self.q > 0, thermo.dewpoint_from_vapor_pressure(self.vapor_pressure), np.nan)

    @property
    def wind_speed(self):
        """Horizontal wind speed [m/s]."""
        return np.hypot(self.u, self.v)

    @property
    def wind_direction_from(self):
        """Meteorological direction the wind blows FROM [deg, 0=N, 90=E]."""
        return np.mod(np.degrees(np.arctan2(-self.u, -self.v)), 360.0)

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def interp(self, alt) -> "Profile":
        """The profile at new altitudes ``alt`` [m] (log-linear in p, rho and the species)."""
        alt = np.asarray(alt, dtype=float)
        linear = {name: np.interp(alt, self.alt, getattr(self, name)) for name in _LINEAR_FIELDS}
        log_linear = {name: np.exp(np.interp(alt, self.alt, np.log(getattr(self, name)))) for name in _LOG_FIELDS}
        species = {}
        for name, density in self.species.items():
            log_density = np.log(np.maximum(np.nan_to_num(density), 1e-300))
            interpolated = np.exp(np.interp(alt, self.alt, log_density))
            species[name] = np.where(interpolated < 1e-200, 0.0, interpolated)  # species absent at this altitude
        return Profile(
            alt=alt,
            species=species,
            lat=self.lat,
            lon=self.lon,
            meta=dict(self.meta),
            **linear,
            **log_linear,
        )

    def copy(self) -> "Profile":
        """A deep copy."""
        return replace(
            self,
            **{name: getattr(self, name).copy() for name in ("alt",) + _STATE_FIELDS},
            species={name: density.copy() for name, density in self.species.items()},
            meta=dict(self.meta),
        )

    def without_wind(self) -> "Profile":
        """A copy with u, v and w set to zero (a no-wind reference flight)."""
        out = self.copy()
        out.u[:] = 0.0
        out.v[:] = 0.0
        out.w[:] = 0.0
        out.meta["wind"] = "none"
        return out

    def to_dict(self, derived=True) -> dict[str, np.ndarray]:
        """The profile as a dict of arrays.

        Parameters
        ----------
        derived:
            Also include ``a``, ``mu``, ``mfp``, ``n``, ``g``, ``Td`` and ``RH``.

        Returns
        -------
        dict
            ``alt``, the state fields, the derived fields and ``n_<species>``.
        """
        columns = {"alt": self.alt}
        columns.update({name: getattr(self, name) for name in _STATE_FIELDS})
        if derived:
            columns.update(
                a=self.speed_of_sound,
                mu=self.viscosity,
                mfp=self.mean_free_path,
                n=self.number_density,
                g=self.gravity,
                Td=self.dewpoint,
                RH=self.relative_humidity,
            )
        columns.update({f"n_{name}": density for name, density in self.species.items()})
        return columns

    def to_csv(self, path, derived=True):
        """Write :meth:`to_dict` as CSV with a header row."""
        columns = self.to_dict(derived)
        names = list(columns)
        table = np.column_stack([np.asarray(columns[name], dtype=float) for name in names])
        np.savetxt(path, table, delimiter=",", header=",".join(names), comments="", fmt="%.8e")

    def __len__(self):
        """Number of altitude levels."""
        return self.alt.size
