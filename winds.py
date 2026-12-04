"""Mean wind models for altitudes without reanalysis data.

Default: geostrophic wind diagnosed from NRLMSIS pressure gradients at
constant geometric altitude (the same physics used to derive the CIRA-86
middle-atmosphere wind climatology). Valid away from the equator and below
~100 km; above that, ion drag and viscosity break geostrophy, so the wind is
faded to zero between 110 and 150 km. Speed is smoothly limited to 150 m/s. Tidal winds are not captured; they are represented in the
perturbation model's wind sigmas.

To use HWM14 instead (e.g. via ``pyhwm2014`` if you can compile it), pass any
callable ``f(time, lat, lon, alt_m) -> (u, v)`` as ``upper_wind_model``.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from .geodesy import coriolis_parameter, radii_of_curvature
from .msis import SpaceWeather, msis_grid, msis_points


class WindModel(Protocol):
    def __call__(self, time, lat, lon, alt_m) -> tuple[np.ndarray, np.ndarray]: ...


class GeostrophicMSIS:
    def __init__(
        self,
        space_weather: SpaceWeather = SpaceWeather(),
        dlat_deg: float = 1.5,
        dlon_deg: float = 1.5,
        equator_cutoff_deg: float = 8.0,
        max_speed: float = 150.0,
        fade_top_km: tuple[float, float] = (110.0, 150.0),
        version: float = 2.1,
    ):
        self.sw = space_weather
        self.dlat = dlat_deg
        self.dlon = dlon_deg
        self.eq = equator_cutoff_deg
        self.vmax = max_speed
        self.fade = fade_top_km
        self.version = version

    def _finish(self, lat, alt_m, p_n, p_s, p_e, p_w, rho):
        m, n = radii_of_curvature(lat)
        dy = 2.0 * np.radians(self.dlat) * m
        dx = 2.0 * np.radians(self.dlon) * n * np.cos(np.radians(lat))
        f = coriolis_parameter(lat)
        f_safe = np.where(np.abs(f) < 1e-6, np.sign(f + 1e-30) * 1e-6, f)
        ug = -(p_n - p_s) / dy / (rho * f_safe)
        vg = (p_e - p_w) / dx / (rho * f_safe)
        # equatorial taper and smooth limiting (keeps direction)
        taper = np.clip((np.abs(lat) - self.eq) / 5.0, 0.0, 1.0)
        z_km = np.asarray(alt_m) / 1e3
        a, b = self.fade
        fade = np.clip((b - z_km) / (b - a), 0.0, 1.0)
        fade = 0.5 - 0.5 * np.cos(np.pi * fade)
        spd = np.hypot(ug, vg)
        lim = self.vmax * np.tanh(spd / self.vmax) / np.where(spd > 0, spd, 1.0)
        k = taper * fade * lim
        return ug * k, vg * k

    def __call__(self, time, lat, lon, alt_m):
        alt_m = np.atleast_1d(np.asarray(alt_m, dtype=float))
        lat_a = np.atleast_1d(np.asarray(lat, dtype=float))
        if lat_a.size == 1:  # profile: one grid call
            lat0 = float(lat_a[0])
            lon0 = float(np.atleast_1d(lon)[0])
            d = msis_grid(
                time,
                [lat0 - self.dlat, lat0, lat0 + self.dlat],
                [lon0 - self.dlon, lon0, lon0 + self.dlon],
                alt_m,
                self.sw,
                self.version,
            )
            p = d["p"]  # (nlon, nlat, nalt)
            return self._finish(lat0, alt_m, p[1, 2], p[1, 0], p[2, 1], p[0, 1], d["rho"][1, 1])
        # trajectory: 5-point stencil per point
        n = lat_a.size
        lon_a = np.broadcast_to(np.asarray(lon, dtype=float), (n,))
        alt_a = np.broadcast_to(alt_m, (n,))
        lats = np.concatenate([lat_a + self.dlat, lat_a - self.dlat, lat_a, lat_a, lat_a])
        lons = np.concatenate([lon_a, lon_a, lon_a + self.dlon, lon_a - self.dlon, lon_a])
        times = np.atleast_1d(time)
        times = np.tile(times if times.size == n else np.repeat(times, n), 5)
        d = msis_points(times, lats, lons, np.tile(alt_a, 5), self.sw, self.version)
        p = d["p"].reshape(5, n)
        rho = d["rho"].reshape(5, n)[4]
        return self._finish(lat_a, alt_a, p[0], p[1], p[2], p[3], rho)


def zero_wind(time, lat, lon, alt_m):
    z = np.zeros_like(np.atleast_1d(np.asarray(alt_m, dtype=float)))
    return z, z.copy()


WindCallable = Callable[..., tuple[np.ndarray, np.ndarray]]
