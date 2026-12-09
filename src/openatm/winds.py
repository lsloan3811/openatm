"""Mean wind models for altitudes without reanalysis data.

Default: the geostrophic wind diagnosed from NRLMSIS pressure gradients at
constant geometric altitude (the same physics used to derive the CIRA-86
middle-atmosphere wind climatology). It is valid away from the equator and
below ~100 km; above that, ion drag and viscosity break geostrophy, so the
wind fades to zero between 110 and 150 km. The speed is smoothly limited to
150 m/s. Tidal winds are not captured; the perturbation model's wind sigmas
represent them.

To use HWM14 instead (e.g. through ``pyhwm2014``, if you can compile it), pass
any callable ``f(time, lat, lon, alt_m) -> (u, v)`` as ``upper_wind_model``.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from .geodesy import coriolis_parameter, radii_of_curvature
from .msis import SpaceWeather, msis_grid, msis_points


class WindModel(Protocol):
    """Any callable ``(time, lat, lon, alt_m) -> (u, v)`` [m/s, east and north]."""

    def __call__(self, time, lat, lon, alt_m) -> tuple[np.ndarray, np.ndarray]: ...


WindCallable = Callable[..., tuple[np.ndarray, np.ndarray]]


class GeostrophicMSIS:
    """Geostrophic wind from NRLMSIS pressure gradients.

    Parameters
    ----------
    space_weather:
        Space weather for MSIS.
    dlat_deg, dlon_deg:
        Half-spacing of the finite-difference stencil [deg].
    equator_cutoff_deg:
        Latitude below which the wind tapers to zero (geostrophy fails at the
        equator); the taper is 5 degrees wide.
    max_speed:
        Speeds are limited smoothly to this [m/s] (``max_speed * tanh(speed / max_speed)``).
    fade_top_km:
        (bottom, top) [km] of the cosine fade to zero wind.
    version:
        MSIS version.
    """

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

    def _wind_from_pressures(self, lat, alt_m, p_north, p_south, p_east, p_west, rho):
        """Geostrophic (u, v) from the stencil pressures, tapered and limited."""
        meridional_radius, prime_vertical_radius = radii_of_curvature(lat)
        dy = 2.0 * np.radians(self.dlat) * meridional_radius
        dx = 2.0 * np.radians(self.dlon) * prime_vertical_radius * np.cos(np.radians(lat))
        f = coriolis_parameter(lat)
        f_safe = np.where(np.abs(f) < 1e-6, np.sign(f + 1e-30) * 1e-6, f)
        u_geo = -(p_north - p_south) / dy / (rho * f_safe)
        v_geo = (p_east - p_west) / dx / (rho * f_safe)

        equator_taper = np.clip((np.abs(lat) - self.eq) / 5.0, 0.0, 1.0)
        z_km = np.asarray(alt_m) / 1e3
        fade_bottom, fade_top = self.fade
        top_fade = np.clip((fade_top - z_km) / (fade_top - fade_bottom), 0.0, 1.0)
        top_fade = 0.5 - 0.5 * np.cos(np.pi * top_fade)
        speed = np.hypot(u_geo, v_geo)
        speed_limit = self.vmax * np.tanh(speed / self.vmax) / np.where(speed > 0, speed, 1.0)
        factor = equator_taper * top_fade * speed_limit
        return u_geo * factor, v_geo * factor

    def __call__(self, time, lat, lon, alt_m):
        """East and north wind [m/s].

        With one ``lat``/``lon``: a vertical profile at ``alt_m`` (one MSIS grid
        call). With arrays: one value per point, e.g. along a trajectory.
        """
        alt_m = np.atleast_1d(np.asarray(alt_m, dtype=float))
        lat_array = np.atleast_1d(np.asarray(lat, dtype=float))
        if lat_array.size == 1:
            return self._profile(time, float(lat_array[0]), float(np.atleast_1d(lon)[0]), alt_m)
        return self._points(time, lat_array, lon, alt_m)

    def _profile(self, time, lat0, lon0, alt_m):
        """Vertical profile: a 3 x 3 MSIS grid around the point."""
        grid = msis_grid(
            time,
            [lat0 - self.dlat, lat0, lat0 + self.dlat],
            [lon0 - self.dlon, lon0, lon0 + self.dlon],
            alt_m,
            self.sw,
            self.version,
        )
        p = grid["p"]  # (nlon, nlat, nalt)
        return self._wind_from_pressures(lat0, alt_m, p[1, 2], p[1, 0], p[2, 1], p[0, 1], grid["rho"][1, 1])

    def _points(self, time, lat_array, lon, alt_m):
        """Scattered points: a 5-point stencil (N, S, E, W, centre) per point."""
        n = lat_array.size
        lon_array = np.broadcast_to(np.asarray(lon, dtype=float), (n,))
        alt_array = np.broadcast_to(alt_m, (n,))
        lats = np.concatenate([lat_array + self.dlat, lat_array - self.dlat, lat_array, lat_array, lat_array])
        lons = np.concatenate([lon_array, lon_array, lon_array + self.dlon, lon_array - self.dlon, lon_array])
        times = np.atleast_1d(time)
        times = np.tile(times if times.size == n else np.repeat(times, n), 5)
        result = msis_points(times, lats, lons, np.tile(alt_array, 5), self.sw, self.version)
        p = result["p"].reshape(5, n)
        rho = result["rho"].reshape(5, n)[4]
        return self._wind_from_pressures(lat_array, alt_array, p[0], p[1], p[2], p[3], rho)


def zero_wind(time, lat, lon, alt_m):
    """A wind model with no wind: ``(0, 0)`` at every altitude."""
    zeros = np.zeros_like(np.atleast_1d(np.asarray(alt_m, dtype=float)))
    return zeros, zeros.copy()
