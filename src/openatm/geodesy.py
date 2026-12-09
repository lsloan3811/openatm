"""WGS84 geodesy, normal gravity and geopotential.

Altitudes in openatm are geodetic heights above the WGS84 ellipsoid, treated
as height above mean sea level. The geoid undulation at Black Rock is about
-20 m; apply it yourself if you need that precision.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    G0,
    R0_USSA76,
    WGS84_A,
    WGS84_B,
    WGS84_E2,
    WGS84_F,
    WGS84_GE,
    WGS84_K,
    WGS84_M,
    WGS84_OMEGA,
)


# ---------------------------------------------------------------------------
# Gravity and geopotential
# ---------------------------------------------------------------------------

def _surface_gravity(sin_lat_squared):
    """Somigliana normal gravity on the ellipsoid [m/s^2]."""
    return WGS84_GE * (1.0 + WGS84_K * sin_lat_squared) / np.sqrt(1.0 - WGS84_E2 * sin_lat_squared)


def normal_gravity(lat_deg, alt_m):
    """WGS84 normal gravity [m/s^2] at a geodetic latitude and height.

    Somigliana's closed form on the ellipsoid plus the second-order free-air
    expansion in height (NIMA TR8350.2 eq. 4-3). Good to ~1e-6 relative below
    ~200 km.

    Parameters
    ----------
    lat_deg:
        Geodetic latitude [deg].
    alt_m:
        Height above the ellipsoid [m].
    """
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(alt_m, dtype=float)
    sin_lat_squared = np.sin(lat) ** 2
    g_surface = _surface_gravity(sin_lat_squared)
    a = WGS84_A
    return g_surface * (
        1.0
        - 2.0 / a * (1.0 + WGS84_F + WGS84_M - 2.0 * WGS84_F * sin_lat_squared) * h
        + 3.0 / a**2 * h**2
    )


def geopotential(lat_deg, alt_m):
    """Geopotential above the ellipsoid surface [m^2/s^2]: the integral of
    :func:`normal_gravity` over height."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(alt_m, dtype=float)
    sin_lat_squared = np.sin(lat) ** 2
    g_surface = _surface_gravity(sin_lat_squared)
    a = WGS84_A
    linear_coefficient = 2.0 / a * (1.0 + WGS84_F + WGS84_M - 2.0 * WGS84_F * sin_lat_squared)
    quadratic_coefficient = 3.0 / a**2
    return g_surface * (h - 0.5 * linear_coefficient * h**2 + quadratic_coefficient * h**3 / 3.0)


def geometric_from_geopotential(phi, lat_deg, tol=1e-4, max_iter=20):
    """Geometric height [m] from geopotential ``phi`` [m^2/s^2]: inverts
    :func:`geopotential` by Newton iteration to ``tol`` metres."""
    phi = np.asarray(phi, dtype=float)
    z = phi / G0  # first guess
    for _ in range(max_iter):
        residual = geopotential(lat_deg, z) - phi
        step = residual / normal_gravity(lat_deg, z)
        z = z - step
        if np.all(np.abs(step) < tol):
            break
    return z


def geopotential_height_ussa76(z_geometric):
    """USSA76 geopotential altitude H [m'] from geometric altitude z [m]."""
    z = np.asarray(z_geometric, dtype=float)
    return R0_USSA76 * z / (R0_USSA76 + z)


def geometric_height_ussa76(h_geopotential):
    """Geometric altitude [m] from USSA76 geopotential altitude [m']:
    the inverse of :func:`geopotential_height_ussa76`."""
    h = np.asarray(h_geopotential, dtype=float)
    return R0_USSA76 * h / (R0_USSA76 - h)


def coriolis_parameter(lat_deg):
    """Coriolis parameter f = 2 Omega sin(lat) [1/s]."""
    return 2.0 * WGS84_OMEGA * np.sin(np.radians(lat_deg))


# ---------------------------------------------------------------------------
# Ellipsoid geometry
# ---------------------------------------------------------------------------

def radii_of_curvature(lat_deg):
    """Meridional (M) and prime-vertical (N) radii of curvature [m] at a latitude.

    Returns
    -------
    tuple
        ``(M, N)``.
    """
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    sin_lat_squared = np.sin(lat) ** 2
    w = np.sqrt(1.0 - WGS84_E2 * sin_lat_squared)
    prime_vertical = WGS84_A / w
    meridional = WGS84_A * (1.0 - WGS84_E2) / w**3
    return meridional, prime_vertical


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    """Earth-centred, Earth-fixed coordinates (x, y, z) [m] of a geodetic position."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    h = np.asarray(alt_m, dtype=float)
    _, prime_vertical = radii_of_curvature(np.degrees(lat))
    x = (prime_vertical + h) * np.cos(lat) * np.cos(lon)
    y = (prime_vertical + h) * np.cos(lat) * np.sin(lon)
    z = (prime_vertical * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """Geodetic (lat [deg], lon [deg], height [m]) of ECEF coordinates [m].

    Bowring's method with two refinements: sub-millimetre below 1000 km.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    a, b, e2 = WGS84_A, WGS84_B, WGS84_E2
    second_eccentricity_squared = (a**2 - b**2) / b**2
    distance_from_axis = np.hypot(x, y)
    lon = np.arctan2(y, x)
    theta = np.arctan2(z * a, distance_from_axis * b)
    lat = np.arctan2(
        z + second_eccentricity_squared * b * np.sin(theta) ** 3,
        distance_from_axis - e2 * a * np.cos(theta) ** 3,
    )
    for _ in range(2):
        prime_vertical = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        h = distance_from_axis / np.cos(lat) - prime_vertical
        lat = np.arctan2(z, distance_from_axis * (1.0 - e2 * prime_vertical / (prime_vertical + h)))
    prime_vertical = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    h = distance_from_axis / np.cos(lat) - prime_vertical
    return np.degrees(lat), np.degrees(lon), h


def horizontal_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance [m] between two positions [deg].

    Uses a sphere of the local mean radius of curvature: fine below ~1000 km.
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    meridional, prime_vertical = radii_of_curvature(np.degrees(0.5 * (lat1 + lat2)))
    radius = np.sqrt(meridional * prime_vertical)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    haversine = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
