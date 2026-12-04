"""WGS84 geodesy, normal gravity, and geopotential conversions.

Altitudes in this package are geodetic heights above the WGS84 ellipsoid, which
we treat as equivalent to height above mean sea level (geoid undulation at
Black Rock is ~ -20 m; apply it yourself if you need that precision).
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


def normal_gravity(lat_deg, alt_m):
    """WGS84 normal gravity magnitude [m/s^2] at geodetic latitude and height.

    Somigliana closed form at the ellipsoid plus the second-order free-air
    expansion in height (NIMA TR8350.2 eq. 4-3). Good to ~1e-6 relative below
    ~200 km.
    """
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(alt_m, dtype=float)
    s2 = np.sin(lat) ** 2
    g_surf = WGS84_GE * (1.0 + WGS84_K * s2) / np.sqrt(1.0 - WGS84_E2 * s2)
    a = WGS84_A
    return g_surf * (
        1.0
        - 2.0 / a * (1.0 + WGS84_F + WGS84_M - 2.0 * WGS84_F * s2) * h
        + 3.0 / a**2 * h**2
    )


def geopotential(lat_deg, alt_m):
    """Geopotential (relative to ellipsoid surface) [m^2/s^2] = integral of g dz."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(alt_m, dtype=float)
    s2 = np.sin(lat) ** 2
    g_surf = WGS84_GE * (1.0 + WGS84_K * s2) / np.sqrt(1.0 - WGS84_E2 * s2)
    a = WGS84_A
    c1 = 2.0 / a * (1.0 + WGS84_F + WGS84_M - 2.0 * WGS84_F * s2)
    c2 = 3.0 / a**2
    return g_surf * (h - 0.5 * c1 * h**2 + c2 * h**3 / 3.0)


def geometric_from_geopotential(phi, lat_deg, tol=1e-4, max_iter=20):
    """Invert :func:`geopotential` (Newton). phi in m^2/s^2 -> geometric height m."""
    phi = np.asarray(phi, dtype=float)
    z = phi / G0  # first guess
    for _ in range(max_iter):
        f = geopotential(lat_deg, z) - phi
        dz = f / normal_gravity(lat_deg, z)
        z = z - dz
        if np.all(np.abs(dz) < tol):
            break
    return z


def geopotential_height_ussa76(z_geometric):
    """USSA76 geopotential altitude H [m'] from geometric altitude z [m]."""
    z = np.asarray(z_geometric, dtype=float)
    return R0_USSA76 * z / (R0_USSA76 + z)


def geometric_height_ussa76(h_geopotential):
    """Inverse of :func:`geopotential_height_ussa76`."""
    h = np.asarray(h_geopotential, dtype=float)
    return R0_USSA76 * h / (R0_USSA76 - h)


def coriolis_parameter(lat_deg):
    return 2.0 * WGS84_OMEGA * np.sin(np.radians(lat_deg))


def radii_of_curvature(lat_deg):
    """Meridional (M) and prime-vertical (N) radii of curvature [m]."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    s2 = np.sin(lat) ** 2
    w = np.sqrt(1.0 - WGS84_E2 * s2)
    n = WGS84_A / w
    m = WGS84_A * (1.0 - WGS84_E2) / w**3
    return m, n


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    h = np.asarray(alt_m, dtype=float)
    _, n = radii_of_curvature(np.degrees(lat))
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """Bowring's method with two refinements (sub-mm below 1000 km)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    a, b, e2 = WGS84_A, WGS84_B, WGS84_E2
    ep2 = (a**2 - b**2) / b**2
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    theta = np.arctan2(z * a, p * b)
    lat = np.arctan2(z + ep2 * b * np.sin(theta) ** 3, p - e2 * a * np.cos(theta) ** 3)
    for _ in range(2):
        n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - e2 * n / (n + h)))
    n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def horizontal_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance [m] on a sphere of the local mean radius (fine < 1000 km)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    m, n = radii_of_curvature(np.degrees(0.5 * (lat1 + lat2)))
    r = np.sqrt(m * n)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
