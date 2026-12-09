"""Surface-layer wind profiles (Monin-Obukhov similarity).

Typical aerodynamic roughness lengths z0 [m]:

    dry lake bed / playa (Black Rock)  0.0002 - 0.001
    short grass                        0.01
    desert scrub / sagebrush           0.03 - 0.1
"""

from __future__ import annotations

import numpy as np

KAPPA = 0.4  # von Karman constant


# ---------------------------------------------------------------------------
# Similarity theory
# ---------------------------------------------------------------------------

def _stability_correction(zeta):
    """Integrated stability function for momentum, psi_m(z / L) (Businger-Dyer / Paulson).

    Stable: phi_m = 1 + 5 zeta up to zeta = 1, then phi_m = 6 (a Holtslag-style
    extension), so psi_m = -5 - 5 ln(zeta) beyond it.
    """
    zeta = np.asarray(zeta, dtype=float)
    psi = np.zeros_like(zeta)

    stable = (zeta > 0) & (zeta <= 1)
    psi[stable] = -5.0 * zeta[stable]

    very_stable = zeta > 1
    psi[very_stable] = -5.0 - 5.0 * np.log(zeta[very_stable])

    unstable = zeta < 0
    x = (1.0 - 16.0 * zeta[unstable]) ** 0.25
    psi[unstable] = 2 * np.log((1 + x) / 2) + np.log((1 + x**2) / 2) - 2 * np.arctan(x) + np.pi / 2
    return psi


def _psi_at(value):
    """:func:`_stability_correction` of one scalar."""
    return _stability_correction(np.atleast_1d(value))[0]


def log_wind_speed(z_agl, u_ref, z_ref=10.0, z0=0.0005, obukhov_length=None):
    """Wind speed versus height from one reference measurement (log law).

    Parameters
    ----------
    z_agl:
        Heights above the ground [m].
    u_ref:
        Measured wind speed [m/s] at ``z_ref``.
    z_ref:
        Measurement height [m]. Default 10 m.
    z0:
        Roughness length [m].
    obukhov_length:
        Obukhov length L [m]: ``None`` or ``inf`` is neutral, L > 0 stable
        (night), L < 0 unstable (sunny afternoon over a playa, typically -10 to -100 m).

    Returns
    -------
    numpy.ndarray
        Wind speed [m/s] at ``z_agl``.
    """
    z = np.maximum(np.asarray(z_agl, dtype=float), z0 * 1.01)
    if obukhov_length is None or np.isinf(obukhov_length):
        shape_at_z = np.log(z / z0)
        shape_at_ref = np.log(z_ref / z0)
    else:
        L = float(obukhov_length)
        shape_at_z = np.log(z / z0) - _stability_correction(z / L) + _psi_at(z0 / L)
        shape_at_ref = np.log(z_ref / z0) - _psi_at(z_ref / L) + _psi_at(z0 / L)
    return u_ref * shape_at_z / shape_at_ref


def power_law_wind_speed(z_agl, u_ref, z_ref=10.0, alpha=1.0 / 7.0):
    """Wind speed [m/s] at ``z_agl`` [m] from the power law u = u_ref (z / z_ref)^alpha."""
    return u_ref * (np.maximum(np.asarray(z_agl, dtype=float), 0.0) / z_ref) ** alpha


def friction_velocity(u_ref, z_ref=10.0, z0=0.0005):
    """Neutral friction velocity u* [m/s] from a wind speed u_ref [m/s] at z_ref [m]."""
    return KAPPA * u_ref / np.log(z_ref / z0)


# ---------------------------------------------------------------------------
# Blending into a profile
# ---------------------------------------------------------------------------

def blend_surface_layer(alt, u, v, ground_alt, bl_depth=1000.0, z0=0.0005, obukhov_length=None):
    """Give the lowest ``bl_depth`` metres of a wind profile a similarity-theory shape.

    The wind direction is kept; the speed becomes a log profile that matches
    the input speed at the top of the layer, blended over the top 20 % of it.

    Parameters
    ----------
    alt:
        Altitudes [m MSL].
    u, v:
        East and north wind [m/s] at ``alt``.
    ground_alt:
        Ground altitude [m MSL].
    bl_depth:
        Depth of the layer [m].
    z0, obukhov_length:
        Roughness length [m] and Obukhov length [m] (see :func:`log_wind_speed`).

    Returns
    -------
    tuple
        The new ``(u, v)``.
    """
    alt = np.asarray(alt, dtype=float)
    height_agl = alt - ground_alt
    i_top = min(np.searchsorted(alt, ground_alt + bl_depth), alt.size - 1)
    speed_at_top = np.hypot(u[i_top], v[i_top])
    speed = np.hypot(u, v)

    target_speed = speed_at_top * log_wind_speed(height_agl, 1.0, bl_depth, z0, obukhov_length)
    below_top = height_agl < bl_depth
    transition = np.clip((bl_depth - height_agl) / (0.2 * bl_depth), 0.0, 1.0)
    new_speed = np.where(below_top, transition * target_speed + (1 - transition) * speed, speed)

    has_wind = speed > 1e-9
    scale = np.where(has_wind, new_speed / np.where(has_wind, speed, 1.0), 0.0)
    return u * scale, v * scale
