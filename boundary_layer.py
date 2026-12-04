"""Surface-layer wind profiles (Monin-Obukhov similarity) and launch-site helpers.

Typical aerodynamic roughness lengths z0 [m]:
    dry lake bed / playa (Black Rock) 0.0002 - 0.001
    short grass                       0.01
    desert scrub / sagebrush          0.03 - 0.1
"""

from __future__ import annotations

import numpy as np

KAPPA = 0.4  # von Karman constant


def _psi_m(zeta):
    """Integrated stability function for momentum (Businger-Dyer / Paulson)."""
    zeta = np.asarray(zeta, dtype=float)
    out = np.zeros_like(zeta)
    # stable: Businger-Dyer phi_m = 1 + 5 zeta up to zeta = 1, then phi_m = 6
    # (constant; Holtslag-style extension), so psi_m = -5 - 5 ln(zeta) beyond.
    st = (zeta > 0) & (zeta <= 1)
    out[st] = -5.0 * zeta[st]
    vs = zeta > 1
    out[vs] = -5.0 - 5.0 * np.log(zeta[vs])
    un = zeta < 0
    x = (1.0 - 16.0 * zeta[un]) ** 0.25
    out[un] = 2 * np.log((1 + x) / 2) + np.log((1 + x**2) / 2) - 2 * np.arctan(x) + np.pi / 2
    return out


def log_wind_speed(z_agl, u_ref, z_ref=10.0, z0=0.0005, obukhov_length=None):
    """Wind speed at height z_agl [m] given a reference measurement.

    obukhov_length L [m]: None/inf = neutral; L>0 stable (night); L<0 unstable
    (sunny afternoon over the playa, typically -10..-100 m).
    """
    z = np.maximum(np.asarray(z_agl, dtype=float), z0 * 1.01)
    if obukhov_length is None or np.isinf(obukhov_length):
        fz = np.log(z / z0)
        fr = np.log(z_ref / z0)
    else:
        L = float(obukhov_length)
        fz = np.log(z / z0) - _psi_m(z / L) + _psi_m(np.atleast_1d(z0 / L))[0]
        fr = np.log(z_ref / z0) - _psi_m(np.atleast_1d(z_ref / L))[0] + _psi_m(np.atleast_1d(z0 / L))[0]
    return u_ref * fz / fr


def power_law_wind_speed(z_agl, u_ref, z_ref=10.0, alpha=1.0 / 7.0):
    return u_ref * (np.maximum(np.asarray(z_agl, dtype=float), 0.0) / z_ref) ** alpha


def friction_velocity(u_ref, z_ref=10.0, z0=0.0005):
    """Neutral friction velocity u* [m/s]."""
    return KAPPA * u_ref / np.log(z_ref / z0)


def blend_surface_layer(alt, u, v, ground_alt, bl_depth=1000.0, z0=0.0005, obukhov_length=None):
    """Impose a similarity-theory shape below ``bl_depth`` AGL.

    Wind direction is kept from the input; speed is replaced by a log profile
    that matches the input speed at the top of the layer. Returns (u, v).
    """
    alt = np.asarray(alt, dtype=float)
    zagl = alt - ground_alt
    i_top = np.searchsorted(alt, ground_alt + bl_depth)
    i_top = min(i_top, alt.size - 1)
    spd_top = np.hypot(u[i_top], v[i_top])
    spd = np.hypot(u, v)
    shape = log_wind_speed(zagl, 1.0, bl_depth, z0, obukhov_length)
    target = spd_top * shape
    below = zagl < bl_depth
    # smooth transition over top 20% of the layer
    w = np.clip((bl_depth - zagl) / (0.2 * bl_depth), 0.0, 1.0)
    new_spd = np.where(below, w * target + (1 - w) * spd, spd)
    scale = np.where(spd > 1e-9, new_spd / np.where(spd > 1e-9, spd, 1.0), 0.0)
    return u * scale, v * scale
