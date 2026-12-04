"""U.S. Standard Atmosphere 1976, 0-86 km geometric (exact table algorithm).

Above 86 km the USSA76 requires a multi-species diffusion integration; this
package uses NRLMSIS 2.x there instead (see :mod:`openatm.msis`).
"""

from __future__ import annotations

import numpy as np

from .constants import G0, R_USSA76
from .geodesy import geopotential_height_ussa76

M0 = 0.0289644  # kg/mol
_HB = np.array([0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0, 84.8520]) * 1e3  # m'
_LB = np.array([-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0]) * 1e-3  # K/m'

# Molecular-to-kinetic temperature ratio M/M0 between 80 and 86 km (Table 8)
_ZM = np.arange(80.0, 86.01, 0.5) * 1e3
_MRATIO = np.array(
    [1.0, 0.999996, 0.999989, 0.999971, 0.999941, 0.999909, 0.999870,
     0.999829, 0.999786, 0.999741, 0.999694, 0.999641, 0.999579]
)


def _base_values():
    tb = [288.15]
    pb = [101325.0]
    for i in range(len(_LB)):
        dh = _HB[i + 1] - _HB[i]
        t0, p0, L = tb[-1], pb[-1], _LB[i]
        if L == 0.0:
            p1 = p0 * np.exp(-G0 * M0 * dh / (R_USSA76 * t0))
        else:
            p1 = p0 * (t0 / (t0 + L * dh)) ** (G0 * M0 / (R_USSA76 * L))
        tb.append(t0 + L * dh)
        pb.append(p1)
    return np.array(tb), np.array(pb)


_TB, _PB = _base_values()


def ussa76(alt_m):
    """Return dict(T, p, rho, M) for geometric altitude(s) in metres, -5..86 km."""
    z = np.atleast_1d(np.asarray(alt_m, dtype=float))
    if np.any(z > 86000.0 + 1e-6) or np.any(z < -5000.0):
        raise ValueError("ussa76 valid for -5 km <= z <= 86 km; use MSIS above")
    h = geopotential_height_ussa76(z)
    i = np.clip(np.searchsorted(_HB, h, side="right") - 1, 0, len(_LB) - 1)
    L = _LB[i]
    dh = h - _HB[i]
    tm = _TB[i] + L * dh
    with np.errstate(divide="ignore", invalid="ignore"):
        p_grad = _PB[i] * (_TB[i] / tm) ** (G0 * M0 / (R_USSA76 * np.where(L == 0, 1.0, L)))
    p_iso = _PB[i] * np.exp(-G0 * M0 * dh / (R_USSA76 * _TB[i]))
    p = np.where(L == 0.0, p_iso, p_grad)
    ratio = np.interp(z, _ZM, _MRATIO, left=1.0, right=_MRATIO[-1])
    T = tm * ratio
    M = M0 * ratio
    rho = p * M0 / (R_USSA76 * tm)
    out = dict(T=T, p=p, rho=rho, M=M)
    if np.ndim(alt_m) == 0:
        out = {k: v[0] for k, v in out.items()}
    return out
