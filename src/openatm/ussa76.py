"""U.S. Standard Atmosphere 1976, 0-86 km geometric (the exact table algorithm).

Above 86 km the USSA76 needs a multi-species diffusion integration; openatm
uses NRLMSIS 2.x there instead (see :mod:`openatm.msis`).
"""

from __future__ import annotations

import numpy as np

from .constants import G0, R_USSA76
from .geodesy import geopotential_height_ussa76

M0 = 0.0289644  # kg/mol, sea-level molar mass

# Layer bases [m'] and the temperature gradient above each [K/m']
_LAYER_BASE_HEIGHT = np.array([0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0, 84.8520]) * 1e3
_LAYER_LAPSE_RATE = np.array([-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0]) * 1e-3

# Molar mass ratio M / M0 between 80 and 86 km (USSA76 Table 8)
_MOLAR_MASS_RATIO_ALT = np.arange(80.0, 86.01, 0.5) * 1e3
_MOLAR_MASS_RATIO = np.array(
    [1.0, 0.999996, 0.999989, 0.999971, 0.999941, 0.999909, 0.999870,
     0.999829, 0.999786, 0.999741, 0.999694, 0.999641, 0.999579]
)


def _layer_base_values():
    """Molecular-scale temperature and pressure at each layer base."""
    base_temperature = [288.15]
    base_pressure = [101325.0]
    for i in range(len(_LAYER_LAPSE_RATE)):
        thickness = _LAYER_BASE_HEIGHT[i + 1] - _LAYER_BASE_HEIGHT[i]
        T_base, p_base, lapse = base_temperature[-1], base_pressure[-1], _LAYER_LAPSE_RATE[i]
        if lapse == 0.0:
            p_top = p_base * np.exp(-G0 * M0 * thickness / (R_USSA76 * T_base))
        else:
            p_top = p_base * (T_base / (T_base + lapse * thickness)) ** (G0 * M0 / (R_USSA76 * lapse))
        base_temperature.append(T_base + lapse * thickness)
        base_pressure.append(p_top)
    return np.array(base_temperature), np.array(base_pressure)


_BASE_TEMPERATURE, _BASE_PRESSURE = _layer_base_values()


def ussa76(alt_m):
    """U.S. Standard Atmosphere 1976 state at geometric altitude(s).

    Parameters
    ----------
    alt_m:
        Geometric altitude [m], scalar or array, between -5 and 86 km.

    Returns
    -------
    dict
        ``T`` [K], ``p`` [Pa], ``rho`` [kg/m^3] and ``M`` [kg/mol]: floats
        for a scalar altitude, arrays otherwise.
    """
    z = np.atleast_1d(np.asarray(alt_m, dtype=float))
    if np.any(z > 86000.0 + 1e-6) or np.any(z < -5000.0):
        raise ValueError("ussa76 valid for -5 km <= z <= 86 km; use MSIS above")
    h = geopotential_height_ussa76(z)
    layer = np.clip(np.searchsorted(_LAYER_BASE_HEIGHT, h, side="right") - 1, 0, len(_LAYER_LAPSE_RATE) - 1)
    lapse = _LAYER_LAPSE_RATE[layer]
    height_above_base = h - _LAYER_BASE_HEIGHT[layer]
    molecular_temperature = _BASE_TEMPERATURE[layer] + lapse * height_above_base

    with np.errstate(divide="ignore", invalid="ignore"):
        exponent = G0 * M0 / (R_USSA76 * np.where(lapse == 0, 1.0, lapse))
        p_gradient_layer = _BASE_PRESSURE[layer] * (_BASE_TEMPERATURE[layer] / molecular_temperature) ** exponent
    p_isothermal_layer = _BASE_PRESSURE[layer] * np.exp(
        -G0 * M0 * height_above_base / (R_USSA76 * _BASE_TEMPERATURE[layer])
    )
    p = np.where(lapse == 0.0, p_isothermal_layer, p_gradient_layer)

    ratio = np.interp(z, _MOLAR_MASS_RATIO_ALT, _MOLAR_MASS_RATIO, left=1.0, right=_MOLAR_MASS_RATIO[-1])
    T = molecular_temperature * ratio
    M = M0 * ratio
    rho = p * M0 / (R_USSA76 * molecular_temperature)

    out = dict(T=T, p=p, rho=rho, M=M)
    if np.ndim(alt_m) == 0:
        out = {name: values[0] for name, values in out.items()}
    return out
