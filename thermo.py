"""Thermodynamic and transport property helpers (vectorized, SI)."""

from __future__ import annotations

import numpy as np

from .constants import (
    COLLISION_DIAMETER,
    EPSILON_WATER,
    K_BOLTZMANN,
    N_AVOGADRO,
    R_UNIVERSAL,
    SPECIES_CV_OVER_R,
    SPECIES_MOLAR_MASS,
    SUTHERLAND_BETA,
    SUTHERLAND_S,
)


def speed_of_sound(T, M=0.0289644, gamma=1.4):
    """a = sqrt(gamma R T / M)."""
    return np.sqrt(np.asarray(gamma) * R_UNIVERSAL * np.asarray(T) / np.asarray(M))


def viscosity_sutherland(T):
    """Dynamic viscosity [Pa s] (Sutherland, USSA76 constants).

    Strictly valid below ~86 km; above that the continuum concept fails anyway
    (check :func:`mean_free_path`).
    """
    T = np.asarray(T, dtype=float)
    return SUTHERLAND_BETA * T**1.5 / (T + SUTHERLAND_S)


def thermal_conductivity(T):
    """Thermal conductivity [W/(m K)], USSA76 eq. 53."""
    T = np.asarray(T, dtype=float)
    return 2.64638e-3 * T**1.5 / (T + 245.4 * 10.0 ** (-12.0 / T))


def mean_free_path(T, p):
    """Mean free path [m], hard-sphere, USSA76 collision diameter."""
    return K_BOLTZMANN * np.asarray(T) / (np.sqrt(2.0) * np.pi * COLLISION_DIAMETER**2 * np.asarray(p))


def number_density(T, p):
    return np.asarray(p) / (K_BOLTZMANN * np.asarray(T))


def mixture_properties(species_m3: dict[str, np.ndarray]):
    """Mean molar mass [kg/mol] and gamma from species number densities.

    NaN densities are treated as zero (MSIS returns NaN for species it does not
    model at low altitude).
    """
    keys = [k for k in species_m3 if k in SPECIES_MOLAR_MASS]
    n = np.stack([np.nan_to_num(np.asarray(species_m3[k], dtype=float)) for k in keys])
    shape = (len(keys),) + (1,) * (n.ndim - 1)
    mm = np.array([SPECIES_MOLAR_MASS[k] for k in keys]).reshape(shape)
    cv = np.array([SPECIES_CV_OVER_R[k] for k in keys]).reshape(shape)
    ntot = n.sum(axis=0)
    x = n / np.where(ntot > 0, ntot, 1.0)
    M = (x * mm).sum(axis=0)
    cv_mix = (x * cv).sum(axis=0)
    gamma = (cv_mix + 1.0) / cv_mix
    return M, gamma, ntot


# --- Moisture -------------------------------------------------------------------

def saturation_vapor_pressure(T, over_ice_below_freezing=True):
    """Saturation vapor pressure [Pa]. Buck (1996) over water/ice."""
    T = np.asarray(T, dtype=float)
    tc = T - 273.15
    e_w = 611.21 * np.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))
    if not over_ice_below_freezing:
        return e_w
    e_i = 611.15 * np.exp((23.036 - tc / 333.7) * (tc / (279.82 + tc)))
    return np.where(tc < 0.0, e_i, e_w)


def vapor_pressure_from_q(q, p):
    q = np.asarray(q, dtype=float)
    return q * np.asarray(p) / (EPSILON_WATER + (1.0 - EPSILON_WATER) * q)


def q_from_vapor_pressure(e, p):
    e = np.asarray(e, dtype=float)
    return EPSILON_WATER * e / (np.asarray(p) - (1.0 - EPSILON_WATER) * e)


def dewpoint_from_vapor_pressure(e):
    """Inverse Magnus (over water) [K]."""
    e = np.maximum(np.asarray(e, dtype=float), 1e-10)
    g = np.log(e / 611.2)
    return 273.15 + 243.5 * g / (17.67 - g)


def vapor_pressure_from_dewpoint(Td):
    tc = np.asarray(Td, dtype=float) - 273.15
    return 611.2 * np.exp(17.67 * tc / (tc + 243.5))


def virtual_temperature(T, q):
    return np.asarray(T) * (1.0 + (1.0 / EPSILON_WATER - 1.0) * np.asarray(q))


def moist_molar_mass(q, M_dry=0.0289644):
    """Molar mass of moist air from specific humidity."""
    q = np.asarray(q, dtype=float)
    return 1.0 / ((1.0 - q) / M_dry + q / (EPSILON_WATER * M_dry))


__all__ = [
    "speed_of_sound",
    "viscosity_sutherland",
    "thermal_conductivity",
    "mean_free_path",
    "number_density",
    "mixture_properties",
    "saturation_vapor_pressure",
    "vapor_pressure_from_q",
    "q_from_vapor_pressure",
    "dewpoint_from_vapor_pressure",
    "vapor_pressure_from_dewpoint",
    "virtual_temperature",
    "moist_molar_mass",
    "N_AVOGADRO",
]
