"""Thermodynamic, transport and moisture properties of air.

Every function accepts scalars or numpy arrays and works element by element.
All units are SI.
"""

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


# ---------------------------------------------------------------------------
# Gas properties
# ---------------------------------------------------------------------------

def speed_of_sound(T, M=0.0289644, gamma=1.4):
    """Speed of sound [m/s]: a = sqrt(gamma R T / M).

    Parameters
    ----------
    T:
        Temperature [K].
    M:
        Mean molar mass [kg/mol]. Default dry air.
    gamma:
        Ratio of specific heats. Default 1.4.
    """
    return np.sqrt(np.asarray(gamma) * R_UNIVERSAL * np.asarray(T) / np.asarray(M))


def viscosity_sutherland(T):
    """Dynamic viscosity [Pa s] from Sutherland's law with the USSA76 constants.

    Strictly valid below ~86 km; above that the continuum concept fails anyway
    (check :func:`mean_free_path`).
    """
    T = np.asarray(T, dtype=float)
    return SUTHERLAND_BETA * T**1.5 / (T + SUTHERLAND_S)


def thermal_conductivity(T):
    """Thermal conductivity [W/(m K)], USSA76 equation 53."""
    T = np.asarray(T, dtype=float)
    return 2.64638e-3 * T**1.5 / (T + 245.4 * 10.0 ** (-12.0 / T))


def mean_free_path(T, p):
    """Mean free path [m] of hard spheres with the USSA76 collision diameter.

    Parameters
    ----------
    T:
        Temperature [K].
    p:
        Pressure [Pa].
    """
    return K_BOLTZMANN * np.asarray(T) / (np.sqrt(2.0) * np.pi * COLLISION_DIAMETER**2 * np.asarray(p))


def number_density(T, p):
    """Total number density [1/m^3] of an ideal gas at temperature T [K] and pressure p [Pa]."""
    return np.asarray(p) / (K_BOLTZMANN * np.asarray(T))


def mixture_properties(species_m3: dict[str, np.ndarray]):
    """Mean molar mass and ratio of specific heats of a gas mixture.

    Parameters
    ----------
    species_m3:
        Number density [1/m^3] of each species, keyed by NRLMSIS species name
        (``"N2"``, ``"O2"``, ``"O"``, ...). Unknown names are ignored, and NaN
        densities count as zero (MSIS returns NaN for the species it does not
        model at low altitude).

    Returns
    -------
    tuple
        ``(M, gamma, total_number_density)``: mean molar mass [kg/mol], ratio
        of specific heats [-] and total number density [1/m^3].
    """
    names = [name for name in species_m3 if name in SPECIES_MOLAR_MASS]
    densities = np.stack([np.nan_to_num(np.asarray(species_m3[name], dtype=float)) for name in names])
    column_shape = (len(names),) + (1,) * (densities.ndim - 1)
    molar_mass = np.array([SPECIES_MOLAR_MASS[name] for name in names]).reshape(column_shape)
    cv_over_r = np.array([SPECIES_CV_OVER_R[name] for name in names]).reshape(column_shape)

    total_density = densities.sum(axis=0)
    mole_fraction = densities / np.where(total_density > 0, total_density, 1.0)
    M = (mole_fraction * molar_mass).sum(axis=0)
    cv_mixture = (mole_fraction * cv_over_r).sum(axis=0)
    gamma = (cv_mixture + 1.0) / cv_mixture
    return M, gamma, total_density


# ---------------------------------------------------------------------------
# Moisture
# ---------------------------------------------------------------------------

def saturation_vapor_pressure(T, over_ice_below_freezing=True):
    """Saturation vapor pressure [Pa], Buck (1996).

    Parameters
    ----------
    T:
        Temperature [K].
    over_ice_below_freezing:
        Below 0 C, use the formula over ice (default) instead of over water.
    """
    T = np.asarray(T, dtype=float)
    celsius = T - 273.15
    over_water = 611.21 * np.exp((18.678 - celsius / 234.5) * (celsius / (257.14 + celsius)))
    if not over_ice_below_freezing:
        return over_water
    over_ice = 611.15 * np.exp((23.036 - celsius / 333.7) * (celsius / (279.82 + celsius)))
    return np.where(celsius < 0.0, over_ice, over_water)


def vapor_pressure_from_q(q, p):
    """Water vapor partial pressure [Pa] from specific humidity q [kg/kg] and pressure p [Pa]."""
    q = np.asarray(q, dtype=float)
    return q * np.asarray(p) / (EPSILON_WATER + (1.0 - EPSILON_WATER) * q)


def q_from_vapor_pressure(e, p):
    """Specific humidity [kg/kg] from vapor pressure e [Pa] and pressure p [Pa]."""
    e = np.asarray(e, dtype=float)
    return EPSILON_WATER * e / (np.asarray(p) - (1.0 - EPSILON_WATER) * e)


def dewpoint_from_vapor_pressure(e):
    """Dewpoint [K] from vapor pressure e [Pa] (inverse Magnus formula, over water)."""
    e = np.maximum(np.asarray(e, dtype=float), 1e-10)
    log_ratio = np.log(e / 611.2)
    return 273.15 + 243.5 * log_ratio / (17.67 - log_ratio)


def vapor_pressure_from_dewpoint(Td):
    """Vapor pressure [Pa] from dewpoint Td [K] (Magnus formula, over water)."""
    celsius = np.asarray(Td, dtype=float) - 273.15
    return 611.2 * np.exp(17.67 * celsius / (celsius + 243.5))


def virtual_temperature(T, q):
    """Virtual temperature [K] from temperature T [K] and specific humidity q [kg/kg]."""
    return np.asarray(T) * (1.0 + (1.0 / EPSILON_WATER - 1.0) * np.asarray(q))


def moist_molar_mass(q, M_dry=0.0289644):
    """Mean molar mass [kg/mol] of moist air with specific humidity q [kg/kg]."""
    q = np.asarray(q, dtype=float)
    return 1.0 / ((1.0 - q) / M_dry + q / (EPSILON_WATER * M_dry))
