"""Physical constants, all SI.

Sources: CODATA 2018, WGS84 (NIMA TR8350.2) and the U.S. Standard Atmosphere 1976.
"""

# ---------------------------------------------------------------------------
# Fundamental
# ---------------------------------------------------------------------------

R_UNIVERSAL = 8.314462618  # J/(mol K), CODATA 2018
R_USSA76 = 8.31432  # J/(mol K), the value used by the 1976 US Standard Atmosphere
K_BOLTZMANN = 1.380649e-23  # J/K
N_AVOGADRO = 6.02214076e23  # 1/mol
G0 = 9.80665  # m/s^2, standard gravity (also defines the geopotential metre)


# ---------------------------------------------------------------------------
# Earth (WGS84)
# ---------------------------------------------------------------------------

WGS84_A = 6378137.0  # m, semi-major axis
WGS84_F = 1.0 / 298.257223563  # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)  # m, semi-minor axis
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared
WGS84_GM = 3.986004418e14  # m^3/s^2
WGS84_OMEGA = 7.292115e-5  # rad/s, Earth rotation rate
WGS84_GE = 9.7803253359  # m/s^2, normal gravity at the equator
WGS84_K = 0.00193185265241  # Somigliana constant
WGS84_M = 0.00344978650684  # omega^2 a^2 b / GM

# USSA76 effective Earth radius for geopotential <-> geometric height conversion
R0_USSA76 = 6356766.0  # m


# ---------------------------------------------------------------------------
# Air and its constituents
# ---------------------------------------------------------------------------

M_DRY_AIR = 0.0289644  # kg/mol, sea-level mean molar mass (USSA76)
M_WATER = 0.01801528  # kg/mol
EPSILON_WATER = M_WATER / M_DRY_AIR  # ~0.622

# Molar masses of the NRLMSIS species [kg/mol]
SPECIES_MOLAR_MASS = {
    "N2": 0.0280134,
    "O2": 0.0319988,
    "O": 0.0159994,
    "He": 0.0040026,
    "H": 0.0010079,
    "Ar": 0.039948,
    "N": 0.0140067,
    "O_anom": 0.0159994,
    "NO": 0.0300061,
}

# Heat capacity at constant volume over R: translational + rotational degrees of
# freedom, vibrations frozen (monatomic 3/2, diatomic 5/2)
SPECIES_CV_OVER_R = {
    "N2": 2.5,
    "O2": 2.5,
    "O": 1.5,
    "He": 1.5,
    "H": 1.5,
    "Ar": 1.5,
    "N": 1.5,
    "O_anom": 1.5,
    "NO": 2.5,
}

GAMMA_AIR = 1.4

# Sutherland's viscosity law (USSA76 constants)
SUTHERLAND_BETA = 1.458e-6  # kg/(m s K^0.5)
SUTHERLAND_S = 110.4  # K

# Effective collision diameter for the mean free path (USSA76)
COLLISION_DIAMETER = 3.65e-10  # m
