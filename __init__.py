"""openatm - high-fidelity atmosphere model for trajectory simulation.

Built only from public models and data: NRLMSIS 2.x, US Standard Atmosphere
1976, ERA5 reanalysis, NOAA IGRA radiosondes, MIL-F-8785C / MIL-HDBK-1797
turbulence, WGS84.
"""

from .auxiliary import AuxiliaryProfile, SurfaceObservation
from .climatology import SiteClimatology
from .dispersions import DispersionModel, ScaleSpec
from .gusts import DrydenGenerator, one_minus_cosine_gust, synthesize_along_path, turbulence_parameters
from .model import Atmosphere, MonteCarloSet, Realization
from .msis import SpaceWeather, msis_profile
from .paths import CLIM_DIR, DATA_DIR, list_climatologies
from .profile import Profile
from .sites import BLACK_ROCK, FAR, SITES, SPACEPORT_AMERICA, Site, get_site
from .table import AtmosphereTable, AtmState
from .ussa76 import ussa76
from .winds import GeostrophicMSIS

__version__ = "0.1.0"

__all__ = [
    "Atmosphere",
    "AtmosphereTable",
    "AtmState",
    "AuxiliaryProfile",
    "BLACK_ROCK",
    "CLIM_DIR",
    "DATA_DIR",
    "list_climatologies",
    "DispersionModel",
    "DrydenGenerator",
    "GeostrophicMSIS",
    "MonteCarloSet",
    "Profile",
    "Realization",
    "SPACEPORT_AMERICA",
    "FAR",
    "ScaleSpec",
    "SITES",
    "Site",
    "get_site",
    "SiteClimatology",
    "SpaceWeather",
    "SurfaceObservation",
    "msis_profile",
    "one_minus_cosine_gust",
    "synthesize_along_path",
    "turbulence_parameters",
    "ussa76",
]
