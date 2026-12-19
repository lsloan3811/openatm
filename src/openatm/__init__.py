"""openatm: a high-fidelity atmosphere model for trajectory simulation.

openatm gives a mean atmosphere plus Monte Carlo dispersions from the ground to
200+ km at a launch site, with fast lookups for use inside a 6-DOF::

    from openatm import Atmosphere

    A = Atmosphere(altitude, latitude, longitude, "2027-07-15T18:00Z", realization=7)
    A.pressure, A.temperature, A.wind_east

or, for a fast lookup table at one launch site::

    from openatm import AtmosphereModel, FAR

    model = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")
    s = model.realization(seed=7).table().scalar(35_000.0)        # m MSL -> AtmState

It is built only from public models and data: NRLMSIS 2.x, the US Standard
Atmosphere 1976, the ERA5 and MERRA-2 reanalyses, NOAA IGRA radiosondes,
MIL-F-8785C / MIL-HDBK-1797 turbulence and WGS84.

The main classes and functions are importable from the package itself. The
modules :mod:`openatm.sounding`, :mod:`openatm.igra`, :mod:`openatm.era5` and
:mod:`openatm.merra2` hold the sounding readers and climatology builders.
"""

from __future__ import annotations

__version__ = "0.2.0"

# Atmosphere at given altitudes, latitudes, longitudes and time
from .atmosphere import Atmosphere

# Site model
from .model import AtmosphereModel, MonteCarloSet, Realization, TrajectoryAtmosphere

# Lookups for the integrator
from .table import AtmosphereStack, AtmosphereTable, AtmState

# Profiles and reference models
from .profile import Profile
from .msis import SpaceWeather, msis_profile
from .ussa76 import ussa76

# Sites
from .sites import BLACK_ROCK, FAR, SITES, SPACEPORT_AMERICA, Site, get_site, list_sites, nearest_site

# Site climatologies and their data
from .climatology import SiteClimatology
from .paths import (
    CLIM_DIR,
    DATA_DIR,
    download_climatology,
    list_climatologies,
    published_climatologies,
)

# Launch-day data
from .auxiliary import AuxiliaryProfile, SurfaceObservation

# Dispersion and wind models
from .dispersions import DispersionModel, ScaleSpec
from .winds import GeostrophicMSIS

# Turbulence and gusts
from .gusts import DrydenGenerator, one_minus_cosine_gust, synthesize_along_path, turbulence_parameters

# Exceptions
from .exceptions import (
    ClimatologyNotFoundError,
    DataDownloadError,
    EarthdataAuthError,
    OpenAtmConfigurationError,
    OpenAtmError,
    SiteLookupError,
)

__all__ = [
    "__version__",
    # atmosphere at given points
    "Atmosphere",
    # site model
    "AtmosphereModel",
    "MonteCarloSet",
    "Realization",
    "TrajectoryAtmosphere",
    # lookups
    "AtmState",
    "AtmosphereStack",
    "AtmosphereTable",
    # profiles and reference models
    "Profile",
    "SpaceWeather",
    "msis_profile",
    "ussa76",
    # sites
    "BLACK_ROCK",
    "FAR",
    "SITES",
    "SPACEPORT_AMERICA",
    "Site",
    "get_site",
    "list_sites",
    "nearest_site",
    # climatologies
    "CLIM_DIR",
    "DATA_DIR",
    "SiteClimatology",
    "download_climatology",
    "list_climatologies",
    "published_climatologies",
    # launch-day data
    "AuxiliaryProfile",
    "SurfaceObservation",
    # dispersion and wind models
    "DispersionModel",
    "GeostrophicMSIS",
    "ScaleSpec",
    # turbulence and gusts
    "DrydenGenerator",
    "one_minus_cosine_gust",
    "synthesize_along_path",
    "turbulence_parameters",
    # exceptions
    "ClimatologyNotFoundError",
    "DataDownloadError",
    "EarthdataAuthError",
    "OpenAtmConfigurationError",
    "OpenAtmError",
    "SiteLookupError",
]
