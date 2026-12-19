import pytest

import openatm
from openatm.paths import resolve_climatology


@pytest.fixture(scope="session")
def msis_atmosphere():
    """An AtmosphereModel with no climatology (NRLMSIS + parametric dispersions): needs no data files."""
    return openatm.AtmosphereModel(openatm.FAR, "2027-07-15T18:00Z", top_km=150.0)


@pytest.fixture(scope="session")
def far_atmosphere():
    """FAR with its radiosonde climatology; skipped when the file is not on disk."""
    try:
        resolve_climatology("far_igra", download=False)
    except openatm.ClimatologyNotFoundError:
        pytest.skip("far_igra.npz not on disk (git lfs pull, or openatm data download far_igra)")
    return openatm.AtmosphereModel(openatm.FAR, "2027-07-15T18:00Z", climatology="far_igra")
