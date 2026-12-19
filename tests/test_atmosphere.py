import numpy as np
import pytest

from openatm import FAR, Atmosphere, OpenAtmConfigurationError, Site, nearest_site
from openatm.paths import resolve_climatology

TIME = "2027-07-15T18:00Z"
ALTITUDE = np.array([1000.0, 12_000.0, 40_000.0, 90_000.0])
LATITUDE = np.array([34.9, 35.35, 35.8])
LONGITUDE = np.array([-118.3, -117.81])


def test_shapes_follow_the_inputs():
    grid = Atmosphere(ALTITUDE, LATITUDE, LONGITUDE, TIME, climatology=None)
    assert grid.pressure.shape == grid.wind_east.shape == (4, 3, 2)
    assert Atmosphere(ALTITUDE, 35.35, -117.81, TIME, site=FAR, climatology=None).density.shape == (4,)
    assert np.ndim(Atmosphere(12_000.0, 35.35, -117.81, TIME, climatology=None).temperature) == 0


@pytest.mark.parametrize("realization", [None, 7])
def test_a_point_does_not_depend_on_what_else_is_asked_for(realization):
    grid = Atmosphere(ALTITUDE, LATITUDE, LONGITUDE, TIME, realization, site=FAR, climatology=None)
    point = Atmosphere(ALTITUDE[1], LATITUDE[2], LONGITUDE[0], TIME, realization, site=FAR, climatology=None)
    for name in ("pressure", "temperature", "density", "speed_of_sound", "wind_east", "wind_north", "wind_up"):
        assert getattr(point, name) == pytest.approx(getattr(grid, name)[1, 2, 0], rel=1e-5, abs=1e-6)


def test_realizations_are_reproducible_and_differ():
    def density(realization):
        return Atmosphere(ALTITUDE, LATITUDE, LONGITUDE, TIME, realization, site=FAR, climatology=None).density

    np.testing.assert_array_equal(density(7), density(7))
    assert not np.allclose(density(7), density(8), rtol=1e-4)
    assert not np.allclose(density(0), density(None), rtol=1e-4)


def test_reference_point_matches_the_site_model(far_atmosphere):
    for realization in (None, 7):
        profile = far_atmosphere.mean_profile() if realization is None else far_atmosphere.realization(7).profile()
        column = Atmosphere(profile.alt, FAR.lat, FAR.lon, TIME, realization, climatology="far_igra")
        np.testing.assert_allclose(column.pressure, profile.p, rtol=1e-12)
        np.testing.assert_allclose(column.density, profile.rho, rtol=1e-12)
        np.testing.assert_allclose(column.wind_east, profile.u, atol=1e-9)


def test_latitude_and_longitude_change_the_result():
    mean = Atmosphere(ALTITUDE, LATITUDE, LONGITUDE, TIME, climatology=None)
    assert np.ptp(mean.temperature[2, :, 0]) > 0.0
    assert np.ptp(mean.temperature[3, 0, :]) > 0.0


def test_bad_inputs():
    for arguments in (
        (np.ones((2, 2)), 35.0, -118.0),
        (1000.0, 95.0, -118.0),
        (np.nan, 35.0, -118.0),
        (500_000.0, 35.0, -118.0),
    ):
        with pytest.raises(OpenAtmConfigurationError):
            Atmosphere(*arguments, TIME, climatology=None)
    for realization in (-1, 1.5, True):
        with pytest.raises(OpenAtmConfigurationError):
            Atmosphere(1000.0, 35.0, -118.0, TIME, realization, climatology=None)
    with pytest.raises(TypeError):
        Atmosphere(1000.0, 35.0, -118.0, TIME, climatology=None, not_an_option=1)


def test_warns_far_from_the_climatology():
    try:
        resolve_climatology("far_igra", download=False)
    except FileNotFoundError:
        pytest.skip("far_igra.npz not on disk")
    with pytest.warns(UserWarning, match="describes FAR"):
        Atmosphere(1000.0, 40.87, -119.06, TIME, climatology="far_igra", site=Site("pad", 40.87, -119.06, 1190.0))


@pytest.mark.parametrize("latitude, longitude, name", [
    (40.869075, -119.113158, "blackrock"),
    (32.9, -106.9, "spaceport"),
    (35.0, -118.2, "far"),
])
def test_nearest_site_climatology_is_the_default(latitude, longitude, name):
    assert nearest_site(latitude, longitude) == name
    try:
        resolve_climatology(name, download=False)
    except FileNotFoundError:
        pytest.skip(f"{name}.npz not on disk")
    default = Atmosphere(12_000.0, latitude, longitude, TIME)
    assert default.climatology == name
    assert default.density == Atmosphere(12_000.0, latitude, longitude, TIME, climatology=name).density
