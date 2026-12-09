import numpy as np

import openatm
from openatm.constants import R_UNIVERSAL
from openatm.geodesy import normal_gravity


def test_ussa76_layer_values():
    s = openatm.ussa76([0.0, 11019.1, 20063.1])
    np.testing.assert_allclose(s["T"], [288.15, 216.65, 216.65], atol=0.01)
    np.testing.assert_allclose(s["p"], [101325.0, 22632.1, 5474.89], rtol=1e-4)
    np.testing.assert_allclose(s["rho"][0], 1.2250, rtol=1e-4)


def test_wgs84_gravity():
    np.testing.assert_allclose(normal_gravity(0.0, 0.0), 9.7803253359, rtol=1e-9)
    np.testing.assert_allclose(normal_gravity(90.0, 0.0), 9.8321849378, rtol=1e-9)


def test_msis_profile_obeys_gas_law():
    alt = np.linspace(0.0, 300e3, 61)
    p = openatm.msis_profile("2027-03-01T12:00Z", 35.0, -117.0, alt, openatm.SpaceWeather.preset("moderate"))
    np.testing.assert_allclose(p.p, p.rho * R_UNIVERSAL * p.T / p.M, rtol=1e-3)
    assert np.all(np.diff(p.p) < 0)


def test_more_solar_activity_means_denser_thermosphere():
    z = [400e3]
    lo = openatm.msis_profile("2027-03-01T12:00Z", 35.0, -117.0, z, openatm.SpaceWeather.preset("low")).rho
    hi = openatm.msis_profile("2027-03-01T12:00Z", 35.0, -117.0, z, openatm.SpaceWeather.preset("high")).rho
    assert hi[0] > 5 * lo[0]
