import numpy as np

from openatm.constants import R_UNIVERSAL


def test_mean_profile_is_physical(msis_atmosphere):
    m = msis_atmosphere.mean_profile()
    assert m.alt[0] == msis_atmosphere.site.elevation_m
    assert np.all(np.diff(m.p) < 0)
    np.testing.assert_allclose(m.p, m.rho * R_UNIVERSAL * m.T / m.M, rtol=2e-3)


def test_realizations_are_reproducible(msis_atmosphere):
    a = msis_atmosphere.realization(seed=11).profile()
    b = msis_atmosphere.realization(seed=11).profile()
    c = msis_atmosphere.realization(seed=12).profile()
    np.testing.assert_array_equal(a.rho, b.rho)
    assert not np.array_equal(a.rho, c.rho)


def test_streamed_realizations_match_monte_carlo(msis_atmosphere):
    mc = msis_atmosphere.monte_carlo(3, seed=5)
    streamed = list(msis_atmosphere.realizations(3, seed=5))
    for r, s in zip(mc, streamed):
        assert r.seed == s.seed
        np.testing.assert_array_equal(r.profile().T, s.profile().T)


def test_perturbed_profiles_keep_the_gas_law(msis_atmosphere):
    p = msis_atmosphere.realization(seed=3).profile()
    np.testing.assert_allclose(p.p, p.rho * R_UNIVERSAL * p.T / p.M, rtol=2e-3)


def test_trajectory_matches_along_trajectory(msis_atmosphere):
    site = msis_atmosphere.site
    t = np.array([0.0, 30.0, 60.0])
    lat = site.lat + np.array([0.0, 0.1, 0.2])
    lon = np.full(3, site.lon)
    alt = np.array([1e3, 20e3, 60e3])
    traj = msis_atmosphere.trajectory(seed=2)
    a = traj.state(t, lat, lon, alt)
    b = msis_atmosphere.along_trajectory(t, lat, lon, alt, seed=2)
    np.testing.assert_allclose(a.rho, b.rho, rtol=1e-12)
    # at the pad, the trajectory atmosphere equals the pad profile
    pad = msis_atmosphere.realization(seed=2).table()
    np.testing.assert_allclose(a.T[0], pad.scalar(1e3).T, rtol=1e-5)  # 10 m table interpolation


def test_site_climatology(far_atmosphere):
    m = far_atmosphere.mean_profile()
    sig = far_atmosphere.sigma_profile()
    assert 280.0 < m.T[0] < 320.0  # July afternoon at the Mojave pad
    assert np.all(sig["rho_rel"] > 0) and np.all(sig["u"] > 0)
    z1, z2 = far_atmosphere.blend
    assert 15e3 < z1 < z2 < 35e3  # radiosonde -> MSIS blend
