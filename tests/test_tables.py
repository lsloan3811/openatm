from itertools import chain

import numpy as np
import pytest

import openatm


@pytest.fixture(scope="module")
def profiles(msis_atmosphere):
    return [msis_atmosphere.mean_profile()] + [r.profile() for r in msis_atmosphere.realizations(3, seed=4)]


def test_scalar_and_vector_lookups_agree(profiles):
    tbl = openatm.AtmosphereTable(profiles[1])
    z = np.array([700.0, 1234.5, 15e3, 80e3, 149e3])
    vec = tbl(z)
    for k, zk in enumerate(z):
        sc = tbl.scalar(float(zk))
        for f in openatm.AtmState._fields:
            np.testing.assert_allclose(getattr(sc, f), getattr(vec, f)[k], rtol=1e-12, err_msg=f)


def test_table_matches_profile_at_its_levels(profiles):
    pr = profiles[0]
    tbl = openatm.AtmosphereTable(pr)
    z = pr.alt[::50]
    s = tbl(z)
    np.testing.assert_allclose(s.T, pr.T[::50], rtol=1e-9)
    np.testing.assert_allclose(s.rho, pr.rho[::50], rtol=1e-9)


def test_extrapolation_above_the_top(profiles):
    tbl = openatm.AtmosphereTable(profiles[0])
    above = tbl.scalar(tbl.top + 10e3)
    top = tbl.scalar(tbl.top)
    assert above.rho < top.rho and above.p < top.p
    assert above.T == top.T  # held


def test_stack_matches_tables(profiles):
    air = openatm.AtmosphereStack(profiles)
    assert len(air) == len(profiles)
    z = np.array([900.0, 10e3, 60e3, 140e3, 160e3])  # the last one is 10 km above the top (extrapolated)
    for run, pr in enumerate(profiles):
        tbl = openatm.AtmosphereTable(pr)
        s, ref = air(np.full(z.size, run), z), tbl(z)
        for f in openatm.AtmState._fields:
            # float32 storage, and the stack interpolates between the profile's levels
            # where the table derives a, mu and mfp on its own 10 m grid
            np.testing.assert_allclose(getattr(s, f), getattr(ref, f), rtol=1e-4, err_msg=f)


def test_stack_fields_seeds_and_without_wind(profiles):
    mean = profiles[0]
    air = openatm.AtmosphereStack(chain([mean, mean.without_wind()], profiles[1:]), fields=("rho", "u", "v", "w"))
    assert air.seeds[0] == air.seeds[1] == -1
    assert all(s >= 0 for s in air.seeds[2:])
    s = air(np.array([0, 1]), np.array([10e3, 10e3]))
    assert s.T is None and s.rho is not None
    assert s.u[1] == s.v[1] == s.w[1] == 0.0
    with pytest.raises(openatm.OpenAtmConfigurationError):
        openatm.AtmosphereStack(profiles, fields=("rho", "density"))


def test_atmstate_aliases_and_wind_vectors(profiles):
    s = openatm.AtmosphereTable(profiles[1]).scalar(5000.0)
    assert s.density == s.rho and s.speed_of_sound == s.a and s.temperature == s.T
    assert s.wind_enu == (s.u, s.v, s.w)
    assert s.wind_ned == (s.v, s.u, -s.w)
    assert s.kinematic_viscosity == pytest.approx(s.mu / s.rho)


def test_table_roundtrip(tmp_path, profiles):
    tbl = openatm.AtmosphereTable(profiles[0], dz=50.0)
    tbl.to_npz(tmp_path / "t.npz")
    back = openatm.AtmosphereTable.from_npz(tmp_path / "t.npz")
    np.testing.assert_allclose(back(30e3).rho, tbl(30e3).rho, rtol=1e-12)
