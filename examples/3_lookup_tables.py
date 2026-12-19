"""
Lookup tables for a 6-DOF.

An AtmosphereTable holds one atmosphere on a 10 m grid. Inside an integrator
call tbl.scalar(alt) for one point (pure Python, a few microseconds) or
tbl(alts) for many. Both return an AtmState.

Altitudes are metres above MEAN SEA LEVEL, not above the pad: the pad is at
site.elevation_m.

This example shows:

    1. Building tables for the mean and for one realization.
    2. AtmState fields, their descriptive aliases, and the wind vectors.
    3. Scalar and vectorised lookups, and their cost.
    4. Exporting a table for MATLAB / C++.
"""

import time
from pathlib import Path

import numpy as np

from openatm import *


atm = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")

mean_tbl = atm.mean_table()                   # the mean atmosphere
tbl = atm.realization(seed=7).table(dz=10.0)  # one dispersed atmosphere


# ---------------------------------------------------------------------------
# One point
# ---------------------------------------------------------------------------

s = tbl.scalar(12_000.0)

print("AtmState fields:", s._fields)
print("Density [kg/m3]:", s.rho, "=", s.density)
print("Speed of sound [m/s]:", s.a, "=", s.speed_of_sound)
print("Dynamic viscosity [Pa s]:", s.mu)
print("Wind east/north/up [m/s]:", s.wind_enu)
print("Wind north/east/down [m/s]:", s.wind_ned)
print("Mean free path [m]:", s.mfp)


# ---------------------------------------------------------------------------
# Inside a derivative function
# ---------------------------------------------------------------------------

def aero(alt_msl, v_enu, ref_length=0.15):
    """Mach, dynamic pressure and Reynolds number of a body moving at v_enu."""
    air = tbl.scalar(alt_msl)
    v_air = np.asarray(v_enu) - air.wind_enu  # velocity relative to the air
    speed = np.linalg.norm(v_air)
    mach = speed / air.a
    q_bar = 0.5 * air.rho * speed**2
    reynolds = air.rho * speed * ref_length / air.mu
    return mach, q_bar, reynolds

print("\nAt 8 km going 600 m/s up: Mach %.2f, q %.0f Pa, Re %.3g" % aero(8000.0, [0.0, 0.0, 600.0]))


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

n = 20_000
alts = np.random.default_rng(0).uniform(FAR.elevation_m, 100e3, n)

t0 = time.perf_counter()
for z in alts:
    tbl.scalar(float(z))
t1 = time.perf_counter()
S = tbl(alts)  # all points at once
t2 = time.perf_counter()

print(f"\nscalar(): {1e6 * (t1 - t0) / n:.1f} us per point")
print(f"vectorised: {1e6 * (t2 - t1) / n:.3f} us per point ({n} points)")


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)
tbl.to_csv(out / "far_seed7_table.csv")  # columns: alt, T, p, rho, a, mu, u, v, w, M, gamma, q, mfp
print(f"\nWrote {out / 'far_seed7_table.csv'} ({tbl.n} rows; look up by the alt column)")
