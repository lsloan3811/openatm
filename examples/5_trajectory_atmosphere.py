"""
Following a 3-D trajectory.

A realization's perturbations are a function of position and time: they equal
the pad profile at the pad and decorrelate with downrange distance and elapsed
time. atm.trajectory(seed) builds one such atmosphere once; then call
traj.state(t, lat, lon, alt) at every step. It is deterministic in its inputs,
so it is safe for Runge-Kutta substeps and rejected adaptive steps.

This example evaluates a straight 200 km downrange arc and compares it with
the pad profile.
"""

import time

import numpy as np

from openatm import *


atm = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")


# ---------------------------------------------------------------------------
# A simple path: 0 -> 120 km altitude and 0 -> 200 km east over 5 minutes
# ---------------------------------------------------------------------------

t_s = np.linspace(0.0, 300.0, 61)
frac = t_s / t_s[-1]
alt = FAR.elevation_m + 120e3 * np.sin(np.pi * frac)          # m MSL, up and down
lat = np.full_like(t_s, FAR.lat)
lon = FAR.lon + np.degrees(200e3 * frac / (6371e3 * np.cos(np.radians(FAR.lat))))


# ---------------------------------------------------------------------------
# Build once, evaluate per step
# ---------------------------------------------------------------------------

traj = atm.trajectory(seed=5)                         # with MSIS horizontal/diurnal variation
fast = atm.trajectory(seed=5, msis_variation=False)   # perturbations only: faster

t0 = time.perf_counter()
path = [traj.state(t, la, lo, z) for t, la, lo, z in zip(t_s, lat, lon, alt)]
t1 = time.perf_counter()
print(f"traj.state(): {1e3 * (t1 - t0) / len(t_s):.2f} ms per step")

# Or the whole path in one call
s = traj.state(t_s, lat, lon, alt)
pad = atm.realization(seed=5).table()

print("\n t [s]   alt [km]   downrange [km]   rho path / rho pad profile")
for k in range(0, len(t_s), 10):
    ratio = s.rho[k] / pad.scalar(alt[k]).rho
    print(f"{t_s[k]:6.0f} {alt[k] / 1e3:10.1f} {200 * frac[k]:16.0f} {ratio:24.4f}")

print("\nWind at apogee [m/s] (E, N, U):", np.round([c[30] for c in s.wind_enu], 2))

f = fast.state(t_s, lat, lon, alt)
print("Max |rho| change from MSIS variation along the path: "
      f"{100 * np.max(np.abs(s.rho / f.rho - 1)):.1f} %")
