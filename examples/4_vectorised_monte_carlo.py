"""
Vectorised Monte Carlo: every run stepped together.

When a simulation integrates all Monte Carlo runs at once (one numpy array per
state variable, one entry per run), an AtmosphereStack looks up every run's
own atmosphere in one call:

    air = AtmosphereStack(profiles, fields=(...))
    s = air(run_index, altitude)

This example flies a toy vertical point-mass rocket (thrust, drag, gravity)
through a no-wind mean atmosphere and 200 dispersed ones, and compares apogees.
"""

from itertools import chain

import numpy as np

from openatm import *


atm = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")


# ---------------------------------------------------------------------------
# Build the stack
# ---------------------------------------------------------------------------

runs = 200
mean = atm.mean_profile()
random_runs = (r.profile() for r in atm.realizations(runs, seed=1))  # a generator: low memory

air = AtmosphereStack(
    chain([mean, mean.without_wind()], random_runs),  # row 0: mean, row 1: no wind, then the runs
    fields=("rho", "a"),                              # keep only what the model uses
)

print(f"{len(air)} atmospheres, grid {air.alt[0]:.0f}-{air.top / 1e3:.0f} km")
print("Seeds of the first rows:", air.seeds[:4], "(-1 = no seed)")


# ---------------------------------------------------------------------------
# Toy vehicle
# ---------------------------------------------------------------------------

mass_dry, mass_prop, burn_time, thrust = 20.0, 15.0, 6.0, 6000.0  # kg, kg, s, N
area, cd = 0.0127, 0.45                                           # m^2, -
g0 = 9.80665


def mass(t):
    return mass_dry + mass_prop * np.clip(1.0 - t / burn_time, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Integrate all runs together
# ---------------------------------------------------------------------------

n = len(air)
run = np.arange(n)
z = np.full(n, FAR.elevation_m)  # m MSL
vz = np.zeros(n)
apogee = z.copy()
flying = np.ones(n, bool)
t, dt = 0.0, 0.01

while flying.any():
    i = run[flying]
    s = air(i, z[i])  # every flying run's own atmosphere, one call
    F = np.where(t < burn_time, thrust, 0.0)
    drag = 0.5 * s.rho * vz[i] * np.abs(vz[i]) * cd * area
    az = (F - drag) / mass(t) - g0
    vz[i] += az * dt
    z[i] += vz[i] * dt
    apogee[i] = np.maximum(apogee[i], z[i])
    flying[i] = vz[i] > 0.0
    t += dt

# Rows 0 and 1 match: a vertical flight is not affected by horizontal wind.
agl = (apogee - FAR.elevation_m) / 1e3
print(f"\nApogee AGL [km]: mean atmosphere {agl[0]:.3f}, no wind {agl[1]:.3f}")
print(f"Dispersed: mean {agl[2:].mean():.3f}, std {1e3 * agl[2:].std():.1f} m, "
      f"min {agl[2:].min():.3f}, max {agl[2:].max():.3f}")
