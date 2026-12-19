"""
Monte Carlo atmospheres.

Each realization is a complete dispersed atmosphere: a historical day's
anomaly from the site climatology below the blend, a Gauss-Markov
perturbation field above it, and scattered space weather. The same seed
always gives the same atmosphere.

This example shows:

    1. Drawing reproducible realizations.
    2. Comparing the sample scatter with the model's sigma profile.
    3. Streaming realizations one at a time with realizations().
"""

import numpy as np

from openatm import *


atm = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")


# ---------------------------------------------------------------------------
# One realization
# ---------------------------------------------------------------------------

r = atm.realization(seed=7)
prof = r.profile()

print("Realization seed:", r.seed)
print("Density at 10 km, mean vs seed 7 [kg/m3]:",
      float(atm.mean_profile().interp([10e3]).rho[0]), float(prof.interp([10e3]).rho[0]))

# Same seed, same atmosphere
assert np.array_equal(atm.realization(seed=7).profile().rho, prof.rho)


# ---------------------------------------------------------------------------
# A Monte Carlo set
# ---------------------------------------------------------------------------

def progress(i, n):
    if i % 50 == 0:
        print(f"  {i}/{n} realizations")


mc = atm.monte_carlo(200, seed=2027, progress=progress)
stats = mc.statistics()
sig = atm.sigma_profile()

print("\n alt [km]   sample sigma rho [%]   model sigma rho [%]")
for z_km in (2, 10, 20, 40, 80):
    i = np.searchsorted(stats["alt"], z_km * 1e3)
    print(f"{z_km:8.0f} {100 * stats['rho_rel_std'][i]:20.1f} {100 * sig['rho_rel'][i]:21.1f}")


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

# realizations() yields the same atmospheres as monte_carlo(), one at a time,
# so only what you keep stays in memory.
apogee_density = [r.profile().interp([30e3]).rho[0] for r in atm.realizations(20, seed=2027)]
print("\nDensity at 30 km over 20 runs [kg/m3]: "
      f"mean {np.mean(apogee_density):.4g}, std {np.std(apogee_density):.2g}")
