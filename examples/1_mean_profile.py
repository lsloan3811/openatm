"""
Mean atmosphere at a launch site.

An AtmosphereModel is one site at one time. Its mean profile runs from the ground
to 200 km: the site climatology near the ground (here FAR's MERRA-2
climatology, downloaded on first use), blended into NRLMSIS 2.1 above.

This example shows:

    1. Building an AtmosphereModel for a built-in site.
    2. Reading the mean profile at a few altitudes.
    3. The 1-sigma dispersions versus altitude.
    4. Writing the profile to CSV.
"""

from pathlib import Path

import numpy as np

from openatm import *


# ---------------------------------------------------------------------------
# Site and time
# ---------------------------------------------------------------------------

site = get_site("far")  # also: FAR, BLACK_ROCK, SPACEPORT_AMERICA, or Site(...)

atm = AtmosphereModel(
    site,
    "2027-07-15T18:00Z",                              # UTC
    space_weather=SpaceWeather.preset("moderate"),    # F10.7 / Ap for the thermosphere
    climatology="far",                                # FAR's MERRA-2 climatology
)

print(site)
print("Climatology -> MSIS blend [km]:", np.round(np.array(atm.blend) / 1e3, 1))


# ---------------------------------------------------------------------------
# Mean profile
# ---------------------------------------------------------------------------

mean = atm.mean_profile()  # a Profile on the model grid, m MSL

print("\n alt [km]    T [K]      p [Pa]   rho [kg/m3]   a [m/s]   wind E/N [m/s]")
for z_km in (site.elevation_m / 1e3, 5, 10, 20, 40, 80, 120, 200):
    p = mean.interp([z_km * 1e3])
    print(f"{z_km:8.1f} {p.T[0]:8.1f} {p.p[0]:11.4g} {p.rho[0]:12.4g} {p.speed_of_sound[0]:9.1f}"
          f"   {p.u[0]:6.1f} {p.v[0]:6.1f}")


# ---------------------------------------------------------------------------
# Dispersions
# ---------------------------------------------------------------------------

sig = atm.sigma_profile()

print("\n alt [km]   sigma rho [%]   sigma T [%]   sigma u [m/s]")
for z_km in (2, 10, 20, 40, 80):
    i = np.searchsorted(sig["alt"], z_km * 1e3)
    print(f"{z_km:8.0f} {100 * sig['rho_rel'][i]:14.1f} {100 * sig['T_rel'][i]:13.1f} {sig['u'][i]:15.1f}")


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)
mean.to_csv(out / "far_mean.csv")
print(f"\nWrote {out / 'far_mean.csv'}")
