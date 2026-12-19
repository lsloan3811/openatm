"""
A custom site, and the thermosphere's space-weather dependence.

Any pad works: define a Site. Without a site climatology the lower atmosphere
is NRLMSIS's zonal climatology with generic dispersions, plus a similarity-
theory boundary layer. That is fine for a first look, but build a climatology
(openatm igra-build, merra2-build) before relying on the dispersions.

Above ~100 km density depends strongly on solar and geomagnetic activity
(F10.7, Ap). SpaceWeather sets them: presets, explicit values, or the
historical indices for a date.
"""

import numpy as np

from openatm import *


# ---------------------------------------------------------------------------
# A site of your own
# ---------------------------------------------------------------------------

pad = Site("My pad", lat=39.0, lon=-118.5, elevation_m=1250.0, z0_m=0.03)

atm = AtmosphereModel(pad, "2027-03-01T16:00Z")  # no climatology: MSIS + defaults
mean = atm.mean_profile()
print(f"{pad.name}: lower atmosphere from {mean.meta['source']}, ground T {mean.T[0]:.1f} K")


# ---------------------------------------------------------------------------
# Space weather
# ---------------------------------------------------------------------------

z = np.array([150e3, 200e3, 300e3, 400e3])
print("\n preset       rho at 150 / 200 / 300 / 400 km [kg/m3]")
for name in ("low", "moderate", "high", "storm"):
    p = msis_profile("2027-03-01T16:00Z", pad.lat, pad.lon, z, SpaceWeather.preset(name))
    print(f" {name:10s}", "  ".join(f"{r:9.3g}" for r in p.rho))

custom = SpaceWeather(f107=180.0, f107a=165.0, ap=22.0)
print("\nExplicit indices:", custom)


# ---------------------------------------------------------------------------
# US Standard Atmosphere 1976, for reference
# ---------------------------------------------------------------------------

std = ussa76([0.0, 11e3, 20e3, 50e3])
print("\nUSSA76 T [K]:", np.round(std["T"], 2), " p [Pa]:", np.round(std["p"], 1))
