"""
Launch-day data: a sounding and the pad weather station.

An AuxiliaryProfile (radiosonde, forecast column, or any measured profile)
replaces the model mean inside its altitude range and fades back to the model
outside it; dispersions inside it shrink by sigma_scale. A SurfaceObservation
imposes the pad's measured T, p, humidity and wind near the ground.

Real soundings come from openatm.sounding: fetch_wyoming() + parse_wyoming_text()
for the University of Wyoming archive, load_csv(), or from_arrays() for any
forecast. This example builds a synthetic one with from_arrays().
"""

import numpy as np

from openatm import *
from openatm.sounding import from_arrays


site = FAR
time = "2027-07-15T18:00Z"


# ---------------------------------------------------------------------------
# A synthetic sounding, ground to 20 km
# ---------------------------------------------------------------------------

alt = site.elevation_m + np.linspace(0.0, 19e3, 120)
sonde = from_arrays(
    alt,
    T=310.0 - 0.0075 * (alt - site.elevation_m),   # K
    p_ref=93_500.0,                                # Pa at the first level; the rest is hydrostatic
    wind_speed=4.0 + 1.5e-3 * (alt - site.elevation_m),
    wind_dir_from=np.full(alt.size, 250.0),        # deg, blowing from WSW
    rh=np.full(alt.size, 0.15),
    source="synthetic sonde",
)


# ---------------------------------------------------------------------------
# Pad weather station
# ---------------------------------------------------------------------------

pad = SurfaceObservation(
    T=312.4,            # K at 2 m
    p=93_620.0,         # Pa
    wind_speed=6.0,     # m/s at 10 m
    wind_dir_from=230.0,
    rh=0.10,
    z0=0.01,            # dry lake bed
)


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

climatology_only = AtmosphereModel(site, time, climatology="far")
launch_day = AtmosphereModel(
    site, time, climatology="far",
    auxiliary_profiles=(AuxiliaryProfile(sonde, fade_m=3000.0, sigma_scale=0.3),),
    surface_obs=pad,
)

a, b = climatology_only.mean_profile(), launch_day.mean_profile()
sa, sb = climatology_only.sigma_profile(), launch_day.sigma_profile()

print(" alt AGL [km]   T clim / day [K]   wind speed clim / day [m/s]   sigma u clim / day [m/s]")
for z_agl in (0.002, 0.5, 2, 5, 10, 15, 25):
    z = site.elevation_m + z_agl * 1e3
    ia, ib = a.interp([z]), b.interp([z])
    i = np.searchsorted(sa["alt"], z)
    print(f"{z_agl:12.3f} {ia.T[0]:9.1f} {ib.T[0]:7.1f} {ia.wind_speed[0]:16.1f} {ib.wind_speed[0]:7.1f}"
          f" {sa['u'][i]:21.1f} {sb['u'][i]:7.1f}")
