# openatm

[![PyPI version](https://img.shields.io/pypi/v/openatm)](https://pypi.org/project/openatm/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/openatm/)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/lsloan3811/openatm/blob/main/LICENSE)

openatm is a Python atmosphere model for trajectory simulation and analysis: a mean atmosphere plus Monte Carlo dispersions from the ground to 200+ km at a launch site, with fast lookups for use inside a 6-DOF.

It provides:

* Temperature, pressure, density, speed of sound, viscosity and mean free path
* East, north and vertical winds
* Composition (N2, O2, O, He, H, Ar, N, NO), molar mass and ratio of specific heats
* Moisture: specific humidity, relative humidity, dewpoint
* Reproducible Monte Carlo realizations with altitude-, distance- and time-correlated perturbations
* Site climatologies from radiosondes and reanalyses, binned by month and hour of day
* Launch-day soundings, forecasts and pad weather blended into the mean
* Dryden and von Kármán turbulence and discrete gusts

openatm is built only from public models and data:

* NRLMSIS 2.1 (thermosphere, mesosphere, composition) through [`pymsis`](https://github.com/SWxTREC/pymsis)
* NOAA IGRA v2 radiosondes
* NASA GMAO MERRA-2 and ECMWF ERA5 reanalyses
* U.S. Standard Atmosphere 1976
* MIL-F-8785C / MIL-HDBK-1797 turbulence
* WGS84 gravity and geodesy, Monin–Obukhov surface-layer similarity

---

## Installation

```bash
pip3 install openatm
```

openatm requires Python 3.11 or newer. Its dependencies are `numpy`, `scipy` and `pymsis`.

The site climatologies (14–330 MB each) are too large for PyPI. openatm downloads the one you need (about 330 MB for a launch site's default) the first time you use it, checks its SHA-256 hash, and keeps it in a per-user data folder. See [Site Climatologies](#site-climatologies).

To build your own climatologies from reanalysis data, install the extras:

```bash
pip3 install "openatm[merra2]"   # NASA MERRA-2 (requests, netCDF4)
pip3 install "openatm[era5]"     # ECMWF ERA5 (cdsapi, xarray, netCDF4)
pip3 install "openatm[examples]" # matplotlib, for the plotting example
```

---

## Why openatm?

A trajectory simulation needs more than a standard atmosphere. Dispersion analysis needs to know how much the density, temperature and wind at *this* site, in *this* month, at *this* hour, vary from day to day, from the pad to the altitudes the vehicle reaches.

openatm assembles that from public sources:

* near the ground and through the stratosphere, measured statistics from 20–30 years of radiosondes or reanalysis at the site;
* above that, NRLMSIS driven by solar and geomagnetic activity;
* on launch day, the latest sounding and the pad's weather station.

Then it hands the result to the simulation in the form an integrator wants:

```python
from openatm import Atmosphere

A = Atmosphere(altitude, latitude, longitude, "2027-07-15T18:00Z", realization=7)

A.pressure       # Pa
A.temperature    # K
A.wind_east      # m/s
```

or, inside an integrator, as a lookup table at one launch site:

```python
from openatm import AtmosphereModel, FAR

atm = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")

tbl = atm.realization(seed=7).table()   # one dispersed atmosphere
s = tbl.scalar(35_000.0)                # altitude in m MSL; a few microseconds

print(s.density)          # kg/m^3
print(s.speed_of_sound)   # m/s
print(s.wind_enu)         # (east, north, up) m/s
```

---

## Class Selection Guide

| Need                                                  | Use                                          |
| ----------------------------------------------------- | -------------------------------------------- |
| Properties at given altitudes, latitudes, longitudes and time | `Atmosphere`                        |
| Mean atmosphere and sigmas at a site and time         | `AtmosphereModel`                                 |
| One dispersed atmosphere                              | `AtmosphereModel.realization(seed)` → `Realization` |
| Many dispersed atmospheres                            | `AtmosphereModel.monte_carlo(n)` / `realizations(n)` |
| Fast lookup, one run at a time                        | `AtmosphereTable`                            |
| Fast lookup, all runs stepped together (vectorised)   | `AtmosphereStack`                            |
| Atmosphere that varies along a 3-D path and in time   | `AtmosphereModel.trajectory(seed)` → `TrajectoryAtmosphere` |
| The state returned by every lookup                    | `AtmState`                                   |
| A vertical profile (arrays vs altitude)               | `Profile`                                    |
| A launch site                                         | `Site`, `get_site`, `nearest_site`           |
| Solar / geomagnetic activity                          | `SpaceWeather`                               |
| A launch-day sounding or forecast                     | `AuxiliaryProfile` (+ `openatm.sounding`)    |
| Pad weather station readings                          | `SurfaceObservation`                         |
| In-the-loop turbulence                                | `DrydenGenerator`                            |
| Frozen turbulence along a path, discrete gusts        | `synthesize_along_path`, `one_minus_cosine_gust` |
| Measured site statistics                              | `SiteClimatology`                            |
| NRLMSIS or USSA76 alone                               | `msis_profile`, `ussa76`                     |

---

## Main Imports

```python
from openatm import Atmosphere, AtmosphereModel
from openatm import AtmosphereTable, AtmosphereStack, AtmState
from openatm import Profile, Site, SpaceWeather
from openatm import AuxiliaryProfile, SurfaceObservation
from openatm import DrydenGenerator

from openatm import FAR, BLACK_ROCK, SPACEPORT_AMERICA, get_site, nearest_site
```

Discovery helpers:

```python
from openatm import list_sites, list_climatologies, published_climatologies

print(list_sites())               # ['blackrock', 'far', 'spaceport']
print(published_climatologies())  # ['blackrock', 'blackrock_igra', 'far', ...]
print(list_climatologies())       # the ones already on disk
```

---

# Quick Start

## Atmosphere at Any Point

```python
import numpy as np
from openatm import Atmosphere

altitude = np.arange(0.0, 150_001.0, 100.0)      # m MSL
latitude = np.array([40.2, 40.87, 41.5])         # deg
longitude = np.array([-120.0, -119.06, -118.2])  # deg

A = Atmosphere(altitude, latitude, longitude, "2027-05-27T15:00Z")
A.pressure.shape     # (1501, 3, 3): altitude, latitude, longitude
A.climatology        # 'blackrock', the closest launch site

A = Atmosphere(altitude, latitude, longitude, "2027-05-27T15:00Z", realization=7)
A.temperature        # dispersed atmosphere number 7

Atmosphere(12_000.0, 40.87, -119.06, "2027-05-27T15:00Z").density    # three numbers give one value
```

* `realization=None` is the mean. The same number always gives the same atmosphere, whatever points are asked for (without a climatology, pass `site=` to fix the reference point).
* The climatology is that of the closest built-in launch site (`nearest_site(lat, lon)`). `climatology="far"` picks one yourself, and `climatology=None` uses NRLMSIS with generic dispersions. A climatology describes one site, so openatm warns when a point is more than 250 km from it.
* The mean varies with latitude and longitude only where it comes from NRLMSIS. Inside the climatology it is the same everywhere; a realization's perturbations still change with distance from the site, equally in every direction.
* Each call evaluates the whole model. Inside an integrator, use a lookup table or interpolate a grid.

The sections below use `AtmosphereModel`, the model for one launch site that `Atmosphere` is built on.

---

## Mean Atmosphere

```python
from openatm import AtmosphereModel, FAR, SpaceWeather

atm = AtmosphereModel(
    FAR,
    "2027-07-15T18:00Z",                            # UTC
    space_weather=SpaceWeather.preset("moderate"),
    climatology="far",                              # FAR's MERRA-2 climatology
)

mean = atm.mean_profile()    # Profile: alt, T, p, rho, u, v, w, q, M, gamma, species
sig = atm.sigma_profile()    # 1-sigma rho_rel, T_rel, p_rel, u, v, w versus altitude

print(mean.T[0], mean.p[0], mean.rho[0])
print(mean.speed_of_sound[:3])
mean.to_csv("far_mean.csv")
```

---

## Monte Carlo

```python
r = atm.realization(seed=7)       # one dispersed atmosphere; the same seed gives the same one
prof = r.profile()                # its profile at the pad

mc = atm.monte_carlo(1000, seed=2027)
stats = mc.statistics()           # sample means and sigmas, to compare with sig

for r in atm.realizations(1000, seed=2027):   # the same 1000, one at a time
    ...
```

---

## Lookup Tables in a 6-DOF

Every lookup returns an `AtmState`. All units are SI, and **altitude is metres above mean sea level**, not above the pad (the pad is at `site.elevation_m`).

```python
tbl = atm.realization(seed=7).table()     # 10 m grid

def derivatives(t, x):
    air = tbl.scalar(alt_msl(x))          # a few microseconds
    v_air = v_enu(x) - np.array(air.wind_enu)
    speed = np.linalg.norm(v_air)
    mach = speed / air.a
    q_bar = 0.5 * air.rho * speed**2
    reynolds = air.rho * speed * ref_length / air.mu
    knudsen = air.mfp / ref_length         # > ~0.1 above ~110-120 km: free-molecular
    ...
```

Pick the lookup that matches how the integrator steps:

| Your simulation                                   | Build once                                   | Call per step                     |
| ------------------------------------------------- | -------------------------------------------- | --------------------------------- |
| One run at a time, one point                      | `tbl = atm.realization(seed).table()`        | `tbl.scalar(alt)`                 |
| One run, many points                              | same                                         | `tbl(alts)`                       |
| All Monte Carlo runs stepped together             | `air = AtmosphereStack(profiles, fields=…)`  | `air(run_indexes, alts)`          |
| A 3-D path that changes with distance and time    | `traj = atm.trajectory(seed)`                | `traj.state(t_s, lat, lon, alt)`  |

---

## Vectorised Monte Carlo

When the simulation integrates every run at once, one numpy entry per run, an `AtmosphereStack` looks up each run's own atmosphere in one call:

```python
from itertools import chain
from openatm import AtmosphereStack

mean = atm.mean_profile()
runs = (r.profile() for r in atm.realizations(1000, seed=1))   # a generator: low memory

air = AtmosphereStack(
    chain([mean, mean.without_wind()], runs),    # rows 0 and 1, then the 1000 runs
    fields=("p", "rho", "a", "u", "v", "w"),     # only what you use: faster, ~50 MB
)

s = air(run, z)       # run, z: arrays with one entry per run still flying
s.rho, s.wind_enu
air.seeds             # each row's seed (-1 for rows without one)
```

`profile.without_wind()` is a copy with u = v = w = 0, for a no-wind reference flight.

---

## Trajectory Atmosphere

Perturbations are a function of position and time: they equal the pad profile at the pad and decorrelate with downrange distance and elapsed time (large scale ~800 km / 48 h, small scale ~40 km / 2 h). The descent passes through the same air structure as the ascent, offset by the downrange distance.

```python
traj = atm.trajectory(seed=5)                  # build once
s = traj.state(t_s, lat, lon, alt)             # per step: ~1-2 ms, deterministic in its inputs

fast = atm.trajectory(seed=5, msis_variation=False)   # perturbations only, ~4x faster
mean = atm.trajectory()                               # seed=None: the unperturbed mean
```

`state` is deterministic in its inputs, so it is safe for Runge–Kutta substeps and rejected adaptive steps. `atm.along_trajectory(t_s, lat, lon, alt, seed=5)` evaluates a whole path in one call, but builds a new realization every time (~50 ms): don't call it per step.

---

## Launch-Day Data

```python
from openatm import AuxiliaryProfile, SurfaceObservation
from openatm.sounding import fetch_wyoming, parse_wyoming_text

# Edwards AFB 12Z sounding (a sounding that has already flown: 00Z or 12Z)
sonde = parse_wyoming_text(fetch_wyoming(72381, "2027-07-15T12:00Z"))

atm = AtmosphereModel(
    FAR,
    "2027-07-15T18:00Z",
    climatology="far",
    auxiliary_profiles=(AuxiliaryProfile(sonde, fade_m=3000, sigma_scale=0.3),),
    surface_obs=SurfaceObservation(T=312.4, p=93_620, wind_speed=6.0, wind_dir_from=230, rh=0.10),
)
```

* **`AuxiliaryProfile`** replaces the mean inside its altitude range and fades back to the model above and below. Dispersions inside it are scaled by `sigma_scale`, but only for what it measured: without winds (or with `use_winds=False`) wind dispersions are untouched. Vertical-wind dispersion is never reduced.
* **`SurfaceObservation`** imposes the pad's T, p and humidity with a decaying offset, and a log-law (optionally stability-corrected) wind profile below `wind_blend_top_agl`. It is applied after the auxiliary profiles, so near the ground the pad reading wins. Where the two overlap, the stronger dispersion reduction applies; they are not multiplied.
* Any forecast (GFS, HRRR, ...) can be fed in with `openatm.sounding.from_arrays(alt, T, p=..., u=..., v=..., rh=...)`. `load_csv` reads a CSV.

---

## Turbulence and Gusts

`AtmosphereModel` does not add turbulence: its smallest perturbations have vertical scales of ~0.5 km. Add shorter gusts in the simulation:

```python
from openatm import DrydenGenerator, one_minus_cosine_gust

gen = DrydenGenerator(seed=1, severity="light")   # light | moderate | severe
ug, vg, wg = gen.step(dt, airspeed, alt_agl)      # m/s: along, lateral, vertical to the airspeed
```

`synthesize_along_path` gives a von Kármán or Dryden series versus distance, and `one_minus_cosine_gust` the MIL-F-8785C discrete gust.

---

# Core Classes

## `Atmosphere`

The atmosphere at the altitudes, latitudes, longitudes and time you give it.

```python
Atmosphere(
    altitude,                        # m MSL: a number or 1-D array
    latitude,                        # deg
    longitude,                       # deg
    time,                            # UTC
    realization=None,                # None: the mean; 0, 1, 2, ...: a dispersed atmosphere
    *,
    climatology="nearest",           # or a name ("far", "far_igra"), .npz path, SiteClimatology, or None
    space_weather=None,              # default SpaceWeather.preset("moderate")
    site=None,                       # reference point and ground altitude; default the climatology's site
    **options,                       # anything else AtmosphereModel takes: top_km, sampling, surface_obs, ...
)
```

Attributes, each shaped (altitude, latitude, longitude); a number instead of an array drops that axis:

* `pressure`, `temperature`, `density`, `speed_of_sound`, `dynamic_viscosity`
* `wind_east`, `wind_north`, `wind_up`
* `molar_mass`, `specific_heat_ratio`, `specific_humidity`, `mean_free_path`
* `climatology`, `site`, `space_weather`: what was used

---

## `AtmosphereModel`

One site at one time: the mean atmosphere, its dispersions, and the realizations drawn from them.

### Constructor

```python
AtmosphereModel(
    site=BLACK_ROCK,
    time="2027-07-15T15:00:00",
    *,
    space_weather=None,              # default SpaceWeather.preset("moderate")
    climatology=None,                # name ("far", "far_igra"), .npz path, or SiteClimatology
    dispersion=None,                 # DispersionModel used where the climatology has no data
    auxiliary_profiles=(),
    surface_obs=None,
    upper_wind_model=None,           # f(time, lat, lon, alt_m) -> (u, v); default geostrophic
    blend_km=None,                   # climatology -> MSIS blend; default from the climatology
    top_km=200.0,
    dz_m=100.0,                      # grid spacing above 3 km AGL
    msis_version=2.1,
    thermo_scale=1.0,                # multipliers on the dispersions
    wind_scale=1.0,
    vertical_wind_scale=1.0,
    sampling="bootstrap",            # "bootstrap" | "gaussian" | "parametric"
    space_weather_dispersion=True,   # also scatter F10.7 / Ap per realization
    bl_depth_m=800.0,                # similarity-theory boundary layer, without a climatology
    obukhov_length=None,
)
```

`sampling`:

* `"bootstrap"`: each realization takes an actual historical day's anomaly from the climatology. Realistic, non-Gaussian, physically consistent. ~0.05 s per realization.
* `"gaussian"`: a multivariate-normal draw with the full measured altitude × variable covariance (EOFs). ~1 s per realization.
* `"parametric"`: the Gauss–Markov model only, with the climatology's sigmas.

Above the climatology, every mode continues into the parametric model.

### Methods

```python
atm.mean_profile()                    # Profile
atm.sigma_profile()                   # dict of 1-sigma arrays
atm.mean_table(dz=10.0)               # AtmosphereTable of the mean
atm.realization(seed)                 # Realization
atm.realizations(n, seed, progress)   # generator of n Realizations
atm.monte_carlo(n, seed, progress)    # MonteCarloSet
atm.trajectory(seed, msis_variation)  # TrajectoryAtmosphere
atm.along_trajectory(t_s, lat, lon, alt, seed)
```

`progress(i, n)` is called after each realization.

---

## `Realization` and `MonteCarloSet`

```python
r = atm.realization(seed=7)
r.seed                      # the seed that reproduces it
r.profile()                 # Profile at the pad
r.table(dz=10.0)            # AtmosphereTable
r.state(t_s, lat, lon, alt) # perturbations along a path (pad mean; see TrajectoryAtmosphere)

mc = atm.monte_carlo(100, seed=1)
mc[3], len(mc)
mc.profiles()               # list of Profile
mc.table_stack()            # AtmosphereStack of all of them
mc.statistics()             # sample means and sigmas
mc.save_npz("mc.npz")
```

---

## `AtmState`

The state returned by every lookup: a named tuple of floats (scalar lookups) or arrays.

| Field   | Alias                 | Meaning                    | Unit    |
| ------- | --------------------- | -------------------------- | ------- |
| `T`     | `temperature`         | temperature                | K       |
| `p`     | `pressure`            | pressure                   | Pa      |
| `rho`   | `density`             | density                    | kg/m³   |
| `a`     | `speed_of_sound`      | speed of sound             | m/s     |
| `mu`    | `dynamic_viscosity`   | dynamic viscosity          | Pa·s    |
| `u`     | `wind_east`           | wind toward east           | m/s     |
| `v`     | `wind_north`          | wind toward north          | m/s     |
| `w`     | `wind_up`             | wind upward                | m/s     |
| `M`     | `molar_mass`          | mean molar mass            | kg/mol  |
| `gamma` | `specific_heat_ratio` | ratio of specific heats    | –       |
| `q`     | `specific_humidity`   | specific humidity          | kg/kg   |
| `mfp`   | `mean_free_path`      | mean free path             | m       |

Derived:

```python
s.wind_enu              # (u, v, w)
s.wind_ned              # (v, u, -w)
s.kinematic_viscosity   # mu / rho, m^2/s
```

Read fields by name, not by position. A field an `AtmosphereStack` was built without is `None`.

---

## `AtmosphereTable`

One atmosphere on a fine grid.

```python
tbl = AtmosphereTable(profile, dz=10.0)
tbl = realization.table()          # the usual way
tbl = atm.mean_table()

tbl.scalar(alt)                    # AtmState of floats: pure Python, a few microseconds
tbl(alts)                          # AtmState of arrays
tbl.top                            # highest level, m MSL

tbl.to_csv("table.csv")            # for MATLAB, C++, ...
tbl.to_npz("table.npz")
AtmosphereTable.from_npz("table.npz")
```

Lookup is linear in altitude and log-linear for p, rho and mfp. Below the first level values are held; above the top, p, rho and mfp follow the top scale height and the rest is held.

Levels are `dz` apart, plus the profile's own levels in the lowest 100 m, where the wind changes too fast for `dz` to resolve (rail exit). Code that reads an exported table must look up by the `alt` column, not by row number.

---

## `AtmosphereStack`

Many atmospheres on one grid, looked up together.

```python
AtmosphereStack(
    profiles,                # any iterable of Profile, stacked in order
    fields=FIELDS,           # the AtmState fields to keep; the rest are None
    dtype=np.float32,        # storage; lookups return float64
)

air(run, alt)    # run, alt: arrays of the same shape (or broadcastable)
len(air)         # number of rows
air.seeds        # realization seed of each row, -1 if none
air.alt, air.top
```

Lookup matches `AtmosphereTable`. 1000 runs with all 12 fields take ~100 MB; with six fields ~50 MB.

---

## `TrajectoryAtmosphere`

```python
traj = atm.trajectory(seed=5, msis_variation=True)
s = traj.state(t_s, lat, lon, alt_m)    # inputs broadcast to 1-D arrays; AtmState of arrays
```

`t_s` is seconds after the model time, `lat`/`lon` in degrees, `alt_m` in m MSL. With `msis_variation=True`, above the climatology blend the mean also varies with MSIS along the path (horizontal and diurnal); `False` is faster.

---

## `Profile`

Arrays versus altitude, all SI:

```python
Profile(alt, T, p, rho, u, v, w=None, q=None, M=None, gamma=None, species={}, lat=0.0, lon=0.0, meta={})
```

```python
prof.alt, prof.T, prof.p, prof.rho, prof.u, prof.v, prof.w, prof.q, prof.M, prof.gamma
prof.temperature, prof.pressure, prof.density

prof.speed_of_sound, prof.viscosity, prof.kinematic_viscosity, prof.mean_free_path
prof.number_density, prof.gravity, prof.geopotential_height
prof.pressure_scale_height, prof.density_scale_height
prof.relative_humidity, prof.dewpoint, prof.vapor_pressure
prof.wind_speed, prof.wind_direction_from
prof.species          # number densities, 1/m^3 (from MSIS)

prof.interp(new_alt)  # log-linear in p, rho and species
prof.copy()
prof.without_wind()
prof.to_csv(path)
```

---

## `Site`

```python
from openatm import Site, get_site, nearest_site, FAR

pad = Site("My pad", lat=39.0, lon=-118.5, elevation_m=1250.0, z0_m=0.03)
get_site("Spaceport America")   # case, spaces, - and _ are ignored
nearest_site(40.9, -119.1)      # 'blackrock'
```

| Name          | Constant            | Position                  | Elevation | Radiosonde station                           |
| ------------- | ------------------- | ------------------------- | --------- | -------------------------------------------- |
| `blackrock`   | `BLACK_ROCK`        | 40.87 N, 119.06 W         | 1190 m    | Reno NV (72489), ~158 km                     |
| `spaceport`   | `SPACEPORT_AMERICA` | 32.99 N, 106.97 W         | 1401 m    | Santa Teresa NM (72364), ~127 km             |
| `far`         | `FAR`               | 35.35 N, 117.81 W         | 620 m     | Edwards AFB (72381) + Desert Rock / Las Vegas |

The FAR elevation is approximate; set the real value and rebuild its climatology if it matters.

---

## `SpaceWeather`

```python
SpaceWeather.preset("moderate")             # low | moderate | high | storm
SpaceWeather(f107=180, f107a=165, ap=22)    # explicit
SpaceWeather.from_date("2024-05-11")        # historical indices (pymsis downloads them)
```

| Preset     | F10.7 | F10.7 (81-day) | Ap  |
| ---------- | ----- | -------------- | --- |
| `low`      | 70    | 70             | 4   |
| `moderate` | 150   | 150            | 15  |
| `high`     | 250   | 250            | 45  |
| `storm`    | 250   | 250            | 200 |

With `space_weather_dispersion=True` each realization also scatters F10.7 (lognormal, 15 %) and Ap (lognormal, factor ~2).

---

# Site Climatologies

Without a climatology, the lower atmosphere is NRLMSIS's zonal climatology with generic placeholder dispersions. MSIS does not know a desert pad's summer surface heating or its local jet statistics. **Use a site climatology.**

## Published climatologies

| Name                | Source                         | Valid to   | Size    |
| ------------------- | ------------------------------ | ---------- | ------- |
| `blackrock`         | MERRA-2 reanalysis, 2005–2024  | ~62–63 km  | 327 MB  |
| `spaceport`         | MERRA-2 reanalysis, 2005–2024  | ~62–63 km  | 328 MB  |
| `far`               | MERRA-2 reanalysis, 2005–2024  | ~62–63 km  | 329 MB  |
| `blackrock_igra`    | radiosondes, Reno NV           | ~29 km     | 73 MB   |
| `spaceport_igra`    | radiosondes, Santa Teresa NM   | ~31 km     | 74 MB   |
| `far_igra`          | radiosondes, Edwards + Las Vegas | ~27 km   | 14 MB   |

Refer to one by name; a site name alone means its MERRA-2 climatology:

```python
AtmosphereModel(FAR, time, climatology="far")          # MERRA-2, MSIS blend 50-60 km
AtmosphereModel(FAR, time, climatology="far_igra")     # radiosondes
AtmosphereModel(FAR, time, climatology="my_build.npz") # any file
```

The first use downloads the file from the project's GitHub release, verifies it, and keeps it. To download ahead of time, or to see what is on disk:

```bash
openatm data list
openatm data download far far_igra       # or: all
openatm data path
```

## Data directory

Climatologies are read from, and built ones written to, one folder:

1. `$OPENATM_DATA`, if set;
2. the repository's `data/` folder, when openatm runs from a source checkout;
3. otherwise a per-user cache: `%LOCALAPPDATA%\openatm` (Windows), `~/Library/Caches/openatm` (macOS), `~/.cache/openatm` (Linux).

Set `OPENATM_OFFLINE=1` to turn downloading off, or `OPENATM_DATA_URL` to download from a mirror.

## Radiosondes (IGRA; no account, ~1 minute)

Means and dispersions from 30 years of 00Z/12Z soundings at the nearest upper-air station:

```bash
openatm igra-build --site blackrock     # Reno NV (72489)
openatm igra-build --site spaceport     # Santa Teresa NM (72364)
openatm igra-build --site far           # Edwards AFB (72381) spliced to Desert Rock / Las Vegas
```

For another site, from Python:

```python
from openatm import Site, igra

site = Site("My site", lat=39.0, lon=-118.5, elevation_m=1250.0)
path = igra.download(72489, "igra_raw")             # WMO number of a nearby station, or an IGRA id
igra.build_climatology(path, site).save("mysite.npz")
```

The build downloads the station's IGRA2 file (~75–95 MB zip) and stores every 00Z/12Z sounding from 1995 to 2024 (~21,500 per station) on the site grid. Heights between reported levels are rebuilt hypsometrically; below the station elevation temperature and pressure are extrapolated and the lowest wind is held.

* **Valid top ≈ 29 km (Reno), 31 km (Santa Teresa).** The highest level where ≥ 75 % of soundings in every month × hour bin have T and wind. The sonde → MSIS blend sits just below it.
* Draws use only soundings **complete up to the blend top** (81–93 % of them), so a balloon burst does not show up as a spurious zero anomaly.
* **Sondes do not measure vertical wind**, so `w` uses the parametric model. Above ~12 km above the station, missing humidity is treated as dry.
* Sondes fly at 00Z/12Z only (≈ 17:00/05:00 local in summer); other hours are interpolated. MERRA-2 (8 per day) resolves the diurnal cycle better.
* The station is 127–158 km from the pad: fine for the free atmosphere, not for the playa boundary layer. Use `SurfaceObservation` and a launch-day sounding for that.

### Spliced stations (FAR)

Edwards AFB (49 km from FAR) launches irregularly and its balloons seldom pass ~20 km. The nearest station that flies high every day is Las Vegas (249 km, from 2010; before that Desert Rock NV, 214 km). `--site far` splices them:

* Every Edwards sounding with T and wind to 16 km is paired with the Desert Rock / Las Vegas sounding of the **same synoptic time**. 4,081 pairs, 1995–2024, ≥ 99 in every month × hour bin.
* Below 13 km the sample is Edwards, above 16 km Desert Rock / Las Vegas; T, u, v and q fade over a cosine weight in between. Pressure is re-integrated hydrostatically from 13 km and density follows from the gas law, so each sample is one hydrostatic column.
* Valid top ≈ 27 km; the sonde → MSIS blend sits at about 21–26 km.

Change the band with `--blend-km 14-17` and the stations with `--station` / `--upper` (`--upper none` gives Edwards alone).

## MERRA-2 (NASA Earthdata login; to ~64 km)

MERRA-2 (NASA GMAO, the GEOS model) has pressure levels to 0.1 hPa (~64 km) every 3 hours, so measured means and dispersions continue through the stratopause into the lower mesosphere. It assimilates Aura MLS temperatures above ~5 hPa from August 2004; the default years are 2005–2024.

One-time setup: a free [NASA Earthdata](https://urs.earthdata.nasa.gov) account with the "NASA GESDISC DATA ARCHIVE" application approved, and either `machine urs.earthdata.nasa.gov login <user> password <pass>` in `~/.netrc` (Windows: `%USERPROFILE%\_netrc`) or a token in `EARTHDATA_TOKEN`.

```bash
pip3 install "openatm[merra2]"
openatm merra2-download --site far     # one small file per month, resumable
openatm merra2-build    --site far     # -> <data>/clim/far.npz, MSIS blend 50-60 km
```

Only the 2 × 2 grid columns around the pad are fetched through Earthdata Cloud OPeNDAP (a few kB per day), bilinearly interpolated to the pad. The 0.5° × 0.625° grid smooths the boundary layer; use `SurfaceObservation` for the pad.

## ERA5 (Copernicus account; to ~48 km)

```bash
pip3 install "openatm[era5]"           # plus a CDS key in ~/.cdsapirc
openatm era5-download --site far --out-dir era5_far --years 1995-2024
openatm era5-build    --site far --in-dir era5_far --out far_era5.npz
```

Every 00/06/12/18Z profile for 30 years, 37 pressure levels plus the surface, on a 50/250/500 m grid from the ground to ~48 km.

## Radiosondes below MERRA-2

Radiosondes resolve real wind shear near the ground but burst at ~25–35 km; MERRA-2 reaches ~64 km but smooths the lowest kilometres. `clim-splice` joins them **day by day**: every sounding is paired with the MERRA-2 profile of the same valid time and joined like the FAR station splice.

```bash
openatm clim-splice --site far     # -> far_sonde_merra2.npz, splice 20-25 km
```

```
 ~60 km ┬ MSIS (blend 50-60 km)
        │ MERRA-2
 ~25 km ┤ splice 20-25 km (--blend-km)
        │ radiosondes
  pad   ┘
```

Only days with both a sounding and MERRA-2 (2005 on) are used. `openatm.climatology.splice_climatologies(lower, upper, lat, blend_m)` joins any two, e.g. sondes below ERA5.

## Measured dispersions

Measured σ at Black Rock and Spaceport against the parametric defaults, which have no season:

|                            | Summer (Jun–Aug) | Winter (Dec–Feb) | Default   |
| -------------------------- | ---------------- | ---------------- | --------- |
| Density, ground–28 km      | 0.5–2.7 %        | 0.9–4.6 %        | 1–3 %     |
| Wind (u or v), 10–12 km    | 8–14 m/s         | 15–21 m/s        | 10–12 m/s |
| Wind (u or v), 20–28 km    | 2–4 m/s          | 4–14 m/s         | 4–6 m/s   |

---

# Model Layering

```
200 km ┐
       │  NRLMSIS 2.1: T, rho, p = n k T, composition (N2 O2 O He H Ar N NO),
       │  M and gamma from composition; F10.7/Ap driven (+ optional dispersion)
       │  winds: geostrophic from MSIS pressure gradients (or a user HWM14 callable)
       ┤  cosine blend: MERRA-2 50–60 km; ERA5 35–45 km; radiosondes ~21–30 km
       │  site climatology: IGRA radiosondes, ERA5, MERRA-2, or sondes spliced
       │  below MERRA-2  (none: MSIS + similarity-theory boundary layer)
ground ┘  + auxiliary profiles + pad observation, anywhere
```

Perturbations: below the blend, the climatology's anomalies (bootstrap or Gaussian draws); above it, a two-scale Gauss–Markov field with altitude-varying sigmas and correlation lengths, pinned to the empirical value at the blend base. Density and temperature perturbations are correlated as measured; pressure follows from the gas law.

---

# Command Line

```bash
openatm profile     --site far --time 2027-07-15T18:00Z --clim far --out mean.csv --sigmas sig.csv
openatm profile     --site far --clim far --seed 7 --out real7.csv
openatm mc          --site far --clim far -n 1000 --seed 1 --out mc.npz [--csv-dir runs/ --dz 50]
openatm trajectory  traj.csv --site far --clim far --seed 3 --out traj_atm.csv   # columns t_s,lat,lon,alt_m

openatm data list | download <names|all> | path

openatm igra-build    --site blackrock|spaceport|far [--years 1995-2024] [--station ID] [--upper IDs] [--blend-km 13-16]
openatm merra2-download / merra2-build --site far [--years 2005-2024] [--blend-km 50-60]
openatm era5-download / era5-build --site far ...
openatm clim-splice   --site far [--lower far_igra] [--upper far] [--blend-km 20-25]
```

Options of `profile`, `mc` and `trajectory`: `--time`, `--site`, `--clim <name or .npz>`, `--sounding <UWyo text or .csv>`, `--top-km`, `--solar low|moderate|high|storm`, `--f107 --f107a --ap`, `--thermo-scale`, `--wind-scale`, `--sampling bootstrap|gaussian|parametric`, `--no-sw-dispersion`, and `--lat --lon --elev --z0` for a custom site. Pad weather (`SurfaceObservation`) is available from Python only.

---

# Units

openatm's public API uses SI units.

| Quantity              | Unit                             |
| --------------------- | -------------------------------- |
| Altitude              | m above mean sea level (geodetic) |
| Latitude, longitude   | degrees (N, E)                   |
| Time                  | UTC; trajectory `t_s` in seconds after the model time |
| Temperature           | K                                |
| Pressure              | Pa                               |
| Density               | kg/m³                            |
| Wind                  | m/s, east / north / up           |
| Dynamic viscosity     | Pa·s                             |
| Molar mass            | kg/mol                           |
| Specific humidity     | kg/kg                            |
| Number density        | 1/m³                             |
| Relative dispersions  | fraction (0.02 = 2 %)            |

---

# Validation

Verified during development (`pytest` covers the checks marked †):

* USSA76 layer-base values to 5 significant figures; WGS84 gravity reference values † ; ECEF and geopotential round trips.
* MSIS gas law, mass and composition consistency, solar-activity response †.
* Mean profile (dp/dz against −ρg, all months, Black Rock and Spaceport, below 80 km): 0.2 % with MSIS alone; with a sonde climatology 1 % outside the climatology → MSIS blend and up to 8 % inside it.
* Gas law in every realization †; reproducible seeds †.
* Monte Carlo sigmas match the specified sigmas; ρ–T correlation, vertical and horizontal decorrelation are reproduced.
* No jumps at the climatology → MSIS blend in all three sampling modes.
* ERA5 processing (synthetic CDS-format netCDF): hydrostatic consistency, recovery of injected sigmas, save/load.
* IGRA reader (synthetic files in the documented layout): round trip, height reconstruction, wind direction convention, burst handling, complete-sounding draws.
* Dryden and von Kármán PSDs integrate to σ²; generator variances are correct.
* Table, stack and trajectory lookups agree with each other †.

---

# Limitations

1. **Default dispersion sigmas are placeholders** (generic mid-latitude magnitudes in `dispersions.py`). Use a site climatology. Above it, consider tuning against published rocketsonde, lidar or satellite variability (SABER, MLS, meteor-radar winds).
2. **Upper winds (> ~45 km, or above the climatology) are geostrophic.** The structure is right (summer easterly and winter westerly jets), but atmospheric tides, tens of m/s at 80–120 km, are only represented statistically through the wind sigmas. Wire in HWM14 through `upper_wind_model` if you can compile it.
3. **The MIL-HDBK-1797 high-altitude turbulence table** was transcribed as commonly reproduced. Check it against the handbook before flight-critical use.
4. **Continuum properties** (Sutherland viscosity, Reynolds number) lose meaning above ~90 km. Use `mfp` and the Knudsen number to switch to free-molecular aerodynamics.
5. Altitudes are geodetic and treated as MSL. The geoid offset at Black Rock is about −20 m.
6. **Pressure is not exactly hydrostatic** inside the climatology → MSIS blend or in perturbed profiles, where it follows from the perturbed density and temperature through the gas law.
7. The model has **not been compared with an independent atmosphere model or flight data**. Comparing means and sigmas at your site is the strongest validation available.

---

# Examples

The [`examples/`](https://github.com/lsloan3811/openatm/tree/main/examples) folder has short, runnable scripts:

| Script                                   | Shows                                                    |
| ---------------------------------------- | -------------------------------------------------------- |
| `1_mean_profile.py`                      | A site's mean atmosphere and sigmas                      |
| `2_monte_carlo.py`                       | Reproducible realizations; sample vs model sigmas        |
| `3_lookup_tables.py`                     | `AtmosphereTable` in a derivative function; cost; export |
| `4_vectorised_monte_carlo.py`            | `AtmosphereStack` driving 200 runs at once               |
| `5_trajectory_atmosphere.py`             | Following a 3-D path                                     |
| `6_launch_day_data.py`                   | A sounding and pad weather                               |
| `7_gusts.py`                             | Dryden, von Kármán and 1-cos gusts                       |
| `8_custom_site_and_space_weather.py`     | Your own site; solar activity                            |
| `9_plot_profiles.py`                     | Mean ± 1σ plot (needs matplotlib)                        |
| `10_six_dof.py`                          | Atmosphere and wind in a 6-DOF: build once, look up in flight |

---

# Development

The repository keeps the built climatologies in [Git LFS](https://git-lfs.com):

```bash
git lfs install
git clone https://github.com/lsloan3811/openatm.git
cd openatm
pip3 install -e .            # or: uv sync
python -m pytest
```

From a source checkout, openatm reads and writes `data/` in the repository. `data/clim/*.npz` is in LFS; the raw downloads in `data/igra/` and `data/merra2/` are git-ignored.

```
openatm/
  src/openatm/         the package
    atmosphere.py      Atmosphere
    model.py           AtmosphereModel, Realization, MonteCarloSet, TrajectoryAtmosphere
    table.py           AtmState, AtmosphereTable, AtmosphereStack
    profile.py         Profile
    msis.py            NRLMSIS wrapper, SpaceWeather
    winds.py           geostrophic upper winds
    climatology.py     SiteClimatology: means, sigmas, bootstrap / EOF draws, splicing
    igra.py, merra2.py, era5.py   climatology builders
    perturbations.py   Gauss-Markov perturbation fields
    dispersions.py     default sigma and correlation-scale model
    auxiliary.py       AuxiliaryProfile, SurfaceObservation
    sounding.py        UWyo, CSV and array profile readers
    gusts.py           Dryden, von Karman, 1-cos
    paths.py           data directory, climatology lookup and download
    sites.py, ussa76.py, geodesy.py, thermo.py, boundary_layer.py, constants.py
    exceptions.py, cli.py
  data/clim/           built climatologies (Git LFS)
  examples/, tests/
```

---

# Acknowledgments

openatm depends on, or uses data from:

* NRLMSIS 2.1 (U.S. Naval Research Laboratory) and the `pymsis` package (SWxTREC)
* NOAA NCEI Integrated Global Radiosonde Archive (IGRA) v2
* NASA GMAO MERRA-2, distributed by the NASA GES DISC
* ECMWF ERA5, distributed by the Copernicus Climate Change Service
* NumPy and SciPy

See [`THIRD_PARTY_LICENSES.md`](https://github.com/lsloan3811/openatm/blob/main/THIRD_PARTY_LICENSES.md).

---

# License

openatm is released under the GNU General Public License v3.0. See [`LICENSE`](https://github.com/lsloan3811/openatm/blob/main/LICENSE).
