# openatm

High-fidelity atmosphere model for trajectory simulation and analysis: mean
atmosphere plus Monte Carlo dispersions from the ground to 200+ km. It provides
temperature, pressure, density, composition, winds, moisture and turbulence at
any site, with optional site climatologies, soundings and surface observations.

It is assembled only from public models and data:

| Component | Source | Licence / status |
|---|---|---|
| Thermosphere/mesosphere state + composition | NRLMSIS 2.1 via [`pymsis`](https://github.com/SWxTREC/pymsis) | public (NRL), wrapper MIT |
| Lower/middle-atmosphere site climatology | ECMWF ERA5 reanalysis (Copernicus CDS) | free, Copernicus licence (attribution) |
| Radiosonde site climatology (to ~30 km) | NOAA IGRA v2 | public, no account |
| Standard atmosphere 0–86 km | U.S. Standard Atmosphere 1976 | public domain |
| Turbulence spectra / intensities | MIL-F-8785C, MIL-HDBK-1797 | public |
| Gravity, geodesy | WGS84 (NIMA TR8350.2) | public |
| Surface layer | Monin–Obukhov similarity (Businger–Dyer) | textbook |

## Install

Python 3.11+. Two ways to install:

```bash
pip install openatm-0.1.0-py3-none-any.whl                    # release file, ~140 MB: includes the site climatologies
pip install git+https://github.com/lsloan3811/openatm.git     # code only: build the climatologies as below
```

The git repo does not contain the climatology data. After installing from git, build it
once per site (downloads ~75-95 MB from NOAA, about a minute each). Do this again if
you reinstall into a new environment:

```bash
openatm igra-build --site blackrock
openatm igra-build --site spaceport
```

### Development

```bash
uv sync                 # numpy, scipy, pymsis
uv sync --extra era5    # + cdsapi, xarray, netCDF4 for building site climatology
uv sync --all-extras    # everything (era5 + plot)
```

`uv sync` is exact: a plain `uv sync` *uninstalls* any extras not named.
Once you use ERA5 or plotting, keep using `uv sync --all-extras`.

**This folder is the package.** The modules sit at the top level and import as
`openatm`. Keep the folder named `openatm`: the editable install works by
putting its parent folder on the Python path. From another repo:

```bash
uv add --editable ../openatm
```

## Quick start

```python
from openatm import Atmosphere, BLACK_ROCK, SpaceWeather

atm = Atmosphere(BLACK_ROCK, "2027-06-20T15:00Z",
                 space_weather=SpaceWeather.preset("moderate"),   # or SpaceWeather(f107, f107a, ap)
                 climatology="blackrock")         # built sonde climatology (see Install), or any .npz path

mean = atm.mean_profile()        # Profile: alt, T, p, rho, u, v, w, q, M, gamma, species...
sig  = atm.sigma_profile()       # 1-sigma rho/T/p (relative), u/v/w (m/s) vs altitude

# Monte Carlo: each realization is a full dispersed atmosphere
mc = atm.monte_carlo(1000, seed=2027)
tbl = mc[17].table(dz=10.0)      # fast lookup table for the integrator
s = tbl.scalar(35_000.0)         # ~1 us -> AtmState(T, p, rho, a, mu, u, v, w, M, gamma, q, mfp)
s.wind_ned                       # (north, east, down)
```

### In a 6-DOF

```python
def derivatives(t, x):
    atm = tbl.scalar(alt_from_state(x))
    v_air = v_ned(x) - np.array(atm.wind_ned)
    mach, q_bar = norm(v_air) / atm.a, 0.5 * atm.rho * norm(v_air)**2
    Re = atm.rho * norm(v_air) * L_ref / atm.mu
    Kn = atm.mfp / L_ref     # > ~0.1 above ~110-120 km: free-molecular aero
    ...
```

To use the tables from MATLAB, C++, etc., write them out with
`tbl.to_csv(...)` / `tbl.to_npz(...)` or run `openatm mc --csv-dir`.
Rows are `dz` apart except in the lowest 100 m, where extra levels resolve the
near-ground wind (rail exit). Look up by the `alt` column, not by row number.

### Trajectory mode (3-D + time correlated)

```python
r = atm.realization(seed=5)
st = r.state(t_s, lat, lon, alt)   # deterministic: safe for RK substeps / step rejection
st = atm.along_trajectory(t_s, lat, lon, alt, seed=5)  # also adds MSIS horizontal/diurnal mean variation
```

Perturbations equal the pad profile at the pad and decorrelate with downrange
distance and elapsed time (large-scale ~800 km / 48 h, small-scale ~40 km /
2 h). Because they are a function of position rather than of the integration
history, the descent passes through the same air structure as the ascent,
just decorrelated by the horizontal offset.

### Launch day: soundings and pad weather

```python
from openatm import AuxiliaryProfile, SurfaceObservation
from openatm.sounding import fetch_wyoming, parse_wyoming_text, load_csv, from_arrays

sonde = parse_wyoming_text(fetch_wyoming(72489, "2027-06-20T12:00Z"))  # Reno (REV) 12Z
atm = Atmosphere(BLACK_ROCK, "2027-06-20T15:00Z",
                 auxiliary_profiles=(AuxiliaryProfile(sonde, fade_m=3000, sigma_scale=0.3),),
                 surface_obs=SurfaceObservation(T=301.2, p=87150, wind_speed=4.5, wind_dir_from=200, rh=0.12))
```

* **Auxiliary profile**: it replaces the
  mean inside its altitude range and fades back to the model above and below.
  Dispersions inside it are scaled by `sigma_scale`, but only for what it
  measured: without winds (or with `use_winds=False`) wind dispersions are
  untouched. Vertical-wind dispersion is never reduced.
* **Surface observation**: imposes the pad's T, p and humidity with a decaying
  offset, and a log-law (optionally stability-corrected) wind profile below
  `wind_blend_top_agl`. `z0` for the playa is ~0.0005 m. It is applied after
  the auxiliary profiles, so near the ground the pad reading wins over a sounding.
  It reduces thermodynamic dispersions only if `T` is given, and wind dispersions
  only if `wind_speed` is given. Where it overlaps an auxiliary profile, the
  stronger of the two reductions applies; they are not multiplied.
* Any forecast (GFS/HRRR through `herbie`, etc.) can be fed in through
  `from_arrays(alt, T, p=..., u=..., v=..., rh=...)`.

### Site climatology from ERA5 (strongly recommended)

Without it, the model below ~45 km is MSIS's zonal climatology plus generic
dispersions. MSIS doesn't know Black Rock's summer surface heating or local
jet statistics. To build a site climatology:

```bash
# 1. free CDS account + ~/.cdsapirc  (https://cds.climate.copernicus.eu/how-to-api)
uv sync --extra era5
uv run openatm era5-download --out-dir era5_blackrock --years 1995-2024
uv run openatm era5-build    --in-dir era5_blackrock  --out blackrock_clim.npz
```

This stores every 00/06/12/18Z profile for 30 years (37 pressure levels plus
the surface) on a 50/250/500 m grid from the ground to ~48 km. From that the
model takes:

* monthly and diurnal means, interpolated between mid-months and between hours
* measured sigma profiles and ρ–T correlations, which replace the defaults
* empirical dispersions: `sampling="bootstrap"` (an actual historical anomaly:
  realistic, non-Gaussian, physically consistent) or `"gaussian"` (full
  altitude×variable covariance through EOFs). Above the data the anomaly
  continues smoothly into the parametric model.

### Site climatology from radiosondes (IGRA; no account, ~1 minute)

Dispersions derived from 30 years of real soundings at the nearest upper-air
station.

The release wheel includes both sites, built, in `data/clim/` as
`blackrock_igra.npz` and `spaceport_igra.npz`. A git checkout or git install does
not: run `igra-build` first (see Install). Refer to them by name:

```python
from openatm import Atmosphere, SPACEPORT_AMERICA, list_climatologies
list_climatologies()                     # ['blackrock_igra', 'spaceport_igra']
atm = Atmosphere(SPACEPORT_AMERICA, "2027-06-20T15:00Z", climatology="spaceport")
```

```bash
uv run openatm mc --site spaceport --clim spaceport -n 1000 --out mc.npz
```

To build them, or rebuild them with a different year range (`--years`):

```bash
uv run openatm igra-build --site blackrock     # Reno NV (72489), ~158 km SW  -> data/clim/blackrock_igra.npz
uv run openatm igra-build --site spaceport     # Santa Teresa NM (72364), ~127 km S
```

`climatology=` and `--clim` accept a bare name, which is looked up in
`data/clim/` (`"spaceport"` finds `spaceport_igra.npz`), or any
`.npz` path. The data folder is git-ignored because the files are large.
A wheel includes whatever is in `data/clim` when it is built (~140 MB for both
sites) and leaves out the raw IGRA downloads, so run `igra-build` before building a release.

The build downloads the station's IGRA2 file (~75–95 MB zip, into `data/igra/`)
and stores every 00Z/12Z sounding from 1995 to 2024 (~21,500 per station)
interpolated onto the site grid. The heights between reported levels are
rebuilt hypsometrically. Below the station elevation, temperature and
pressure are extrapolated and the lowest wind is held. Each sounding goes
into its month × UTC-hour bin.

How it is used:
* **Valid top ≈ 29 km (Reno) / 31 km (Santa Teresa).** This is the highest level
  where ≥ 75 % of soundings in every month × hour bin have T and wind (balloons
  burst at 25–35 km). The sonde → MSIS blend then sits just below it
  (about 23–28 km and 25–30 km).
* Bootstrap and Gaussian draws use only soundings that are **complete up to the
  blend top** (about 85 % of them). This keeps a burst from showing up as a
  spurious zero anomaly.
* **Vertical wind is not measured by sondes**, so `w` uses the parametric
  model. Above about 12 km above the station, missing humidity is treated as dry.
* Sondes launch at 00Z/12Z only (≈ 17:00/05:00 local in summer). Afternoon
  launch times are interpolated between the two. ERA5's 06/18Z is better for
  the diurnal cycle near the surface.
* The station is 130–160 km from the pad, which is fine for the free
  atmosphere. The boundary layer at the playa differs; use `SurfaceObservation`
  and a launch-day sounding for that.

Compared with the parametric defaults, the sonde statistics are markedly calmer in
summer (density σ 0.4–1 % vs 1.5–3 %, 20–30 km wind σ ~3 m/s vs 5–6 m/s) and
more active at the winter jet (wind σ ~17 m/s at 10–12 km vs 12).

## Layering

```
200 km ┐
       │  NRLMSIS 2.1: T, rho, p = n k T, composition (N2 O2 O He H Ar N NO),
       │  M and gamma from composition; F10.7/Ap driven (+ optional dispersion)
       │  winds: geostrophic from MSIS pressure gradients (or user HWM14 callable)
 45 km ┤  cosine blend (35–45 km; ~23–30 km with a sonde climatology)
       │  ERA5 or IGRA site climatology  (or MSIS + similarity-theory boundary layer)
ground ┘  + auxiliary profiles + pad observation, anywhere
```

## Capabilities

| Capability | Supported | Notes |
|---|---|---|
| Mean T, p, ρ, winds 0 → exosphere | ✅ | ERA5/MSIS/geostrophic |
| Species concentrations | ✅ | MSIS species, `Profile.species` |
| Thermosphere solar/geomagnetic dependence | ✅ | `SpaceWeather` (presets, explicit, historical `from_date`) |
| Space-weather uncertainty in MC | ✅ | lognormal F10.7/Ap scatter per realization |
| Site-specific climatology | ✅ | IGRA sonde builder (to ~30 km) or ERA5 builder (to ~48 km), monthly × UTC hour |
| Seasonal/diurnal interpolation | ✅ | between mid-months and between hours |
| Large- + small-scale random perturbations | ✅ | Gauss–Markov, altitude-varying scales |
| Perturbation scale factors | ✅ | `thermo_scale`, `wind_scale`, `vertical_wind_scale` |
| Vertical/horizontal/time correlation along trajectory | ✅ | deterministic position-based field |
| Monte Carlo with seeds | ✅ | `monte_carlo(n, seed)`, reproducible |
| Auxiliary profiles | ✅ | sondes, forecasts, CSV, arrays |
| Vertical winds | ✅ | ERA5 ω-derived mean + perturbations |
| Moisture (q, RH, dewpoint, vapor pressure) | ✅ | ERA5 / sounding / pad obs |
| Speed of sound, viscosity, conductivity, mean free path, scale heights | ✅ | composition-aware γ, M |
| Boundary layer / surface winds | ✅ | Monin–Obukhov |
| Gusts / turbulence | ✅ | Dryden (in-the-loop) and von Kármán (spectral), 1-cos discrete gust |
| Sigma (standard deviation) output | ✅ | `sigma_profile()`, `MonteCarloSet.statistics()` |
| Alternative thermosphere models (JB2008, MET) | ❌ | MSIS 2.1 only (MSIS 2.0/00 via `msis_version`) |
| HWM-class empirical upper winds with tides | ⚠️ | geostrophic default; plug HWM14 in through `upper_wind_model` |
| Global gridded lower-atmosphere climatology | ⚠️ | per-site ERA5 (fine for one launch site) |
| Validation against an independent atmosphere model | ❌ | not done yet; see below |

## Validation status

Verified during development (the test suite isn't included in this folder):
* USSA76 layer-base values to 5 significant figures. WGS84 gravity reference values. ECEF and geopotential round trips.
* MSIS mass and composition consistency, gas law, and solar-activity response.
* Mean profile is hydrostatic to 1% below 80 km. Gas law holds in every realization.
* Monte Carlo sigmas match the specified sigmas. ρ–T correlation, vertical and horizontal decorrelation are reproduced.
* No jumps at the ERA5 → MSIS blend, in all three sampling modes.
* ERA5 processing (synthetic CDS-format netCDF): hydrostatic consistency, recovery of the injected sigmas, save/load.
* IGRA reader (synthetic files in the documented fixed-width layout): round trip, height reconstruction, wind direction convention, burst handling, complete-sounding draws.
* Dryden and von Kármán PSDs integrate to σ². Generator variances are correct.
* Sounding parser, aux-profile and surface-obs blending, table lookup and extrapolation.

**Known limitations / do before flight use**
1. **Default dispersion sigmas are placeholders** (generic mid-latitude
   magnitudes, [dispersions.py](dispersions.py)). Build the ERA5
   climatology. Above 45 km, consider tuning against published
   rocketsonde/lidar/satellite variability (e.g. SABER, MLS, meteor-radar
   winds).
2. **Upper winds (> ~45 km) are geostrophic.** The structure is right (summer
   easterly and winter westerly jets), but atmospheric tides, which reach
   tens of m/s at 80–120 km, are only represented statistically through the
   wind sigmas. Wire in HWM14 if you can compile it (`pyhwm2014` needs
   gfortran). Wind effects on the trajectory above ~40 km are small anyway at
   that dynamic pressure.
3. **The MIL-HDBK-1797 high-altitude turbulence table** was transcribed as
   commonly reproduced. Check it against the handbook.
4. **Continuum properties** (Sutherland viscosity, Re) lose meaning above
   ~90 km. Use `mfp` and the Knudsen number to switch to free-molecular aero.
5. Altitudes are geodetic and treated as MSL. The geoid offset at Black Rock
   is about −20 m.
6. The model has not been compared with an independent atmosphere model or
   flight data. Comparing means and sigmas at your site is the strongest
   validation available.

## CLI

```bash
openatm profile    --time 2027-06-20T15:00Z --out mean.csv --sigmas sig.csv [--clim spaceport] [--sounding s.txt]
openatm profile    --seed 7 --out real7.csv
openatm mc         -n 1000 --seed 1 --out mc.npz --csv-dir runs/ --dz 50
openatm trajectory traj.csv --seed 3 --out traj_atm.csv      # columns t_s,lat,lon,alt_m
openatm igra-build --site blackrock|spaceport [--out clim.npz] [--years 1995-2024] [--station 72489]
openatm era5-download / era5-build ...
```
Common options: `--site blackrock|spaceport`, `--clim <name or .npz>`,
`--solar low|moderate|high|storm`, `--f107 --f107a --ap`,
`--thermo-scale`, `--wind-scale`, `--sampling bootstrap|gaussian|parametric`,
`--no-sw-dispersion`, `--lat --lon --elev` (overrides `--site`).

## Layout

```
openatm/           this folder = the package
  pyproject.toml, uv.lock, README.md
  data/clim/       built site climatologies (blackrock_igra.npz, spaceport_igra.npz); not in git
  data/igra/       raw IGRA2 station downloads (only needed to rebuild)
  paths.py         data locations + climatology name lookup
  model.py         Atmosphere, Realization, MonteCarloSet (top level)
  table.py         AtmosphereTable / AtmState (integrator lookup)
  msis.py          NRLMSIS wrapper + SpaceWeather
  winds.py         geostrophic upper winds, pluggable wind model
  climatology.py   SiteClimatology (means, sigmas, bootstrap/EOF draws)
  era5.py          ERA5 download + processing
  igra.py          IGRA2 radiosonde download + processing
  perturbations.py Gauss-Markov perturbation fields
  dispersions.py   default sigma / correlation-scale model
  auxiliary.py     auxiliary profiles, surface observations, blending
  sounding.py      UWyo / CSV / array profile ingestion
  boundary_layer.py  Monin-Obukhov surface layer
  gusts.py         Dryden / von Karman / 1-cos gusts
  ussa76.py, geodesy.py, thermo.py, constants.py, profile.py, sites.py, cli.py
```
