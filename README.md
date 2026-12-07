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
| Reanalysis site climatology to ~64 km | NASA GMAO MERRA-2 (GEOS) | public, free Earthdata login |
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
uv sync --extra merra2  # + requests, netCDF4 for the MERRA-2 (GEOS) climatology
uv sync --all-extras    # everything (era5 + matplotlib for your own plots; openatm does not use it)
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
                 climatology="blackrock")         # built sonde climatology (see Install), or an .npz path string

mean = atm.mean_profile()        # Profile: alt, T, p, rho, u, v, w, q, M, gamma, species...
sig  = atm.sigma_profile()       # 1-sigma rho/T/p (relative), u/v/w (m/s) vs altitude

# Monte Carlo: each realization is a full dispersed atmosphere
mc = atm.monte_carlo(1000, seed=2027)
tbl = mc[17].table(dz=10.0)      # fast lookup table for the integrator
s = tbl.scalar(35_000.0)         # a few us -> AtmState(T, p, rho, a, mu, u, v, w, M, gamma, q, mfp)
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

# Reno (REV) 12Z. Use a sounding that has already flown: 00Z or 12Z, not a future date
sonde = parse_wyoming_text(fetch_wyoming(72489, "2027-06-20T12:00Z"))
atm = Atmosphere(BLACK_ROCK, "2027-06-20T15:00Z",
                 auxiliary_profiles=(AuxiliaryProfile(sonde, fade_m=3000, sigma_scale=0.3),),
                 surface_obs=SurfaceObservation(T=301.2, p=87150, wind_speed=4.5, wind_dir_from=200, rh=0.12))
```

* **Auxiliary profile**: it replaces the mean inside its altitude range and
  fades back to the model above and below.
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

### Turbulence and gusts

`Atmosphere` does not add turbulence. Its small-scale perturbations have vertical
scales of 0.5 km and up; for shorter gusts, add these in your simulation:

```python
from openatm import DrydenGenerator, one_minus_cosine_gust
gen = DrydenGenerator(seed=1, severity="light")      # light | moderate | severe
ug, vg, wg = gen.step(dt, airspeed, alt_agl)         # m/s: along, lateral, vertical to the airspeed
```

`synthesize_along_path` gives a von Kármán or Dryden series versus distance, and
`one_minus_cosine_gust` a discrete gust.

### Site climatologies (strongly recommended)

Without one, the lower atmosphere is MSIS's zonal climatology plus generic
dispersions. MSIS doesn't know Black Rock's summer surface heating or local
jet statistics. There are three sources: radiosondes (IGRA: quick, no account, to
~30 km), ERA5 (needs an account and a long download, to ~48 km) and MERRA-2
(needs an Earthdata login, to ~64 km, 8x daily).

### Site climatology from ERA5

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
  continues smoothly into the parametric model. `"gaussian"` redoes the EOFs for
  every realization: about 1 s each, against about 0.05 s for `"bootstrap"`.

The ERA5 commands take `--site blackrock|spaceport|far` (default Black Rock), or
`--lat --lon --elev` for another pad; give the same values to both.

### Site climatology from MERRA-2 (GEOS; Earthdata login, to ~64 km)

NASA GMAO's MERRA-2 reanalysis (the GEOS-5 model) has pressure levels to 0.1 hPa
(~64 km) every 3 hours, so measured means and dispersions continue through the
stratopause into the lower mesosphere, where the other sources hand over to
MSIS and the placeholder default sigmas. Above ~5 hPa it assimilates Aura MLS
temperatures from August 2004; the default years are 2005-2024 to avoid the
discontinuity when MLS came in.

One-time: a free NASA Earthdata account (https://urs.earthdata.nasa.gov). In
the profile, under Applications -> Authorized Apps, approve "NASA GESDISC DATA
ARCHIVE". Then either add
`machine urs.earthdata.nasa.gov login <user> password <pass>` to `~/.netrc`
(Windows: `%USERPROFILE%\_netrc`), or create a token on the profile page and set
`EARTHDATA_TOKEN`.

```bash
uv sync --extra merra2
uv run openatm merra2-download --site far        # -> data/merra2/far/, one small file per month, resumable
uv run openatm merra2-build    --site far        # -> data/clim/far_merra2.npz
```
```python
atm = Atmosphere(FAR, "2027-07-15T18:00Z", climatology="far_merra2")   # MSIS blend 50-60 km
```

Only the 2x2 grid columns around the pad are fetched through Earthdata Cloud
OPeNDAP (a few kB per day; day file names are looked up in NASA's public CMR
catalogue), bilinearly interpolated to the pad, and processed by the same code
as ERA5. The file stores its blend band (`--blend-km`, default 50-60 km), which
`Atmosphere` uses unless you pass `blend_km=`. The grid is 0.5° x 0.625°, so
the boundary layer is smoothed like ERA5's; use `SurfaceObservation` for the pad.

### Layered: radiosondes, then MERRA-2, then MSIS

Radiosondes resolve real wind shear near the ground but burst at ~25-35 km;
MERRA-2 reaches ~64 km but smooths the lowest kilometres. `clim-splice` joins
them **day by day**: every sounding is paired with the MERRA-2 profile of the
same valid time and joined like the FAR station splice (cosine fade of T, u, v,
q across the band, pressure re-integrated hydrostatically, density from the gas
law). Each sample is then one real day's column from the pad to ~60 km, so
bootstrap draws stay consistent across the join; MSIS takes over at the 50-60 km
band stored in the MERRA-2 file.

```bash
uv run openatm igra-build   --site far      # sondes (the file must store sample times; rebuild older ones)
uv run openatm merra2-build --site far
uv run openatm clim-splice  --site far      # -> data/clim/far_sonde_merra2.npz, splice 20-25 km
```
```python
atm = Atmosphere(FAR, "2027-07-15T18:00Z", climatology="far_sonde_merra2")
```

```
 ~60 km ┬ MSIS (blend 50-60 km)
        │ MERRA-2
 ~25 km ┤ splice 20-25 km (--blend-km)
        │ radiosondes
  pad   ┘
```

Only days with both a sounding and MERRA-2 (2005 on) are used. Sample times
are stored in climatologies built by this version (`SiteClimatology.times`);
`splice_climatologies(lower, upper, lat, blend_m)` joins any two, e.g. sondes
below ERA5.

### Site climatology from radiosondes (IGRA; no account, ~1 minute)

Means and dispersions from 30 years of real soundings at the nearest upper-air
station.

The built climatologies for all three sites are in `data/clim/` (`<site>_igra.npz`
and `<site>_merra2.npz`), stored in Git LFS: install [Git LFS](https://git-lfs.com)
before cloning, or run `git lfs pull` in an existing checkout. The release wheel
includes them too. Refer to them by name:

```python
from openatm import Atmosphere, SPACEPORT_AMERICA, list_climatologies
list_climatologies()                     # ['blackrock_igra', 'blackrock_merra2', 'far_igra', ...]
atm = Atmosphere(SPACEPORT_AMERICA, "2027-06-20T15:00Z", climatology="spaceport")
```

```bash
uv run openatm mc --site spaceport --clim spaceport -n 1000 --out mc.npz
```

To build them, or rebuild them with a different year range (`--years`):

```bash
uv run openatm igra-build --site blackrock     # Reno NV (72489), ~158 km SW  -> data/clim/blackrock_igra.npz
uv run openatm igra-build --site spaceport     # Santa Teresa NM (72364), ~127 km S
uv run openatm igra-build --site far           # Edwards AFB (72381) spliced to Desert Rock/Las Vegas, see below
```

The command covers these sites. For another one, use Python:

```python
from openatm import Site, igra
site = Site("My site", lat=39.0, lon=-118.5, elevation_m=1250.0)
path = igra.download(72489, "igra_raw")              # WMO number of a nearby US station, or a full IGRA id
igra.build_climatology(path, site).save("mysite.npz")
```

`climatology=` and `--clim` accept a bare name, which is looked up in
`data/clim/` (`"spaceport"` finds `spaceport_igra.npz`), or any
`.npz` path as a string. Only `data/clim/*.npz` is in git (via LFS, ~1.15 GB); the
raw IGRA and MERRA-2 downloads in `data/igra/` and `data/merra2/` are git-ignored.
A wheel includes whatever is in `data/clim` when it is built and leaves out the raw downloads.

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
  blend top** (81–93 % of them, depending on month and hour). This keeps a burst from showing up as a
  spurious zero anomaly.
* **Vertical wind is not measured by sondes**, so `w` uses the parametric
  model. Above about 12 km above the station, missing humidity is treated as dry.
* Sondes launch at 00Z/12Z only (≈ 17:00/05:00 local in summer). Afternoon
  launch times are interpolated between the two. ERA5's 06/18Z is better for
  the diurnal cycle near the surface.
* The station is 127 km (Spaceport) or 158 km (Black Rock) from the pad, which is fine for the free
  atmosphere. The boundary layer at the playa differs; use `SurfaceObservation`
  and a launch-day sounding for that.

#### Spliced stations (FAR)

At the Friends of Amateur Rocketry site (Koehn Dry Lake, CA) the closest sonde
station, Edwards AFB (49 km), launches irregularly for test support and its
balloons seldom pass ~20 km: alone it is valid only to ~16 km. The nearest
station that flies high every day is Las Vegas (249 km), whose IGRA record starts
in 2010; before that the same NWS launches were at Desert Rock NV (214 km).
`--site far` therefore splices them:

* Every Edwards sounding with T and wind up to 16 km is paired with the Desert
  Rock / Las Vegas sounding of the **same 00/12Z synoptic time** (launches up to
  6 h off-synoptic are paired to the nearest one). 4,081 pairs, 1995–2024,
  ≥ 99 in every month × hour bin.
* Below 13 km the sample is Edwards, above 16 km Desert Rock / Las Vegas. In between, T, u, v and q
  fade over with a cosine weight. From 13 km up, pressure is re-integrated
  hydrostatically from the Edwards value and density follows from the gas law,
  so each sample is one hydrostatic column with no pressure jump. Pairing by time
  keeps bootstrap draws physically consistent across the join.
* Valid top ≈ 27 km; the sonde → MSIS blend sits at about 21–26 km.
* Above the band, Las Vegas's winter jet is ~1–3 m/s stronger than at FAR (it is
  ~0.7° farther north); σ agrees within ~1 m/s.

Change the band with `--blend-km 14-17`, the stations with `--station`/`--upper`
(`--upper none` gives Edwards alone). From Python:
`igra.build_spliced_climatology(lower_path, [upper_paths...], site, blend_m=(13e3, 16e3))`.
The FAR pad elevation in `sites.py` (620 m) is approximate; set the real value
and rebuild.

Measured σ at the two sites against the parametric defaults, which have no season:

| | Summer (Jun–Aug) | Winter (Dec–Feb) | Default |
|---|---|---|---|
| Density, ground–28 km | 0.5–2.7 % | 0.9–4.6 % | 1–3 % |
| Wind (u or v), 10–12 km | 8–14 m/s | 15–21 m/s | 10–12 m/s |
| Wind (u or v), 20–28 km | 2–4 m/s | 4–14 m/s | 4–6 m/s |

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
| Site-specific climatology | ✅ | IGRA sonde builder (to ~30 km), ERA5 (to ~48 km) or MERRA-2 (to ~64 km), monthly × UTC hour |
| Seasonal/diurnal interpolation | ✅ | between mid-months and between hours |
| Large- + small-scale random perturbations | ✅ | Gauss–Markov, altitude-varying scales |
| Perturbation scale factors | ✅ | `thermo_scale`, `wind_scale`, `vertical_wind_scale` |
| Vertical/horizontal/time correlation along trajectory | ✅ | deterministic position-based field |
| Monte Carlo with seeds | ✅ | `monte_carlo(n, seed)`, reproducible |
| Auxiliary profiles | ✅ | sondes, forecasts, CSV, arrays |
| Vertical winds | ✅ | perturbations; mean from ERA5 ω only (zero otherwise) |
| Moisture (q, RH, dewpoint, vapor pressure) | ✅ | ERA5 / sounding / pad obs |
| Speed of sound, viscosity, conductivity, mean free path, scale heights | ✅ | composition-aware γ, M |
| Boundary layer / surface winds | ✅ | Monin–Obukhov |
| Gusts / turbulence | ✅ | separate generators, not added by `Atmosphere`: Dryden (in-the-loop), von Kármán (spectral), 1-cos |
| Sigma (standard deviation) output | ✅ | `sigma_profile()`, `MonteCarloSet.statistics()` |
| Alternative thermosphere models (JB2008, MET) | ❌ | MSIS 2.1 only (MSIS 2.0/00 via `msis_version`) |
| HWM-class empirical upper winds with tides | ⚠️ | geostrophic default; plug HWM14 in through `upper_wind_model` |
| Global gridded lower-atmosphere climatology | ⚠️ | one site at a time, from ERA5 or IGRA |
| Validation against an independent atmosphere model | ❌ | not done yet; see below |

## Validation status

Verified during development (the test suite isn't included in this folder):
* USSA76 layer-base values to 5 significant figures. WGS84 gravity reference values. ECEF and geopotential round trips.
* MSIS mass and composition consistency, gas law, and solar-activity response.
* Mean profile (dp/dz against −ρg, all months, both sites, below 80 km): 0.2% with MSIS alone; with a sonde climatology 1% outside the climatology → MSIS blend and up to 8% inside it.
* Gas law holds in every realization.
* Monte Carlo sigmas match the specified sigmas. ρ–T correlation, vertical and horizontal decorrelation are reproduced.
* No jumps at the ERA5 → MSIS blend, in all three sampling modes.
* ERA5 processing (synthetic CDS-format netCDF): hydrostatic consistency, recovery of the injected sigmas, save/load.
* IGRA reader (synthetic files in the documented fixed-width layout): round trip, height reconstruction, wind direction convention, burst handling, complete-sounding draws.
* Dryden and von Kármán PSDs integrate to σ². Generator variances are correct.
* Sounding parser, aux-profile and surface-obs blending, table lookup and extrapolation.

**Known limitations / do before flight use**
1. **Default dispersion sigmas are placeholders** (generic mid-latitude
   magnitudes, [dispersions.py](dispersions.py)). Build a site
   climatology. Above it, consider tuning against published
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
6. **Pressure is not exactly hydrostatic** in the climatology → MSIS blend (see
   above) or in perturbed profiles, where it follows from the perturbed density
   and temperature through the gas law.
7. The model has not been compared with an independent atmosphere model or
   flight data. Comparing means and sigmas at your site is the strongest
   validation available.

## CLI

```bash
openatm profile    --time 2027-06-20T15:00Z --out mean.csv --sigmas sig.csv [--clim spaceport] [--sounding s.txt]
openatm profile    --seed 7 --out real7.csv
openatm mc         -n 1000 --seed 1 --out mc.npz --csv-dir runs/ --dz 50
openatm trajectory traj.csv --seed 3 --out traj_atm.csv      # columns t_s,lat,lon,alt_m
openatm igra-build --site blackrock|spaceport|far [--out clim.npz] [--years 1995-2024] [--station 72489]
                   [--upper 72387,72388] [--blend-km 13-16]
openatm era5-download / era5-build --site far ...
openatm merra2-download / merra2-build --site far [--years 2005-2024] [--blend-km 50-60]
openatm clim-splice --site far [--lower far] [--upper far_merra2] [--blend-km 20-25] [--out ...]
```
Options of `profile`, `mc` and `trajectory`: `--time`, `--site blackrock|spaceport|far`,
`--clim <name or .npz>`, `--sounding <UWyo text or .csv>`, `--top-km`,
`--solar low|moderate|high|storm`, `--f107 --f107a --ap`,
`--thermo-scale`, `--wind-scale`, `--sampling bootstrap|gaussian|parametric`,
`--no-sw-dispersion`, `--lat --lon --elev --z0` (override `--site`). Pad weather
(`SurfaceObservation`) is available from Python only.

## Layout

```
openatm/           this folder = the package
  pyproject.toml, uv.lock, README.md
  data/clim/       built site climatologies (<site>_igra.npz, <site>_merra2.npz); in Git LFS
  data/igra/       raw IGRA2 station downloads (only needed to rebuild)
  paths.py         data locations + climatology name lookup
  model.py         Atmosphere, Realization, MonteCarloSet (top level)
  table.py         AtmosphereTable / AtmState (integrator lookup)
  msis.py          NRLMSIS wrapper + SpaceWeather
  winds.py         geostrophic upper winds, pluggable wind model
  climatology.py   SiteClimatology (means, sigmas, bootstrap/EOF draws)
  era5.py          ERA5 download + processing
  merra2.py        MERRA-2 (GEOS) download + processing (shares era5.py's core)
  igra.py          IGRA2 radiosonde download + processing
  perturbations.py Gauss-Markov perturbation fields
  dispersions.py   default sigma / correlation-scale model
  auxiliary.py     auxiliary profiles, surface observations, blending
  sounding.py      UWyo / CSV / array profile ingestion
  boundary_layer.py  Monin-Obukhov surface layer
  gusts.py         Dryden / von Karman / 1-cos gusts
  ussa76.py, geodesy.py, thermo.py, constants.py, profile.py, sites.py, cli.py
```
