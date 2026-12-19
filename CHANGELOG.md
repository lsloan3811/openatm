# Changelog

## 0.2.0

First PyPI release.

### Added

- `Atmosphere(altitude, latitude, longitude, time, realization=None)`: properties on an altitude x latitude x longitude grid (`A.pressure`, `A.temperature`, `A.wind_east`, ...). It uses the climatology of the closest built-in launch site; `climatology=` picks another, or `None` for NRLMSIS alone.
- `nearest_site(lat, lon)`.
- `examples/10_six_dof.py`: the atmosphere and wind inside a 6-DOF.

### Changed

- **Breaking:** the site model `Atmosphere(site, time, ...)` is now `AtmosphereModel(site, time, ...)`. Only the name changed; its results are identical.
- **Breaking:** a site name alone (`"blackrock"`, `"far"`, `"spaceport"`) is now its MERRA-2 climatology, not its radiosonde one. `"far_merra2"` is now `"far"`, and the radiosondes are `"far_igra"`. The files are unchanged, and still download from `data-v1`.

## 0.1.0

Not published on PyPI.

### Added

- `pip3 install openatm`: the package now uses the `src/` layout and the `uv_build` backend, and ships code only.
- Site climatologies are downloaded on first use from the GitHub release `data-v1`, checked against SHA-256 hashes, and kept in a per-user data folder (`OPENATM_DATA`, `OPENATM_OFFLINE` and `OPENATM_DATA_URL` override this). A source checkout keeps using the repository's `data/` folder.
- `openatm data list | download | path | manifest` and `openatm --version`.
- `download_climatology()`, `published_climatologies()` and `list_sites()`.
- `AtmosphereStack`: many atmospheres looked up together (`air(run, alt)`) for a vectorised Monte Carlo, with `fields=` to keep only what the simulation uses and `seeds` per row.
- `Atmosphere.realizations(n, seed, progress)`: the same atmospheres as `monte_carlo()`, one at a time. `monte_carlo()` also takes `progress`.
- `Atmosphere.trajectory(seed)` → `TrajectoryAtmosphere`: build once, then `.state(t, lat, lon, alt)` per step (~1-2 ms instead of ~50 ms for `along_trajectory()` per step).
- `Profile.without_wind()`, `AtmState.wind_enu`.
- Descriptive aliases on `AtmState` (`density`, `speed_of_sound`, `temperature`, `wind_east`, ...) and `Profile` (`temperature`, `pressure`, `density`, `dynamic_viscosity`).
- An exception hierarchy under `OpenAtmError`: `OpenAtmConfigurationError`, `SiteLookupError`, `ClimatologyNotFoundError`, `DataDownloadError`, `EarthdataAuthError`. Each also derives from the built-in exception raised before.
- A clear error when a climatology file is a Git LFS pointer instead of the data.
- `examples/` (nine runnable scripts), `tests/` (pytest), docstrings across the public API.
- MERRA-2 climatologies to ~62-63 km for Black Rock, Spaceport America and FAR.

### Changed

- `Atmosphere(sampling=...)` and `SpaceWeather.preset(...)` reject unknown values with `OpenAtmConfigurationError`.
- `AtmosphereTable` fits its above-the-top scale height over exactly the top 20 km, as `AtmosphereStack` does (it was 19.99 km). Values above the grid top can differ by ~0.1 %; nothing below the top changes.
- `DrydenGenerator` carries its filter state in whitened coordinates, so a falling time constant (rising airspeed) no longer amplifies the gusts.
- The `plot` extra is now `examples`.
- `blend_profiles` (and so any profile with a climatology) lists its species in a fixed order; it varied from run to run, which reordered the `n_<species>` columns of `Profile.to_csv`. The values are unchanged.
- The modules were rewritten for readability (descriptive names, numpy-style docstrings, section banners, one function per CLI command). The public API and every numerical result are unchanged: all outputs were checked bit-for-bit against the previous version.
