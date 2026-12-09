# Third-Party Licenses and Data Sources

openatm itself is released under the GNU General Public License v3.0 (see `LICENSE`). It depends on the packages and uses the data below, each under its own terms. This file is a summary, not legal advice: the authoritative terms are those published by each project.

---

## Runtime dependencies

| Package  | License      | Use                                   |
| -------- | ------------ | ------------------------------------- |
| NumPy    | BSD-3-Clause | arrays and numerics                   |
| SciPy    | BSD-3-Clause | linear algebra (turbulence filters)   |
| pymsis   | MIT          | Python interface to NRLMSIS           |

`pymsis` builds and distributes the NRLMSIS Fortran source from the U.S. Naval Research Laboratory; see the pymsis distribution for the terms of that source.

## Optional dependencies

| Extra      | Packages and licenses                                                     |
| ---------- | ------------------------------------------------------------------------- |
| `era5`     | cdsapi (Apache-2.0), xarray (Apache-2.0), netCDF4 (MIT)                    |
| `merra2`   | requests (Apache-2.0), netCDF4 (MIT)                                       |
| `examples` | matplotlib (Matplotlib license, BSD-compatible)                           |

---

## Models

* **NRLMSIS 2.1**, U.S. Naval Research Laboratory. Emmert, J. T., et al. (2021), NRLMSIS 2.0: A whole-atmosphere empirical model of temperature and neutral species densities, *Earth and Space Science*, 8, e2020EA001321.
* **U.S. Standard Atmosphere 1976**, NOAA / NASA / USAF. Public domain.
* **MIL-F-8785C** and **MIL-HDBK-1797** turbulence models, U.S. Department of Defense. Public.
* **WGS84**, NIMA TR8350.2. Public.

---

## Data in the published climatologies

The climatology files downloaded by openatm (GitHub release `data-v1`) are derived from:

* **NOAA Integrated Global Radiosonde Archive (IGRA) v2**, NOAA National Centers for Environmental Information. U.S. Government data, distributed without restriction. Durre, I., X. Yin, R. S. Vose, S. Applequist, and J. Arnfield (2018), Enhancing the Data Coverage in the Integrated Global Radiosonde Archive, *J. Atmos. Oceanic Technol.*, 35, 1753-1770.
* **MERRA-2**, NASA Global Modeling and Assimilation Office, distributed by the NASA Goddard Earth Sciences Data and Information Services Center (GES DISC). NASA data are distributed without restriction; GMAO asks users to cite Gelaro, R., et al. (2017), The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2), *J. Climate*, 30, 5419-5454.

Climatologies you build from **ERA5** (`openatm era5-build`) are subject to the Copernicus licence, which requires attribution: "Contains modified Copernicus Climate Change Service information." Hersbach, H., et al. (2020), The ERA5 global reanalysis, *Q. J. R. Meteorol. Soc.*, 146, 1999-2049.
