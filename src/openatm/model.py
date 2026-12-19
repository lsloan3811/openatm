"""The atmosphere model: a mean atmosphere plus Monte Carlo realizations.

::

    from openatm import AtmosphereModel, AtmosphereStack, BLACK_ROCK, SpaceWeather

    atm = AtmosphereModel(BLACK_ROCK, "2027-07-15T14:00Z", space_weather=SpaceWeather.preset("moderate"))
    mean = atm.mean_profile()             # Profile, ground .. 200 km
    real = atm.realization(seed=7)        # one dispersed atmosphere
    tbl = real.table()                    # fast lookup for the 6-DOF
    s = tbl.scalar(35_000.0)              # AtmState(T, p, rho, a, mu, u, v, w, ...), alt in m MSL
    air = AtmosphereStack(r.profile() for r in atm.realizations(1000, seed=1))  # all runs at once
    traj = atm.trajectory(seed=7)         # 3-D + time correlated; build once, then
    s = traj.state(t_s, lat, lon, alt)    # call every step

Altitude layering
-----------------
lower atmosphere
    The site climatology if one is given: radiosondes (IGRA), ERA5 or
    MERRA-2. Otherwise NRLMSIS 2.x, whose lower atmosphere is a MERRA-2
    based zonal climatology.
blend
    Smooth; stored in the climatology (MERRA-2: 50-60 km), else 35-45 km,
    lowered to fit below the climatology's top (~23-30 km with radiosondes).
above
    NRLMSIS 2.x (T, rho, p, composition) and geostrophic (or user HWM)
    winds, driven by F10.7 and Ap.
anywhere
    Auxiliary profiles (soundings, forecasts) and pad weather.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .auxiliary import AuxiliaryProfile, SurfaceObservation, blend_profiles, cosine_ramp
from .boundary_layer import blend_surface_layer
from .climatology import CLIM_VARS, SiteClimatology
from .dispersions import DispersionModel
from .exceptions import OpenAtmConfigurationError
from .geodesy import horizontal_distance
from .msis import SpaceWeather, msis_points, msis_profile, to_datetime64
from .perturbations import VARS, PerturbationField, blend_fields, generate_parametric
from .profile import Profile
from .sites import BLACK_ROCK, Site
from .table import AtmosphereStack, AtmosphereTable, AtmState
from .thermo import mean_free_path, speed_of_sound, viscosity_sutherland
from .winds import GeostrophicMSIS

SAMPLING_MODES = ("bootstrap", "gaussian", "parametric")

# Climatology variable that supplies each dispersion sigma (corr: coverage of lnrho)
_SIGMA_SOURCE = {"lnrho": "lnrho", "lnT": "T", "u": "u", "v": "v", "w": "w", "corr": "lnrho"}
# Climatology variable behind each perturbation variable (perturbations.VARS order)
_PERTURBATION_SOURCE = ("lnrho", "T", "u", "v", "w")


def default_grid(ground_m, top_m, dz_m=100.0):
    """The model's altitude grid [m MSL].

    Fine near the ground (log wind profile, rail exit), 25 m spacing up to
    3 km above it, then ``dz_m`` up to ``top_m``.
    """
    surface_layer = np.array([0.0, 0.5, 1, 2, 3, 5, 7.5, 10, 12.5, 15, 20])
    boundary_layer = np.arange(25.0, 3000.0, 25.0)
    free_atmosphere = np.arange(3000.0, top_m - ground_m + 0.5 * dz_m, dz_m)
    return ground_m + np.concatenate([surface_layer, boundary_layer, free_atmosphere])


def _strongest_reduction(current, new):
    """Combine two sigma factors: the strongest reduction wins.

    Overlapping sources are not multiplied (their errors are not
    independent). A factor > 1 (inflation) applies only if neither reduces.
    """
    lowest = np.minimum(current, new)
    return np.where(lowest < 1.0, lowest, np.maximum(current, new))


# ---------------------------------------------------------------------------
# One realization
# ---------------------------------------------------------------------------

@dataclass
class Realization:
    """One dispersed atmosphere: the mean profile plus a perturbation field and dispersed space weather.

    Made by :meth:`AtmosphereModel.realization`. Use :meth:`profile` for the
    vertical profile at the pad, :meth:`table` for a fast lookup table, or
    :meth:`state` to follow a 3-D path. ``seed`` is the seed that reproduces it.
    """

    mean: Profile
    field: PerturbationField
    sw_offsets: dict[str, np.ndarray]
    site: Site
    time: np.datetime64
    seed: int | None
    space_weather: SpaceWeather

    def _apply(self, mean_vals: dict, d: dict, sw: dict):
        """Perturbed (T, rho, p, u, v, w) from mean values, perturbations ``d`` and space-weather offsets ``sw``."""
        T = mean_vals["T"] * np.exp(d["lnT"] + sw["lnT"])
        rho = mean_vals["rho"] * np.exp(d["lnrho"] + sw["lnrho"])
        p = mean_vals["p"] * np.exp(d["lnrho"] + d["lnT"] + sw["lnp"])
        u = mean_vals["u"] + d["u"]
        v = mean_vals["v"] + d["v"]
        w = mean_vals["w"] + d["w"]
        return T, rho, p, u, v, w

    def profile(self) -> Profile:
        """The perturbed vertical profile at the reference (pad) location."""
        mean = self.mean
        perturbation = self.field.vertical()
        mean_values = dict(T=mean.T, rho=mean.rho, p=mean.p, u=mean.u, v=mean.v, w=mean.w)
        T, rho, p, u, v, w = self._apply(mean_values, perturbation, self.sw_offsets)
        density_scale = np.exp(perturbation["lnrho"] + self.sw_offsets["lnrho"])
        species = {
            name: density * density_scale * np.exp(self.sw_offsets.get("sp_" + name, 0.0))
            for name, density in mean.species.items()
        }
        return Profile(
            alt=mean.alt,
            T=T,
            p=p,
            rho=rho,
            u=u,
            v=v,
            w=w,
            q=mean.q,
            M=mean.M * np.exp(self.sw_offsets["lnM"]),
            gamma=mean.gamma,
            species=species,
            lat=mean.lat,
            lon=mean.lon,
            meta={**mean.meta, "seed": self.seed, "space_weather": self.space_weather},
        )

    def table(self, dz: float = 10.0) -> AtmosphereTable:
        """:meth:`profile` as an :class:`AtmosphereTable` with ``dz`` [m] spacing."""
        return AtmosphereTable(self.profile(), dz=dz, meta={"seed": self.seed})

    def state(self, t_s, lat, lon, alt_m) -> AtmState:
        """The state along a path.

        The mean is the pad profile (horizontally uniform); the perturbations
        decorrelate with downrange distance and time. Deterministic in its
        inputs, so safe for RK substeps and adaptive steps. For the MSIS
        horizontal and diurnal variation of the mean as well, use
        :meth:`AtmosphereModel.trajectory`.

        Parameters
        ----------
        t_s:
            Seconds after the model time.
        lat, lon:
            Position [deg].
        alt_m:
            Altitude [m MSL].
        """
        alt_m = np.asarray(alt_m, dtype=float)
        distance = horizontal_distance(self.site.lat, self.site.lon, lat, lon)
        perturbation = self.field.at(alt_m, distance, t_s)
        mean = self.mean

        def lin(values):
            return np.interp(alt_m, mean.alt, values)

        def loglin(values):
            return np.exp(np.interp(alt_m, mean.alt, np.log(values)))

        mean_values = dict(
            T=lin(mean.T), rho=loglin(mean.rho), p=loglin(mean.p), u=lin(mean.u), v=lin(mean.v), w=lin(mean.w)
        )
        sw_offsets = {name: lin(self.sw_offsets[name]) for name in ("lnT", "lnrho", "lnp")}
        T, rho, p, u, v, w = self._apply(mean_values, perturbation, sw_offsets)
        M = lin(mean.M) * np.exp(lin(self.sw_offsets["lnM"]))
        gamma = lin(mean.gamma)
        return AtmState(
            T=T,
            p=p,
            rho=rho,
            a=speed_of_sound(T, M, gamma),
            mu=viscosity_sutherland(T),
            u=u,
            v=v,
            w=w,
            M=M,
            gamma=gamma,
            q=lin(mean.q),
            mfp=mean_free_path(T, p),
        )


@dataclass
class MonteCarloSet:
    """A list of realizations from :meth:`AtmosphereModel.monte_carlo`, indexable like a list."""

    realizations: list[Realization]
    alt: np.ndarray = field(init=False)

    def __post_init__(self):
        self.alt = self.realizations[0].mean.alt

    def __len__(self):
        return len(self.realizations)

    def __getitem__(self, i):
        return self.realizations[i]

    def profiles(self) -> list[Profile]:
        """Every realization's pad profile."""
        return [realization.profile() for realization in self.realizations]

    def table_stack(self) -> AtmosphereStack:
        """Every realization in one vectorised lookup: ``air(run, alt)``."""
        return AtmosphereStack(realization.profile() for realization in self.realizations)

    def stack(self, names=("T", "p", "rho", "u", "v", "w")) -> dict[str, np.ndarray]:
        """Profiles stacked into (run, altitude) arrays, plus ``alt``, ``seed`` and ``a``."""
        profiles = self.profiles()
        seeds = np.array([r.seed if r.seed is not None else -1 for r in self.realizations])
        out = {"alt": self.alt, "seed": seeds}
        for name in names:
            out[name] = np.stack([getattr(profile, name) for profile in profiles])
        out["a"] = np.stack([profile.speed_of_sound for profile in profiles])
        return out

    def statistics(self) -> dict[str, np.ndarray]:
        """Sample means and standard deviations versus altitude (for checking the dispersions)."""
        stacked = self.stack()
        return {
            "alt": stacked["alt"],
            "rho_mean": stacked["rho"].mean(0),
            "rho_rel_std": np.std(np.log(stacked["rho"]), 0),
            "T_mean": stacked["T"].mean(0),
            "T_std": stacked["T"].std(0),
            "p_rel_std": np.std(np.log(stacked["p"]), 0),
            "u_std": stacked["u"].std(0),
            "v_std": stacked["v"].std(0),
        }

    def save_npz(self, path):
        """Write :meth:`stack` to a compressed .npz."""
        np.savez_compressed(path, **self.stack())


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class AtmosphereModel:
    """Mean atmosphere plus Monte Carlo dispersions for one site and time.

    ::

        atm = AtmosphereModel(FAR, "2027-07-15T18:00Z", climatology="far")
        mean = atm.mean_profile()
        tbl = atm.realization(seed=7).table()

    Parameters
    ----------
    site:
        The launch :class:`~openatm.Site` (default Black Rock).
    time:
        UTC time: ISO string (``"2027-07-15T18:00Z"``), ``datetime`` or ``numpy.datetime64``.
    space_weather:
        F10.7 / Ap drivers for the thermosphere (default: the "moderate" preset).
    climatology:
        A :class:`~openatm.SiteClimatology`, or a string: the name of a
        climatology (``"far"``, ``"far_igra"``; downloaded on first use if
        published) or an ``.npz`` path. Without one the lower atmosphere is
        MSIS's zonal climatology with generic dispersions.
    dispersion:
        :class:`~openatm.DispersionModel` used where the climatology has no data.
    auxiliary_profiles:
        Soundings or forecasts (:class:`~openatm.AuxiliaryProfile`), applied in order.
    surface_obs:
        Pad weather (:class:`~openatm.SurfaceObservation`), applied last so it
        wins near the ground.
    upper_wind_model:
        Callable ``(time, lat, lon, alt_m) -> (u, v)``; default geostrophic from MSIS.
    blend_km:
        (bottom, top) of the climatology -> MSIS blend [km], lowered if the
        climatology ends below it. Default: the climatology's own
        ``meta["blend_km"]`` if it has one (MERRA-2: 50-60 km), else 35-45 km.
    top_km:
        Top of the model grid [km]. Default 200.
    dz_m:
        Grid spacing above 3 km above the pad [m]. Default 100.
    msis_version:
        NRLMSIS version passed to pymsis (2.1, 2.0 or 0 for MSISE-00).
    thermo_scale, wind_scale, vertical_wind_scale:
        Multipliers on the density/temperature, horizontal-wind and
        vertical-wind dispersions.
    sampling:
        How realizations draw the climatology's anomalies: ``"bootstrap"`` (a
        real historical day; default), ``"gaussian"`` (EOF draws; ~1 s each) or
        ``"parametric"`` (the Gauss-Markov model only). The first two need a
        climatology.
    space_weather_dispersion:
        Also scatter F10.7 / Ap in each realization.
    bl_depth_m, obukhov_length:
        Similarity-theory wind layer, used only without a climatology.

    Notes
    -----
    Altitudes are metres above mean sea level. Turbulence and discrete gusts
    are not included: add them in the simulation (:class:`~openatm.DrydenGenerator`).
    """

    def __init__(
        self,
        site: Site = BLACK_ROCK,
        time="2027-07-15T15:00:00",
        *,
        space_weather: SpaceWeather | None = None,
        climatology: SiteClimatology | str | None = None,
        dispersion: DispersionModel | None = None,
        auxiliary_profiles: tuple[AuxiliaryProfile, ...] = (),
        surface_obs: SurfaceObservation | None = None,
        upper_wind_model=None,
        blend_km: tuple[float, float] | None = None,
        top_km: float = 200.0,
        dz_m: float = 100.0,
        msis_version: float = 2.1,
        thermo_scale: float = 1.0,
        wind_scale: float = 1.0,
        vertical_wind_scale: float = 1.0,
        sampling: str = "bootstrap",
        space_weather_dispersion: bool = True,
        bl_depth_m: float = 800.0,
        obukhov_length: float | None = None,
    ):
        if sampling not in SAMPLING_MODES:
            raise OpenAtmConfigurationError(f"unknown sampling {sampling!r}; choose from {SAMPLING_MODES}")
        self.site = site
        self.time = to_datetime64(time)
        self.sw = space_weather or SpaceWeather.preset("moderate")
        if isinstance(climatology, str):
            climatology = SiteClimatology.load(climatology)
        self.clim = climatology
        self.aux = tuple(auxiliary_profiles)
        self.surface_obs = surface_obs
        self.upper_wind_model = upper_wind_model or GeostrophicMSIS(self.sw, version=msis_version)
        self.msis_version = msis_version
        self.scales = dict(thermo=thermo_scale, wind=wind_scale, w=vertical_wind_scale)
        self.sampling = sampling
        self.sw_dispersion = space_weather_dispersion
        self.bl_depth = bl_depth_m
        self.obukhov = obukhov_length
        self.alt = default_grid(site.elevation_m, top_km * 1e3, dz_m)

        utc = self.time.astype("datetime64[s]").astype(object)
        self.month = utc.month
        self.day = utc.day + utc.hour / 24.0
        self.hour = utc.hour + utc.minute / 60.0

        self.blend = self._blend_band(blend_km)
        if self.clim is not None:
            blend_bottom, blend_top = self.blend
            self.w_lower = 1.0 - cosine_ramp((self.alt - blend_bottom) / (blend_top - blend_bottom))
        else:
            self.w_lower = np.zeros_like(self.alt)

        self._emp_valid = {}
        self.dispersion = self._dispersion_model(dispersion or DispersionModel())
        self._mean = None
        self._sigma_factor = None

    def _blend_band(self, blend_km):
        """(bottom, top) [m] of the climatology -> MSIS blend, kept below the climatology's top."""
        if blend_km is None:
            clim_meta = self.clim.meta if self.clim is not None else {}
            blend_km = tuple(clim_meta.get("blend_km", (35.0, 45.0)))
        bottom, top = blend_km[0] * 1e3, blend_km[1] * 1e3
        if self.clim is not None:
            top = min(top, self.clim.top_alt - 1000.0)
            bottom = min(bottom, top - 5000.0)
        return (bottom, top)

    def _dispersion_model(self, base: DispersionModel) -> DispersionModel:
        """``base`` with the climatology's measured sigmas where it has enough data.

        Also records, per variable, where the empirical anomalies are valid
        (``self._emp_valid``).
        """
        if self.clim is None:
            return base
        blend_top = self.blend[1]
        sigmas = self.clim.dispersion_sigmas(self.month, self.hour)
        coverage = self.clim.coverage(self.month, self.hour)
        clim_alt = np.asarray(sigmas.pop("z_km")) * 1e3
        for name, source in _SIGMA_SOURCE.items():
            # measured statistics only where >= half the samples have data, and
            # only below the blend top; NaN means the parametric default there
            measured = (coverage[:, CLIM_VARS.index(source)] >= 0.5) & (clim_alt <= blend_top)
            sigmas[name] = np.where(measured, np.asarray(sigmas[name], dtype=float), np.nan)
            if name != "corr":
                self._emp_valid[name] = np.interp(self.alt, clim_alt, measured.astype(float), right=0.0) > 0.5
        return base.with_overrides(clim_alt / 1e3, **sigmas)

    # ------------------------------------------------------------------
    # Mean atmosphere
    # ------------------------------------------------------------------

    def _upper(self, sw: SpaceWeather) -> Profile:
        """The NRLMSIS profile on the model grid for space weather ``sw``."""
        # pymsis works in single precision: evaluate no finer than 25 m and
        # interpolate log-linearly, so float32 rounding does not show up as
        # noise in dp/dz on the fine near-surface levels.
        coarse = self.alt[(self.alt - self.alt[0] >= 25.0) | (np.arange(self.alt.size) == 0)]
        msis = msis_profile(self.time, self.site.lat, self.site.lon, coarse, sw, self.msis_version)
        out = msis.interp(self.alt)
        out.meta = msis.meta
        return out

    def _lower_and_upper(self) -> Profile:
        """The climatology blended into MSIS; without a climatology, MSIS with a surface layer."""
        alt = self.alt
        upper = self._upper(self.sw)
        upper.u, upper.v = self.upper_wind_model(self.time, self.site.lat, self.site.lon, alt)
        if self.clim is None:
            upper.u, upper.v = blend_surface_layer(
                alt, upper.u, upper.v, self.site.elevation_m, self.bl_depth, self.site.z0_m, self.obukhov
            )
            return upper

        lower = self.clim.mean_profile(self.month, self.hour, self.day, self.site.lat, self.site.lon)
        lower_on_grid = lower.interp(alt)  # edge values held outside the climatology range
        # carry the MSIS composition into the lower region, rescaled to its number density
        ratio = lower_on_grid.number_density / upper.number_density
        lower_on_grid.species = {name: density * ratio for name, density in upper.species.items()}
        lower_on_grid.gamma = upper.gamma.copy()
        mean = blend_profiles(lower_on_grid, upper, self.w_lower)
        mean.meta = {"source": f"{lower.meta.get('source')} + NRLMSIS {self.msis_version}"}
        return mean

    def mean_profile(self) -> Profile:
        """The mean atmosphere at the pad, ground to ``top_km`` (computed once, then cached)."""
        if self._mean is not None:
            return self._mean
        alt = self.alt
        mean = self._lower_and_upper()

        sigma_factor = {"thermo": np.ones_like(alt), "wind": np.ones_like(alt)}
        # the pad observation goes last: it is the most local data, so it must win
        # near the ground over a sounding taken elsewhere
        steps = [aux.apply for aux in self.aux]
        if self.surface_obs is not None:
            steps.append(lambda profile: self.surface_obs.apply(profile, self.site.elevation_m))
        for step in steps:
            mean, factors = step(mean)
            for name, current in sigma_factor.items():
                sigma_factor[name] = _strongest_reduction(current, factors[name])

        mean.lat, mean.lon = self.site.lat, self.site.lon
        mean.meta.update(time=str(self.time), space_weather=self.sw, site=self.site.name)
        self._mean, self._sigma_factor = mean, sigma_factor
        return mean

    def mean_table(self, dz: float = 10.0) -> AtmosphereTable:
        """The mean profile as an :class:`AtmosphereTable` with ``dz`` [m] spacing."""
        return AtmosphereTable(self.mean_profile(), dz=dz, meta={"seed": None})

    def sigma_profile(self) -> dict[str, np.ndarray]:
        """1-sigma dispersions on the model grid.

        Returns
        -------
        dict
            ``alt`` [m]; ``rho_rel``, ``T_rel``, ``p_rel`` (relative, e.g.
            0.02 = 2 %); ``u``, ``v``, ``w`` [m/s]; and ``corr_rho_T``.
        """
        self.mean_profile()
        sigma = self.dispersion.sigmas(self.alt / 1e3)
        thermo_factor, wind_factor = self._scale_factors()
        sigma_lnp = np.sqrt(sigma["lnrho"] ** 2 + sigma["lnT"] ** 2 + 2 * sigma["corr"] * sigma["lnrho"] * sigma["lnT"])
        return dict(
            alt=self.alt,
            rho_rel=sigma["lnrho"] * thermo_factor,
            T_rel=sigma["lnT"] * thermo_factor,
            p_rel=sigma_lnp * thermo_factor,
            u=sigma["u"] * wind_factor,
            v=sigma["v"] * wind_factor,
            w=sigma["w"] * self.scales["w"],
            corr_rho_T=sigma["corr"],
        )

    def _scale_factors(self):
        """(thermo, wind) dispersion multipliers versus altitude: user scale x source reduction."""
        return (
            self.scales["thermo"] * self._sigma_factor["thermo"],
            self.scales["wind"] * self._sigma_factor["wind"],
        )

    # ------------------------------------------------------------------
    # Dispersions
    # ------------------------------------------------------------------

    def _empirical_large(self, rng):
        """Climatology anomaly draws (2 independent copies) mapped to the model grid."""
        clim = self.clim
        draws = clim.draw_anomalies(rng, self.month, self.hour, n=2, method=self.sampling, complete_to_m=self.blend[1])
        T_mean = clim.mean(self.month, self.hour)[:, CLIM_VARS.index("T")]
        disp = self.dispersion
        large_fraction = np.sqrt(1.0 - np.array([disp.small_frac_thermo] * 2 + [disp.small_frac_wind] * 3))
        has_T = np.isfinite(T_mean)
        clim_alt, T_mean = clim.alt[has_T], T_mean[has_T]
        alt = np.clip(self.alt, clim_alt[0], clim_alt[-1])
        out = {}
        for j, (name, source) in enumerate(zip(VARS, _PERTURBATION_SOURCE)):
            anomalies = draws[:, has_T, CLIM_VARS.index(source)]
            if name == "lnT":
                anomalies = np.log1p(anomalies / T_mean)
            copies = [np.interp(alt, clim_alt, anomalies[copy]) for copy in range(2)]
            out[name] = large_fraction[j] * np.stack(copies)
        return out

    def _perturbation_field(self, rng) -> PerturbationField:
        """Climatology draws below the blend, continued by the parametric model above (unscaled)."""
        if self.clim is None or self.sampling not in ("bootstrap", "gaussian"):
            return generate_parametric(self.alt, self.dispersion, rng)
        blend_bottom = self.blend[0]
        empirical = self._empirical_large(rng)
        i0 = int(np.clip(np.searchsorted(self.alt, blend_bottom), 0, self.alt.size - 1))
        valid = {name: self._emp_valid.get(name, np.ones(self.alt.size, bool)) for name in VARS}
        # pin the parametric continuation to the empirical value at the blend
        # base, but only for variables the climatology actually measures there
        pinned = {name: (empirical[name][:, i0] if valid[name][i0] else None) for name in VARS}
        parametric = generate_parametric(self.alt, self.dispersion, rng, large_init=pinned, init_alt_m=blend_bottom)
        weights = {name: self.w_lower * valid[name] for name in VARS}
        return blend_fields(empirical, parametric, weights)

    def _space_weather_offsets(self, sw_dispersed: SpaceWeather) -> dict[str, np.ndarray]:
        """Log offsets of the MSIS state for dispersed space weather, faded out below the blend."""
        nominal, dispersed = self._upper(self.sw), self._upper(sw_dispersed)
        weight_upper = 1.0 - self.w_lower
        offsets = {
            "lnrho": weight_upper * np.log(dispersed.rho / nominal.rho),
            "lnT": weight_upper * np.log(dispersed.T / nominal.T),
            "lnp": weight_upper * np.log(dispersed.p / nominal.p),
            "lnM": weight_upper * np.log(dispersed.M / nominal.M),
        }
        for name in nominal.species:
            a = np.maximum(nominal.species[name], 1e-300)
            b = np.maximum(dispersed.species[name], 1e-300)
            offsets["sp_" + name] = weight_upper * (np.log(b / a) - np.log(dispersed.rho / nominal.rho))
        return offsets

    def realization(self, seed=None) -> Realization:
        """One dispersed atmosphere. The same ``seed`` always gives the same one."""
        self.mean_profile()
        rng = np.random.default_rng(seed)
        # the random draws come in a fixed order: climatology anomalies,
        # the parametric field, then space weather
        perturbations = self._perturbation_field(rng)
        thermo_factor, wind_factor = self._scale_factors()
        perturbations = perturbations.scaled(
            {"lnrho": thermo_factor, "lnT": thermo_factor, "u": wind_factor, "v": wind_factor, "w": self.scales["w"]}
        )

        zeros = np.zeros_like(self.alt)
        sw_offsets = {"lnrho": zeros, "lnT": zeros, "lnp": zeros, "lnM": zeros}
        sw_realized = self.sw
        if self.sw_dispersion:
            sw_realized = self.sw.dispersed(rng)
            sw_offsets = self._space_weather_offsets(sw_realized)
        return Realization(self._mean, perturbations, sw_offsets, self.site, self.time, seed, sw_realized)

    def realizations(self, n: int, seed: int = 0, progress=None):
        """Yield ``n`` realizations one at a time, the same ones :meth:`monte_carlo` returns.

        Lighter on memory than ``monte_carlo`` (each realization is ~0.5 MB)
        when only their profiles are kept, e.g.
        ``AtmosphereStack(r.profile() for r in atm.realizations(1000))``.

        Parameters
        ----------
        n:
            Number of realizations.
        seed:
            Master seed; realization i gets the i-th seed of ``SeedSequence(seed)``.
        progress:
            Optional ``progress(i, n)``, called after each one.
        """
        for i, realization_seed in enumerate(np.random.SeedSequence(seed).generate_state(n), 1):
            yield self.realization(int(realization_seed))
            if progress is not None:
                progress(i, n)

    def monte_carlo(self, n: int, seed: int = 0, progress=None) -> MonteCarloSet:
        """``n`` reproducible realizations; ``progress(i, n)`` is called after each one."""
        return MonteCarloSet(list(self.realizations(n, seed, progress)))

    # ------------------------------------------------------------------
    # Trajectory
    # ------------------------------------------------------------------

    def trajectory(self, seed=None, msis_variation=True) -> "TrajectoryAtmosphere":
        """One atmosphere to fly through in 3-D and time.

        Build it once, then call ``.state(t_s, lat, lon, alt_m)`` at every step.

        Parameters
        ----------
        seed:
            Realization seed; ``None`` gives the unperturbed mean.
        msis_variation:
            Above the climatology blend, also vary the mean with MSIS along
            the path (horizontal and diurnal). Each ``state`` call then
            evaluates MSIS at its points, so ``False`` is faster.
        """
        realization = self.realization(seed)
        if seed is None:
            zero = {name: np.zeros_like(values) for name, values in realization.field.large.items()}
            realization.field = PerturbationField(realization.field.alt, zero, dict(zero), 1, 1, 1, 1)
            realization.sw_offsets = {name: np.zeros_like(values) for name, values in realization.sw_offsets.items()}
        return TrajectoryAtmosphere(self, realization, msis_variation)

    def along_trajectory(self, t_s, lat, lon, alt_m, seed=None, msis_variation=True) -> AtmState:
        """One-off batch evaluation of :meth:`trajectory` along a whole path.

        Builds a new realization on every call: inside an integrator, use
        ``traj = atm.trajectory(seed)`` once and ``traj.state(...)`` per step.
        """
        return self.trajectory(seed, msis_variation).state(t_s, lat, lon, alt_m)


@dataclass
class TrajectoryAtmosphere:
    """A realization followed along a path: from :meth:`AtmosphereModel.trajectory`.

    ``state`` is deterministic in its inputs, so it is safe for RK substeps and
    rejected adaptive steps. Perturbations equal the pad profile at the pad and
    decorrelate with horizontal distance and time.
    """

    atmosphere: AtmosphereModel
    realization: Realization
    msis_variation: bool = True

    def state(self, t_s, lat, lon, alt_m) -> AtmState:
        """The state at points along the path.

        Parameters
        ----------
        t_s:
            Seconds after the model time.
        lat, lon:
            Position [deg].
        alt_m:
            Altitude [m MSL].

        Returns
        -------
        AtmState
            Arrays; the inputs broadcast to 1-D.
        """
        atm = self.atmosphere
        t_s = np.atleast_1d(np.asarray(t_s, dtype=float))
        n = t_s.size
        lat = np.broadcast_to(np.asarray(lat, dtype=float), (n,))
        lon = np.broadcast_to(np.asarray(lon, dtype=float), (n,))
        alt_m = np.broadcast_to(np.asarray(alt_m, dtype=float), (n,))
        state = self.realization.state(t_s, lat, lon, alt_m)
        if not self.msis_variation:
            return state

        # MSIS at the points, relative to MSIS above the pad at the model time
        times = atm.time + (t_s * 1e3).astype("timedelta64[ms]")
        here = msis_points(times, lat, lon, alt_m, atm.sw, atm.msis_version)
        pad = msis_points(
            np.full(n, atm.time), np.full(n, atm.site.lat), np.full(n, atm.site.lon), alt_m, atm.sw, atm.msis_version
        )
        weight_upper = np.interp(alt_m, atm.alt, 1.0 - atm.w_lower) if atm.clim is not None else np.ones(n)
        dlnT = weight_upper * np.log(here["T"] / pad["T"])
        dlnrho = weight_upper * np.log(here["rho"] / pad["rho"])
        dlnp = weight_upper * np.log(here["p"] / pad["p"])
        T = state.T * np.exp(dlnT)
        p = state.p * np.exp(dlnp)
        return state._replace(
            T=T,
            rho=state.rho * np.exp(dlnrho),
            p=p,
            a=speed_of_sound(T, state.M, state.gamma),
            mu=viscosity_sutherland(T),
            mfp=mean_free_path(T, p),
        )
