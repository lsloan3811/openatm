"""Top-level atmosphere model: mean model + Monte Carlo realisations.

    from openatm import Atmosphere, BLACK_ROCK, SpaceWeather
    atm = Atmosphere(BLACK_ROCK, "2027-07-15T14:00Z", space_weather=SpaceWeather.preset("moderate"))
    mean = atm.mean_profile()             # Profile, ground .. 200 km
    real = atm.realization(seed=7)        # one dispersed atmosphere
    tbl = real.table()                    # fast lookup for the 6-DOF
    s = tbl.scalar(35_000.0)              # AtmState(T, p, rho, a, mu, u, v, w, ...)
    traj = real.state(t_s, lat, lon, alt) # trajectory-following (3-D + time correlated)

Altitude layering
-----------------
lower atmosphere : site climatology if provided, ERA5 or radiosonde (else
                   NRLMSIS 2.x, whose lower atmosphere is a MERRA-2 based
                   climatology)
blend            : smooth, 35-45 km with ERA5, ~23-30 km with radiosondes
above            : NRLMSIS 2.x (T, rho, p, composition) + geostrophic (or
                   user HWM) winds, driven by F10.7 / Ap
anywhere         : auxiliary profiles (sondes/forecasts) and pad weather
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .auxiliary import AuxiliaryProfile, SurfaceObservation, blend_profiles, cosine_ramp
from .boundary_layer import blend_surface_layer
from .climatology import CLIM_VARS, SiteClimatology
from .dispersions import DispersionModel
from .geodesy import horizontal_distance
from .msis import SpaceWeather, msis_points, msis_profile, to_datetime64
from .perturbations import VARS, PerturbationField, blend_fields, generate_parametric
from .profile import Profile
from .sites import BLACK_ROCK, Site
from .table import AtmosphereTable, AtmState
from .thermo import mean_free_path, speed_of_sound, viscosity_sutherland
from .winds import GeostrophicMSIS


def default_grid(ground_m, top_m, dz_m=100.0):
    """Fine near the ground (log wind profile / rail exit), 25 m to 3 km, then dz_m."""
    surf = np.array([0.0, 0.5, 1, 2, 3, 5, 7.5, 10, 12.5, 15, 20])
    a = np.arange(25.0, 3000.0, 25.0)
    b = np.arange(3000.0, top_m - ground_m + 0.5 * dz_m, dz_m)
    return ground_m + np.concatenate([surf, a, b])


@dataclass
class Realization:
    """One dispersed atmosphere: mean profile + perturbation field (+ space weather)."""

    mean: Profile
    field: PerturbationField
    sw_offsets: dict[str, np.ndarray]
    site: Site
    time: np.datetime64
    seed: int | None
    space_weather: SpaceWeather

    def _apply(self, mean_vals: dict, d: dict, sw: dict):
        T = mean_vals["T"] * np.exp(d["lnT"] + sw["lnT"])
        rho = mean_vals["rho"] * np.exp(d["lnrho"] + sw["lnrho"])
        p = mean_vals["p"] * np.exp(d["lnrho"] + d["lnT"] + sw["lnp"])
        return T, rho, p, mean_vals["u"] + d["u"], mean_vals["v"] + d["v"], mean_vals["w"] + d["w"]

    def profile(self) -> Profile:
        """Perturbed vertical profile at the reference (pad) location."""
        m = self.mean
        d = self.field.vertical()
        mv = dict(T=m.T, rho=m.rho, p=m.p, u=m.u, v=m.v, w=m.w)
        T, rho, p, u, v, w = self._apply(mv, d, self.sw_offsets)
        scale = np.exp(d["lnrho"] + self.sw_offsets["lnrho"])
        species = {k: s * scale * np.exp(self.sw_offsets.get("sp_" + k, 0.0)) for k, s in m.species.items()}
        return Profile(alt=m.alt, T=T, p=p, rho=rho, u=u, v=v, w=w, q=m.q, M=m.M * np.exp(self.sw_offsets["lnM"]),
                       gamma=m.gamma, species=species, lat=m.lat, lon=m.lon,
                       meta={**m.meta, "seed": self.seed, "space_weather": self.space_weather})

    def table(self, dz: float = 10.0) -> AtmosphereTable:
        return AtmosphereTable(self.profile(), dz=dz, meta={"seed": self.seed})

    def state(self, t_s, lat, lon, alt_m) -> AtmState:
        """Trajectory-following state. ``t_s`` = seconds after the model time.

        Deterministic in its inputs: safe for RK substeps / adaptive steps.
        The mean is the pad profile (horizontally uniform); perturbations
        decorrelate with downrange distance and time. For MSIS horizontal /
        diurnal variation of the mean as well, use :meth:`Atmosphere.along_trajectory`.
        """
        alt_m = np.asarray(alt_m, dtype=float)
        dist = horizontal_distance(self.site.lat, self.site.lon, lat, lon)
        d = self.field.at(alt_m, dist, t_s)
        m = self.mean
        I = lambda a: np.interp(alt_m, m.alt, a)  # noqa: E731
        Il = lambda a: np.exp(np.interp(alt_m, m.alt, np.log(a)))  # noqa: E731
        mv = dict(T=I(m.T), rho=Il(m.rho), p=Il(m.p), u=I(m.u), v=I(m.v), w=I(m.w))
        sw = {k: I(self.sw_offsets[k]) for k in ("lnT", "lnrho", "lnp")}
        T, rho, p, u, v, w = self._apply(mv, d, sw)
        M = I(m.M) * np.exp(I(self.sw_offsets["lnM"]))
        gamma = I(m.gamma)
        return AtmState(T, p, rho, speed_of_sound(T, M, gamma), viscosity_sutherland(T), u, v, w, M, gamma,
                        I(m.q), mean_free_path(T, p))


@dataclass
class MonteCarloSet:
    realizations: list[Realization]
    alt: np.ndarray = field(init=False)

    def __post_init__(self):
        self.alt = self.realizations[0].mean.alt

    def __len__(self):
        return len(self.realizations)

    def __getitem__(self, i):
        return self.realizations[i]

    def profiles(self) -> list[Profile]:
        return [r.profile() for r in self.realizations]

    def stack(self, names=("T", "p", "rho", "u", "v", "w")) -> dict[str, np.ndarray]:
        prs = self.profiles()
        out = {"alt": self.alt, "seed": np.array([r.seed if r.seed is not None else -1 for r in self.realizations])}
        for k in names:
            out[k] = np.stack([getattr(p, k) for p in prs])
        out["a"] = np.stack([p.speed_of_sound for p in prs])
        return out

    def statistics(self):
        s = self.stack()
        return {
            "alt": s["alt"],
            "rho_mean": s["rho"].mean(0),
            "rho_rel_std": np.std(np.log(s["rho"]), 0),
            "T_mean": s["T"].mean(0),
            "T_std": s["T"].std(0),
            "p_rel_std": np.std(np.log(s["p"]), 0),
            "u_std": s["u"].std(0),
            "v_std": s["v"].std(0),
        }

    def save_npz(self, path):
        np.savez_compressed(path, **self.stack())


class Atmosphere:
    """Mean atmosphere plus dispersions for one site and time.

    site, time          : :class:`Site` and UTC time (ISO string, datetime or datetime64)
    space_weather       : F10.7 / Ap drivers (default: the "moderate" preset)
    climatology         : SiteClimatology, or a string: the name of one in data/clim
                          or an .npz path (pass ``str(path)`` for a pathlib.Path)
    dispersion          : DispersionModel used where the climatology has no data
    auxiliary_profiles  : soundings / forecasts, applied in order
    surface_obs         : pad weather, applied last so that it wins near the ground
    upper_wind_model    : callable (time, lat, lon, alt_m) -> (u, v); default geostrophic
    blend_km            : climatology -> MSIS blend, lowered if the climatology ends below it.
                          Default: the climatology's own ``meta["blend_km"]`` if it has one
                          (MERRA-2: 50-60 km), else 35-45 km
    top_km, dz_m        : grid top, and grid spacing above 3 km AGL
    thermo_scale, wind_scale, vertical_wind_scale : multipliers on the dispersions
    sampling            : "bootstrap", "gaussian" (much slower per realization) or
                          "parametric"; the first two need a climatology
    space_weather_dispersion : also scatter F10.7 / Ap in each realization
    bl_depth_m, obukhov_length : similarity-theory wind layer, used only without a climatology

    Turbulence and discrete gusts (gusts.py) are not included: add them in the simulation.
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

        t = self.time.astype("datetime64[s]").astype(object)
        self.month, self.day = t.month, t.day + t.hour / 24.0
        self.hour = t.hour + t.minute / 60.0

        if blend_km is None:
            blend_km = tuple((self.clim.meta if self.clim is not None else {}).get("blend_km", (35.0, 45.0)))
        z1, z2 = blend_km[0] * 1e3, blend_km[1] * 1e3
        if self.clim is not None:
            ctop = self.clim.top_alt
            z2 = min(z2, ctop - 1000.0)
            z1 = min(z1, z2 - 5000.0)
        self.blend = (z1, z2)
        self.w_lower = 1.0 - cosine_ramp((self.alt - z1) / (z2 - z1)) if self.clim is not None else np.zeros_like(self.alt)

        base = dispersion or DispersionModel()
        self._emp_valid = {}
        if self.clim is not None:
            s = self.clim.dispersion_sigmas(self.month, self.hour)
            cov = self.clim.coverage(self.month, self.hour)
            zc = np.asarray(s.pop("z_km")) * 1e3
            src = {"lnrho": "lnrho", "lnT": "T", "u": "u", "v": "v", "w": "w", "corr": "lnrho"}
            for k, cv in src.items():
                # use measured statistics only where >= half the samples have data,
                # and only below the blend top; NaN -> parametric default there
                good = (cov[:, CLIM_VARS.index(cv)] >= 0.5) & (zc <= z2)
                s[k] = np.where(good, np.asarray(s[k], dtype=float), np.nan)
                if k != "corr":
                    self._emp_valid[k] = np.interp(self.alt, zc, good.astype(float), right=0.0) > 0.5
            base = base.with_overrides(zc / 1e3, **s)
        self.dispersion = base
        self._mean = None
        self._sigma_factor = None

    # ------------------------------------------------------------------ mean
    def _upper(self, sw: SpaceWeather) -> Profile:
        # pymsis works in single precision: evaluate no finer than 25 m and
        # interpolate log-linearly, so float32 rounding does not show up as
        # noise in dp/dz on the fine near-surface levels.
        coarse = self.alt[(self.alt - self.alt[0] >= 25.0) | (np.arange(self.alt.size) == 0)]
        pr = msis_profile(self.time, self.site.lat, self.site.lon, coarse, sw, self.msis_version)
        out = pr.interp(self.alt)
        out.meta = pr.meta
        return out

    def mean_profile(self) -> Profile:
        if self._mean is not None:
            return self._mean
        alt = self.alt
        upper = self._upper(self.sw)
        upper.u, upper.v = self.upper_wind_model(self.time, self.site.lat, self.site.lon, alt)
        if self.clim is not None:
            lower = self.clim.mean_profile(self.month, self.hour, self.day, self.site.lat, self.site.lon)
            lo = lower.interp(alt)  # edge values held outside the climatology range
            # carry MSIS composition into the lower region, rescaled to its number density
            ratio = lo.number_density / upper.number_density
            lo.species = {k: v * ratio for k, v in upper.species.items()}
            lo.gamma = upper.gamma.copy()
            mean = blend_profiles(lo, upper, self.w_lower)
            mean.meta = {"source": f"{lower.meta.get('source')} + NRLMSIS {self.msis_version}"}
        else:
            mean = upper
            mean.u, mean.v = blend_surface_layer(alt, mean.u, mean.v, self.site.elevation_m, self.bl_depth,
                                                 self.site.z0_m, self.obukhov)
        sigma_factor = {"thermo": np.ones_like(alt), "wind": np.ones_like(alt)}
        # the pad observation goes last: it is the most local data, so it must win
        # near the ground over a sounding taken elsewhere
        steps = [ap.apply for ap in self.aux]
        if self.surface_obs is not None:
            steps.append(lambda m: self.surface_obs.apply(m, self.site.elevation_m))
        for step in steps:
            mean, f = step(mean)
            for k, a in sigma_factor.items():
                # overlapping sources: keep the strongest reduction, do not multiply (their
                # errors are not independent). A factor > 1 (inflation) applies if none reduces.
                lo = np.minimum(a, f[k])
                sigma_factor[k] = np.where(lo < 1.0, lo, np.maximum(a, f[k]))
        mean.lat, mean.lon = self.site.lat, self.site.lon
        mean.meta.update(time=str(self.time), space_weather=self.sw, site=self.site.name)
        self._mean, self._sigma_factor = mean, sigma_factor
        return mean

    def sigma_profile(self) -> dict[str, np.ndarray]:
        """1-sigma dispersions on the model grid."""
        self.mean_profile()
        s = self.dispersion.sigmas(self.alt / 1e3)
        f = self._sigma_factor
        th, wd = self.scales["thermo"] * f["thermo"], self.scales["wind"] * f["wind"]
        lnp = np.sqrt(s["lnrho"] ** 2 + s["lnT"] ** 2 + 2 * s["corr"] * s["lnrho"] * s["lnT"])
        return dict(alt=self.alt, rho_rel=s["lnrho"] * th, T_rel=s["lnT"] * th, p_rel=lnp * th,
                    u=s["u"] * wd, v=s["v"] * wd, w=s["w"] * self.scales["w"], corr_rho_T=s["corr"])

    # ------------------------------------------------------------------ dispersions
    def _empirical_large(self, rng):
        """Climatology anomaly draws (2 independent copies) mapped to the model grid."""
        c = self.clim
        draws = c.draw_anomalies(rng, self.month, self.hour, n=2, method=self.sampling, complete_to_m=self.blend[1])
        Tm = c.mean(self.month, self.hour)[:, CLIM_VARS.index("T")]
        f = np.sqrt(1.0 - np.array([self.dispersion.small_frac_thermo] * 2 + [self.dispersion.small_frac_wind] * 3))
        iv = CLIM_VARS.index
        okalt = np.isfinite(Tm)
        za, Tm = c.alt[okalt], Tm[okalt]
        alt = np.clip(self.alt, za[0], za[-1])
        out = {}
        for j, (k, src) in enumerate(zip(VARS, ("lnrho", "T", "u", "v", "w"))):
            a = draws[:, okalt, iv(src)]
            if k == "lnT":
                a = np.log1p(a / Tm)
            out[k] = f[j] * np.stack([np.interp(alt, za, a[r]) for r in range(2)])
        return out

    def realization(self, seed=None) -> Realization:
        self.mean_profile()
        rng = np.random.default_rng(seed)
        z1 = self.blend[0]
        if self.clim is not None and self.sampling in ("bootstrap", "gaussian"):
            emp = self._empirical_large(rng)
            i0 = int(np.clip(np.searchsorted(self.alt, z1), 0, self.alt.size - 1))
            valid = {k: self._emp_valid.get(k, np.ones(self.alt.size, bool)) for k in VARS}
            # pin the parametric continuation to the empirical value at the blend
            # base, but only for variables the climatology actually measures there
            init = {k: (emp[k][:, i0] if valid[k][i0] else None) for k in VARS}
            par = generate_parametric(self.alt, self.dispersion, rng, large_init=init, init_alt_m=z1)
            weights = {k: self.w_lower * valid[k] for k in VARS}
            fld = blend_fields(emp, par, weights)
        else:
            fld = generate_parametric(self.alt, self.dispersion, rng)
        f = self._sigma_factor
        th, wd = self.scales["thermo"] * f["thermo"], self.scales["wind"] * f["wind"]
        fld = fld.scaled({"lnrho": th, "lnT": th, "u": wd, "v": wd, "w": self.scales["w"]})

        zeros = np.zeros_like(self.alt)
        sw_off = {"lnrho": zeros, "lnT": zeros, "lnp": zeros, "lnM": zeros}
        sw_i = self.sw
        if self.sw_dispersion:
            sw_i = self.sw.dispersed(rng)
            p0, p1 = self._upper(self.sw), self._upper(sw_i)
            wu = 1.0 - self.w_lower
            sw_off = {
                "lnrho": wu * np.log(p1.rho / p0.rho),
                "lnT": wu * np.log(p1.T / p0.T),
                "lnp": wu * np.log(p1.p / p0.p),
                "lnM": wu * np.log(p1.M / p0.M),
            }
            for k in p0.species:
                a, b = np.maximum(p0.species[k], 1e-300), np.maximum(p1.species[k], 1e-300)
                sw_off["sp_" + k] = wu * (np.log(b / a) - np.log(p1.rho / p0.rho))
        return Realization(self._mean, fld, sw_off, self.site, self.time, seed, sw_i)

    def monte_carlo(self, n: int, seed: int = 0) -> MonteCarloSet:
        seeds = np.random.SeedSequence(seed).generate_state(n)
        return MonteCarloSet([self.realization(int(s)) for s in seeds])

    def mean_table(self, dz: float = 10.0) -> AtmosphereTable:
        return AtmosphereTable(self.mean_profile(), dz=dz, meta={"seed": None})

    # ------------------------------------------------------------------ trajectory
    def along_trajectory(self, t_s, lat, lon, alt_m, seed=None, msis_variation=True) -> AtmState:
        """Trajectory mode (batch). ``t_s`` seconds after model time.

        Includes perturbations correlated along the path and, above the
        climatology blend, MSIS horizontal/diurnal variation of the mean.
        ``seed=None`` returns the unperturbed mean along the path.
        """
        t_s = np.atleast_1d(np.asarray(t_s, dtype=float))
        n = t_s.size
        lat = np.broadcast_to(np.asarray(lat, dtype=float), (n,))
        lon = np.broadcast_to(np.asarray(lon, dtype=float), (n,))
        alt_m = np.broadcast_to(np.asarray(alt_m, dtype=float), (n,))
        r = self.realization(seed)
        if seed is None:
            zero = {k: np.zeros_like(v) for k, v in r.field.large.items()}
            r.field = PerturbationField(r.field.alt, zero, dict(zero), 1, 1, 1, 1)
            r.sw_offsets = {k: np.zeros_like(v) for k, v in r.sw_offsets.items()}
        s = r.state(t_s, lat, lon, alt_m)
        if not msis_variation:
            return s
        times = self.time + (t_s * 1e3).astype("timedelta64[ms]")
        here = msis_points(times, lat, lon, alt_m, self.sw, self.msis_version)
        pad = msis_points(np.full(n, self.time), np.full(n, self.site.lat), np.full(n, self.site.lon), alt_m,
                          self.sw, self.msis_version)
        wu = np.interp(alt_m, self.alt, 1.0 - self.w_lower) if self.clim is not None else np.ones(n)
        dT = wu * np.log(here["T"] / pad["T"])
        drho = wu * np.log(here["rho"] / pad["rho"])
        dp = wu * np.log(here["p"] / pad["p"])
        T = s.T * np.exp(dT)
        p = s.p * np.exp(dp)
        return s._replace(T=T, rho=s.rho * np.exp(drho), p=p, a=speed_of_sound(T, s.M, s.gamma),
                          mu=viscosity_sutherland(T), mfp=mean_free_path(T, p))
