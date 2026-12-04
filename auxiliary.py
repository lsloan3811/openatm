"""Auxiliary-profile and surface-observation blending.

An auxiliary profile (sounding, forecast, or any user profile) replaces the
mean atmosphere inside its altitude range and fades back to the underlying
model over ``fade_m`` above its top (and below its bottom). Inside the
profile, random perturbations are scaled by ``sigma_scale`` (a fresh sonde
still differs from the air the vehicle actually flies through, so the default
is not zero).

Only what was measured has its dispersion reduced: ``apply`` returns separate
"thermo" and "wind" sigma factors, and a source without wind data leaves the
wind factor at 1. Neither source measures vertical wind, so its dispersion is
never reduced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundary_layer import log_wind_speed
from .constants import R_UNIVERSAL
from .profile import Profile
from .thermo import moist_molar_mass, q_from_vapor_pressure, saturation_vapor_pressure, vapor_pressure_from_dewpoint


def cosine_ramp(x):
    """0 for x<=0, 1 for x>=1, smooth in between."""
    x = np.clip(x, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def blend_profiles(a: Profile, b: Profile, w_a) -> Profile:
    """Pointwise blend of two profiles on the same grid: w_a*a + (1-w_a)*b.

    T, p, rho, M are blended in log space, which keeps the gas law exactly
    satisfied when both inputs satisfy it.
    """
    w = np.asarray(w_a, dtype=float)
    lin = lambda k: w * getattr(a, k) + (1 - w) * getattr(b, k)  # noqa: E731
    lg = lambda k: np.exp(w * np.log(getattr(a, k)) + (1 - w) * np.log(getattr(b, k)))  # noqa: E731
    species = {}
    for k in set(a.species) | set(b.species):
        sa = a.species.get(k, b.species.get(k))
        sb = b.species.get(k, sa)
        species[k] = np.exp(w * np.log(np.maximum(sa, 1e-300)) + (1 - w) * np.log(np.maximum(sb, 1e-300)))
    return Profile(
        alt=a.alt, T=lg("T"), p=lg("p"), rho=lg("rho"), u=lin("u"), v=lin("v"), w=lin("w"), q=lin("q"),
        M=lg("M"), gamma=lin("gamma"), species=species, lat=b.lat, lon=b.lon, meta=dict(b.meta),
    )


@dataclass
class AuxiliaryProfile:
    profile: Profile
    fade_m: float = 3000.0
    sigma_scale: float = 0.3
    use_thermo: bool = True
    use_winds: bool = True

    def weight(self, alt):
        alt = np.asarray(alt, dtype=float)
        lo, hi = self.profile.alt[0], self.profile.alt[-1]
        w_top = 1.0 - cosine_ramp((alt - hi) / self.fade_m)
        w_bot = cosine_ramp((alt - (lo - self.fade_m)) / self.fade_m)
        w = np.minimum(w_top, w_bot)
        return np.where((alt >= lo) & (alt <= hi), 1.0, w)

    def apply(self, base: Profile) -> tuple[Profile, dict[str, np.ndarray]]:
        alt = base.alt
        lo, hi = self.profile.alt[0], self.profile.alt[-1]
        aux = self.profile.interp(alt)  # np.interp holds edge values outside [lo, hi]
        # outside the aux range, shift the aux edge values to follow the base shape
        # so the fade zone blends shapes rather than a constant extrapolation
        for k, logk in (("T", True), ("p", True), ("rho", True), ("u", False), ("v", False), ("q", False)):
            av, bv = getattr(aux, k), getattr(base, k)
            edge_lo = np.interp(lo, alt, bv)
            edge_hi = np.interp(hi, alt, bv)
            if logk:
                off_lo, off_hi = np.log(av[0]) - np.log(edge_lo), np.log(av[-1]) - np.log(edge_hi)
                new = np.where(alt < lo, np.exp(np.log(bv) + off_lo), np.where(alt > hi, np.exp(np.log(bv) + off_hi), av))
            else:
                off_lo, off_hi = av[0] - edge_lo, av[-1] - edge_hi
                new = np.where(alt < lo, bv + off_lo, np.where(alt > hi, bv + off_hi, av))
            setattr(aux, k, new)
        has_wind = np.isfinite(aux.u) & np.isfinite(aux.v)
        aux.u = np.where(np.isfinite(aux.u), aux.u, base.u)
        aux.v = np.where(np.isfinite(aux.v), aux.v, base.v)
        aux.w = base.w.copy()
        aux.M = moist_molar_mass(np.clip(aux.q, 0, None)) if np.any(aux.q > 0) else base.M.copy()
        aux.gamma = base.gamma.copy()
        aux.species = base.species
        w = self.weight(alt)
        out = base.copy()
        if self.use_thermo:
            th = blend_profiles(aux, base, w)
            out.T, out.p, out.rho, out.q, out.M = th.T, th.p, th.rho, th.q, th.M
        if self.use_winds:
            out.u = w * aux.u + (1 - w) * base.u
            out.v = w * aux.v + (1 - w) * base.v
        reduced = 1.0 - w * (1.0 - self.sigma_scale)
        ones = np.ones_like(reduced)
        return out, {
            "thermo": reduced if self.use_thermo else ones,
            "wind": np.where(has_wind, reduced, 1.0) if self.use_winds else ones,
        }


@dataclass
class SurfaceObservation:
    """Launch-pad weather station reading blended into the lowest layer.

    T [K], p [Pa] at station height; wind speed [m/s] and direction-from [deg]
    at ``wind_height_agl``; humidity as rh (0-1) or dewpoint [K].
    """

    T: float | None = None
    p: float | None = None
    wind_speed: float | None = None
    wind_dir_from: float | None = None
    rh: float | None = None
    dewpoint: float | None = None
    station_height_agl: float = 2.0
    wind_height_agl: float = 10.0
    thermo_decay_m: float = 1500.0
    wind_blend_top_agl: float = 1000.0
    z0: float = 0.0005
    obukhov_length: float | None = None
    sigma_scale_at_surface: float = 0.3

    def apply(self, base: Profile, ground_alt: float) -> tuple[Profile, dict[str, np.ndarray]]:
        out = base.copy()
        zagl = base.alt - ground_alt
        decay = np.exp(-np.maximum(zagl - self.station_height_agl, 0.0) / self.thermo_decay_m)
        zs = ground_alt + self.station_height_agl
        if self.T is not None:
            dT = self.T - np.interp(zs, base.alt, base.T)
            out.T = base.T + dT * decay
        if self.p is not None:
            dlnp = np.log(self.p) - np.log(np.interp(zs, base.alt, base.p))
            # surface pressure anomaly decays with a deep (synoptic) scale
            out.p = base.p * np.exp(dlnp * np.exp(-np.maximum(zagl, 0) / 8000.0))
        e = None
        if self.dewpoint is not None:
            e = vapor_pressure_from_dewpoint(self.dewpoint)
        elif self.rh is not None:
            Tsurf = self.T if self.T is not None else np.interp(zs, base.alt, base.T)
            e = self.rh * saturation_vapor_pressure(Tsurf)
        if e is not None:
            q_obs = q_from_vapor_pressure(e, np.interp(zs, out.alt, out.p))
            dq = q_obs - np.interp(zs, base.alt, base.q)
            out.q = np.clip(base.q + dq * decay, 0, None)
        out.M = moist_molar_mass(out.q) * (base.M / moist_molar_mass(base.q))
        out.rho = out.p * out.M / (R_UNIVERSAL * out.T)
        if self.wind_speed is not None:
            top = self.wind_blend_top_agl
            sp_obs_prof = log_wind_speed(zagl, self.wind_speed, self.wind_height_agl, self.z0, self.obukhov_length)
            d_obs = np.radians(self.wind_dir_from if self.wind_dir_from is not None else 0.0)
            u_obs, v_obs = -sp_obs_prof * np.sin(d_obs), -sp_obs_prof * np.cos(d_obs)
            # cosine blend from obs-shaped profile at ground to model at top of layer
            wgt = 1.0 - cosine_ramp(zagl / top)
            out.u = wgt * u_obs + (1 - wgt) * base.u
            out.v = wgt * v_obs + (1 - wgt) * base.v
        reduced = 1.0 - decay * (1.0 - self.sigma_scale_at_surface)
        ones = np.ones_like(reduced)
        # pressure or humidity alone say little about T (and so about density)
        return out, {
            "thermo": reduced if self.T is not None else ones,
            "wind": reduced if self.wind_speed is not None else ones,
        }
