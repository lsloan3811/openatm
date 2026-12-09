"""Blending auxiliary profiles and surface observations into the model atmosphere.

An auxiliary profile (a sounding, a forecast column or any user profile)
replaces the mean atmosphere inside its altitude range and fades back to the
underlying model over ``fade_m`` above its top (and below its bottom). Inside
the profile the random perturbations are scaled by ``sigma_scale``: a fresh
sonde still differs from the air the vehicle actually flies through, so the
default is not zero.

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

# Fields shifted to follow the base profile outside the auxiliary range: (name, in log space)
_EDGE_SHIFTED_FIELDS = (("T", True), ("p", True), ("rho", True), ("u", False), ("v", False), ("q", False))


# ---------------------------------------------------------------------------
# Blending helpers
# ---------------------------------------------------------------------------

def cosine_ramp(x):
    """0 for x <= 0, 1 for x >= 1, and a smooth cosine in between."""
    x = np.clip(x, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def blend_profiles(a: Profile, b: Profile, w_a) -> Profile:
    """Pointwise blend ``w_a * a + (1 - w_a) * b`` of two profiles on the same grid.

    T, p, rho, M and the species are blended in log space, which keeps the gas
    law exactly satisfied when both inputs satisfy it. A species present in
    only one profile is taken from it.

    Parameters
    ----------
    a, b:
        Profiles on the same altitude grid. The result takes ``b``'s location
        and metadata.
    w_a:
        Weight of ``a`` (scalar or one per level).
    """
    w = np.asarray(w_a, dtype=float)

    def linear(name):
        return w * getattr(a, name) + (1 - w) * getattr(b, name)

    def logarithmic(name):
        return np.exp(w * np.log(getattr(a, name)) + (1 - w) * np.log(getattr(b, name)))

    species = {}
    species_names = list(a.species) + [name for name in b.species if name not in a.species]
    for name in species_names:
        density_a = a.species.get(name, b.species.get(name))
        density_b = b.species.get(name, density_a)
        log_a = np.log(np.maximum(density_a, 1e-300))
        log_b = np.log(np.maximum(density_b, 1e-300))
        species[name] = np.exp(w * log_a + (1 - w) * log_b)

    return Profile(
        alt=a.alt,
        T=logarithmic("T"),
        p=logarithmic("p"),
        rho=logarithmic("rho"),
        u=linear("u"),
        v=linear("v"),
        w=linear("w"),
        q=linear("q"),
        M=logarithmic("M"),
        gamma=linear("gamma"),
        species=species,
        lat=b.lat,
        lon=b.lon,
        meta=dict(b.meta),
    )


# ---------------------------------------------------------------------------
# Auxiliary profile
# ---------------------------------------------------------------------------

@dataclass
class AuxiliaryProfile:
    """A measured or forecast profile that replaces the model mean inside its altitude range.

    Parameters
    ----------
    profile:
        The :class:`~openatm.Profile` (from :mod:`openatm.sounding`, a GFS or
        HRRR column, or your own).
    fade_m:
        Distance over which it fades back to the model above its top and below
        its bottom [m].
    sigma_scale:
        Factor on the dispersions inside the profile. Not zero by default: a
        fresh sonde still differs from the air the vehicle flies through.
    use_thermo, use_winds:
        Use its temperature, pressure, density and humidity; use its winds.
    """

    profile: Profile
    fade_m: float = 3000.0
    sigma_scale: float = 0.3
    use_thermo: bool = True
    use_winds: bool = True

    def weight(self, alt):
        """Blend weight versus altitude [m]: 1 inside the profile, fading to 0 outside."""
        alt = np.asarray(alt, dtype=float)
        bottom, top = self.profile.alt[0], self.profile.alt[-1]
        weight_above = 1.0 - cosine_ramp((alt - top) / self.fade_m)
        weight_below = cosine_ramp((alt - (bottom - self.fade_m)) / self.fade_m)
        weight = np.minimum(weight_above, weight_below)
        return np.where((alt >= bottom) & (alt <= top), 1.0, weight)

    def _on_base_grid(self, base: Profile) -> tuple[Profile, np.ndarray]:
        """The auxiliary profile on ``base``'s grid, and where it has wind data.

        Outside its own range the edge values are shifted to follow the shape
        of ``base``, so the fade zone blends shapes rather than a constant
        extrapolation. Wind gaps, w, gamma and the species come from ``base``.
        """
        alt = base.alt
        bottom, top = self.profile.alt[0], self.profile.alt[-1]
        aux = self.profile.interp(alt)  # np.interp holds the edge values outside [bottom, top]
        for name, in_log_space in _EDGE_SHIFTED_FIELDS:
            aux_values, base_values = getattr(aux, name), getattr(base, name)
            base_at_bottom = np.interp(bottom, alt, base_values)
            base_at_top = np.interp(top, alt, base_values)
            if in_log_space:
                offset_bottom = np.log(aux_values[0]) - np.log(base_at_bottom)
                offset_top = np.log(aux_values[-1]) - np.log(base_at_top)
                shifted_below = np.exp(np.log(base_values) + offset_bottom)
                shifted_above = np.exp(np.log(base_values) + offset_top)
            else:
                offset_bottom = aux_values[0] - base_at_bottom
                offset_top = aux_values[-1] - base_at_top
                shifted_below = base_values + offset_bottom
                shifted_above = base_values + offset_top
            new_values = np.where(alt < bottom, shifted_below, np.where(alt > top, shifted_above, aux_values))
            setattr(aux, name, new_values)

        has_wind = np.isfinite(aux.u) & np.isfinite(aux.v)
        aux.u = np.where(np.isfinite(aux.u), aux.u, base.u)
        aux.v = np.where(np.isfinite(aux.v), aux.v, base.v)
        aux.w = base.w.copy()
        aux.M = moist_molar_mass(np.clip(aux.q, 0, None)) if np.any(aux.q > 0) else base.M.copy()
        aux.gamma = base.gamma.copy()
        aux.species = base.species
        return aux, has_wind

    def apply(self, base: Profile) -> tuple[Profile, dict[str, np.ndarray]]:
        """Blend into ``base``.

        Returns
        -------
        tuple
            The new profile, and the sigma factors ``{"thermo": ..., "wind": ...}``.
        """
        aux, has_wind = self._on_base_grid(base)
        weight = self.weight(base.alt)
        out = base.copy()
        if self.use_thermo:
            blended = blend_profiles(aux, base, weight)
            out.T = blended.T
            out.p = blended.p
            out.rho = blended.rho
            out.q = blended.q
            out.M = blended.M
        if self.use_winds:
            out.u = weight * aux.u + (1 - weight) * base.u
            out.v = weight * aux.v + (1 - weight) * base.v

        reduced = 1.0 - weight * (1.0 - self.sigma_scale)
        ones = np.ones_like(reduced)
        return out, {
            "thermo": reduced if self.use_thermo else ones,
            "wind": np.where(has_wind, reduced, 1.0) if self.use_winds else ones,
        }


# ---------------------------------------------------------------------------
# Surface observation
# ---------------------------------------------------------------------------

@dataclass
class SurfaceObservation:
    """A launch-pad weather-station reading blended into the lowest layer.

    Every field is optional: give only what the station measured.

    Parameters
    ----------
    T, p:
        Temperature [K] and pressure [Pa] at ``station_height_agl``.
    wind_speed, wind_dir_from:
        Wind speed [m/s] and the direction it blows from [deg, 0 = N, 90 = E],
        at ``wind_height_agl``.
    rh, dewpoint:
        Humidity as relative humidity (0-1) or dewpoint [K].
    station_height_agl, wind_height_agl:
        Sensor heights above the ground [m]. Defaults 2 m and 10 m.
    thermo_decay_m:
        e-folding height of the temperature and humidity offsets [m].
    wind_blend_top_agl:
        Height where the log-law wind has faded into the model wind [m].
    z0, obukhov_length:
        Roughness length [m] and Obukhov length [m] (None: neutral) of the log law.
    sigma_scale_at_surface:
        Factor on the dispersions at the ground, relaxing to 1 with height.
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

    def _vapor_pressure(self, base: Profile, station_alt):
        """Observed water-vapour pressure [Pa], or ``None`` without a humidity reading."""
        if self.dewpoint is not None:
            return vapor_pressure_from_dewpoint(self.dewpoint)
        if self.rh is not None:
            T_station = self.T if self.T is not None else np.interp(station_alt, base.alt, base.T)
            return self.rh * saturation_vapor_pressure(T_station)
        return None

    def apply(self, base: Profile, ground_alt: float) -> tuple[Profile, dict[str, np.ndarray]]:
        """Blend into ``base`` above ground altitude ``ground_alt`` [m MSL].

        Returns
        -------
        tuple
            The new profile, and the sigma factors ``{"thermo": ..., "wind": ...}``.
        """
        out = base.copy()
        height_agl = base.alt - ground_alt
        decay = np.exp(-np.maximum(height_agl - self.station_height_agl, 0.0) / self.thermo_decay_m)
        station_alt = ground_alt + self.station_height_agl

        if self.T is not None:
            T_offset = self.T - np.interp(station_alt, base.alt, base.T)
            out.T = base.T + T_offset * decay
        if self.p is not None:
            lnp_offset = np.log(self.p) - np.log(np.interp(station_alt, base.alt, base.p))
            # the surface pressure anomaly decays with a deep (synoptic) scale
            out.p = base.p * np.exp(lnp_offset * np.exp(-np.maximum(height_agl, 0) / 8000.0))
        vapor_pressure = self._vapor_pressure(base, station_alt)
        if vapor_pressure is not None:
            q_observed = q_from_vapor_pressure(vapor_pressure, np.interp(station_alt, out.alt, out.p))
            q_offset = q_observed - np.interp(station_alt, base.alt, base.q)
            out.q = np.clip(base.q + q_offset * decay, 0, None)
        out.M = moist_molar_mass(out.q) * (base.M / moist_molar_mass(base.q))
        out.rho = out.p * out.M / (R_UNIVERSAL * out.T)

        if self.wind_speed is not None:
            observed_speed = log_wind_speed(
                height_agl, self.wind_speed, self.wind_height_agl, self.z0, self.obukhov_length
            )
            direction = np.radians(self.wind_dir_from if self.wind_dir_from is not None else 0.0)
            u_observed = -observed_speed * np.sin(direction)
            v_observed = -observed_speed * np.cos(direction)
            # cosine blend from the observation-shaped profile at the ground to the model at the top
            weight = 1.0 - cosine_ramp(height_agl / self.wind_blend_top_agl)
            out.u = weight * u_observed + (1 - weight) * base.u
            out.v = weight * v_observed + (1 - weight) * base.v

        reduced = 1.0 - decay * (1.0 - self.sigma_scale_at_surface)
        ones = np.ones_like(reduced)
        # pressure or humidity alone say little about T (and so about density)
        return out, {
            "thermo": reduced if self.T is not None else ones,
            "wind": reduced if self.wind_speed is not None else ones,
        }
