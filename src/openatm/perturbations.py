"""Random perturbation model: large and small scales, correlated in 3-D and time.

Design
------
Each perturbed quantity X (ln rho, ln T, u, v, w) is

    dX(z, P) = sum over k in (large, small) of
               r_k(P) * dX_kA(z) + sqrt(1 - r_k(P)^2) * dX_kB(z)

where dX_kA and dX_kB are two independent vertical realisations of a
first-order Gauss-Markov process in the stretched altitude coordinate
s(z) = integral of dz / L_z(z). Their correlation is exp(-|s1 - s2|), so the
correlation length can vary with altitude and the covariance is positive
definite by construction. The horizontal and time correlation is

    r_k(P) = exp(-d_h / L_h,k - |t - t0| / L_t,k)

with d_h the horizontal distance of the point P from the reference (launch)
point. At the pad the perturbation is exactly realisation A; it decorrelates
smoothly with downrange distance and elapsed time. The field is a
deterministic function of (t, lat, lon, alt): an integrator may evaluate it
at any point, in any order, any number of times (RK substeps, rejected
adaptive steps, descent through the same altitudes) and get a consistent
answer.

ln rho and ln T are cross-correlated (coefficient c(z)); pressure follows from
the gas law, p' / p = exp(d ln rho + d ln T).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dispersions import DispersionModel

VARS = ("lnrho", "lnT", "u", "v", "w")

_WIND_VARS = ("u", "v", "w")


# ---------------------------------------------------------------------------
# Gauss-Markov profiles
# ---------------------------------------------------------------------------

def stretched_coordinate(alt_m, Lz_km_func):
    """The stretched coordinate s(z) = integral of dz / L_z(z) (dimensionless).

    Parameters
    ----------
    alt_m:
        Increasing altitudes [m].
    Lz_km_func:
        Vertical correlation length [km] as a function of altitude [km].

    Returns
    -------
    numpy.ndarray
        s at each altitude (trapezoid rule, s = 0 at the first).
    """
    z = np.asarray(alt_m, dtype=float)
    inverse_length = 1.0 / (Lz_km_func(z / 1e3) * 1e3)
    ds = 0.5 * (inverse_length[1:] + inverse_length[:-1]) * np.diff(z)
    return np.concatenate([[0.0], np.cumsum(ds)])


def markov_profiles(s, rng, n=1, init=None, i0=0):
    """Unit-variance Gauss-Markov realisations along the coordinate ``s``.

    Parameters
    ----------
    s:
        Increasing coordinate (see :func:`stretched_coordinate`).
    rng:
        ``numpy.random.Generator``.
    n:
        Number of realisations.
    init:
        Optional values (shape (n,)) to pin at index ``i0``; the recursion
        then runs up and down from there, giving a draw conditioned on them.
    i0:
        Index of the pinned value.

    Returns
    -------
    numpy.ndarray
        Shape (n, len(s)).
    """
    s = np.asarray(s, dtype=float)
    m = s.size
    out = np.empty((n, m))
    noise = rng.standard_normal((n, m))
    out[:, i0] = noise[:, i0] if init is None else np.asarray(init, dtype=float)
    upward = np.arange(i0, m)
    downward = np.arange(i0, -1, -1)
    if upward.size > 1:
        out[:, upward] = _ar1_closed_form(s[upward] - s[i0], out[:, i0], noise[:, upward])
    if downward.size > 1:
        out[:, downward] = _ar1_closed_form(s[i0] - s[downward], out[:, i0], noise[:, downward])
    return out


def _ar1_closed_form(t, x0, noise, chunk=30.0):
    """The AR(1) recursion x_i = e^-(t_i - t_i-1) x_i-1 + sqrt(1 - e^-2dt) noise_i, vectorised.

    Within chunks of span <= ``chunk`` it uses
    x_i = e^-(t_i - t_k) [x_k + sum_j q_j noise_j e^(t_j - t_k)], so the
    exponentials stay well inside the float range.
    """
    m = t.size
    out = np.empty((x0.size, m))
    out[:, 0] = x0
    innovation_scale = np.sqrt(-np.expm1(-2.0 * np.diff(t)))
    k = 0
    while k < m - 1:
        end = int(np.searchsorted(t, t[k] + chunk, side="right"))
        end = min(max(end, k + 2), m)
        idx = np.arange(k + 1, end)
        growth = np.exp(t[idx] - t[k])
        accumulated = np.cumsum(innovation_scale[idx - 1] * noise[:, idx] * growth, axis=1)
        out[:, idx] = (out[:, [k]] + accumulated) / growth
        k = end - 1
    return out


# ---------------------------------------------------------------------------
# Perturbation field
# ---------------------------------------------------------------------------

@dataclass
class PerturbationField:
    """Physical perturbations on an altitude grid.

    ``large`` and ``small`` map each of :data:`VARS` to an array shaped
    (2, nz): the two independent copies A and B of that scale. ``Lh_*_km``
    and ``Lt_*_hr`` are the horizontal [km] and time [h] correlation scales.
    """

    alt: np.ndarray
    large: dict[str, np.ndarray]
    small: dict[str, np.ndarray]
    Lh_large_km: float
    Lt_large_hr: float
    Lh_small_km: float
    Lt_small_hr: float

    def correlation_factors(self, horiz_dist_m=0.0, dt_s=0.0):
        """Correlation (r_large, r_small) with the reference point.

        Parameters
        ----------
        horiz_dist_m:
            Horizontal distance from the reference point [m].
        dt_s:
            Time since the reference time [s].
        """
        distance_km = np.abs(np.asarray(horiz_dist_m, dtype=float)) / 1e3
        elapsed_hr = np.abs(np.asarray(dt_s, dtype=float)) / 3600.0
        r_large = np.exp(-distance_km / self.Lh_large_km - elapsed_hr / self.Lt_large_hr)
        r_small = np.exp(-distance_km / self.Lh_small_km - elapsed_hr / self.Lt_small_hr)
        return r_large, r_small

    def at(self, alt_m, horiz_dist_m=0.0, dt_s=0.0) -> dict[str, np.ndarray]:
        """Perturbations at altitudes ``alt_m`` [m], a distance [m] and a time [s] from the reference."""
        alt_m = np.asarray(alt_m, dtype=float)
        r_large, r_small = self.correlation_factors(horiz_dist_m, dt_s)
        q_large = np.sqrt(1 - r_large**2)
        q_small = np.sqrt(1 - r_small**2)

        def interpolate(copies, which):
            return np.interp(alt_m, self.alt, copies[which])

        out = {}
        for name in VARS:
            large, small = self.large[name], self.small[name]
            out[name] = (
                r_large * interpolate(large, 0)
                + q_large * interpolate(large, 1)
                + r_small * interpolate(small, 0)
                + q_small * interpolate(small, 1)
            )
        return out

    def vertical(self) -> dict[str, np.ndarray]:
        """The perturbation profile at the reference point (copy A of both scales)."""
        return {name: self.large[name][0] + self.small[name][0] for name in VARS}

    def scaled(self, factors: dict[str, np.ndarray | float]) -> "PerturbationField":
        """A copy with each variable multiplied by ``factors[name]`` (default 1)."""

        def scale(copies):
            return {name: copies[name] * np.asarray(factors.get(name, 1.0)) for name in VARS}

        return PerturbationField(
            self.alt,
            scale(self.large),
            scale(self.small),
            self.Lh_large_km,
            self.Lt_large_hr,
            self.Lh_small_km,
            self.Lt_small_hr,
        )


# ---------------------------------------------------------------------------
# Drawing a field
# ---------------------------------------------------------------------------

def _combine_thermo(eta1, eta2, sig_rho, sig_T, c):
    """Correlated (d ln rho, d ln T) from two independent unit draws and correlation ``c``."""
    d_rho = sig_rho * eta1
    d_T = sig_T * (c * eta1 + np.sqrt(1 - c**2) * eta2)
    return d_rho, d_T


def _pinned_unit_values(large_init, sig, i0, large_frac_thermo, large_frac_wind):
    """Unit-variance values at index ``i0`` reproducing the measured large-scale perturbations.

    Returns a dict over ``e1``, ``e2``, ``u``, ``v``, ``w``; ``None`` means
    the variable was not measured there and is drawn freely.
    """
    thermo_scale = np.sqrt(large_frac_thermo)
    wind_scale = np.sqrt(large_frac_wind)
    c = sig["corr"][i0]
    measured = large_init.get
    pinned = {key: None for key in ("e1", "e2", *_WIND_VARS)}
    if measured("lnrho") is not None and measured("lnT") is not None:
        e1 = measured("lnrho") / (sig["lnrho"][i0] * thermo_scale)
        pinned["e1"] = e1
        pinned["e2"] = (measured("lnT") / (sig["lnT"][i0] * thermo_scale) - c * e1) / np.sqrt(1 - c**2)
    for name in _WIND_VARS:
        if measured(name) is not None:
            pinned[name] = measured(name) / max(sig[name][i0] * wind_scale, 1e-9)
    return {key: (None if value is None else np.clip(value, -5, 5)) for key, value in pinned.items()}


def generate_parametric(
    alt_m,
    disp: DispersionModel,
    rng: np.random.Generator,
    large_init: dict[str, np.ndarray] | None = None,
    init_alt_m: float | None = None,
) -> PerturbationField:
    """Draw a :class:`PerturbationField` from the parametric dispersion model.

    Parameters
    ----------
    alt_m:
        Altitude grid [m].
    disp:
        Sigmas and correlation scales.
    rng:
        ``numpy.random.Generator``.
    large_init, init_alt_m:
        Optionally pin the large-scale physical perturbations (keys of
        :data:`VARS`, shape (2,), ``None`` = not measured) at ``init_alt_m``
        [m]: used to continue an empirical (climatology) realisation smoothly
        upward.
    """
    alt = np.asarray(alt_m, dtype=float)
    sig = disp.sigmas(alt / 1e3)
    small_frac_thermo, small_frac_wind = disp.small_frac_thermo, disp.small_frac_wind
    s_large = stretched_coordinate(alt, disp.large.Lz)
    s_small = stretched_coordinate(alt, disp.small.Lz)

    i0 = 0
    pinned_values = {key: None for key in ("e1", "e2", *_WIND_VARS)}
    if large_init is not None and init_alt_m is not None:
        i0 = int(np.clip(np.searchsorted(alt, init_alt_m), 0, alt.size - 1))
        pinned_values = _pinned_unit_values(large_init, sig, i0, 1 - small_frac_thermo, 1 - small_frac_wind)

    def draw(s, key, pin):
        if pin and pinned_values[key] is not None:
            return markov_profiles(s, rng, 2, pinned_values[key], i0)
        return markov_profiles(s, rng, 2)

    large, small = {}, {}
    scales = (
        (s_large, 1 - small_frac_thermo, 1 - small_frac_wind, large, True),
        (s_small, small_frac_thermo, small_frac_wind, small, False),
    )
    # The draw order (e1, e2, u, v, w; large then small) fixes the random sequence
    for s, frac_thermo, frac_wind, store, pin in scales:
        e1 = draw(s, "e1", pin)
        e2 = draw(s, "e2", pin)
        store["lnrho"], store["lnT"] = _combine_thermo(
            e1, e2, sig["lnrho"] * np.sqrt(frac_thermo), sig["lnT"] * np.sqrt(frac_thermo), sig["corr"]
        )
        for name in _WIND_VARS:
            store[name] = sig[name] * np.sqrt(frac_wind) * draw(s, name, pin)

    return PerturbationField(
        alt,
        large,
        small,
        disp.large.horizontal_km,
        disp.large.time_hr,
        disp.small.horizontal_km,
        disp.small.time_hr,
    )


def blend_fields(lower: dict, upper: PerturbationField, w_lower) -> PerturbationField:
    """Blend the large scale: ``w_lower * lower + (1 - w_lower) * upper.large``.

    Parameters
    ----------
    lower:
        Large-scale perturbations, a dict of (2, nz) arrays.
    upper:
        The field supplying the rest (small scale and correlation scales).
    w_lower:
        One weight profile, or a dict of per-variable weight profiles.
    """
    weights = w_lower if isinstance(w_lower, dict) else {name: w_lower for name in VARS}
    large = {name: weights[name] * lower[name] + (1 - weights[name]) * upper.large[name] for name in VARS}
    return PerturbationField(
        upper.alt,
        large,
        upper.small,
        upper.Lh_large_km,
        upper.Lt_large_hr,
        upper.Lh_small_km,
        upper.Lt_small_hr,
    )
