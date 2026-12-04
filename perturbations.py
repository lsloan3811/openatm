"""Random perturbation model (large-scale + small-scale, correlated in 3-D + time).

Design
------
Each perturbed quantity X (ln rho, ln T, u, v, w) is

    dX(z, P) = sum_{k in large, small}  r_k(P) * dX_kA(z) + sqrt(1 - r_k(P)^2) * dX_kB(z)

where dX_kA, dX_kB are two independent vertical realisations of a first-order
Gauss-Markov process in a stretched altitude coordinate
s(z) = int dz / L_z(z) (correlation exp(-|s1 - s2|), altitude-varying
correlation length, positive definite by construction), and

    r_k(P) = exp(-d_h / L_h,k - |t - t0| / L_t,k)

with d_h the horizontal distance of point P from the reference (launch) point.
So the perturbation at the pad is exactly realisation A; it decorrelates
smoothly with downrange distance and elapsed time, and the field is a
*deterministic* function of (t, lat, lon, alt): an integrator can evaluate it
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


def stretched_coordinate(alt_m, Lz_km_func):
    """s(z) = integral of dz / L_z(z) (dimensionless), trapezoid rule."""
    z = np.asarray(alt_m, dtype=float)
    inv = 1.0 / (Lz_km_func(z / 1e3) * 1e3)
    ds = 0.5 * (inv[1:] + inv[:-1]) * np.diff(z)
    return np.concatenate([[0.0], np.cumsum(ds)])


def markov_profiles(s, rng, n=1, init=None, i0=0):
    """Unit-variance Gauss-Markov realisations along coordinate s, shape (n, len(s)).

    If ``init`` (shape (n,)) is given, the value at index ``i0`` is pinned and the
    recursion runs outward (up and down) from there, i.e. the result is a draw
    conditioned on that value.
    """
    s = np.asarray(s, dtype=float)
    m = s.size
    out = np.empty((n, m))
    eps = rng.standard_normal((n, m))
    out[:, i0] = eps[:, i0] if init is None else np.asarray(init, dtype=float)
    up = np.arange(i0, m)
    dn = np.arange(i0, -1, -1)
    if up.size > 1:
        out[:, up] = _ar1_closed_form(s[up] - s[i0], out[:, i0], eps[:, up])
    if dn.size > 1:
        out[:, dn] = _ar1_closed_form(s[i0] - s[dn], out[:, i0], eps[:, dn])
    return out


def _ar1_closed_form(t, x0, eps, chunk=30.0):
    """x_i = e^{-(t_i - t_{i-1})} x_{i-1} + sqrt(1 - e^{-2 dt}) eps_i, vectorised.

    Uses x_i = e^{-(t_i - t_k)} [x_k + sum_j q_j eps_j e^{(t_j - t_k)}] within
    chunks of span <= ``chunk`` so the exponentials stay well inside float range.
    """
    m = t.size
    out = np.empty((x0.size, m))
    out[:, 0] = x0
    q = np.sqrt(-np.expm1(-2.0 * np.diff(t)))
    k = 0
    while k < m - 1:
        end = int(np.searchsorted(t, t[k] + chunk, side="right"))
        end = min(max(end, k + 2), m)
        idx = np.arange(k + 1, end)
        g = np.exp(t[idx] - t[k])
        acc = np.cumsum(q[idx - 1] * eps[:, idx] * g, axis=1)
        out[:, idx] = (out[:, [k]] + acc) / g
        k = end - 1
    return out


@dataclass
class PerturbationField:
    """Physical perturbations on an altitude grid, two independent copies (A, B)
    per scale. Arrays shaped (2, nz)."""

    alt: np.ndarray
    large: dict[str, np.ndarray]
    small: dict[str, np.ndarray]
    Lh_large_km: float
    Lt_large_hr: float
    Lh_small_km: float
    Lt_small_hr: float

    def correlation_factors(self, horiz_dist_m=0.0, dt_s=0.0):
        dh = np.abs(np.asarray(horiz_dist_m, dtype=float)) / 1e3
        dt = np.abs(np.asarray(dt_s, dtype=float)) / 3600.0
        rl = np.exp(-dh / self.Lh_large_km - dt / self.Lt_large_hr)
        rs = np.exp(-dh / self.Lh_small_km - dt / self.Lt_small_hr)
        return rl, rs

    def at(self, alt_m, horiz_dist_m=0.0, dt_s=0.0) -> dict[str, np.ndarray]:
        alt_m = np.asarray(alt_m, dtype=float)
        rl, rs = self.correlation_factors(horiz_dist_m, dt_s)
        ql, qs = np.sqrt(1 - rl**2), np.sqrt(1 - rs**2)
        out = {}
        for k in VARS:
            L, S = self.large[k], self.small[k]
            iL = lambda j: np.interp(alt_m, self.alt, L[j])  # noqa: E731
            iS = lambda j: np.interp(alt_m, self.alt, S[j])  # noqa: E731
            out[k] = rl * iL(0) + ql * iL(1) + rs * iS(0) + qs * iS(1)
        return out

    def vertical(self) -> dict[str, np.ndarray]:
        """Perturbation profile at the reference point (copy A, both scales)."""
        return {k: self.large[k][0] + self.small[k][0] for k in VARS}

    def scaled(self, factors: dict[str, np.ndarray | float]) -> "PerturbationField":
        f = lambda d: {k: d[k] * np.asarray(factors.get(k, 1.0)) for k in VARS}  # noqa: E731
        return PerturbationField(
            self.alt, f(self.large), f(self.small), self.Lh_large_km, self.Lt_large_hr, self.Lh_small_km, self.Lt_small_hr
        )


def _combine_thermo(eta1, eta2, sig_rho, sig_T, c):
    d_rho = sig_rho * eta1
    d_T = sig_T * (c * eta1 + np.sqrt(1 - c**2) * eta2)
    return d_rho, d_T


def generate_parametric(
    alt_m,
    disp: DispersionModel,
    rng: np.random.Generator,
    large_init: dict[str, np.ndarray] | None = None,
    init_alt_m: float | None = None,
) -> PerturbationField:
    """Draw a :class:`PerturbationField` from the parametric dispersion model.

    ``large_init`` optionally pins the large-scale physical perturbation values
    (keys of VARS, shape (2,)) at ``init_alt_m``: used to continue an empirical
    (climatology) realisation smoothly upward.
    """
    alt = np.asarray(alt_m, dtype=float)
    zk = alt / 1e3
    sig = disp.sigmas(zk)
    fT, fW = disp.small_frac_thermo, disp.small_frac_wind
    sL = stretched_coordinate(alt, disp.large.Lz)
    sS = stretched_coordinate(alt, disp.small.Lz)

    i0 = 0
    init_eta = {k: None for k in ("e1", "e2", "u", "v", "w")}
    if large_init is not None and init_alt_m is not None:
        i0 = int(np.clip(np.searchsorted(alt, init_alt_m), 0, alt.size - 1))
        a = np.sqrt(1 - fT)
        b = np.sqrt(1 - fW)
        c = sig["corr"][i0]
        g = large_init.get  # a None entry means "not measured there: draw freely"
        if g("lnrho") is not None and g("lnT") is not None:
            e1 = g("lnrho") / (sig["lnrho"][i0] * a)
            init_eta["e1"] = e1
            init_eta["e2"] = (g("lnT") / (sig["lnT"][i0] * a) - c * e1) / np.sqrt(1 - c**2)
        for k in ("u", "v", "w"):
            if g(k) is not None:
                init_eta[k] = g(k) / max(sig[k][i0] * b, 1e-9)
        init_eta = {k: (None if v is None else np.clip(v, -5, 5)) for k, v in init_eta.items()}

    def draw(s, key, pinned):
        if pinned and init_eta[key] is not None:
            return markov_profiles(s, rng, 2, init_eta[key], i0)
        return markov_profiles(s, rng, 2)

    large, small = {}, {}
    for comp, s, frac_T, frac_W, store, pinned in (
        ("L", sL, 1 - fT, 1 - fW, large, True),
        ("S", sS, fT, fW, small, False),
    ):
        e1 = draw(s, "e1", pinned)
        e2 = draw(s, "e2", pinned)
        store["lnrho"], store["lnT"] = _combine_thermo(
            e1, e2, sig["lnrho"] * np.sqrt(frac_T), sig["lnT"] * np.sqrt(frac_T), sig["corr"]
        )
        for k in ("u", "v", "w"):
            store[k] = sig[k] * np.sqrt(frac_W) * draw(s, k, pinned)

    return PerturbationField(
        alt, large, small, disp.large.horizontal_km, disp.large.time_hr, disp.small.horizontal_km, disp.small.time_hr
    )


def blend_fields(lower: dict, upper: PerturbationField, w_lower) -> PerturbationField:
    """Large-scale: w*lower + (1-w)*upper (lower given as dict of (2, nz) arrays).

    ``w_lower`` is one weight profile or a dict of per-variable weight profiles.
    """
    W = w_lower if isinstance(w_lower, dict) else {k: w_lower for k in VARS}
    large = {k: W[k] * lower[k] + (1 - W[k]) * upper.large[k] for k in VARS}
    return PerturbationField(
        upper.alt, large, upper.small, upper.Lh_large_km, upper.Lt_large_hr, upper.Lh_small_km, upper.Lt_small_hr
    )
