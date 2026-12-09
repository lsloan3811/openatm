"""Continuous turbulence (Dryden, von Karman) and discrete gusts.

The spectra follow MIL-F-8785C / MIL-HDBK-1797 (public):

    Dryden      Phi_u = s_u^2 (2 L_u / pi) / (1 + (L_u W)^2)
                Phi_v = s_v^2 (L_v / pi) (1 + 3 (L_v W)^2) / (1 + (L_v W)^2)^2
    von Karman  Phi_u = s_u^2 (2 L_u / pi) / (1 + (1.339 L_u W)^2)^(5/6)
                Phi_v = s_v^2 (L_v / pi) (1 + 8/3 (1.339 L_v W)^2) / (1 + (1.339 L_v W)^2)^(11/6)

with W the spatial frequency [rad/m] (one-sided, integrating to sigma^2).
The components are u longitudinal (along the airspeed vector), v lateral and
w vertical.

Two generators:

* :class:`DrydenGenerator`: exact discrete-time state-space Dryden, for use
  in the loop with time-varying airspeed and altitude.
* :func:`synthesize_along_path`: FFT spectral synthesis of frozen turbulence
  versus distance (exact Dryden or von Karman spectrum, stationary parameters).

The medium/high-altitude probability-of-exceedance table below is
transcribed from MIL-HDBK-1797 Fig. 266 as commonly reproduced; verify it
against the handbook before flight-critical use.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

FT = 0.3048  # m per ft
KT = 0.514444  # m/s per knot

# ---------------------------------------------------------------------------
# Turbulence intensities (MIL-F-8785C / MIL-HDBK-1797)
# ---------------------------------------------------------------------------

# High-altitude RMS turbulence [ft/s] versus altitude [ft], one row per exceedance probability
_HI_ALT_FT = np.array([500, 1750, 3750, 7500, 15000, 25000, 35000, 45000, 55000, 65000, 75000, 80000], float)
_HI_PROB = np.array([2e-1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
_HI_SIGMA_FTS = np.array(
    [
        [3.2, 2.2, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [4.2, 3.6, 3.3, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [6.6, 6.9, 7.4, 6.7, 4.6, 2.7, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0],
        [8.6, 9.6, 10.6, 10.1, 8.0, 6.6, 5.0, 4.2, 2.7, 0.0, 0.0, 0.0],
        [11.8, 13.0, 16.0, 15.1, 11.6, 9.7, 8.1, 8.2, 7.9, 4.9, 3.2, 2.1],
        [15.6, 17.6, 23.0, 23.6, 22.1, 20.0, 16.0, 15.1, 12.1, 7.9, 6.2, 5.1],
        [18.7, 21.5, 28.4, 30.2, 30.7, 31.0, 25.2, 23.1, 17.5, 10.7, 8.4, 7.2],
    ]
)
SEVERITY_PROB = {"light": 1e-2, "moderate": 1e-3, "severe": 1e-5}
SEVERITY_W20_KT = {"light": 15.0, "moderate": 30.0, "severe": 45.0}


def _low_altitude_parameters(h_ft, w20_ft):
    """Low-altitude model (below 1000 ft) in ft and ft/s: (s_u, s_v, s_w, L_u, L_v, L_w)."""
    h = min(h_ft, 1000.0)
    sigma_w = 0.1 * w20_ft
    sigma_u = sigma_w / (0.177 + 0.000823 * h) ** 0.4
    L_u = h / (0.177 + 0.000823 * h) ** 1.2
    return sigma_u, sigma_u, sigma_w, L_u, L_u, h


def _high_altitude_parameters(h_ft, severity, model):
    """High-altitude model (above 2000 ft) in ft and ft/s: (s_u, s_v, s_w, L_u, L_v, L_w)."""
    probability = SEVERITY_PROB[severity]
    row = np.interp(np.log10(probability), np.log10(_HI_PROB[::-1]), np.arange(len(_HI_PROB))[::-1])
    row_below, row_above = int(np.floor(row)), int(np.ceil(row))
    sigma_below = np.interp(h_ft, _HI_ALT_FT, _HI_SIGMA_FTS[row_below])
    sigma_above = np.interp(h_ft, _HI_ALT_FT, _HI_SIGMA_FTS[row_above])
    sigma = sigma_below + (row - row_below) * (sigma_above - sigma_below)
    L = 1750.0 if model == "dryden" else 2500.0
    return sigma, sigma, sigma, L, L, L


def turbulence_parameters(alt_agl_m, severity="light", w20_mps=None, model="dryden"):
    """RMS intensities and scale lengths per MIL-F-8785C.

    Below 1000 ft above ground the low-altitude model, driven by the wind at
    20 ft, is used; above 2000 ft the high-altitude table; in between a
    linear blend.

    Parameters
    ----------
    alt_agl_m:
        Height above ground [m].
    severity:
        ``"light"``, ``"moderate"`` or ``"severe"``.
    w20_mps:
        Wind speed at 20 ft [m/s]; default from ``severity``.
    model:
        ``"dryden"`` or ``"vonkarman"`` (sets the high-altitude scale length).

    Returns
    -------
    dict
        ``sig_u``, ``sig_v``, ``sig_w`` [m/s] and ``L_u``, ``L_v``, ``L_w`` [m].
    """
    h_ft = max(float(alt_agl_m) / FT, 10.0)
    w20_ft = (SEVERITY_W20_KT[severity] * KT if w20_mps is None else w20_mps) / FT

    if h_ft <= 1000.0:
        values = _low_altitude_parameters(h_ft, w20_ft)
    elif h_ft >= 2000.0:
        values = _high_altitude_parameters(h_ft, severity, model)
    else:
        low = np.array(_low_altitude_parameters(1000.0, w20_ft))
        high = np.array(_high_altitude_parameters(2000.0, severity, model))
        fraction = (h_ft - 1000.0) / 1000.0
        values = tuple(low + fraction * (high - low))
    sigma_u, sigma_v, sigma_w, L_u, L_v, L_w = values
    return dict(
        sig_u=sigma_u * FT,
        sig_v=sigma_v * FT,
        sig_w=sigma_w * FT,
        L_u=L_u * FT,
        L_v=L_v * FT,
        L_w=L_w * FT,
    )


# ---------------------------------------------------------------------------
# Spectra and frozen-turbulence synthesis
# ---------------------------------------------------------------------------

def psd(omega, sigma, L, model="dryden", component="longitudinal"):
    """One-sided spatial power spectral density [(m/s)^2 / (rad/m)].

    Parameters
    ----------
    omega:
        Spatial frequency [rad/m].
    sigma:
        RMS intensity [m/s].
    L:
        Scale length [m].
    model:
        ``"dryden"`` or ``"vonkarman"``.
    component:
        ``"longitudinal"``, or anything else for the transverse form.
    """
    W = np.asarray(omega, dtype=float)
    if model == "dryden":
        x = (L * W) ** 2
        if component == "longitudinal":
            return sigma**2 * 2 * L / np.pi / (1 + x)
        return sigma**2 * L / np.pi * (1 + 3 * x) / (1 + x) ** 2
    if model == "vonkarman":
        x = (1.339 * L * W) ** 2
        if component == "longitudinal":
            return sigma**2 * 2 * L / np.pi / (1 + x) ** (5 / 6)
        return sigma**2 * L / np.pi * (1 + 8 / 3 * x) / (1 + x) ** (11 / 6)
    raise ValueError(model)


def synthesize_along_path(n, ds, sigma, L, rng, model="vonkarman", component="longitudinal"):
    """A frozen-turbulence realisation at ``n`` points spaced ``ds`` [m] (FFT synthesis).

    A periodic domain padded to 4x avoids losing the low frequencies, and the
    variance is renormalised to correct for the spectral truncation.

    Returns
    -------
    numpy.ndarray
        Gust velocity [m/s] at the ``n`` points.
    """
    m = 1 << int(np.ceil(np.log2(max(4 * n, 64))))
    W = 2 * np.pi * np.fft.rfftfreq(m, ds)
    dW = W[1] - W[0]
    spectrum = psd(W, 1.0, L, model, component)
    spectrum[0] = 0.0
    amplitude = 0.5 * np.sqrt(spectrum * dW)  # each rfft bin contributes 4 * amplitude^2 to the variance
    coefficients = amplitude * (rng.standard_normal(W.size) + 1j * rng.standard_normal(W.size))
    x = np.fft.irfft(coefficients, m) * m
    x = x[:n]
    # Truncation correction: make the ensemble variance sigma^2
    theoretical_variance = np.sum(spectrum * dW)
    return sigma * x / np.sqrt(theoretical_variance)


# ---------------------------------------------------------------------------
# In-the-loop Dryden generator
# ---------------------------------------------------------------------------

def _dryden_ss(tau, component):
    """State-space (A, B, C) of the unit-variance Dryden shaping filter with time constant ``tau``."""
    if component == "longitudinal":
        A = np.array([[-1.0 / tau]])
        B = np.array([[1.0]])
        C = np.array([[1.0 / tau]])
    else:
        A = np.array([[0.0, 1.0], [-1.0 / tau**2, -2.0 / tau]])
        B = np.array([[0.0], [1.0]])
        C = np.array([[1.0 / tau**2, np.sqrt(3.0) / tau]])
    return A, B, C


class DrydenGenerator:
    """Exactly discretised Dryden gusts with time-varying airspeed and altitude.

    ::

        gen = DrydenGenerator(seed=1, severity="light")
        ug, vg, wg = gen.step(dt, airspeed, alt_agl)   # m/s: along, lateral, vertical

    Parameters
    ----------
    seed:
        Random seed (``None``: fresh entropy).
    severity:
        ``"light"``, ``"moderate"`` or ``"severe"`` (MIL-F-8785C).
    w20_mps:
        Wind speed at 20 ft [m/s] for the low-altitude intensities; default
        from ``severity``.

    Notes
    -----
    The filter time constant tau = L / V changes with airspeed and altitude.
    The state is therefore carried in whitened coordinates w = Ph^-1 x, where
    P(tau) = Ph Ph^T is the stationary covariance of the shaping filter: w has
    unit covariance for every tau, so a change of tau does not leave a state
    that is out of scale for the new filter. (Carrying x itself, whose
    variance scales with tau, amplifies the output by up to tau_old / tau_new
    when tau drops: hundreds of m/s during an ascent.) At constant tau this is
    only a change of coordinates and gives the same sequence.
    """

    def __init__(self, seed=None, severity="light", w20_mps=None):
        self.rng = np.random.default_rng(seed)
        self.severity = severity
        self.w20 = w20_mps
        self.w = {"longitudinal": None, "lateral": None, "vertical": None}
        self._cache = {}

    def _matrices(self, tau, dt, kind):
        """(M, N, c) with the whitened update w' = M w + N e and the unit-variance output c w."""
        key = (round(tau, 9), round(dt, 12), kind)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        A, B, C = _dryden_ss(tau, kind)
        P = solve_continuous_lyapunov(A, -B @ B.T)  # stationary covariance
        Phi = expm(A * dt)
        Qd = P - Phi @ P @ Phi.T  # discrete process-noise covariance
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (Qd + Qd.T))
        Qd_sqrt = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))
        P_sqrt = np.linalg.cholesky(P + 1e-12 * np.trace(P) * np.eye(len(P)))
        M = np.linalg.solve(P_sqrt, Phi @ P_sqrt)
        N = np.linalg.solve(P_sqrt, Qd_sqrt)
        c = (C @ P_sqrt).ravel() / np.sqrt(float((C @ P @ C.T).item()))

        matrices = (M, N, c)
        if len(self._cache) > 256:
            self._cache.clear()
        self._cache[key] = matrices
        return matrices

    def _step_component(self, comp, dt, V, sigma, L):
        """Advance one component and return its gust velocity [m/s]."""
        tau = max(L, 1e-3) / max(V, 1e-3)
        kind = "longitudinal" if comp == "longitudinal" else "transverse"
        M, N, c = self._matrices(tau, dt, kind)
        e = self.rng.standard_normal(M.shape[0])
        state = self.w[comp]
        state = e if state is None else M @ state + N @ e  # first call: stationary start
        self.w[comp] = state
        return sigma * float(c @ state)

    def step(self, dt, airspeed, alt_agl_m):
        """Advance by ``dt`` [s] at ``airspeed`` [m/s] and ``alt_agl_m`` [m above ground].

        Returns
        -------
        tuple
            The (longitudinal, lateral, vertical) gust velocities [m/s] in the
            frame of the airspeed vector.
        """
        params = turbulence_parameters(alt_agl_m, self.severity, self.w20, "dryden")
        if airspeed < 1.0:  # on the pad there is no meaningful frozen-turbulence mapping
            airspeed = 1.0
        return (
            self._step_component("longitudinal", dt, airspeed, params["sig_u"], params["L_u"]),
            self._step_component("lateral", dt, airspeed, params["sig_v"], params["L_v"]),
            self._step_component("vertical", dt, airspeed, params["sig_w"], params["L_w"]),
        )


# ---------------------------------------------------------------------------
# Discrete gust
# ---------------------------------------------------------------------------

def one_minus_cosine_gust(x, amplitude, half_length):
    """MIL-F-8785C discrete gust, v = Vm/2 (1 - cos(pi x / d_m)) for 0 <= x <= 2 d_m.

    Parameters
    ----------
    x:
        Distance into the gust [m].
    amplitude:
        Peak gust velocity Vm [m/s].
    half_length:
        Gust half-length d_m [m].
    """
    x = np.asarray(x, dtype=float)
    v = 0.5 * amplitude * (1 - np.cos(np.pi * x / half_length))
    return np.where((x >= 0) & (x <= 2 * half_length), v, 0.0)
