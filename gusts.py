"""Continuous turbulence (Dryden, von Karman) and discrete gusts.

Spectra follow MIL-F-8785C / MIL-HDBK-1797 (public):

    Dryden     Phi_u = s_u^2 (2 L_u/pi) / (1 + (L_u W)^2)
               Phi_v = s_v^2 (L_v/pi) (1 + 3 (L_v W)^2) / (1 + (L_v W)^2)^2
    von Karman Phi_u = s_u^2 (2 L_u/pi) / (1 + (1.339 L_u W)^2)^(5/6)
               Phi_v = s_v^2 (L_v/pi) (1 + 8/3 (1.339 L_v W)^2) / (1 + (1.339 L_v W)^2)^(11/6)

with W the spatial frequency [rad/m] (one-sided, integrating to sigma^2).
Components: u longitudinal (along the airspeed vector), v lateral, w vertical.

Two generators:
* :class:`DrydenGenerator` - exact discrete-time state-space Dryden for
  in-the-loop use with time-varying airspeed/altitude.
* :func:`synthesize_along_path` - FFT spectral synthesis of frozen turbulence
  versus distance (exact Dryden or von Karman spectrum, stationary params).

Intensity tables: the medium/high-altitude probability-of-exceedance table
below is transcribed from MIL-HDBK-1797 Fig. 266 as commonly reproduced;
verify against the handbook before flight-critical use.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

FT = 0.3048
KT = 0.514444

# --- MIL-HDBK-1797 high-altitude RMS turbulence (ft/s) vs altitude (ft) ------------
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


def turbulence_parameters(alt_agl_m, severity="light", w20_mps=None, model="dryden"):
    """RMS intensities [m/s] and scale lengths [m] per MIL-F-8785C.

    Returns dict(sig_u, sig_v, sig_w, L_u, L_v, L_w). Below 1000 ft AGL the
    low-altitude model driven by the 20 ft wind ``w20_mps`` is used; above
    2000 ft the high-altitude table; linear blend in between.
    """
    h_ft = max(float(alt_agl_m) / FT, 10.0)
    w20_ft = (SEVERITY_W20_KT[severity] * KT if w20_mps is None else w20_mps) / FT

    def low(h):
        h = min(h, 1000.0)
        sw = 0.1 * w20_ft
        su = sw / (0.177 + 0.000823 * h) ** 0.4
        Lu = h / (0.177 + 0.000823 * h) ** 1.2
        return su, su, sw, Lu, Lu, h

    def high(h):
        prob = SEVERITY_PROB[severity]
        row = np.interp(np.log10(prob), np.log10(_HI_PROB[::-1]), np.arange(len(_HI_PROB))[::-1])
        i0, i1 = int(np.floor(row)), int(np.ceil(row))
        s0 = np.interp(h, _HI_ALT_FT, _HI_SIGMA_FTS[i0])
        s1 = np.interp(h, _HI_ALT_FT, _HI_SIGMA_FTS[i1])
        s = s0 + (row - i0) * (s1 - s0)
        L = 1750.0 if model == "dryden" else 2500.0
        return s, s, s, L, L, L

    if h_ft <= 1000.0:
        vals = low(h_ft)
    elif h_ft >= 2000.0:
        vals = high(h_ft)
    else:
        a, b = np.array(low(1000.0)), np.array(high(2000.0))
        f = (h_ft - 1000.0) / 1000.0
        vals = tuple(a + f * (b - a))
    su, sv, sw, Lu, Lv, Lw = vals
    return dict(sig_u=su * FT, sig_v=sv * FT, sig_w=sw * FT, L_u=Lu * FT, L_v=Lv * FT, L_w=Lw * FT)


# --- spectra --------------------------------------------------------------------------
def psd(omega, sigma, L, model="dryden", component="longitudinal"):
    """One-sided spatial PSD [ (m/s)^2 / (rad/m) ]."""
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
    """Frozen-turbulence realisation at n points spaced ds [m] (FFT synthesis).

    Uses a 4x padded periodic domain so low-frequency content is not lost;
    variance is renormalised to account for spectral truncation.
    """
    m = 1 << int(np.ceil(np.log2(max(4 * n, 64))))
    W = 2 * np.pi * np.fft.rfftfreq(m, ds)
    dW = W[1] - W[0]
    S = psd(W, 1.0, L, model, component)
    S[0] = 0.0
    amp = 0.5 * np.sqrt(S * dW)  # each rfft bin contributes 4*amp^2 to the variance
    coef = amp * (rng.standard_normal(W.size) + 1j * rng.standard_normal(W.size))
    x = np.fft.irfft(coef, m) * m
    x = x[:n]
    # truncation correction: ensure the ensemble variance equals sigma^2
    var_theory = np.sum(S * dW)
    return sigma * x / np.sqrt(var_theory)


# --- in-the-loop Dryden ---------------------------------------------------------------
def _dryden_ss(tau, component):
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
    """Exact-discretisation Dryden gusts with time-varying airspeed and altitude.

    gen = DrydenGenerator(seed=1)
    ug, vg, wg = gen.step(dt, airspeed, alt_agl)   # m/s, gust-frame components
    """

    def __init__(self, seed=None, severity="light", w20_mps=None):
        self.rng = np.random.default_rng(seed)
        self.severity = severity
        self.w20 = w20_mps
        self.x = {"longitudinal": None, "lateral": None, "vertical": None}
        self._cache = {}

    def _matrices(self, tau, dt, kind):
        key = (round(tau, 9), round(dt, 12), kind)
        hit = self._cache.get(key)
        if hit is None:
            A, B, C = _dryden_ss(tau, kind)
            P = solve_continuous_lyapunov(A, -B @ B.T)
            Phi = expm(A * dt)
            Qd = P - Phi @ P @ Phi.T
            evals, evecs = np.linalg.eigh(0.5 * (Qd + Qd.T))
            Qh = evecs * np.sqrt(np.clip(evals, 0, None))
            Ph = np.linalg.cholesky(P + 1e-15 * np.eye(len(P)))
            hit = (Phi, Qh, Ph, C, float((C @ P @ C.T).item()))
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = hit
        return hit

    def _step_component(self, comp, dt, V, sigma, L):
        tau = max(L, 1e-3) / max(V, 1e-3)
        kind = "longitudinal" if comp == "longitudinal" else "transverse"
        Phi, Qh, Ph, C, var = self._matrices(tau, dt, kind)
        x = self.x[comp]
        e = self.rng.standard_normal(Phi.shape[0])
        x = Ph @ e if x is None else Phi @ x + Qh @ e  # first call: stationary start
        self.x[comp] = x
        return sigma * float((C @ x).item()) / np.sqrt(var)

    def step(self, dt, airspeed, alt_agl_m):
        p = turbulence_parameters(alt_agl_m, self.severity, self.w20, "dryden")
        if airspeed < 1.0:  # on the pad: no meaningful frozen-turbulence mapping
            airspeed = 1.0
        return (
            self._step_component("longitudinal", dt, airspeed, p["sig_u"], p["L_u"]),
            self._step_component("lateral", dt, airspeed, p["sig_v"], p["L_v"]),
            self._step_component("vertical", dt, airspeed, p["sig_w"], p["L_w"]),
        )


def one_minus_cosine_gust(x, amplitude, half_length):
    """MIL-F-8785C discrete gust: v = Vm/2 (1 - cos(pi x / d_m)) for 0 <= x <= 2 d_m."""
    x = np.asarray(x, dtype=float)
    v = 0.5 * amplitude * (1 - np.cos(np.pi * x / half_length))
    return np.where((x >= 0) & (x <= 2 * half_length), v, 0.0)
