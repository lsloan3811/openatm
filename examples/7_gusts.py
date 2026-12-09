"""
Turbulence and discrete gusts.

Atmosphere's own perturbations have vertical scales of 0.5 km and up. Shorter
gusts are added in the simulation:

    1. DrydenGenerator: in-the-loop Dryden turbulence with time-varying
       airspeed and altitude (MIL-F-8785C / MIL-HDBK-1797 intensities).
    2. synthesize_along_path: frozen von Karman or Dryden turbulence versus distance.
    3. one_minus_cosine_gust: the MIL-F-8785C discrete gust.
"""

import numpy as np

from openatm import *


# ---------------------------------------------------------------------------
# In the loop: a 60 s ascent
# ---------------------------------------------------------------------------

gen = DrydenGenerator(seed=1, severity="moderate")

dt = 0.01
t = np.arange(0.0, 60.0, dt)
airspeed = np.minimum(30.0 * t, 900.0)     # m/s
alt_agl = np.cumsum(airspeed) * dt         # m above ground

gusts = np.array([gen.step(dt, V, h) for V, h in zip(airspeed, alt_agl)])  # (n, 3): along, lateral, vertical

print("Dryden gusts during the ascent, RMS [m/s] (along, lateral, vertical):")
for lo, hi in ((0, 1e3), (1e3, 10e3), (10e3, 30e3)):
    k = (alt_agl >= lo) & (alt_agl < hi)
    print(f"  {lo / 1e3:4.0f}-{hi / 1e3:<4.0f} km:", np.round(np.sqrt(np.mean(gusts[k] ** 2, axis=0)), 2))


# ---------------------------------------------------------------------------
# Frozen turbulence along a path
# ---------------------------------------------------------------------------

p = turbulence_parameters(500.0, severity="light", model="vonkarman")  # sigmas and scale lengths at 500 m AGL
rng = np.random.default_rng(3)
u = synthesize_along_path(4096, ds=1.0, sigma=p["sig_u"], L=p["L_u"], rng=rng, model="vonkarman")
print(f"\nvon Karman, 500 m AGL, light: sigma_u {p['sig_u']:.2f} m/s, L_u {p['L_u']:.0f} m, "
      f"sample std {u.std():.2f} m/s")


# ---------------------------------------------------------------------------
# Discrete gust
# ---------------------------------------------------------------------------

x = np.linspace(-20.0, 140.0, 9)
v = one_minus_cosine_gust(x, amplitude=10.0, half_length=60.0)

print("\n1-cos gust, 10 m/s over 120 m:")
for xi, vi in zip(x, v):
    print(f"  x {xi:6.0f} m   {vi:5.2f} m/s")
