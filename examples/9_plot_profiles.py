"""
Plot the mean atmosphere with its dispersions.

Needs matplotlib:  pip3 install "openatm[examples]"

Draws temperature, density divided by the mean, and the east/north winds, with
1-sigma bands and five realizations, from the ground to 80 km. Saves
output/far_profiles.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openatm import *


atm = AtmosphereModel(FAR, "2027-01-15T18:00Z", climatology="far")
mean = atm.mean_profile()
sig = atm.sigma_profile()
runs = [r.profile() for r in atm.realizations(5, seed=11)]

top = 80e3
k = mean.alt <= top
z = mean.alt[k] / 1e3

fig, axes = plt.subplots(1, 4, figsize=(13, 6), sharey=True)
panels = (
    ("Temperature [K]", mean.T, sig["T_rel"] * mean.T, "T"),
    ("Density / mean [-]", np.ones_like(mean.rho), sig["rho_rel"], "rho"),
    ("Wind east [m/s]", mean.u, sig["u"], "u"),
    ("Wind north [m/s]", mean.v, sig["v"], "v"),
)

for ax, (label, m, s, field) in zip(axes, panels):
    ax.fill_betweenx(z, (m - s)[k], (m + s)[k], color="tab:blue", alpha=0.2, label="mean ± 1σ")
    ax.plot(m[k], z, color="tab:blue", lw=2, label="mean")
    for r in runs:
        y = getattr(r, field) / (mean.rho if field == "rho" else 1.0)
        ax.plot(y[k], z, color="0.4", lw=0.6, alpha=0.8)
    ax.set_xlabel(label)
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Altitude [km MSL]")
axes[0].legend(loc="upper right")
fig.suptitle(f"{FAR.name}, January 18Z: mean, ±1σ and 5 realizations")
fig.tight_layout()

out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)
fig.savefig(out / "far_profiles.png", dpi=130)
print(f"Wrote {out / 'far_profiles.png'}")
