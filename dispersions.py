"""Default (parametric) dispersion statistics.

These generic mid-latitude values are representative magnitudes of
day-to-day variability about a monthly mean, assembled from open literature
(radiosonde/rocketsonde climatologies, reanalysis spread, MSIS model-data
residuals). They are PLACEHOLDERS for when no site climatology is loaded.
Load a site climatology to replace them with measured statistics: radiosondes
(``openatm igra-build``) up to ~28-30 km, or ERA5 (``openatm era5-build``) up to
~45 km. Vertical wind stays parametric with radiosondes, which do not measure it.

Everything is a function of geometric altitude in km and is linearly
interpolated. Thermosphere density sigma excludes solar-activity uncertainty,
which is handled separately through :class:`openatm.msis.SpaceWeather`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_Z = np.array([0, 2, 5, 8, 10, 12, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 150, 250.0])

_SIG_LNRHO = np.array([2.5, 2.0, 1.5, 1.0, 1.5, 2.5, 3.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10, 12, 14, 15, 15, 15]) / 100
_SIG_LNT = np.array([2.0, 1.8, 1.6, 1.6, 1.8, 2.0, 2.0, 1.8, 1.8, 2.0, 2.3, 2.8, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 8.0, 8.0]) / 100
_SIG_U = np.array([3.5, 5.0, 7.0, 10, 12, 12, 9.0, 5.0, 6.0, 9.0, 13, 16, 20, 25, 30, 32, 35, 35, 35, 35.0])
_SIG_V = 0.85 * _SIG_U
_SIG_W = np.array([0.2, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0, 4.0, 4.0])
# correlation between ln(rho) and ln(T) perturbations at the same point
_CORR_RHO_T = np.array([-0.8, -0.8, -0.8, -0.7, -0.5, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.4, -0.3, -0.2, -0.2, -0.2, -0.2, -0.2])


@dataclass
class ScaleSpec:
    """Correlation scales for one (large- or small-) scale perturbation component."""

    vertical_km: tuple[np.ndarray, np.ndarray]  # (alt_km knots, L_z km)
    horizontal_km: float
    time_hr: float

    def Lz(self, z_km):
        zk, lk = self.vertical_km
        return np.interp(z_km, zk, lk)


@dataclass
class DispersionModel:
    """Sigma profiles + correlation structure for the random perturbation model."""

    z_km: np.ndarray = field(default_factory=lambda: _Z.copy())
    sig_lnrho: np.ndarray = field(default_factory=lambda: _SIG_LNRHO.copy())
    sig_lnT: np.ndarray = field(default_factory=lambda: _SIG_LNT.copy())
    sig_u: np.ndarray = field(default_factory=lambda: _SIG_U.copy())
    sig_v: np.ndarray = field(default_factory=lambda: _SIG_V.copy())
    sig_w: np.ndarray = field(default_factory=lambda: _SIG_W.copy())
    corr_rho_T: np.ndarray = field(default_factory=lambda: _CORR_RHO_T.copy())
    # fraction of variance carried by the small-scale component
    small_frac_thermo: float = 0.2
    small_frac_wind: float = 0.3
    large: ScaleSpec = field(
        default_factory=lambda: ScaleSpec(
            (np.array([0, 20, 50, 100, 250.0]), np.array([4.0, 6.0, 8.0, 10.0, 15.0])), 800.0, 48.0
        )
    )
    small: ScaleSpec = field(
        default_factory=lambda: ScaleSpec(
            (np.array([0, 20, 60, 100, 250.0]), np.array([0.5, 1.0, 2.0, 3.0, 5.0])), 40.0, 2.0
        )
    )

    def sigmas(self, z_km):
        z = np.asarray(z_km, dtype=float)
        f = lambda a: np.interp(z, self.z_km, a)  # noqa: E731
        return dict(
            lnrho=f(self.sig_lnrho),
            lnT=f(self.sig_lnT),
            u=f(self.sig_u),
            v=f(self.sig_v),
            w=f(self.sig_w),
            corr=np.clip(f(self.corr_rho_T), -0.99, 0.99),
        )

    def with_overrides(self, z_km, **sig) -> "DispersionModel":
        """Return a copy where given sigma arrays (on ``z_km``) replace the defaults
        inside their altitude range, blending smoothly back to defaults above."""
        z_km = np.asarray(z_km, dtype=float)
        znew = np.union1d(self.z_km, z_km)
        out = DispersionModel(
            z_km=znew,
            small_frac_thermo=self.small_frac_thermo,
            small_frac_wind=self.small_frac_wind,
            large=self.large,
            small=self.small,
        )
        names = {"lnrho": "sig_lnrho", "lnT": "sig_lnT", "u": "sig_u", "v": "sig_v", "w": "sig_w", "corr": "corr_rho_T"}
        for key, attr in names.items():
            base = np.interp(znew, self.z_km, getattr(self, attr))
            vals = None if sig.get(key) is None else np.asarray(sig[key], dtype=float)
            if vals is not None:
                ok = np.isfinite(vals)  # each variable may cover a different range (or none)
                if ok.sum() >= 2:
                    zk, vk = z_km[ok], vals[ok]
                    top = zk.max()
                    span = max(15.0, 0.3 * top)  # gentle hand-off: abrupt sigma/corr changes act like jumps
                    wgt = np.clip((top + span - znew) / span, 0.0, 1.0)
                    wgt = 0.5 - 0.5 * np.cos(np.pi * wgt)
                    ov = np.interp(znew, zk, vk)
                    base = wgt * ov + (1 - wgt) * base
            setattr(out, attr, base)
        return out
