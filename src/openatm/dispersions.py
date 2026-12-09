"""Default (parametric) dispersion statistics.

These generic mid-latitude values are representative magnitudes of
day-to-day variability about a monthly mean, assembled from open literature
(radiosonde and rocketsonde climatologies, reanalysis spread, MSIS model-data
residuals). They are PLACEHOLDERS for when no site climatology is loaded. A
site climatology replaces them with measured statistics: radiosondes
(``openatm igra-build``) up to ~28-30 km, MERRA-2 (``openatm merra2-build``) up
to ~60 km. Vertical wind stays parametric with radiosondes, which do not
measure it.

Everything is a function of geometric altitude in km and is linearly
interpolated. The thermosphere density sigma excludes solar-activity
uncertainty, which :class:`openatm.msis.SpaceWeather` handles separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Default sigma profiles
# ---------------------------------------------------------------------------

_Z = np.array([0, 2, 5, 8, 10, 12, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 150, 250.0])  # km

_SIG_LNRHO = np.array([2.5, 2.0, 1.5, 1.0, 1.5, 2.5, 3.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10, 12, 14, 15, 15, 15]) / 100
_SIG_LNT = np.array([2.0, 1.8, 1.6, 1.6, 1.8, 2.0, 2.0, 1.8, 1.8, 2.0, 2.3, 2.8, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 8.0, 8.0]) / 100
_SIG_U = np.array([3.5, 5.0, 7.0, 10, 12, 12, 9.0, 5.0, 6.0, 9.0, 13, 16, 20, 25, 30, 32, 35, 35, 35, 35.0])  # m/s
_SIG_V = 0.85 * _SIG_U
_SIG_W = np.array([0.2, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0, 4.0, 4.0])
# correlation between the ln(rho) and ln(T) perturbations at the same point
_CORR_RHO_T = np.array([-0.8, -0.8, -0.8, -0.7, -0.5, -0.4, -0.4, -0.4, -0.4, -0.4,
                        -0.4, -0.4, -0.4, -0.4, -0.3, -0.2, -0.2, -0.2, -0.2, -0.2])

# DispersionModel attribute holding each sigma
_SIGMA_ATTRIBUTE = {
    "lnrho": "sig_lnrho",
    "lnT": "sig_lnT",
    "u": "sig_u",
    "v": "sig_v",
    "w": "sig_w",
    "corr": "corr_rho_T",
}


# ---------------------------------------------------------------------------
# Correlation scales
# ---------------------------------------------------------------------------

@dataclass
class ScaleSpec:
    """Correlation scales of one (large- or small-scale) perturbation component.

    Parameters
    ----------
    vertical_km:
        ``(altitude knots [km], vertical correlation length [km])``.
    horizontal_km:
        Horizontal correlation length [km].
    time_hr:
        Correlation time [h].
    """

    vertical_km: tuple[np.ndarray, np.ndarray]
    horizontal_km: float
    time_hr: float

    def Lz(self, z_km):
        """Vertical correlation length [km] at altitude ``z_km`` [km]."""
        knots_km, lengths_km = self.vertical_km
        return np.interp(z_km, knots_km, lengths_km)


def _default_large_scale():
    return ScaleSpec((np.array([0, 20, 50, 100, 250.0]), np.array([4.0, 6.0, 8.0, 10.0, 15.0])), 800.0, 48.0)


def _default_small_scale():
    return ScaleSpec((np.array([0, 20, 60, 100, 250.0]), np.array([0.5, 1.0, 2.0, 3.0, 5.0])), 40.0, 2.0)


# ---------------------------------------------------------------------------
# Dispersion model
# ---------------------------------------------------------------------------

@dataclass
class DispersionModel:
    """Sigma profiles and correlation structure of the random perturbation model.

    The sigmas are given on the altitude knots ``z_km`` [km]: ``sig_lnrho`` and
    ``sig_lnT`` are relative (0.02 = 2 %), ``sig_u``, ``sig_v`` and ``sig_w`` in
    m/s, and ``corr_rho_T`` is the ln(rho)-ln(T) correlation. A fraction of
    the variance (``small_frac_thermo``, ``small_frac_wind``) goes to the
    small-scale component, the rest to the large-scale one.
    """

    z_km: np.ndarray = field(default_factory=lambda: _Z.copy())
    sig_lnrho: np.ndarray = field(default_factory=lambda: _SIG_LNRHO.copy())
    sig_lnT: np.ndarray = field(default_factory=lambda: _SIG_LNT.copy())
    sig_u: np.ndarray = field(default_factory=lambda: _SIG_U.copy())
    sig_v: np.ndarray = field(default_factory=lambda: _SIG_V.copy())
    sig_w: np.ndarray = field(default_factory=lambda: _SIG_W.copy())
    corr_rho_T: np.ndarray = field(default_factory=lambda: _CORR_RHO_T.copy())
    small_frac_thermo: float = 0.2
    small_frac_wind: float = 0.3
    large: ScaleSpec = field(default_factory=_default_large_scale)
    small: ScaleSpec = field(default_factory=_default_small_scale)

    def sigmas(self, z_km) -> dict[str, np.ndarray]:
        """Sigmas at altitudes ``z_km`` [km]: ``lnrho``, ``lnT``, ``u``, ``v``, ``w`` and ``corr``."""
        z = np.asarray(z_km, dtype=float)

        def at_z(values):
            return np.interp(z, self.z_km, values)

        return dict(
            lnrho=at_z(self.sig_lnrho),
            lnT=at_z(self.sig_lnT),
            u=at_z(self.sig_u),
            v=at_z(self.sig_v),
            w=at_z(self.sig_w),
            corr=np.clip(at_z(self.corr_rho_T), -0.99, 0.99),
        )

    def with_overrides(self, z_km, **sigmas) -> "DispersionModel":
        """A copy in which measured sigmas replace the defaults inside their altitude range.

        Parameters
        ----------
        z_km:
            Altitudes [km] of the measured sigmas.
        **sigmas:
            Any of ``lnrho``, ``lnT``, ``u``, ``v``, ``w``, ``corr``: arrays on
            ``z_km``. NaN marks levels without data, so each variable may cover
            a different range, or none. Above the top of the data the values
            blend back to the defaults over max(15 km, 30 % of the top).
        """
        z_km = np.asarray(z_km, dtype=float)
        merged_z = np.union1d(self.z_km, z_km)
        out = DispersionModel(
            z_km=merged_z,
            small_frac_thermo=self.small_frac_thermo,
            small_frac_wind=self.small_frac_wind,
            large=self.large,
            small=self.small,
        )
        for key, attribute in _SIGMA_ATTRIBUTE.items():
            values = np.interp(merged_z, self.z_km, getattr(self, attribute))
            measured = None if sigmas.get(key) is None else np.asarray(sigmas[key], dtype=float)
            if measured is not None:
                values = _blend_in_measured(merged_z, values, z_km, measured)
            setattr(out, attribute, values)
        return out


def _blend_in_measured(z, default, measured_z, measured):
    """``default`` on ``z`` with ``measured`` (NaN = no data) taking over inside its range."""
    has_data = np.isfinite(measured)
    if has_data.sum() < 2:
        return default
    data_z, data = measured_z[has_data], measured[has_data]
    top = data_z.max()
    span = max(15.0, 0.3 * top)  # a gentle hand-off: abrupt sigma or correlation changes act like jumps
    weight = np.clip((top + span - z) / span, 0.0, 1.0)
    weight = 0.5 - 0.5 * np.cos(np.pi * weight)
    measured_on_z = np.interp(z, data_z, data)
    return weight * measured_on_z + (1 - weight) * default
