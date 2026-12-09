"""Site climatologies built from radiosondes (igra.py) or reanalysis (merra2.py, era5.py).

A climatology stores, for each (month, UTC hour) bin, every historical profile
interpolated onto a common altitude grid. That gives:

* monthly and diurnal means (interpolated between mid-months and between hours);
* standard deviations and ln(rho)-ln(T) correlations, which feed the
  dispersion model;
* empirical perturbation draws, either

  - ``bootstrap``: the anomaly of an actual historical profile (it keeps the
    real, non-Gaussian, physically consistent structure), or
  - ``gaussian``: a multivariate-normal draw with the full measured
    altitude x variable covariance (EOF/SVD of the anomaly matrix).
"""

from __future__ import annotations

import contextlib
import json
import warnings
from dataclasses import dataclass, field

import numpy as np

from .constants import R_UNIVERSAL
from .exceptions import OpenAtmConfigurationError
from .geodesy import normal_gravity
from .profile import Profile
from .thermo import moist_molar_mass

CLIM_VARS = ("T", "lnp", "lnrho", "u", "v", "w", "q")  # the variable axis of every sample
_VAR = {name: index for index, name in enumerate(CLIM_VARS)}
_DAYS_IN_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


@contextlib.contextmanager
def _quiet_nan_warnings():
    """Silence the warnings of all-NaN columns (variables a source does not measure)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


@dataclass
class SiteClimatology:
    """Every historical profile at one site, binned by month and UTC hour.

    Load one with ``SiteClimatology.load("far_merra2")`` (a name or an .npz
    path), or pass the name straight to ``Atmosphere(climatology=...)``. Build
    new ones with ``openatm igra-build``, ``era5-build`` or ``merra2-build``.

    Parameters
    ----------
    alt:
        Altitude grid [m MSL].
    hours:
        UTC hours present, e.g. ``[0, 6, 12, 18]``.
    samples:
        ``(month, hour) -> array (n, nz, nvar)`` (float32) with the variables
        :data:`CLIM_VARS`.
    meta:
        Source, site, years and build settings.
    times:
        ``(month, hour) -> (n,) datetime64[h]`` valid time of each sample (the
        synoptic time for sondes). It lets two climatologies be joined day by
        day (:func:`splice_climatologies`); empty in files built before times
        were stored.
    """

    alt: np.ndarray
    hours: np.ndarray
    samples: dict[tuple[int, int], np.ndarray]
    meta: dict = field(default_factory=dict)
    times: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    # Fraction of a bin's samples that must carry T, u and v for a level to count
    # as "covered". Reanalysis is complete everywhere; radiosondes thin out above
    # ~25 km as balloons burst (draws then use only soundings complete to the
    # blend top, see draw_anomalies), so 75 % keeps them useful to ~28-30 km.
    top_coverage: float = 0.75

    # ------------------------------------------------------------------
    # Reading and writing
    # ------------------------------------------------------------------

    def save(self, path):
        """Write a compressed .npz that :meth:`load` reads."""
        arrays = {"alt": self.alt, "hours": self.hours}
        for (month, hour), values in self.samples.items():
            arrays[f"s_{month:02d}_{hour:02d}"] = values.astype(np.float32)
        for (month, hour), valid_times in self.times.items():
            arrays[f"t_{month:02d}_{hour:02d}"] = np.asarray(valid_times).astype("datetime64[h]").astype(np.int64)
        arrays["meta"] = np.array(json.dumps(self.meta))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "SiteClimatology":
        """Read a climatology.

        Parameters
        ----------
        path:
            An .npz file, or a name looked up in the data directory
            (``"spaceport"`` -> spaceport_igra.npz), downloaded on first use if
            published (see :mod:`openatm.paths`).
        """
        from .paths import resolve_climatology

        stored = np.load(resolve_climatology(path), allow_pickle=False)
        samples, times = {}, {}
        for key in stored.files:
            if key.startswith(("s_", "t_")):
                kind, month, hour = key.split("_")
                if kind == "s":
                    samples[(int(month), int(hour))] = stored[key]
                else:
                    times[(int(month), int(hour))] = stored[key].astype("datetime64[h]")
        meta = json.loads(str(stored["meta"])) if "meta" in stored.files else {}
        return cls(stored["alt"], stored["hours"], samples, meta, times)

    # ------------------------------------------------------------------
    # Coverage
    # ------------------------------------------------------------------

    @property
    def top_alt(self) -> float:
        """Highest altitude [m] covered (to ``top_coverage``) in every bin."""
        tops = []
        for values in self.samples.values():
            complete = self._complete_mask(values)
            covered = np.nonzero(np.mean(complete, axis=0) >= self.top_coverage)[0]
            tops.append(self.alt[covered.max()] if covered.size else self.alt[0])
        return float(min(tops))

    @staticmethod
    def _complete_mask(values):
        """(n, nz): True where the temperature and both horizontal winds are present."""
        return (
            np.isfinite(values[..., _VAR["T"]])
            & np.isfinite(values[..., _VAR["u"]])
            & np.isfinite(values[..., _VAR["v"]])
        )

    def coverage(self, month: int, hour: float) -> np.ndarray:
        """Fraction of samples with data, per (altitude, variable)."""
        values = self._bin(month, self._nearest_hour(hour))
        return np.mean(np.isfinite(values), axis=0)

    # ------------------------------------------------------------------
    # Bins and interpolation weights
    # ------------------------------------------------------------------

    def _bin(self, month: int, hour: int) -> np.ndarray:
        return self.samples[(month, hour)]

    def _nearest_hour(self, hour: float) -> int:
        """The stored UTC hour closest to ``hour`` (wrapping around midnight)."""
        distance = np.abs(((self.hours - hour) + 12) % 24 - 12)
        return int(self.hours[np.argmin(distance)])

    def _hour_weights(self, hour: float):
        """[(hour, weight), ...] interpolating linearly between the stored hours."""
        stored = np.sort(self.hours)
        if stored.size == 1:
            return [(int(stored[0]), 1.0)]
        wrapped = np.concatenate([stored, [stored[0] + 24]])
        h = hour % 24
        if h < stored[0]:
            h += 24
        i = np.searchsorted(wrapped, h, side="right") - 1
        i = min(i, len(stored) - 1)
        hour_before, hour_after = wrapped[i], wrapped[i + 1]
        weight_after = (h - hour_before) / (hour_after - hour_before)
        return [(int(hour_before % 24), 1 - weight_after), (int(hour_after % 24), weight_after)]

    @staticmethod
    def _month_weights(month: int, day: float):
        """[(month, weight), ...] interpolating linearly between adjacent mid-months."""
        mid = _DAYS_IN_MONTH[month - 1] / 2.0 + 0.5
        if day >= mid:
            other = month % 12 + 1
            weight = (day - mid) / (_DAYS_IN_MONTH[month - 1] - mid + _DAYS_IN_MONTH[other - 1] / 2.0 + 0.5)
        else:
            other = (month - 2) % 12 + 1
            weight = (mid - day) / (mid + _DAYS_IN_MONTH[other - 1] / 2.0 - 0.5)
        return [(month, 1 - weight), (other, weight)]

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def mean(self, month: int, hour: float, day: float | None = None) -> np.ndarray:
        """Mean state (nz, nvar), interpolated in hour and, with ``day``, in day of year."""
        month_weights = self._month_weights(month, day) if day is not None else [(month, 1.0)]
        total, weight_sum = 0.0, 0.0
        for m, month_weight in month_weights:
            if month_weight == 0:
                continue
            for h, hour_weight in self._hour_weights(hour):
                if (m, h) not in self.samples:
                    continue
                with _quiet_nan_warnings():
                    total = total + month_weight * hour_weight * np.nanmean(self._bin(m, h), axis=0)
                weight_sum += month_weight * hour_weight
        if weight_sum == 0:
            raise KeyError(f"no climatology for month {month}")
        return total / weight_sum

    def anomalies(self, month: int, hour: float) -> np.ndarray:
        """Each sample of the nearest bin minus the bin mean, (n, nz, nvar)."""
        values = self._bin(month, self._nearest_hour(hour)).astype(float)
        with np.errstate(invalid="ignore"), _quiet_nan_warnings():
            return values - np.nanmean(values, axis=0)

    def std(self, month: int, hour: float) -> np.ndarray:
        """Standard deviation (nz, nvar) of the nearest bin."""
        with _quiet_nan_warnings():
            return np.nanstd(self.anomalies(month, hour), axis=0)

    def rho_T_correlation(self, month: int, hour: float) -> np.ndarray:
        """Correlation of the ln(rho) and T anomalies at each level (levels with both)."""
        anomalies = self.anomalies(month, hour)
        x, y = anomalies[..., _VAR["lnrho"]], anomalies[..., _VAR["T"]]
        both = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(both, x, np.nan), np.where(both, y, np.nan)
        with np.errstate(invalid="ignore"), _quiet_nan_warnings():
            x = x - np.nanmean(x, 0)
            y = y - np.nanmean(y, 0)
            return np.nanmean(x * y, 0) / (np.nanstd(x, 0) * np.nanstd(y, 0) + 1e-30)

    def dispersion_sigmas(self, month: int, hour: float, mean_T=None):
        """Sigmas in the variables of the parametric model, on ``alt``.

        Returns
        -------
        dict
            ``z_km`` and the arrays ``lnrho``, ``lnT``, ``u``, ``v``, ``w``,
            ``corr`` (see :meth:`DispersionModel.with_overrides`).
        """
        sigma = self.std(month, hour)
        T_mean = self.mean(month, hour)[:, 0] if mean_T is None else mean_T
        return dict(
            z_km=self.alt / 1e3,
            lnrho=sigma[:, _VAR["lnrho"]],
            lnT=sigma[:, _VAR["T"]] / T_mean,
            u=sigma[:, _VAR["u"]],
            v=sigma[:, _VAR["v"]],
            w=sigma[:, _VAR["w"]],
            corr=self.rho_T_correlation(month, hour),
        )

    # ------------------------------------------------------------------
    # Random draws
    # ------------------------------------------------------------------

    def complete_samples(self, month, hour, up_to_m: float) -> np.ndarray:
        """Indices of the bin's samples with T, u and v at every covered level up to ``up_to_m`` [m].

        Levels that nobody measures (e.g. below a sonde station) are ignored.
        """
        values = self._bin(month, self._nearest_hour(hour))
        complete = self._complete_mask(values)
        required = (self.alt <= up_to_m) & (complete.mean(axis=0) >= 0.5)
        return np.nonzero(np.all(complete[:, required], axis=1))[0]

    def draw_anomalies(self, rng, month, hour, n=1, method="bootstrap", max_eofs=None, complete_to_m=None):
        """Random anomaly draws, (n, nz, nvar); missing values become zero anomaly.

        Parameters
        ----------
        rng:
            ``numpy.random.Generator``.
        month, hour:
            The bin.
        n:
            Number of draws.
        method:
            ``"bootstrap"`` (a historical sample) or ``"gaussian"`` (an EOF draw).
        max_eofs:
            Number of EOFs for ``"gaussian"`` (default all).
        complete_to_m:
            Draw only from soundings complete up to this altitude [m], so a
            draw never has a spurious zero-anomaly gap above a balloon burst;
            all samples are used if fewer than 30 qualify.
        """
        anomalies = self.anomalies(month, hour)
        if complete_to_m is not None:
            complete = self.complete_samples(month, hour, complete_to_m)
            if complete.size >= 30:
                anomalies = anomalies[complete]
        anomalies = np.nan_to_num(anomalies)

        if method == "bootstrap":
            return anomalies[rng.integers(0, anomalies.shape[0], n)]
        if method == "gaussian":
            n_samples, nz, nvar = anomalies.shape
            X = anomalies.reshape(n_samples, nz * nvar)
            # normalise each column by its std so the SVD is well conditioned
            column_std = X.std(axis=0) + 1e-12
            _, singular_values, eofs = np.linalg.svd(X / column_std, full_matrices=False)
            k = singular_values.size if max_eofs is None else min(max_eofs, singular_values.size)
            coefficients = rng.standard_normal((n, k)) * (singular_values[:k] / np.sqrt(max(n_samples - 1, 1)))
            return ((coefficients @ eofs[:k]) * column_std).reshape(n, nz, nvar)
        raise OpenAtmConfigurationError(f"unknown sampling method {method!r}; use 'bootstrap' or 'gaussian'")

    # ------------------------------------------------------------------
    # Mean profile
    # ------------------------------------------------------------------

    def mean_profile(self, month, hour, day=None, lat=0.0, lon=0.0) -> Profile:
        """The mean state as a :class:`~openatm.Profile`, where T, p, rho and the winds all exist.

        The averaged density is reconciled with the gas law (geometric mean of
        the averaged density and the one the gas law gives).
        """
        mean = self.mean(month, hour, day)
        core = [_VAR[name] for name in ("T", "lnp", "lnrho", "u", "v")]
        has_core = np.all(np.isfinite(mean[:, core]), axis=1)
        mean, alt = mean[has_core], self.alt[has_core]
        mean[:, _VAR["w"]] = np.nan_to_num(mean[:, _VAR["w"]])  # e.g. sondes: no vertical wind
        q = np.clip(np.nan_to_num(mean[:, _VAR["q"]]), 0, None)
        T = mean[:, _VAR["T"]]
        p = np.exp(mean[:, _VAR["lnp"]])
        rho = np.exp(mean[:, _VAR["lnrho"]])
        M = moist_molar_mass(q)
        rho_gas_law = p * M / (R_UNIVERSAL * T)
        rho = np.sqrt(rho * rho_gas_law)
        return Profile(
            alt=alt,
            T=T,
            p=p,
            rho=rho,
            u=mean[:, _VAR["u"]],
            v=mean[:, _VAR["v"]],
            w=mean[:, _VAR["w"]],
            q=q,
            M=M,
            lat=lat,
            lon=lon,
            meta={"source": self.meta.get("source", "site climatology")},
        )


# ---------------------------------------------------------------------------
# Splicing two sources
# ---------------------------------------------------------------------------

def splice_profiles(lower, upper, alt, lat, blend_m):
    """Join two gridded soundings (:data:`CLIM_VARS` columns) into one profile.

    ``lower`` is used below ``blend_m[0]`` and ``upper`` above ``blend_m[1]``.
    In between, T, u, v and q fade from one to the other with a cosine weight.
    From ``blend_m[0]`` upward, pressure is integrated hydrostatically from
    ``lower``'s value and density follows from the gas law, so the result is a
    single hydrostatic column with no jump in p. Vertical wind is left as in
    ``lower`` (sondes do not measure it).

    Parameters
    ----------
    lower, upper:
        Arrays (nz, nvar) on ``alt``.
    alt:
        Altitude grid [m].
    lat:
        Latitude [deg] for gravity.
    blend_m:
        (bottom, top) of the blend band [m].

    Returns
    -------
    numpy.ndarray
        The spliced profile, (nz, nvar) float32.
    """
    alt = np.asarray(alt, dtype=float)
    band_bottom, band_top = blend_m
    weight_upper = np.clip((alt - band_bottom) / (band_top - band_bottom), 0.0, 1.0)
    weight_upper = 0.5 - 0.5 * np.cos(np.pi * weight_upper)
    out = np.array(lower, dtype=float)
    below_band, above_band = alt <= band_bottom, alt >= band_top
    for name in ("T", "u", "v", "q"):
        a = lower[:, _VAR[name]].astype(float)
        b = upper[:, _VAR[name]].astype(float)
        a_filled = np.where(np.isfinite(a), a, b)
        b_filled = np.where(np.isfinite(b), b, a)
        blended = (1 - weight_upper) * a_filled + weight_upper * b_filled
        out[:, _VAR[name]] = np.where(below_band, a, np.where(above_band, b, blended))

    # hydrostatic pressure from the top of the lower-only part upward
    i0 = int(np.nonzero(below_band)[0][-1])
    T = out[:, _VAR["T"]]
    q = np.nan_to_num(out[:, _VAR["q"]])
    M = moist_molar_mass(q)
    dlnp_dz = normal_gravity(lat, alt) * M / (R_UNIVERSAL * T)  # -d ln p / dz
    lnp = out[:, _VAR["lnp"]]
    for i in range(i0, alt.size - 1):
        lnp[i + 1] = lnp[i] - 0.5 * (dlnp_dz[i] + dlnp_dz[i + 1]) * (alt[i + 1] - alt[i])  # NaN once T ends
    upward = slice(i0, None)
    out[upward, _VAR["lnp"]] = lnp[upward]
    out[upward, _VAR["lnrho"]] = lnp[upward] + np.log(M[upward]) - np.log(R_UNIVERSAL * T[upward])
    return out.astype(np.float32)


def _complete_up_to(prof, alt, z_top, z_bottom=-np.inf):
    """True if T, u and v are present at every grid level in [z_bottom, z_top]."""
    in_range = (alt >= z_bottom) & (alt <= z_top)
    return bool(np.all(np.isfinite(prof[in_range][:, [_VAR["T"], _VAR["u"], _VAR["v"]]])))


def _on_grid(samples, src_alt, alt):
    """Samples (n, nz_src, nvar) on the grid ``alt``.

    NaN-padded if ``src_alt`` is a prefix of ``alt`` (the usual case: the same
    default grid), otherwise interpolated level by level.
    """
    src_alt = np.asarray(src_alt, dtype=float)
    out = np.full((samples.shape[0], alt.size, samples.shape[2]), np.nan, dtype=np.float32)
    if src_alt.size <= alt.size and np.allclose(src_alt, alt[: src_alt.size]):
        out[:, : src_alt.size] = samples
        return out
    for i in range(samples.shape[0]):
        for k in range(samples.shape[2]):
            present = np.isfinite(samples[i, :, k])
            if present.sum() >= 2:
                out[i, :, k] = np.interp(alt, src_alt[present], samples[i, present, k], left=np.nan, right=np.nan)
    return out


def splice_climatologies(
    lower: SiteClimatology,
    upper: SiteClimatology,
    lat: float,
    blend_m=(20000.0, 25000.0),
) -> SiteClimatology:
    """Join two climatologies day by day: ``lower`` below the blend band, ``upper`` above.

    For example radiosondes (real wind shear, but balloons burst at ~25-35 km)
    below a reanalysis that reaches ~64 km. Every ``lower`` sample is paired
    with the ``upper`` sample of the same valid time (both need stored
    ``times``) and joined with :func:`splice_profiles`, so each result is one
    real day's column and bootstrap draws stay consistent across the join. A
    pair is kept if ``lower`` has T and wind up to ``blend_m[1]`` and ``upper``
    across the band.

    Returns
    -------
    SiteClimatology
        ``lower``'s month x hour bins on ``upper``'s (taller) grid;
        ``upper``'s ``meta["blend_km"]`` (its MSIS blend) is carried over.
    """
    if not lower.times or not upper.times:
        raise ValueError(
            "both climatologies need sample times: rebuild them with this version "
            "(igra-build / merra2-build / era5-build)"
        )
    alt = np.asarray(upper.alt, dtype=float)
    band_bottom, band_top = blend_m
    upper_by_time = {}
    for key, valid_times in upper.times.items():
        for i, t in enumerate(valid_times):
            upper_by_time[t] = (key, i)

    samples, times = {}, {}
    n_lower = n_paired = 0
    for key, values in lower.samples.items():
        lower_on_grid = _on_grid(values, lower.alt, alt)
        spliced, spliced_times = [], []
        for i, t in enumerate(lower.times[key]):
            n_lower += 1
            match = upper_by_time.get(t)
            if match is None or not _complete_up_to(lower_on_grid[i], alt, band_top):
                continue
            upper_key, upper_index = match
            upper_profile = upper.samples[upper_key][upper_index]
            if not _complete_up_to(upper_profile, alt, band_top, band_bottom):
                continue
            spliced.append(splice_profiles(lower_on_grid[i], upper_profile, alt, lat, blend_m))
            spliced_times.append(t)
        if spliced:
            samples[key] = np.stack(spliced)
            times[key] = np.array(spliced_times, dtype="datetime64[h]")
            n_paired += len(spliced)
    if not samples:
        raise ValueError("no lower/upper samples share a valid time")

    years = sorted({int(str(t)[:4]) for valid_times in times.values() for t in valid_times})
    lower_source = lower.meta.get("source", "lower")
    upper_source = upper.meta.get("source", "upper")
    meta = dict(
        source=f"{lower_source} | spliced {band_bottom / 1e3:g}-{band_top / 1e3:g} km | {upper_source}",
        site=lower.meta.get("site", upper.meta.get("site")),
        blend_m=[float(band_bottom), float(band_top)],
        years=f"{years[0]}-{years[-1]}",
        lower_samples=n_lower,
        soundings_used=n_paired,
        lower_meta=lower.meta,
        upper_meta=upper.meta,
    )
    if "blend_km" in upper.meta:
        meta["blend_km"] = upper.meta["blend_km"]
    hours = np.array(sorted({hour for _, hour in samples}))
    return SiteClimatology(alt, hours, samples, meta, times)
