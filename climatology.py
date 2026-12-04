"""Site climatology built from ERA5 reanalysis (era5.py) or radiosondes (igra.py).

Stores, for each (month, UTC hour) bin, every historical profile interpolated
onto a common altitude grid. That gives:

* monthly / diurnal means (interpolated between mid-month and between hours)
* standard deviations and ln(rho)-ln(T) correlations (feed the dispersion model)
* empirical perturbation draws, either
    - ``bootstrap``: an actual historical profile's anomaly (keeps real,
      non-Gaussian, physically consistent structure), or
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
from .profile import Profile
from .thermo import moist_molar_mass

CLIM_VARS = ("T", "lnp", "lnrho", "u", "v", "w", "q")
_DAYS_IN_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


@contextlib.contextmanager
def _quiet_nan_warnings():
    """All-NaN columns (variables a source does not measure) are expected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


@dataclass
class SiteClimatology:
    alt: np.ndarray  # m MSL
    hours: np.ndarray  # UTC hours present, e.g. [0, 6, 12, 18]
    samples: dict[tuple[int, int], np.ndarray]  # (month, hour) -> (n, nz, nvar) float32
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    def save(self, path):
        arrays = {"alt": self.alt, "hours": self.hours}
        for (m, h), a in self.samples.items():
            arrays[f"s_{m:02d}_{h:02d}"] = a.astype(np.float32)
        arrays["meta"] = np.array(json.dumps(self.meta))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "SiteClimatology":
        """``path``: an .npz file, or the name of one in data/clim (e.g. "spaceport", see paths.py)."""
        from .paths import resolve_climatology

        z = np.load(resolve_climatology(path), allow_pickle=False)
        samples = {}
        for k in z.files:
            if k.startswith("s_"):
                _, m, h = k.split("_")
                samples[(int(m), int(h))] = z[k]
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        return cls(z["alt"], z["hours"], samples, meta)

    # ------------------------------------------------------------------ stats
    # fraction of a bin's samples that must carry T, u and v for a level to count as
    # "covered". Reanalysis is complete everywhere; radiosondes thin out above
    # ~25 km as balloons burst (draws then use only soundings complete to the
    # blend top, see draw_anomalies), so 75 % keeps them useful to ~28-30 km.
    top_coverage: float = 0.75

    @property
    def top_alt(self) -> float:
        """Highest altitude covered (``top_coverage``) in every bin."""
        tops = []
        for a in self.samples.values():
            fin = self._complete_mask(a)
            idx = np.nonzero(np.mean(fin, axis=0) >= self.top_coverage)[0]
            tops.append(self.alt[idx.max()] if idx.size else self.alt[0])
        return float(min(tops))

    @staticmethod
    def _complete_mask(a):
        """(n, nz) True where thermodynamics AND horizontal winds are present."""
        iv = CLIM_VARS.index
        return np.isfinite(a[..., iv("T")]) & np.isfinite(a[..., iv("u")]) & np.isfinite(a[..., iv("v")])

    def _bin(self, month: int, hour: int) -> np.ndarray:
        return self.samples[(month, hour)]

    def _nearest_hour(self, hour: float) -> int:
        d = np.abs(((self.hours - hour) + 12) % 24 - 12)
        return int(self.hours[np.argmin(d)])

    def _hour_weights(self, hour: float):
        hs = np.sort(self.hours)
        if hs.size == 1:
            return [(int(hs[0]), 1.0)]
        ext = np.concatenate([hs, [hs[0] + 24]])
        h = hour % 24
        if h < hs[0]:
            h += 24
        i = np.searchsorted(ext, h, side="right") - 1
        i = min(i, len(hs) - 1)
        h0, h1 = ext[i], ext[i + 1]
        w1 = (h - h0) / (h1 - h0)
        return [(int(h0 % 24), 1 - w1), (int(h1 % 24), w1)]

    @staticmethod
    def _month_weights(month: int, day: float):
        """Linear interpolation between adjacent mid-month climatologies."""
        mid = _DAYS_IN_MONTH[month - 1] / 2.0 + 0.5
        if day >= mid:
            other = month % 12 + 1
            w = (day - mid) / (_DAYS_IN_MONTH[month - 1] - mid + _DAYS_IN_MONTH[other - 1] / 2.0 + 0.5)
        else:
            other = (month - 2) % 12 + 1
            w = (mid - day) / (mid + _DAYS_IN_MONTH[other - 1] / 2.0 - 0.5)
        return [(month, 1 - w), (other, w)]

    def mean(self, month: int, hour: float, day: float | None = None) -> np.ndarray:
        """Mean state (nz, nvar) interpolated in day-of-year and hour."""
        mw = self._month_weights(month, day) if day is not None else [(month, 1.0)]
        acc, wsum = 0.0, 0.0
        for m, wm in mw:
            if wm == 0:
                continue
            for h, wh in self._hour_weights(hour):
                if (m, h) not in self.samples:
                    continue
                with _quiet_nan_warnings():
                    acc = acc + wm * wh * np.nanmean(self._bin(m, h), axis=0)
                wsum += wm * wh
        if wsum == 0:
            raise KeyError(f"no climatology for month {month}")
        return acc / wsum

    def anomalies(self, month: int, hour: float) -> np.ndarray:
        a = self._bin(month, self._nearest_hour(hour)).astype(float)
        with np.errstate(invalid="ignore"), _quiet_nan_warnings():
            return a - np.nanmean(a, axis=0)

    def std(self, month: int, hour: float) -> np.ndarray:
        with _quiet_nan_warnings():
            return np.nanstd(self.anomalies(month, hour), axis=0)

    def rho_T_correlation(self, month: int, hour: float) -> np.ndarray:
        a = self.anomalies(month, hour)
        x, y = a[..., CLIM_VARS.index("lnrho")], a[..., CLIM_VARS.index("T")]
        both = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(both, x, np.nan), np.where(both, y, np.nan)
        with np.errstate(invalid="ignore"):
            x = x - np.nanmean(x, 0)
            y = y - np.nanmean(y, 0)
            return np.nanmean(x * y, 0) / (np.nanstd(x, 0) * np.nanstd(y, 0) + 1e-30)

    def dispersion_sigmas(self, month: int, hour: float, mean_T=None):
        """Sigmas in the parametric model's variables (on self.alt / km)."""
        s = self.std(month, hour)
        Tm = self.mean(month, hour)[:, 0] if mean_T is None else mean_T
        iv = CLIM_VARS.index
        return dict(
            z_km=self.alt / 1e3,
            lnrho=s[:, iv("lnrho")],
            lnT=s[:, iv("T")] / Tm,
            u=s[:, iv("u")],
            v=s[:, iv("v")],
            w=s[:, iv("w")],
            corr=self.rho_T_correlation(month, hour),
        )

    # ------------------------------------------------------------------ draws
    def complete_samples(self, month, hour, up_to_m: float) -> np.ndarray:
        """Indices of the bin's samples with T, u, v at every covered level <= ``up_to_m``.

        (Levels nobody measures, e.g. below a sonde station, are ignored.)
        """
        a = self._bin(month, self._nearest_hour(hour))
        fin = self._complete_mask(a)
        need = (self.alt <= up_to_m) & (fin.mean(axis=0) >= 0.5)
        return np.nonzero(np.all(fin[:, need], axis=1))[0]

    def draw_anomalies(self, rng, month, hour, n=1, method="bootstrap", max_eofs=None, complete_to_m=None):
        """Return (n, nz, nvar) anomaly draws (NaN set to zero anomaly).

        ``complete_to_m``: draw only from soundings complete up to that altitude
        (so a draw never has a spurious zero-anomaly gap above a balloon burst);
        falls back to all samples if fewer than 30 qualify.
        """
        a = self.anomalies(month, hour)
        if complete_to_m is not None:
            idx = self.complete_samples(month, hour, complete_to_m)
            if idx.size >= 30:
                a = a[idx]
        a = np.nan_to_num(a)
        if method == "bootstrap":
            return a[rng.integers(0, a.shape[0], n)]
        if method == "gaussian":
            nsamp, nz, nv = a.shape
            X = a.reshape(nsamp, nz * nv)
            # normalise by per-column std so the SVD is well conditioned
            sd = X.std(axis=0) + 1e-12
            _, sv, vt = np.linalg.svd(X / sd, full_matrices=False)
            k = sv.size if max_eofs is None else min(max_eofs, sv.size)
            coef = rng.standard_normal((n, k)) * (sv[:k] / np.sqrt(max(nsamp - 1, 1)))
            return ((coef @ vt[:k]) * sd).reshape(n, nz, nv)
        raise ValueError(f"unknown method {method!r}")

    # ------------------------------------------------------------------ profile
    def coverage(self, month: int, hour: float) -> np.ndarray:
        """Fraction of samples with data, per (altitude, variable)."""
        a = self._bin(month, self._nearest_hour(hour))
        return np.mean(np.isfinite(a), axis=0)

    def mean_profile(self, month, hour, day=None, lat=0.0, lon=0.0) -> Profile:
        iv = CLIM_VARS.index
        m = self.mean(month, hour, day)
        core = [iv(k) for k in ("T", "lnp", "lnrho", "u", "v")]
        ok = np.all(np.isfinite(m[:, core]), axis=1)
        m, alt = m[ok], self.alt[ok]
        m[:, iv("w")] = np.nan_to_num(m[:, iv("w")])  # e.g. sondes: no vertical wind
        q = np.clip(np.nan_to_num(m[:, iv("q")]), 0, None)
        T = m[:, iv("T")]
        p = np.exp(m[:, iv("lnp")])
        rho = np.exp(m[:, iv("lnrho")])
        M = moist_molar_mass(q)
        # enforce gas-law consistency of the averaged state
        rho_eos = p * M / (R_UNIVERSAL * T)
        rho = np.sqrt(rho * rho_eos)
        return Profile(
            alt=alt, T=T, p=p, rho=rho, u=m[:, iv("u")], v=m[:, iv("v")], w=m[:, iv("w")], q=q, M=M,
            lat=lat, lon=lon, meta={"source": self.meta.get("source", "site climatology")},
        )
