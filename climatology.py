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
from .geodesy import normal_gravity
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
    # (month, hour) -> (n,) datetime64[h] valid time of each sample (synoptic time for
    # sondes); lets two climatologies be joined day by day (splice_climatologies).
    # Empty for files built before times were stored.
    times: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    def save(self, path):
        arrays = {"alt": self.alt, "hours": self.hours}
        for (m, h), a in self.samples.items():
            arrays[f"s_{m:02d}_{h:02d}"] = a.astype(np.float32)
        for (m, h), t in self.times.items():
            arrays[f"t_{m:02d}_{h:02d}"] = np.asarray(t).astype("datetime64[h]").astype(np.int64)
        arrays["meta"] = np.array(json.dumps(self.meta))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "SiteClimatology":
        """``path``: an .npz file, or the name of one in data/clim (e.g. "spaceport", see paths.py)."""
        from .paths import resolve_climatology

        z = np.load(resolve_climatology(path), allow_pickle=False)
        samples, times = {}, {}
        for k in z.files:
            if k.startswith(("s_", "t_")):
                kind, m, h = k.split("_")
                if kind == "s":
                    samples[(int(m), int(h))] = z[k]
                else:
                    times[(int(m), int(h))] = z[k].astype("datetime64[h]")
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        return cls(z["alt"], z["hours"], samples, meta, times)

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
        with np.errstate(invalid="ignore"), _quiet_nan_warnings():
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


# ---------------------------------------------------------------------------- splicing
def splice_profiles(lower, upper, alt, lat, blend_m):
    """Join two gridded soundings (CLIM_VARS columns) into one profile.

    ``lower`` is used below ``blend_m[0]`` and ``upper`` above ``blend_m[1]``.
    In between, T, u, v and q fade from one to the other with a cosine weight.
    From ``blend_m[0]`` upward, pressure is integrated hydrostatically from
    ``lower``'s value and density follows from the gas law, so the result is a
    single hydrostatic column with no jump in p. Vertical wind is left as in
    ``lower`` (sondes do not measure it).
    """
    iv = CLIM_VARS.index
    alt = np.asarray(alt, dtype=float)
    z0, z1 = blend_m
    w = np.clip((alt - z0) / (z1 - z0), 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * w)  # weight of ``upper``
    out = np.array(lower, dtype=float)
    lo_band, hi_band = alt <= z0, alt >= z1
    for k in ("T", "u", "v", "q"):
        a, b = lower[:, iv(k)].astype(float), upper[:, iv(k)].astype(float)
        aa, bb = np.where(np.isfinite(a), a, b), np.where(np.isfinite(b), b, a)
        out[:, iv(k)] = np.where(lo_band, a, np.where(hi_band, b, (1 - w) * aa + w * bb))

    i0 = int(np.nonzero(lo_band)[0][-1])
    T, q = out[:, iv("T")], np.nan_to_num(out[:, iv("q")])
    M = moist_molar_mass(q)
    k_hyd = normal_gravity(lat, alt) * M / (R_UNIVERSAL * T)  # -d ln p / dz
    lnp = out[:, iv("lnp")]
    for i in range(i0, alt.size - 1):
        lnp[i + 1] = lnp[i] - 0.5 * (k_hyd[i] + k_hyd[i + 1]) * (alt[i + 1] - alt[i])  # NaN once T ends
    up = slice(i0, None)
    out[up, iv("lnp")] = lnp[up]
    out[up, iv("lnrho")] = lnp[up] + np.log(M[up]) - np.log(R_UNIVERSAL * T[up])
    return out.astype(np.float32)


def _complete_up_to(prof, alt, z_top, z_bottom=-np.inf):
    """True if T, u and v are present at every grid level in [z_bottom, z_top]."""
    iv = CLIM_VARS.index
    sel = (alt >= z_bottom) & (alt <= z_top)
    return bool(np.all(np.isfinite(prof[sel][:, [iv("T"), iv("u"), iv("v")]])))


def _on_grid(a, src_alt, alt):
    """Samples (n, nz_src, nvar) on ``alt``: NaN-padded if ``src_alt`` is a prefix
    of ``alt`` (the usual case, same default grid), else interpolated level by level."""
    src_alt = np.asarray(src_alt, dtype=float)
    if src_alt.size <= alt.size and np.allclose(src_alt, alt[: src_alt.size]):
        out = np.full((a.shape[0], alt.size, a.shape[2]), np.nan, dtype=np.float32)
        out[:, : src_alt.size] = a
        return out
    out = np.full((a.shape[0], alt.size, a.shape[2]), np.nan, dtype=np.float32)
    for i in range(a.shape[0]):
        for k in range(a.shape[2]):
            ok = np.isfinite(a[i, :, k])
            if ok.sum() >= 2:
                out[i, :, k] = np.interp(alt, src_alt[ok], a[i, ok, k], left=np.nan, right=np.nan)
    return out


def splice_climatologies(lower: SiteClimatology, upper: SiteClimatology, lat: float,
                         blend_m=(20000.0, 25000.0)) -> SiteClimatology:
    """Join two climatologies day by day: ``lower`` below the band, ``upper`` above.

    E.g. radiosondes (real wind shear, but balloons burst ~25-35 km) below a
    reanalysis that reaches ~64 km. Every ``lower`` sample is paired with the
    ``upper`` sample of the same valid time (both need stored ``times``) and
    joined with :func:`splice_profiles`, so each result is one real day's
    column and bootstrap draws stay consistent across the join. A pair is
    kept if ``lower`` has T and wind up to ``blend_m[1]`` and ``upper`` across
    the band. Result: ``lower``'s month x hour bins on ``upper``'s (taller)
    grid; ``upper``'s ``meta["blend_km"]`` (its MSIS blend) is carried over.
    """
    if not lower.times or not upper.times:
        raise ValueError("both climatologies need sample times: rebuild them with this version "
                         "(igra-build / merra2-build / era5-build)")
    alt = np.asarray(upper.alt, dtype=float)
    z0, z1 = blend_m
    index = {}
    for key, ts in upper.times.items():
        for i, t in enumerate(ts):
            index[t] = (key, i)
    samples, times = {}, {}
    n_lower = n_paired = 0
    for key, a in lower.samples.items():
        lo = _on_grid(a, lower.alt, alt)
        out, tout = [], []
        for i, t in enumerate(lower.times[key]):
            n_lower += 1
            hit = index.get(t)
            if hit is None or not _complete_up_to(lo[i], alt, z1):
                continue
            up = upper.samples[hit[0]][hit[1]]
            if not _complete_up_to(up, alt, z1, z0):
                continue
            out.append(splice_profiles(lo[i], up, alt, lat, blend_m))
            tout.append(t)
        if out:
            samples[key], times[key] = np.stack(out), np.array(tout, dtype="datetime64[h]")
            n_paired += len(out)
    if not samples:
        raise ValueError("no lower/upper samples share a valid time")
    yrs = sorted({int(str(t)[:4]) for ts in times.values() for t in ts})
    meta = dict(
        source=f"{lower.meta.get('source', 'lower')} | spliced {z0 / 1e3:g}-{z1 / 1e3:g} km | "
               f"{upper.meta.get('source', 'upper')}",
        site=lower.meta.get("site", upper.meta.get("site")), blend_m=[float(z0), float(z1)],
        years=f"{yrs[0]}-{yrs[-1]}", lower_samples=n_lower, soundings_used=n_paired,
        lower_meta=lower.meta, upper_meta=upper.meta,
    )
    if "blend_km" in upper.meta:
        meta["blend_km"] = upper.meta["blend_km"]
    return SiteClimatology(alt, np.array(sorted({h for _, h in samples})), samples, meta, times)
