"""Command line interface: ``openatm <command> --help``."""

from __future__ import annotations

import argparse
import os

import numpy as np

from .sites import Site, get_site


def _site(a) -> Site:
    if a.lat is None:
        return get_site(getattr(a, "site", None) or "blackrock")
    return Site("custom", a.lat, a.lon, a.elev, z0_m=a.z0)


def _atm(a):
    from .model import Atmosphere
    from .msis import SpaceWeather

    sw = SpaceWeather.preset(a.solar) if a.f107 is None else SpaceWeather(a.f107, a.f107a or a.f107, a.ap)
    aux = []
    if a.sounding:
        from .auxiliary import AuxiliaryProfile
        from .sounding import load_csv, parse_wyoming_text

        if a.sounding.lower().endswith(".csv"):
            prof = load_csv(a.sounding)
        else:
            with open(a.sounding, encoding="utf-8", errors="replace") as f:
                prof = parse_wyoming_text(f.read())
        aux.append(AuxiliaryProfile(prof))
    return Atmosphere(
        _site(a), a.time, space_weather=sw, climatology=a.clim, top_km=a.top_km, auxiliary_profiles=tuple(aux),
        thermo_scale=a.thermo_scale, wind_scale=a.wind_scale, sampling=a.sampling,
        space_weather_dispersion=not a.no_sw_dispersion,
    )


def _common(p):
    p.add_argument("--time", default="2027-07-15T15:00:00", help="UTC ISO time")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (ignored if --lat given)")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--elev", type=float, default=0.0, help="ground elevation m (with --lat/--lon)")
    p.add_argument("--z0", type=float, default=0.03)
    p.add_argument("--solar", default="moderate", choices=["low", "moderate", "high", "storm"])
    p.add_argument("--f107", type=float)
    p.add_argument("--f107a", type=float)
    p.add_argument("--ap", type=float, default=15.0)
    p.add_argument("--clim", help="site climatology: .npz path, or the name of one in data/clim, e.g. spaceport")
    p.add_argument("--sounding", help="auxiliary profile: UWyo TEXT:LIST file or CSV")
    p.add_argument("--top-km", type=float, default=200.0)
    p.add_argument("--thermo-scale", type=float, default=1.0)
    p.add_argument("--wind-scale", type=float, default=1.0)
    p.add_argument("--sampling", default="bootstrap", choices=["bootstrap", "gaussian", "parametric"])
    p.add_argument("--no-sw-dispersion", action="store_true")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openatm", description="High-fidelity atmosphere model")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile", help="write mean (or one dispersed) profile to CSV")
    _common(p)
    p.add_argument("--seed", type=int, help="if given, write a dispersed realisation")
    p.add_argument("--out", default="profile.csv")
    p.add_argument("--sigmas", help="also write 1-sigma profile CSV here")

    p = sub.add_parser("mc", help="Monte Carlo set -> npz (and per-run table CSVs)")
    _common(p)
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="mc.npz")
    p.add_argument("--csv-dir", help="write one AtmosphereTable CSV per realisation")
    p.add_argument("--dz", type=float, default=50.0)

    p = sub.add_parser("trajectory", help="evaluate along a trajectory CSV (t_s,lat,lon,alt_m)")
    _common(p)
    p.add_argument("traj")
    p.add_argument("--seed", type=int)
    p.add_argument("--out", default="trajectory_atm.csv")

    p = sub.add_parser("era5-download", help="download ERA5 (needs cdsapi + key) for --site, or --lat/--lon/--elev")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (ignored if --lat given)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--years", default="1995-2024")
    p.add_argument("--months", default="1-12")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--elev", type=float, default=0.0)
    p.add_argument("--z0", type=float, default=0.03)

    p = sub.add_parser("era5-build", help="build site climatology npz from downloaded ERA5 (same --site or --lat/--lon/--elev)")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (ignored if --lat given)")
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--elev", type=float, default=0.0)
    p.add_argument("--z0", type=float, default=0.03)

    for name, hlp in (("merra2-download", "download the site's MERRA-2 (GEOS) column (needs a NASA Earthdata login)"),
                      ("merra2-build", "build a site climatology npz (to ~64 km) from downloaded MERRA-2")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (ignored if --lat given)")
        p.add_argument("--lat", type=float)
        p.add_argument("--lon", type=float)
        p.add_argument("--elev", type=float, default=0.0)
        p.add_argument("--z0", type=float, default=0.03)
        p.add_argument("--dir", help="monthly MERRA-2 files (default: data/merra2/<site> in the package)")
        if name == "merra2-download":
            p.add_argument("--years", default="2005-2024", help="default 2005-2024 (MLS assimilated from Aug 2004)")
            p.add_argument("--months", default="1-12")
            p.add_argument("--workers", type=int, default=16, help="parallel requests (default 16)")
        else:
            p.add_argument("--out", help="output .npz (default: data/clim/<site>_merra2.npz in the package)")
            p.add_argument("--blend-km", default="50-60", help="default climatology -> MSIS blend stored in the file")

    p = sub.add_parser("clim-splice", help="join two climatologies day by day, e.g. radiosondes below MERRA-2")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (sets the defaults below)")
    p.add_argument("--lower", help="lower climatology name or .npz (default: <site>, its radiosonde climatology)")
    p.add_argument("--upper", help="upper climatology name or .npz (default: <site>_merra2)")
    p.add_argument("--blend-km", default="20-25", help="splice band, km MSL (default 20-25)")
    p.add_argument("--out", help="output .npz (default: data/clim/<site>_sonde_merra2.npz in the package)")

    p = sub.add_parser("igra-build", help="build a radiosonde site climatology from NOAA IGRA (no account)")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (sets pad + default station)")
    p.add_argument("--station", help="WMO or IGRA id (default: the site's nearest sonde station)")
    p.add_argument("--upper", help="comma-separated stations spliced in above --station (default: the site's, if any;"
                                   " 'none' to use --station alone)")
    p.add_argument("--blend-km", default="13-16", help="splice band, km MSL (with --upper), default 13-16")
    p.add_argument("--years", default="1995-2024")
    p.add_argument("--data-dir", help="raw IGRA download dir (default: data/igra in the package)")
    p.add_argument("--out", help="output .npz (default: data/clim/<site>_igra.npz in the package)")

    a = ap.parse_args(argv)
    rng = lambda s: range(int(s.split("-")[0]), int(s.split("-")[-1]) + 1)  # noqa: E731

    if a.cmd == "profile":
        atm = _atm(a)
        prof = atm.mean_profile() if a.seed is None else atm.realization(a.seed).profile()
        prof.to_csv(a.out)
        if a.sigmas:
            s = atm.sigma_profile()
            keys = list(s)
            np.savetxt(a.sigmas, np.column_stack([s[k] for k in keys]), delimiter=",", header=",".join(keys),
                       comments="", fmt="%.6e")
        print(f"wrote {a.out}")
    elif a.cmd == "mc":
        atm = _atm(a)
        mc = atm.monte_carlo(a.n, a.seed)
        mc.save_npz(a.out)
        if a.csv_dir:
            os.makedirs(a.csv_dir, exist_ok=True)
            for i, r in enumerate(mc):
                r.table(a.dz).to_csv(os.path.join(a.csv_dir, f"atm_{i:04d}.csv"))
        print(f"wrote {a.out} ({a.n} realisations)")
    elif a.cmd == "trajectory":
        atm = _atm(a)
        d = np.genfromtxt(a.traj, delimiter=",", names=True)
        n = d.dtype.names
        s = atm.along_trajectory(d[n[0]], d[n[1]], d[n[2]], d[n[3]], seed=a.seed)
        cols = [d[n[0]], d[n[1]], d[n[2]], d[n[3]]] + [np.asarray(x) for x in s]
        hdr = "t_s,lat,lon,alt_m," + ",".join(s._fields)
        np.savetxt(a.out, np.column_stack(cols), delimiter=",", header=hdr, comments="", fmt="%.8e")
        print(f"wrote {a.out}")
    elif a.cmd == "era5-download":
        from .era5 import download

        download(_site(a), a.out_dir, rng(a.years), rng(a.months))
    elif a.cmd == "era5-build":
        from .era5 import build_climatology

        clim = build_climatology(a.in_dir, _site(a))
        clim.save(a.out)
        print(f"wrote {a.out}: bins={len(clim.samples)} top={clim.top_alt / 1e3:.1f} km")
    elif a.cmd in ("merra2-download", "merra2-build"):
        from . import merra2
        from .paths import CLIM_DIR, MERRA2_DIR

        site = _site(a)
        from .sites import SITES

        key = next(k for k, s in SITES.items() if s == site) if a.lat is None else f"custom_{a.lat:g}_{a.lon:g}"
        d = a.dir or str(MERRA2_DIR / key)
        if a.cmd == "merra2-download":
            merra2.download(site, d, rng(a.years), rng(a.months), workers=a.workers)
            print(f"MERRA-2 columns in {d}")
        else:
            clim = merra2.build_climatology(d, site, blend_km=tuple(float(x) for x in a.blend_km.split("-")))
            if a.out is None:
                CLIM_DIR.mkdir(parents=True, exist_ok=True)
                a.out = str(CLIM_DIR / f"{key}_merra2.npz")
            clim.save(a.out)
            print(f"wrote {a.out}: {clim.meta['profiles']} profiles ({clim.meta['years']}), "
                  f"valid to {clim.top_alt / 1e3:.1f} km, MSIS blend {a.blend_km} km")
    elif a.cmd == "clim-splice":
        from .climatology import SiteClimatology, splice_climatologies
        from .paths import CLIM_DIR
        from .sites import SITES

        site = get_site(a.site)
        key = next(k for k, s in SITES.items() if s == site)
        lower = SiteClimatology.load(a.lower or key)
        upper = SiteClimatology.load(a.upper or f"{key}_merra2")
        band = tuple(float(x) * 1e3 for x in a.blend_km.split("-"))
        clim = splice_climatologies(lower, upper, site.lat, band)
        out = a.out or str(CLIM_DIR / f"{key}_sonde_merra2.npz")
        clim.save(out)
        m = clim.meta
        print(f"wrote {out}: {m['soundings_used']} of {m['lower_samples']} lower samples paired ({m['years']}), "
              f"splice {a.blend_km} km, valid to {clim.top_alt / 1e3:.1f} km, MSIS blend {m.get('blend_km')} km")
    elif a.cmd == "igra-build":
        from . import igra
        from .paths import CLIM_DIR, IGRA_DIR
        from .sites import SITES

        site = get_site(a.site)
        station = a.station or site.raob_station
        path = igra.download(station, a.data_dir or IGRA_DIR)
        print(f"station {igra.igra_id(station)} -> {path}")
        upper = site.raob_upper if a.upper is None and not a.station else ()
        if a.upper and a.upper.lower() != "none":
            upper = tuple(a.upper.split(","))
        if upper:
            up_paths = [igra.download(u, a.data_dir or IGRA_DIR) for u in upper]
            print(f"upper stations {', '.join(igra.igra_id(u) for u in upper)}")
            band = tuple(float(x) * 1e3 for x in a.blend_km.split("-"))
            clim = igra.build_spliced_climatology(path, up_paths, site, band, rng(a.years))
        else:
            clim = igra.build_climatology(path, site, rng(a.years))
        if a.out is None:
            key = next(k for k, s in SITES.items() if s == site)
            CLIM_DIR.mkdir(parents=True, exist_ok=True)
            a.out = str(CLIM_DIR / f"{key}_igra.npz")
        clim.save(a.out)
        m = clim.meta
        print(f"wrote {a.out}: {m['soundings_used']} soundings ({m['years']}), station {m['station_distance_km']} km "
              f"from pad, valid to {clim.top_alt / 1e3:.1f} km")
        for sid, u in m.get("upper_stations", {}).items():
            print(f"  above {m['blend_m'][0] / 1e3:g}-{m['blend_m'][1] / 1e3:g} km: {sid}, {u['distance_km']} km from pad")


if __name__ == "__main__":
    main()
