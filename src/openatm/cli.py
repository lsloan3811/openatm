"""Command line interface: ``openatm <command> --help``.

    openatm profile / mc / trajectory           run the model, write CSV or .npz
    openatm data list / download / path         published climatologies and the data directory
    openatm igra-build / era5-* / merra2-* / clim-splice   build site climatologies
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from .sites import SITES, Site, get_site

_SITE_HELP = "blackrock | spaceport | far (ignored if --lat given)"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _year_range(text):
    """``"1995-2024"`` -> range(1995, 2025); ``"7"`` -> range(7, 8)."""
    first, last = text.split("-")[0], text.split("-")[-1]
    return range(int(first), int(last) + 1)


def _km_band(text):
    """``"20-25"`` -> (20000.0, 25000.0) [m]."""
    return tuple(float(x) * 1e3 for x in text.split("-"))


def _site(args) -> Site:
    """The site from ``--site``, or a custom one from ``--lat/--lon/--elev/--z0``."""
    if args.lat is None:
        return get_site(getattr(args, "site", None) or "blackrock")
    return Site("custom", args.lat, args.lon, args.elev, z0_m=args.z0)


def _site_key(site: Site) -> str:
    """The short name of a built-in site, e.g. ``"far"``."""
    return next(key for key, known in SITES.items() if known == site)


def _atm(args):
    """The :class:`~openatm.Atmosphere` described by the common model options."""
    from .model import Atmosphere
    from .msis import SpaceWeather

    if args.f107 is None:
        space_weather = SpaceWeather.preset(args.solar)
    else:
        space_weather = SpaceWeather(args.f107, args.f107a or args.f107, args.ap)

    auxiliary = []
    if args.sounding:
        from .auxiliary import AuxiliaryProfile
        from .sounding import load_csv, parse_wyoming_text

        if args.sounding.lower().endswith(".csv"):
            profile = load_csv(args.sounding)
        else:
            with open(args.sounding, encoding="utf-8", errors="replace") as f:
                profile = parse_wyoming_text(f.read())
        auxiliary.append(AuxiliaryProfile(profile))

    return Atmosphere(
        _site(args),
        args.time,
        space_weather=space_weather,
        climatology=args.clim,
        top_km=args.top_km,
        auxiliary_profiles=tuple(auxiliary),
        thermo_scale=args.thermo_scale,
        wind_scale=args.wind_scale,
        sampling=args.sampling,
        space_weather_dispersion=not args.no_sw_dispersion,
    )


def _write_csv(path, columns: dict, fmt):
    names = list(columns)
    table = np.column_stack([columns[name] for name in names])
    np.savetxt(path, table, delimiter=",", header=",".join(names), comments="", fmt=fmt)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _data(args):
    """``openatm data list | download | path | manifest``."""
    import json

    from . import paths

    if args.data_cmd == "path":
        print(paths.DATA_DIR)
    elif args.data_cmd == "list":
        on_disk = set(paths.list_climatologies())
        published = paths.published_climatologies()
        print(f"data directory: {paths.DATA_DIR}")
        for name in published:
            megabytes = paths.PUBLISHED[name + ".npz"]["bytes"] / 1e6
            print(f"  {name:<22} {megabytes:6.0f} MB   {'on disk' if name in on_disk else '-'}")
        for name in sorted(on_disk - set(published)):
            print(f"  {name:<22} {'':>9}   on disk (local build)")
    elif args.data_cmd == "download":
        names = paths.published_climatologies() if args.names == ["all"] else args.names
        for name in names:
            print(paths.download_climatology(name, force=args.force))
    elif args.data_cmd == "manifest":
        print(json.dumps(paths.data_manifest(), indent=4))


def _profile(args):
    """``openatm profile``: the mean (or one dispersed) profile to CSV."""
    atm = _atm(args)
    profile = atm.mean_profile() if args.seed is None else atm.realization(args.seed).profile()
    profile.to_csv(args.out)
    if args.sigmas:
        _write_csv(args.sigmas, atm.sigma_profile(), fmt="%.6e")
    print(f"wrote {args.out}")


def _monte_carlo(args):
    """``openatm mc``: a Monte Carlo set to .npz, optionally one table CSV per run."""
    atm = _atm(args)
    runs = atm.monte_carlo(args.n, args.seed)
    runs.save_npz(args.out)
    if args.csv_dir:
        os.makedirs(args.csv_dir, exist_ok=True)
        for i, realization in enumerate(runs):
            realization.table(args.dz).to_csv(os.path.join(args.csv_dir, f"atm_{i:04d}.csv"))
    print(f"wrote {args.out} ({args.n} realisations)")


def _trajectory(args):
    """``openatm trajectory``: the atmosphere along a trajectory CSV (t_s, lat, lon, alt_m)."""
    atm = _atm(args)
    path = np.genfromtxt(args.traj, delimiter=",", names=True)
    t_s, lat, lon, alt_m = (path[name] for name in path.dtype.names[:4])
    state = atm.along_trajectory(t_s, lat, lon, alt_m, seed=args.seed)
    columns = [t_s, lat, lon, alt_m] + [np.asarray(values) for values in state]
    header = "t_s,lat,lon,alt_m," + ",".join(state._fields)
    np.savetxt(args.out, np.column_stack(columns), delimiter=",", header=header, comments="", fmt="%.8e")
    print(f"wrote {args.out}")


def _era5_download(args):
    from .era5 import download

    download(_site(args), args.out_dir, _year_range(args.years), _year_range(args.months))


def _era5_build(args):
    from .era5 import build_climatology

    clim = build_climatology(args.in_dir, _site(args))
    clim.save(args.out)
    print(f"wrote {args.out}: bins={len(clim.samples)} top={clim.top_alt / 1e3:.1f} km")


def _merra2(args):
    """``openatm merra2-download`` and ``merra2-build``."""
    from . import merra2
    from .paths import CLIM_DIR, MERRA2_DIR

    site = _site(args)
    key = _site_key(site) if args.lat is None else f"custom_{args.lat:g}_{args.lon:g}"
    column_dir = args.dir or str(MERRA2_DIR / key)
    if args.cmd == "merra2-download":
        merra2.download(site, column_dir, _year_range(args.years), _year_range(args.months), workers=args.workers)
        print(f"MERRA-2 columns in {column_dir}")
        return

    blend_km = tuple(float(x) for x in args.blend_km.split("-"))
    clim = merra2.build_climatology(column_dir, site, blend_km=blend_km)
    if args.out is None:
        CLIM_DIR.mkdir(parents=True, exist_ok=True)
        args.out = str(CLIM_DIR / f"{key}_merra2.npz")
    clim.save(args.out)
    print(
        f"wrote {args.out}: {clim.meta['profiles']} profiles ({clim.meta['years']}), "
        f"valid to {clim.top_alt / 1e3:.1f} km, MSIS blend {args.blend_km} km"
    )


def _clim_splice(args):
    """``openatm clim-splice``: join two climatologies day by day."""
    from .climatology import SiteClimatology, splice_climatologies
    from .paths import CLIM_DIR

    site = get_site(args.site)
    key = _site_key(site)
    lower = SiteClimatology.load(args.lower or key)
    upper = SiteClimatology.load(args.upper or f"{key}_merra2")
    clim = splice_climatologies(lower, upper, site.lat, _km_band(args.blend_km))
    out = args.out or str(CLIM_DIR / f"{key}_sonde_merra2.npz")
    clim.save(out)
    meta = clim.meta
    print(
        f"wrote {out}: {meta['soundings_used']} of {meta['lower_samples']} lower samples paired ({meta['years']}), "
        f"splice {args.blend_km} km, valid to {clim.top_alt / 1e3:.1f} km, MSIS blend {meta.get('blend_km')} km"
    )


def _igra_build(args):
    """``openatm igra-build``: a radiosonde climatology from NOAA IGRA."""
    from . import igra
    from .paths import CLIM_DIR, IGRA_DIR

    site = get_site(args.site)
    raw_dir = args.data_dir or IGRA_DIR
    station = args.station or site.raob_station
    path = igra.download(station, raw_dir)
    print(f"station {igra.igra_id(station)} -> {path}")

    upper = site.raob_upper if args.upper is None and not args.station else ()
    if args.upper and args.upper.lower() != "none":
        upper = tuple(args.upper.split(","))
    if upper:
        upper_paths = [igra.download(u, raw_dir) for u in upper]
        print(f"upper stations {', '.join(igra.igra_id(u) for u in upper)}")
        clim = igra.build_spliced_climatology(path, upper_paths, site, _km_band(args.blend_km), _year_range(args.years))
    else:
        clim = igra.build_climatology(path, site, _year_range(args.years))

    if args.out is None:
        CLIM_DIR.mkdir(parents=True, exist_ok=True)
        args.out = str(CLIM_DIR / f"{_site_key(site)}_igra.npz")
    clim.save(args.out)
    meta = clim.meta
    print(
        f"wrote {args.out}: {meta['soundings_used']} soundings ({meta['years']}), "
        f"station {meta['station_distance_km']} km from pad, valid to {clim.top_alt / 1e3:.1f} km"
    )
    for station_id, info in meta.get("upper_stations", {}).items():
        band = f"{meta['blend_m'][0] / 1e3:g}-{meta['blend_m'][1] / 1e3:g}"
        print(f"  above {band} km: {station_id}, {info['distance_km']} km from pad")


_COMMANDS = {
    "data": _data,
    "profile": _profile,
    "mc": _monte_carlo,
    "trajectory": _trajectory,
    "era5-download": _era5_download,
    "era5-build": _era5_build,
    "merra2-download": _merra2,
    "merra2-build": _merra2,
    "clim-splice": _clim_splice,
    "igra-build": _igra_build,
}


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _add_model_options(parser):
    """Options shared by the commands that run the model."""
    parser.add_argument("--time", default="2027-07-15T15:00:00", help="UTC ISO time")
    parser.add_argument("--site", default="blackrock", help=_SITE_HELP)
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--elev", type=float, default=0.0, help="ground elevation m (with --lat/--lon)")
    parser.add_argument("--z0", type=float, default=0.03)
    parser.add_argument("--solar", default="moderate", choices=["low", "moderate", "high", "storm"])
    parser.add_argument("--f107", type=float)
    parser.add_argument("--f107a", type=float)
    parser.add_argument("--ap", type=float, default=15.0)
    parser.add_argument("--clim", help="site climatology: .npz path, or the name of one in data/clim, e.g. spaceport")
    parser.add_argument("--sounding", help="auxiliary profile: UWyo TEXT:LIST file or CSV")
    parser.add_argument("--top-km", type=float, default=200.0)
    parser.add_argument("--thermo-scale", type=float, default=1.0)
    parser.add_argument("--wind-scale", type=float, default=1.0)
    parser.add_argument("--sampling", default="bootstrap", choices=["bootstrap", "gaussian", "parametric"])
    parser.add_argument("--no-sw-dispersion", action="store_true")


def _add_custom_site_options(parser):
    """``--site`` or a custom pad from ``--lat/--lon/--elev/--z0``."""
    parser.add_argument("--site", default="blackrock", help=_SITE_HELP)
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--elev", type=float, default=0.0)
    parser.add_argument("--z0", type=float, default=0.03)


def _build_parser():
    from . import __version__

    parser = argparse.ArgumentParser(prog="openatm", description="High-fidelity atmosphere model")
    parser.add_argument("--version", action="version", version=f"openatm {__version__}")
    commands = parser.add_subparsers(dest="cmd", required=True)

    # data
    p = commands.add_parser("data", help="list / download the published site climatologies")
    data_commands = p.add_subparsers(dest="data_cmd", required=True)
    data_commands.add_parser("list", help="published climatologies and which are on disk")
    q = data_commands.add_parser("download", help="download climatologies: names, a site (its _igra file), or 'all'")
    q.add_argument("names", nargs="+", help="e.g. far far_merra2, or all")
    q.add_argument("--force", action="store_true", help="download again even if present")
    data_commands.add_parser("path", help="print the data directory")
    data_commands.add_parser(
        "manifest", help="(maintainers) print the size + SHA-256 of every file in the clim directory"
    )

    # running the model
    p = commands.add_parser("profile", help="write mean (or one dispersed) profile to CSV")
    _add_model_options(p)
    p.add_argument("--seed", type=int, help="if given, write a dispersed realisation")
    p.add_argument("--out", default="profile.csv")
    p.add_argument("--sigmas", help="also write 1-sigma profile CSV here")

    p = commands.add_parser("mc", help="Monte Carlo set -> npz (and per-run table CSVs)")
    _add_model_options(p)
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="mc.npz")
    p.add_argument("--csv-dir", help="write one AtmosphereTable CSV per realisation")
    p.add_argument("--dz", type=float, default=50.0)

    p = commands.add_parser("trajectory", help="evaluate along a trajectory CSV (t_s,lat,lon,alt_m)")
    _add_model_options(p)
    p.add_argument("traj")
    p.add_argument("--seed", type=int)
    p.add_argument("--out", default="trajectory_atm.csv")

    # building climatologies
    p = commands.add_parser("era5-download", help="download ERA5 (needs cdsapi + key) for --site, or --lat/--lon/--elev")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--years", default="1995-2024")
    p.add_argument("--months", default="1-12")
    _add_custom_site_options(p)

    p = commands.add_parser(
        "era5-build", help="build site climatology npz from downloaded ERA5 (same --site or --lat/--lon/--elev)"
    )
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out", required=True)
    _add_custom_site_options(p)

    p = commands.add_parser(
        "merra2-download", help="download the site's MERRA-2 (GEOS) column (needs a NASA Earthdata login)"
    )
    _add_custom_site_options(p)
    p.add_argument("--dir", help="monthly MERRA-2 files (default: data/merra2/<site> in the data directory)")
    p.add_argument("--years", default="2005-2024", help="default 2005-2024 (MLS assimilated from Aug 2004)")
    p.add_argument("--months", default="1-12")
    p.add_argument("--workers", type=int, default=16, help="parallel requests (default 16)")

    p = commands.add_parser("merra2-build", help="build a site climatology npz (to ~64 km) from downloaded MERRA-2")
    _add_custom_site_options(p)
    p.add_argument("--dir", help="monthly MERRA-2 files (default: data/merra2/<site> in the data directory)")
    p.add_argument("--out", help="output .npz (default: data/clim/<site>_merra2.npz in the data directory)")
    p.add_argument("--blend-km", default="50-60", help="default climatology -> MSIS blend stored in the file")

    p = commands.add_parser("clim-splice", help="join two climatologies day by day, e.g. radiosondes below MERRA-2")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (sets the defaults below)")
    p.add_argument("--lower", help="lower climatology name or .npz (default: <site>, its radiosonde climatology)")
    p.add_argument("--upper", help="upper climatology name or .npz (default: <site>_merra2)")
    p.add_argument("--blend-km", default="20-25", help="splice band, km MSL (default 20-25)")
    p.add_argument("--out", help="output .npz (default: data/clim/<site>_sonde_merra2.npz in the data directory)")

    p = commands.add_parser("igra-build", help="build a radiosonde site climatology from NOAA IGRA (no account)")
    p.add_argument("--site", default="blackrock", help="blackrock | spaceport | far (sets pad + default station)")
    p.add_argument("--station", help="WMO or IGRA id (default: the site's nearest sonde station)")
    p.add_argument(
        "--upper",
        help="comma-separated stations spliced in above --station (default: the site's, if any;"
        " 'none' to use --station alone)",
    )
    p.add_argument("--blend-km", default="13-16", help="splice band, km MSL (with --upper), default 13-16")
    p.add_argument("--years", default="1995-2024")
    p.add_argument("--data-dir", help="raw IGRA download dir (default: data/igra in the data directory)")
    p.add_argument("--out", help="output .npz (default: data/clim/<site>_igra.npz in the data directory)")
    return parser


def main(argv=None):
    """Run the ``openatm`` command line with ``argv`` (default ``sys.argv[1:]``)."""
    args = _build_parser().parse_args(argv)
    _COMMANDS[args.cmd](args)


if __name__ == "__main__":
    main()
