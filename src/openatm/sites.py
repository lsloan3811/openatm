"""Launch sites.

Three are built in: ``BLACK_ROCK``, ``SPACEPORT_AMERICA`` and ``FAR``. Look
them up by name with :func:`get_site` or by position with
:func:`nearest_site`, or define your own ``Site``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .exceptions import SiteLookupError
from .geodesy import horizontal_distance


@dataclass(frozen=True)
class Site:
    """A launch site.

    Parameters
    ----------
    name:
        Display name.
    lat, lon:
        Pad position [deg N, deg E].
    elevation_m:
        Ground altitude above mean sea level [m].
    z0_m:
        Aerodynamic roughness length [m] (playa ~0.0005, desert scrub ~0.03).
    raob_station:
        WMO id of the nearest radiosonde station (for ``openatm igra-build``).
    raob_upper:
        Stations spliced in above ``raob_station``'s balloons, in time order.
    """

    name: str
    lat: float  # deg N
    lon: float  # deg E
    elevation_m: float  # ground altitude above MSL
    z0_m: float = 0.03  # aerodynamic roughness length
    raob_station: str | None = None  # nearest radiosonde (WMO id)
    # if set: stations spliced in above raob_station's balloons (igra.build_spliced_climatology),
    # in time order (a successor station last)
    raob_upper: tuple[str, ...] = ()


# Black Rock Desert playa, NV. Coordinates are a representative point on the
# playa; set your actual pad location (it matters little for the atmosphere,
# but it is the reference point for horizontal decorrelation).
BLACK_ROCK = Site("Black Rock Desert, NV", 40.87, -119.06, 1190.0, z0_m=0.0005, raob_station="72489")

SPACEPORT_AMERICA = Site("Spaceport America, NM", 32.99, -106.97, 1401.0, z0_m=0.03, raob_station="72364")

# Friends of Amateur Rocketry (FAR) site, next to the RRS Mojave Test Area, Koehn Dry Lake, CA.
# Coordinates from RRS's published position (35 21'02"N 117 48'30"W); elevation approximate.
FAR = Site(
    "FAR (Friends of Amateur Rocketry), CA",
    35.35,
    -117.81,
    620.0,
    z0_m=0.01,
    raob_station="72381",
    raob_upper=("72387", "72388"),
)

# Radiosonde stations: Black Rock -> Reno NV (REV, ~158 km SW);
# Spaceport America -> Santa Teresa NM (EPZ, ~127 km S);
# FAR -> Edwards AFB (EDW, ~49 km S) up to the blend band, then Desert Rock NV
# (DRA, to mid-2010) / Las Vegas NV (VEF, its successor, ~249 km NE) above.

# Lookup keys (lower case, no spaces, "-" or "_") -> site; the first key of a site is its short name
SITES = {
    "blackrock": BLACK_ROCK,
    "spaceport": SPACEPORT_AMERICA,
    "spaceportamerica": SPACEPORT_AMERICA,
    "far": FAR,
    "friendsofamateurrocketry": FAR,
}


def get_site(name: str) -> Site:
    """A built-in site by name; case, spaces, ``-`` and ``_`` are ignored.

    ``get_site("spaceport")``, ``get_site("Spaceport America")`` and
    ``get_site("far")`` all work. Raises :class:`~openatm.SiteLookupError` for an
    unknown name.
    """
    try:
        return SITES[name.lower().replace(" ", "").replace("_", "").replace("-", "")]
    except KeyError:
        raise SiteLookupError(f"unknown site {name!r}; choose from {sorted(SITES)}") from None


def nearest_site(lat: float, lon: float) -> str:
    """Short name of the built-in site closest to a position: ``nearest_site(40.9, -119.1)`` -> ``"blackrock"``."""
    return min(list_sites(), key=lambda name: float(horizontal_distance(lat, lon, SITES[name].lat, SITES[name].lon)))


def list_sites() -> list[str]:
    """Short names of the built-in sites: ``["blackrock", "far", "spaceport"]``."""
    return ["blackrock", "far", "spaceport"]
