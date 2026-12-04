"""Launch sites."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    name: str
    lat: float  # deg N
    lon: float  # deg E
    elevation_m: float  # ground altitude above MSL
    z0_m: float = 0.03  # aerodynamic roughness length
    raob_station: str | None = None  # nearest radiosonde (WMO id)


# Black Rock Desert playa, NV. Coordinates are a representative point on the
# playa; set your actual pad location (it matters little for the atmosphere,
# but it is the reference point for horizontal decorrelation).
BLACK_ROCK = Site("Black Rock Desert, NV", 40.87, -119.06, 1190.0, z0_m=0.0005, raob_station="72489")

SPACEPORT_AMERICA = Site("Spaceport America, NM", 32.99, -106.97, 1401.0, z0_m=0.03, raob_station="72364")

# radiosonde stations: Black Rock -> Reno NV (REV, ~158 km SW);
# Spaceport America -> Santa Teresa NM (EPZ, ~127 km S).
SITES = {"blackrock": BLACK_ROCK, "spaceport": SPACEPORT_AMERICA, "spaceportamerica": SPACEPORT_AMERICA}


def get_site(name: str) -> Site:
    try:
        return SITES[name.lower().replace(" ", "").replace("_", "").replace("-", "")]
    except KeyError:
        raise KeyError(f"unknown site {name!r}; choose from {sorted(SITES)}") from None
