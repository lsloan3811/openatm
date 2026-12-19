"""The atmosphere at given altitudes, latitudes, longitudes and time.

::

    from openatm import Atmosphere

    A = Atmosphere(altitude, latitude, longitude, "2027-05-27T15:00Z")
    A.pressure, A.temperature          # the mean atmosphere

    A = Atmosphere(altitude, latitude, longitude, "2027-05-27T15:00Z", realization=7)
    A.pressure, A.wind_east            # dispersed atmosphere number 7
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from .climatology import SiteClimatology
from .exceptions import OpenAtmConfigurationError
from .geodesy import horizontal_distance
from .model import AtmosphereModel
from .msis import SpaceWeather, to_datetime64
from .sites import SITES, Site, nearest_site
from .table import AtmState

CLIMATOLOGY_RANGE_M = 250e3  # warn when a point is farther than this from the climatology's site


class Atmosphere:
    """Atmospheric properties on an altitude x latitude x longitude grid.

    Every property has the shape (altitude, latitude, longitude). A scalar
    input drops its axis, so three scalars give floats and an altitude array at
    one place gives a vertical profile.

    Parameters
    ----------
    altitude:
        Altitude(s) above mean sea level [m].
    latitude, longitude:
        Geodetic latitude(s) and longitude(s) [deg].
    time:
        UTC time: ISO string (``"2027-05-27T15:00Z"``), ``datetime`` or ``numpy.datetime64``.
    realization:
        ``None`` for the mean atmosphere, or a nonnegative integer for a dispersed one.
        The same number always gives the same atmosphere, whatever points are asked for
        (without a climatology, pass ``site`` to fix the reference point).
    climatology:
        Site climatology for the lower atmosphere. ``"nearest"`` (the default) is
        that of the built-in launch site closest to ``site``, or to the middle of the
        grid. Or a name (``"blackrock"``), an ``.npz`` path or a
        :class:`~openatm.SiteClimatology`. ``None`` uses NRLMSIS with generic dispersions.
    space_weather:
        Solar and geomagnetic activity (default: the "moderate" preset).
    site:
        Reference :class:`~openatm.Site`: the ground altitude, and the point from
        which a realization decorrelates with distance. Default: the climatology's
        site, or without a climatology the middle of the grid at sea level.
    **options:
        Anything else :class:`~openatm.AtmosphereModel` takes (``top_km``,
        ``surface_obs``, ``wind_scale``, ...).

    Attributes
    ----------
    pressure, temperature, density:
        [Pa], [K], [kg/m^3].
    speed_of_sound, dynamic_viscosity:
        [m/s], [Pa s].
    wind_east, wind_north, wind_up:
        Velocity of the air over the ground [m/s].
    molar_mass, specific_heat_ratio, specific_humidity, mean_free_path:
        [kg/mol], [-], [kg/kg], [m].
    climatology:
        The climatology used, e.g. ``"blackrock"`` when ``"nearest"`` was asked for.
    space_weather:
        The :class:`~openatm.SpaceWeather` used, dispersed if a realization was asked for.

    Notes
    -----
    Horizontally, the mean varies with NRLMSIS above the climatology (everywhere
    without one); inside the climatology it is uniform, because a climatology
    describes one site. A realization's perturbations also change with distance
    from ``site``, by the same amount in every direction.

    Below the ground altitude the ground values are held.
    """

    def __init__(
        self,
        altitude,
        latitude,
        longitude,
        time,
        realization: int | None = None,
        *,
        climatology: SiteClimatology | str | None = "nearest",
        space_weather: SpaceWeather | None = None,
        site: Site | None = None,
        **options,
    ):
        self.altitude = _axis("altitude", altitude)
        self.latitude = _axis("latitude", latitude)
        self.longitude = _axis("longitude", longitude)
        self.time = to_datetime64(time)
        self.realization = _realization_number(realization)

        if np.any(np.abs(self.latitude) > 90.0):
            raise OpenAtmConfigurationError("latitude must be between -90 and 90 degrees")

        if isinstance(climatology, str) and climatology == "nearest":
            if site is None:
                climatology = nearest_site(float(np.mean(self.latitude)), float(np.mean(self.longitude)))
            else:
                climatology = nearest_site(site.lat, site.lon)
        self.climatology = climatology

        if site is None:
            site = _reference_site(climatology, self.latitude, self.longitude)
        self.site = site

        model = _model(site, self.time, climatology, space_weather, options)
        half_step = 0.5 * (model.alt[-1] - model.alt[-2])  # the model rounds its top to a grid step
        if self.altitude.max() > model.alt[-1] + half_step:
            raise OpenAtmConfigurationError(
                f"altitude {self.altitude.max():g} m is above the model top ({model.alt[-1]:g} m); raise top_km"
            )

        points = np.meshgrid(self.altitude, self.latitude, self.longitude, indexing="ij")
        alt, lat, lon = (values.ravel() for values in points)
        if climatology is not None:
            _warn_if_far(model, lat, lon)

        path = model.trajectory(self.realization)
        self.space_weather = model.sw if self.realization is None else path.realization.space_weather

        state = path.state(np.zeros(alt.size), lat, lon, alt)
        shape = self.altitude.shape + self.latitude.shape + self.longitude.shape
        self._state = AtmState(*(np.asarray(values).reshape(shape)[()] for values in state))

        self.pressure = self._state.pressure
        self.temperature = self._state.temperature
        self.density = self._state.density
        self.speed_of_sound = self._state.speed_of_sound
        self.dynamic_viscosity = self._state.dynamic_viscosity
        self.wind_east = self._state.wind_east
        self.wind_north = self._state.wind_north
        self.wind_up = self._state.wind_up
        self.molar_mass = self._state.molar_mass
        self.specific_heat_ratio = self._state.specific_heat_ratio
        self.specific_humidity = self._state.specific_humidity
        self.mean_free_path = self._state.mean_free_path

    def __repr__(self):
        which = "mean" if self.realization is None else f"realization {self.realization}"
        return f"<Atmosphere {which}, {self.time}Z, shape {np.shape(self.pressure)}>"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _axis(name, values):
    values = np.asarray(values, dtype=float)
    if values.ndim > 1:
        raise OpenAtmConfigurationError(f"{name} must be a number or a 1-D array")
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise OpenAtmConfigurationError(f"{name} must be finite and not empty")
    return values


def _realization_number(realization):
    if realization is None:
        return None
    if isinstance(realization, bool) or int(realization) != realization or realization < 0:
        raise OpenAtmConfigurationError("realization must be None or a nonnegative integer")
    return int(realization)


def _reference_site(climatology, latitude, longitude) -> Site:
    """The climatology's own site, or the middle of the grid at sea level."""
    if climatology is None:
        return Site("grid centre", float(np.mean(latitude)), float(np.mean(longitude)), 0.0)

    site = _climatology_site(climatology if isinstance(climatology, SiteClimatology) else _load_climatology(climatology))
    if site is None:
        raise OpenAtmConfigurationError("this climatology does not say where it is; pass site=Site(...)")
    return site


def _climatology_site(clim) -> Site | None:
    """Where a climatology was measured, if it says."""
    name, lat, lon = (clim.meta.get(key) for key in ("site", "lat", "lon"))
    for site in SITES.values():
        if site.name == name:
            return site
    if lat is None or lon is None:
        return None
    return Site(str(name), float(lat), float(lon), float(clim.alt[0]))


def _warn_if_far(model, lat, lon):
    """Warn if any point is far from where the climatology was measured."""
    source = _climatology_site(model.clim) or model.site
    distance = float(np.max(horizontal_distance(source.lat, source.lon, lat, lon)))
    if distance > CLIMATOLOGY_RANGE_M:
        warnings.warn(
            f"the climatology describes {source.name}, up to {distance / 1e3:.0f} km from the requested points",
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# Model reuse: a climatology is large, so keep the last one for the next call
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_climatology(name) -> SiteClimatology:
    return SiteClimatology.load(name)


def _build_model(site, time, climatology, space_weather, options) -> AtmosphereModel:
    if climatology is not None and not isinstance(climatology, SiteClimatology):
        climatology = _load_climatology(climatology)
    return AtmosphereModel(site, time, climatology=climatology, space_weather=space_weather, **dict(options))


_cached_model = lru_cache(maxsize=2)(_build_model)


def _model(site, time, climatology, space_weather, options) -> AtmosphereModel:
    key = (site, time, climatology, space_weather, tuple(sorted(options.items())))
    try:
        hash(key)
    except TypeError:  # e.g. a SiteClimatology object or a surface observation
        return _build_model(*key)
    return _cached_model(*key)
