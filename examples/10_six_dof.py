"""Using openatm in a 6-DOF: build the atmosphere and wind once, then look them up in flight."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from openatm import Atmosphere

# Before flight: the closest launch site's data is found from the latitude and longitude
time = "2027-05-27T15:00Z"                              # UTC
altitude = np.arange(0.0, 150_001.0, 100.0)             # m MSL
latitude = np.array([40.2, 40.87, 41.5])                # deg
longitude = np.array([-120.0, -119.11, -118.2])         # deg

# The same realization for both is one consistent day. A Monte Carlo can also draw them
# separately, as here. Leave realization out for the mean.
A = Atmosphere(altitude, latitude, longitude, time, realization=7)
W = Atmosphere(altitude, latitude, longitude, time, realization=12)

grid = (altitude, latitude, longitude)
atmosphere = RegularGridInterpolator(
    grid, np.stack([A.pressure, A.temperature, A.density, A.speed_of_sound, A.dynamic_viscosity], axis=-1)
)
wind = RegularGridInterpolator(grid, np.stack([W.wind_east, W.wind_north, W.wind_up], axis=-1))

# In flight: look them up at the vehicle's position, at every step
position = (12_000.0, 40.88, -119.10)                   # altitude, latitude, longitude
velocity = np.array([50.0, 10.0, 600.0])                # east, north, up [m/s]
length = 0.3                                            # m, for the Reynolds number

pressure, temperature, density, speed_of_sound, viscosity = atmosphere(position)
airspeed = np.linalg.norm(velocity - wind(position))

print("Data set:", A.climatology)
print(f"Mach number: {airspeed / speed_of_sound:.3f}")
print(f"Dynamic pressure: {0.5 * density * airspeed**2:.0f} Pa")
print(f"Reynolds number: {density * airspeed * length / viscosity:.3g}")
