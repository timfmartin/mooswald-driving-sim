"""From the scene's metres to latitude and longitude.

The scene uses the map grid of the open geodata, ETRS89 / UTM zone 32N (EPSG:25832), moved to a point in Mooswald:
x = east - 412000, z = 5319000 - north, y = height above sea level - 240.
"""
from math import atan, atan2, cos, cosh, degrees, pi, radians, sin, sinh, sqrt

EAST, NORTH, HEIGHT = 412000.0, 5319000.0, 240.0
A, F = 6378137.0, 1 / 298.257222101  # GRS80
K0, LON0 = 0.9996, radians(9.0)
_n = F / (2 - F)
_R = A / (1 + _n) * (1 + _n**2 / 4 + _n**4 / 64)
_B = (_n / 2 - 2 * _n**2 / 3 + 37 * _n**3 / 96, _n**2 / 48 + _n**3 / 15, 17 * _n**3 / 480)
_D = (2 * _n - 2 * _n**2 / 3 - 2 * _n**3, 7 * _n**2 / 3 - 8 * _n**3 / 5, 56 * _n**3 / 15)


def to_wgs84(x: float, z: float) -> tuple[float, float, float]:
  """Latitude and longitude in degrees, and by how many degrees true north lies left (+) of the map's north (Krueger series)."""
  xi, eta = (NORTH - z) / (K0 * _R), (EAST + x - 500000.0) / (K0 * _R)
  xi1 = xi - sum(b * sin(2 * j * xi) * cosh(2 * j * eta) for j, b in enumerate(_B, 1))
  eta1 = eta - sum(b * cos(2 * j * xi) * sinh(2 * j * eta) for j, b in enumerate(_B, 1))
  chi = atan2(sin(xi1), sqrt(sinh(eta1)**2 + cos(xi1)**2))
  lat = chi + sum(d * sin(2 * j * chi) for j, d in enumerate(_D, 1))
  dlon = atan2(sinh(eta1), cos(xi1))
  return degrees(lat), degrees(LON0 + dlon), degrees(atan(sinh(eta1) / cos(xi1) * sin(lat)))


def bearing(yaw: float, convergence: float) -> float:
  """Compass bearing in degrees, 0 to 360. In the scene a car with heading `yaw` points to (sin yaw, cos yaw) in (east, south)."""
  return (degrees(pi - yaw) + convergence) % 360.0
