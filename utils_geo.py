# utils_geo.py
import math
from dataclasses import dataclass

R_EARTH = 6378137.0  # meters

@dataclass
class LocalFrame:
    lat0: float
    lon0: float
    alt0: float

    @property
    def cos_lat0(self):
        return math.cos(math.radians(self.lat0))

def llh_to_local_m(lat: float, lon: float, alt: float, frame: LocalFrame):
    dlat = math.radians(lat - frame.lat0)
    dlon = math.radians(lon - frame.lon0)
    y_north = dlat * R_EARTH
    x_east = dlon * R_EARTH * frame.cos_lat0
    z_up = alt - frame.alt0
    return x_east, y_north, z_up

def local_m_to_llh(x_east: float, y_north: float, z_up: float, frame: LocalFrame):
    dlat = y_north / R_EARTH
    dlon = x_east / (R_EARTH * frame.cos_lat0 + 1e-12)
    lat = frame.lat0 + math.degrees(dlat)
    lon = frame.lon0 + math.degrees(dlon)
    alt = frame.alt0 + z_up
    return lat, lon, alt
