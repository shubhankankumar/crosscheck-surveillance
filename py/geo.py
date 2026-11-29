"""WGS-84 geodetic <-> local East-North-Up (ENU) conversion."""
import numpy as np

A = 6378137.0                # WGS-84 semi-major axis (m)
E2 = 6.69437999014e-3        # first eccentricity squared
B = A * np.sqrt(1 - E2)


def lla_to_ecef(lat, lon, alt):
    lat, lon = np.radians(lat), np.radians(lon)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.stack([(n + alt) * np.cos(lat) * np.cos(lon),
                     (n + alt) * np.cos(lat) * np.sin(lon),
                     (n * (1 - E2) + alt) * np.sin(lat)], axis=-1)


def ecef_to_lla(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    lon = np.arctan2(y, x)
    r = np.hypot(x, y)
    ep2 = (A * A - B * B) / (B * B)
    th = np.arctan2(z * A, r * B)  # Bowring's closed form, mm-level for aircraft altitudes
    lat = np.arctan2(z + ep2 * B * np.sin(th) ** 3, r - E2 * A * np.cos(th) ** 3)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    alt = r / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), alt


class LocalFrame:
    """Tangent-plane frame centred on (lat0, lon0, alt0). Earth curvature is kept:
    distant aircraft get lower 'up' values, just as a real radar sees them."""

    def __init__(self, lat0, lon0, alt0=0.0):
        self.origin = lla_to_ecef(lat0, lon0, alt0)
        la, lo = np.radians(lat0), np.radians(lon0)
        self.rot = np.array([[-np.sin(lo), np.cos(lo), 0],
                             [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                             [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])

    def to_enu(self, lat, lon, alt):
        return (lla_to_ecef(lat, lon, alt) - self.origin) @ self.rot.T

    def to_lla(self, enu):
        return ecef_to_lla(np.asarray(enu) @ self.rot + self.origin)
