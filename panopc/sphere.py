"""Equirectangular pixel <-> world ray, in the Model API frame (z up, metres).

Panoramas were rendered facing a fixed world HEADING, but each still carries
its scan's tilt (verified in Phase 1 on T243 against camera positions). So:

  pano dir d  -> world dir:  tilt @ d,   tilt = R_quat @ Rz(heading(R_quat))^T
  pano dir -> pixel:  lon = lon_sign * atan2(y, x) + lon0,  lat = asin(z) + lat0
                      col = lon / 2pi * W - 0.5,  row = (0.5 - lat / pi) * H - 0.5

`lon_sign = -1`: the image is mirrored relative to the (right-handed) world.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np


@dataclasses.dataclass(frozen=True)
class Convention:
    lon_sign: int = 1
    lon0_deg: float = 270.0
    lat0_deg: float = -0.703

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


#: From lens-qaqc-plumbline-runner (fitted against Matterport skybox faces,
#: not against positions). Wrong for positions: mirrored, and assumes no tilt.
PRIOR = Convention()

#: Phase 1 starting point on T243 (before fine-tuning lon0 / lat0).
MIRRORED = Convention(lon_sign=-1, lon0_deg=270.0, lat0_deg=-0.703)


def pixel_lonlat(x, y, width: int, height: int):
    """Convention-free sphere coordinates of a pixel (radians)."""
    lon = (np.asarray(x, float) + 0.5) / width * 2 * np.pi
    lat = (0.5 - (np.asarray(y, float) + 0.5) / height) * np.pi
    return lon, lat


def lonlat_pixel(lon, lat, width: int, height: int):
    x = (np.asarray(lon) / (2 * np.pi)) % 1.0 * width - 0.5
    y = (0.5 - np.asarray(lat) / np.pi) * height - 0.5
    return x, y


def lonlat_dir(lon, lat) -> np.ndarray:
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def pixel_to_ray(x, y, width: int, height: int, conv: Convention,
                 tilt: np.ndarray | None = None) -> np.ndarray:
    """Equirect pixel -> unit world direction (N, 3). `tilt`: the pano's
    3x3 tilt (see module doc); None leaves the ray in the pano frame."""
    lon, lat = pixel_lonlat(x, y, width, height)
    theta = conv.lon_sign * (lon - np.radians(conv.lon0_deg))
    phi = lat - np.radians(conv.lat0_deg)
    d = lonlat_dir(theta, phi)
    return d if tilt is None else d @ tilt.T


def ray_to_pixel(d: np.ndarray, width: int, height: int, conv: Convention,
                 tilt: np.ndarray | None = None):
    """World direction -> equirect pixel (inverse of `pixel_to_ray`)."""
    if tilt is not None:
        d = d @ tilt
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    lon = conv.lon_sign * np.arctan2(d[..., 1], d[..., 0]) + np.radians(conv.lon0_deg)
    lat = np.arcsin(np.clip(d[..., 2], -1, 1)) + np.radians(conv.lat0_deg)
    return lonlat_pixel(lon, lat, width, height)


# ---------------------------------------------------------------------------
# perspective views (convention-free: defined on the pixel sphere)
# ---------------------------------------------------------------------------

def view_rays(yaw_deg: float, pitch_deg: float, fov_deg: float, size: int) -> np.ndarray:
    """Unit rays (size, size, 3) of a pinhole view, in pixel-sphere coords
    (x: lon 0, y: lon 90deg, z: up). Image right = increasing lon."""
    f = 0.5 * size / np.tan(np.radians(fov_deg) / 2)
    t = np.arange(size) + 0.5 - size / 2
    u, v = np.meshgrid(t, t)
    cam = np.stack([np.full_like(u, f), u, -v], axis=-1)  # fwd, right(+lon), up
    cam /= np.linalg.norm(cam, axis=-1, keepdims=True)
    yw, pt = np.radians(yaw_deg), np.radians(pitch_deg)
    Rp = np.array([[np.cos(pt), 0, -np.sin(pt)], [0, 1, 0], [np.sin(pt), 0, np.cos(pt)]])
    Ry = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1]])
    return cam @ (Ry @ Rp).T


def render_view(eq: np.ndarray, rays: np.ndarray):
    """Sample an equirect image along pixel-sphere rays. Returns image and the
    equirect (x, y) of every view pixel."""
    h, w = eq.shape[:2]
    lon = np.arctan2(rays[..., 1], rays[..., 0])
    lat = np.arcsin(np.clip(rays[..., 2], -1, 1))
    x, y = lonlat_pixel(lon, lat, w, h)
    pad = 8
    eqp = np.concatenate([eq[:, -pad:], eq, eq[:, :pad]], axis=1)
    img = cv2.remap(eqp, (x + pad).astype(np.float32), y.astype(np.float32),
                    cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return img, x.astype(np.float32), y.astype(np.float32)
