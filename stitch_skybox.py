#!/usr/bin/env python3
"""Stitch a Matterport skybox (6 cube faces from the Model API) into an equirectangular panorama.

Face layout (checked by edge continuity on T242):
    skybox0 = up, skybox1..4 = sides going clockwise (left to right in the panorama), skybox5 = down.
    Faces are used as stored: top/bottom need no rotation or flip in the frame below.

Output: equirect with skybox1's centre at the image centre, longitude increasing to the right,
latitude +90° at the top row. Pixel (col, row) -> lon = (col + 0.5) / W * 360° - 180°,
lat = 90° - (row + 0.5) / H * 180°.

Usage:
    python stitch_skybox.py <dir with skybox0..5.jpg> <out.jpg> [--width 8192]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def equirect_maps(width, face_size):
    """Face index and pixel coordinates (x, y) in that face for every equirect pixel."""
    h = width // 2
    lon = ((np.arange(width) + 0.5) / width * 2 - 1) * np.pi
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    # Camera frame: x right, y up, z forward (= centre of skybox1)
    d = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    ax = np.abs(d)
    face = np.empty(lon.shape, np.int8)
    u = np.empty(lon.shape)  # face coordinates in [-1, 1]: u to the right, v downwards
    v = np.empty(lon.shape)

    def put(mask, f, uu, vv):
        face[mask], u[mask], v[mask] = f, uu[mask], vv[mask]

    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    side = (ax[..., 1] < ax[..., 0]) | (ax[..., 1] < ax[..., 2])
    # Sides: forward axes z, x, -z, -x for skybox1..4
    put(side & (ax[..., 2] >= ax[..., 0]) & (z > 0), 1, x / z, -y / z)
    put(side & (ax[..., 0] > ax[..., 2]) & (x > 0), 2, -z / x, -y / x)
    put(side & (ax[..., 2] >= ax[..., 0]) & (z <= 0), 3, x / z, y / z)
    put(side & (ax[..., 0] > ax[..., 2]) & (x <= 0), 4, -z / x, y / x)
    # Up: looking up, skybox1 at the image bottom. Down: skybox1 at the image top
    put(~side & (y > 0), 0, x / y, z / y)
    put(~side & (y <= 0), 5, -x / y, z / y)
    px = (u + 1) / 2 * face_size - 0.5
    py = (v + 1) / 2 * face_size - 0.5
    return face, px.astype(np.float32), py.astype(np.float32)


def stitch(faces, width):
    """faces: list of 6 HxWx3 arrays (skybox0..5). Returns the equirect image."""
    n = faces[0].shape[0]
    face, px, py = equirect_maps(width, n)
    out = np.zeros(face.shape + (3,), faces[0].dtype)
    # Pad each face by one pixel from its neighbours' edges would be exact; border replicate is
    # within half a pixel at the seams, which is enough here
    for i, img in enumerate(faces):
        m = face == i
        sampled = cv2.remap(img, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[m] = sampled[m]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("face_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=8192, help="equirect width; 4x the face size keeps full detail")
    args = ap.parse_args()
    faces = [cv2.imread(str(args.face_dir / f"skybox{i}.jpg")) for i in range(6)]
    cv2.imwrite(str(args.out), stitch(faces, args.width), [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    main()
