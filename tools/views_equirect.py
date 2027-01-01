"""Optimal-view masks of every pano back on its 360 deg image: the 6 cube-face masks of p3_views.py (faces/<pano>.npz:
core, core + margin) mapped to the equirect (each equirect pixel -> the cube face its direction falls in -> face pixel).

Picture: bright = this camera's own surface (core), yellow = shared margin, dark = another camera's job; thin lines =
cube-face borders. Also writes the masks as equirect PNGs (core = 255, margin only = 128) for later use.

usage: python tools/views_equirect.py data/T243_9Mjc534HGfP outputs/T243_E/views_surface_reg imgs/T243/E/views_surface_reg/equirect [width]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import lonlat_dir, pixel_lonlat  # noqa: E402
from p3_views import FACES  # noqa: E402


def face_lookup(W, H, size):
    """For every equirect pixel: cube face index, and its column / row in that face (same geometry as view_rays)."""
    x, y = np.meshgrid(np.arange(W), np.arange(H)); lon, lat = pixel_lonlat(x, y, W, H); d = lonlat_dir(lon, lat)
    f = 0.5 * size / np.tan(np.radians(45.0)); best = np.full((H, W), -np.inf); fi = np.zeros((H, W), int)
    col = np.zeros((H, W)); row = np.zeros((H, W))
    for k, (yaw, pitch) in enumerate(FACES.values()):
        yw, pt = np.radians(yaw), np.radians(pitch)
        Rp = np.array([[np.cos(pt), 0, -np.sin(pt)], [0, 1, 0], [np.sin(pt), 0, np.cos(pt)]])
        Ry = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1]])
        c = d @ (Ry @ Rp)                                                # camera coords: (fwd, right, up)
        better = c[..., 0] > best; best = np.where(better, c[..., 0], best); fi = np.where(better, k, fi)
        cs = np.maximum(c[..., 0], 1e-9)
        col = np.where(better, f * c[..., 1] / cs + size / 2 - 0.5, col); row = np.where(better, -f * c[..., 2] / cs + size / 2 - 0.5, row)
    return fi, np.clip(np.round(col).astype(int), 0, size - 1), np.clip(np.round(row).astype(int), 0, size - 1)


def main(cap_dir, vdir, out, width=2048):
    cap = load_capture(cap_dir); vdir, out = Path(vdir), Path(out); out.mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(exist_ok=True)
    W, H = int(width), int(width) // 2; by_idx = {p.index: p for p in cap.panos}; lut = None
    for fz in sorted((vdir / "faces").glob("*.npz")):
        z = np.load(fz); core, marg = z["core"], z["core_margin"]; size = core.shape[1]
        if lut is None:
            lut = face_lookup(W, H, size); fi, cc, rr = lut
            border = np.zeros((H, W), bool); border[:, 1:] |= fi[:, 1:] != fi[:, :-1]; border[1:] |= fi[1:] != fi[:-1]
        p = by_idx[int(fz.stem.split("_")[0])]
        C = core[fi, rr, cc]; M = marg[fi, rr, cc]
        img = cv2.resize(cv2.imread(str(p.image)), (W, H), interpolation=cv2.INTER_AREA); ov = img.copy()
        ov[~M] = (ov[~M] * 0.3).astype(np.uint8); band = M & ~C
        ov[band] = (0.5 * ov[band] + 0.5 * np.array([0, 200, 255])).astype(np.uint8); ov[border] = (255, 255, 255)
        cv2.putText(ov, f"#{p.index} {p.room}: own surface {100 * C.mean():.0f} % of the pano, + margin {100 * (M & ~C).mean():.0f} %; white lines = cube faces",
                    (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"{p.index:02d}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 82])
        cv2.imwrite(str(out / "masks" / f"{p.index:02d}_{p.sweep_id}.png"), np.where(C, 255, np.where(M, 128, 0)).astype(np.uint8))
    print(f"{len(list(out.glob('*.jpg')))} panos written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
