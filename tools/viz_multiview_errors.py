"""Anchors seen in 3+ panos that are still off (evaluation only): every view of the point side by side.
Red = the keypoint, green = where the raycast truth point lands, magenta = where the triangulated anchor lands.
The pano with the truth is marked (A). Crops from the full-resolution equirect, 2x.

usage: python tools/viz_multiview_errors.py data/T243_9Mjc534HGfP outputs/T243_B runs/B/analysis imgs/T243/B [n] [seed]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402

W0, H0, R, MAXV = 4096, 2048, 90, 5


def main(cap_dir, out_root, ana_dir, img_dir, n=10, seed=0):
    cap = load_capture(cap_dir); out_root = Path(out_root); P = cap.panos
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    sp = np.load(out_root / "phase2/sparse.npz"); op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
    df = pd.read_csv(Path(ana_dir) / "anchor_errors.csv")
    sel = df[(df.n_panos >= 3) & (df.abs_rel >= 0.04) & (df.err.abs() > 0.05) & (df.dist < 5)].drop_duplicates("pt")
    sel = sel.sample(min(int(n), len(sel)), random_state=int(seed)).sort_values("pano")
    imgs = {}
    rows = []
    for _, r in sel.iterrows():
        o = int(r.o); ia = int(op[o]); pa = P[ia]; pt = opt[o]
        ra = pixel_to_ray(ox[o:o + 1, 0], ox[o:o + 1, 1], W0, H0, conv, pa.tilt)[0]
        T = pa.center + r.dist * ra; X = sp["xyz"][pt].astype(float)
        obs = np.where(opt == pt)[0]
        _, first = np.unique(op[obs], return_index=True); obs = obs[first][:MAXV]       # one per pano
        tiles = []
        for b in obs:
            j = int(op[b]); pb = P[j]
            if j not in imgs:
                imgs[j] = cv2.imread(str(pb.image))
            img = imgs[j]; hh, ww = img.shape[:2]; s = ww / W0
            cx0, cy0 = int(ox[b, 0] * s), int(np.clip(ox[b, 1] * s, R, hh - R))
            c = np.roll(img, ww // 2 - cx0, 1)[cy0 - R:cy0 + R, ww // 2 - R:ww // 2 + R].copy()
            c = cv2.resize(c, (4 * R, 4 * R), interpolation=cv2.INTER_CUBIC)
            def mark(x, y, col, rad):
                dx = ((x * s - cx0 + ww / 2) % ww - ww / 2); dy = y * s - cy0
                px, py = int(2 * R + 2 * dx), int(2 * R + 2 * dy)
                if 0 <= px < 4 * R and 0 <= py < 4 * R:
                    cv2.circle(c, (px, py), rad, col, 2)
                else:
                    cv2.putText(c, "truth outside crop" if col == (0, 255, 0) else "", (6, 4 * R - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            for Q, col, rad in ((T, (0, 255, 0), 13), (X, (255, 0, 255), 8)):
                v = Q - pb.center; v /= np.linalg.norm(v); cx, cy = ray_to_pixel(v[None], W0, H0, conv, pb.tilt); mark(cx[0], cy[0], col, rad)
            mark(ox[b, 0], ox[b, 1], (0, 0, 255), 4)
            c = np.ascontiguousarray(np.pad(c, ((22, 0), (0, 4), (0, 0)), constant_values=255))
            c[:22] = 0
            cv2.putText(c, f"#{pb.index}{' (A)' if j == ia else ''} {np.linalg.norm(T - pb.center):.2f} m", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(c)
        while len(tiles) < MAXV:
            tiles.append(np.zeros_like(tiles[0]))
        head = np.zeros((26, tiles[0].shape[1] * MAXV, 3), np.uint8)
        cv2.putText(head, f"#{pa.index} {pa.room}: truth {r.dist:.2f} m, anchor {np.linalg.norm(X - pa.center):.2f} m "
                          f"({100 * r.rel:+.0f}%), {int(r.n_panos)} views, context {r.ctx}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.vstack([head, np.hstack(tiles), np.full((6, tiles[0].shape[1] * MAXV, 3), 255, np.uint8)]))
    out = Path(img_dir) / "19_multiview_errors.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(out, len(sel))


if __name__ == "__main__":
    main(*sys.argv[1:5], *sys.argv[5:7])
