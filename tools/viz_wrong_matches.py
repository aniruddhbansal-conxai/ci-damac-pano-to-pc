"""Show 'wrong match' anchors (evaluation only): keypoint A1 in pano A, its matched keypoint B1 in pano B,
and C1 = where the raycast truth point of A1 lands in pano B. If B1 and C1 are on different features the
match is wrong; if on the same feature the raycast mesh (simplified) is off.

Each row: [A around A1 (yellow)] [B around B1 (red, matched)] [B around C1 (green, true spot)]; one crop
when B1 and C1 are close. Crops from the full-resolution equirect, 2x.

usage: python tools/viz_wrong_matches.py data/T243_9Mjc534HGfP outputs/T243_B runs/B/analysis imgs/T243/B [n] [class]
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

W0, H0 = 4096, 2048
R = 70          # crop half-size in keypoint pixels


def crop(img, x, y, marks):
    h, w = img.shape[:2]; sx, sy = w / W0, h / H0
    cx, cy = int(x * sx), int(np.clip(y * sy, R, h - R))
    c = np.roll(img, w // 2 - cx, 1)[cy - R:cy + R, w // 2 - R:w // 2 + R].copy()
    c = cv2.resize(c, (4 * R, 4 * R), interpolation=cv2.INTER_CUBIC)
    for mx, my, col in marks:
        dx = ((mx * sx - cx + w / 2) % w - w / 2); dy = my * sy - cy
        px, py = int(2 * R + 2 * dx), int(2 * R + 2 * dy)
        if 0 <= px < 4 * R and 0 <= py < 4 * R:
            cv2.circle(c, (px, py), 9, col, 2); cv2.circle(c, (px, py), 2, col, -1)
    return c


def label(im, t, t2=""):
    im = np.ascontiguousarray(np.pad(im, ((40, 0), (0, 0), (0, 0))))
    cv2.putText(im, t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(im, t2, (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return im


def main(cap_dir, out_root, ana_dir, img_dir, n=12, cls=1):
    cap = load_capture(cap_dir); out_root = Path(out_root); P = cap.panos
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    sp = np.load(out_root / "phase2/sparse.npz")
    df = pd.read_csv(Path(ana_dir) / "anchor_errors.csv")
    df["miss_cm"] = 100 * np.radians(df.res_max / (W0 / 360)) * df.dist
    sel = df[(df.abs_rel >= 0.02) & (df.miss_cm > 10) & (df.seg == int(cls)) & (df.dist > 1) & (df.dist < 4)]
    sel = sel.sample(min(int(n), len(sel)), random_state=1).sort_values("pano")
    op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
    imgs = {}
    def im(j):
        if j not in imgs:
            imgs[j] = cv2.imread(str(P[j].image))
        return imgs[j]
    rows = []
    for _, r in sel.iterrows():
        o = int(r.o); ia = int(op[o]); pa = P[ia]
        ra = pixel_to_ray(ox[o:o + 1, 0], ox[o:o + 1, 1], W0, H0, conv, pa.tilt)[0]
        T = pa.center + r.dist * ra                                       # raycast truth point
        others = np.where((opt == opt[o]) & (op != ia))[0]
        best = None
        for b in others:
            pb = P[op[b]]; v = T - pb.center; v /= np.linalg.norm(v)
            cx, cy = ray_to_pixel(v[None], W0, H0, conv, pb.tilt)
            rb = pixel_to_ray(ox[b:b + 1, 0], ox[b:b + 1, 1], W0, H0, conv, pb.tilt)[0]
            ang = np.degrees(np.arccos(np.clip(rb @ v, -1, 1)))
            if best is None or ang > best[0]:
                best = (ang, b, float(cx[0]), float(cy[0]))
        ang, b, cx, cy = best; jb = int(op[b])
        X = sp["xyz"][opt[o]]
        t1 = f"A #{pa.index} {pa.room[:14]}  A1"
        a = label(crop(im(ia), ox[o, 0], ox[o, 1], [(ox[o, 0], ox[o, 1], (0, 255, 255))]), t1,
                  f"truth {r.dist:.2f} m, anchor {np.linalg.norm(X - pa.center):.2f} m, {int(r.n_panos)} views")
        close = abs(((ox[b, 0] - cx + W0 / 2) % W0) - W0 / 2) < R * 0.8 and abs(ox[b, 1] - cy) < R * 0.8
        mk = [(ox[b, 0], ox[b, 1], (0, 0, 255)), (cx, cy, (0, 255, 0))]
        if close:
            mx = cx + (((ox[b, 0] - cx + W0 / 2) % W0) - W0 / 2) / 2
            bb = label(crop(im(jb), mx, (ox[b, 1] + cy) / 2, mk), f"B #{P[jb].index}: B1 matched (red), C1 true (green)",
                       f"apart {ang * W0 / 360:.0f} px = {r.miss_cm:.0f} cm")
            cc = np.zeros_like(bb)
        else:
            bb = label(crop(im(jb), ox[b, 0], ox[b, 1], mk), f"B #{P[jb].index}: B1 matched (red)", f"apart {ang * W0 / 360:.0f} px = {r.miss_cm:.0f} cm")
            cc = label(crop(im(jb), cx, cy, mk), f"B #{P[jb].index}: C1 true spot (green)", "")
        rows.append(np.hstack([a, np.full((a.shape[0], 6, 3), 255, np.uint8), bb, np.full((a.shape[0], 6, 3), 255, np.uint8), cc]))
    out = Path(img_dir) / f"18_wrong_matches_cls{cls}.jpg"
    cv2.imwrite(str(out), np.vstack([np.vstack([r_, np.full((6, r_.shape[1], 3), 255, np.uint8)]) for r_ in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:5], *sys.argv[5:7])
