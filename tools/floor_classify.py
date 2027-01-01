"""Which pixels show floor / ceiling? Heuristic from surface orientation only (no semantics).

Surface normals come from the SHAPE of the mono depth map (cross product of neighbouring 3D points),
so they do not depend on the metric scale and little on lighting. Rules:
  floor   : ray looks down (lat < -5 deg) and normal within ANGLE of straight up
  ceiling : ray looks up   (lat > +5 deg) and normal within ANGLE of straight down
Truth for floor (6 raycast panos): Matterport hit within 3 cm of the camera's floor height.
Also checks anchors that land on predicted floor pixels.

usage: python tools/floor_classify.py data/T243_9Mjc534HGfP outputs/T243 runs/A/analysis imgs/T243 [angle_deg]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402


def normals(D, rays, step=3):
    X = D[..., None] * rays
    du = np.roll(X, -step, axis=1) - np.roll(X, step, axis=1)
    dv = np.zeros_like(X); dv[step:-step] = X[2 * step:] - X[:-2 * step]
    n = np.cross(du, dv); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    n *= -np.sign((n * rays).sum(-1, keepdims=True))          # face the camera
    return n


def main(cap_dir, out_root, ana_dir, img_dir, angle=15.0):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp = np.load(out_root / "phase2/sparse.npz")
    cz = np.cos(np.radians(angle)); res = {}
    for f in sorted((out_root / "raycast").glob("*.npz")):
        p = next(q for q in cap.panos if q.sweep_id == f.stem); pi = cap.panos.index(p)
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        h, w = D.shape; n = normals(D, rays)
        lat = (0.5 - (np.arange(h)[:, None] + 0.5) / h) * 180 * np.ones((1, w))
        floor = (lat < -5) & (n[..., 2] > cz) & (lat > P2.NADIR_DEG)
        ceil = (lat > 5) & (n[..., 2] < -cz)
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt)
        xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = lat[yi, xi] > P2.NADIR_DEG
        truth_floor = np.abs(hits[:, 2] - p.floor_point[2]) < 0.03
        pred = floor[yi, xi]
        tp = (pred & truth_floor & ok).sum(); fp = (pred & ~truth_floor & ok).sum(); fn = (~pred & truth_floor & ok).sum()
        # anchors on predicted floor pixels: height above the floor point
        k = np.where(sp["obs_pano"] == pi)[0]; ax, ay = sp["obs_xy"][k, 0] * w / 4096, sp["obs_xy"][k, 1] * h / 2048
        on = floor[np.clip(ay.astype(int), 0, h - 1), np.clip(ax.astype(int), 0, w - 1)]
        dz = sp["xyz"][sp["obs_point"][k][on], 2] - p.floor_point[2]
        # ceiling height implied by predicted ceiling pixels (raycast), spread = plausibility
        cz_hits = hits[ceil[yi, xi] & (dr < 8), 2] - p.floor_point[2]
        res[f"#{p.index} {p.room}"] = {
            "floor_precision_pct": round(100 * tp / max(tp + fp, 1), 1), "floor_recall_pct": round(100 * tp / max(tp + fn, 1), 1),
            "anchors_on_pred_floor": int(on.sum()), "their_height_abs_cm_median": round(float(np.median(np.abs(dz))) * 100, 1) if len(dz) else None,
            "their_height_within_5cm_pct": round(100 * float((np.abs(dz) < 0.05).mean()), 1) if len(dz) else None,
            "pred_ceiling_pixels_pct": round(100 * float(ceil.mean()), 1),
            "raycast_height_of_pred_ceiling_m": {"median": round(float(np.median(cz_hits)), 2), "p10": round(float(np.percentile(cz_hits, 10)), 2),
                                                 "p90": round(float(np.percentile(cz_hits, 90)), 2)} if len(cz_hits) > 50 else None}
        if p.index in (20, 50):
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA); ov = img.copy()
            ov[floor] = (60, 200, 60); ov[ceil] = (255, 120, 40)
            wrong = np.zeros((h, w), bool); wrong[yi[pred & ~truth_floor & ok], xi[pred & ~truth_floor & ok]] = True
            ov[cv2.dilate(wrong.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
            a = cv2.addWeighted(img, 0.45, ov, 0.55, 0)
            cv2.rectangle(a, (0, 0), (1180, 40), (0, 0, 0), -1)
            cv2.putText(a, f"#{p.index}: green = floor (normal up), orange = ceiling (normal down), red = predicted floor but raycast says not floor",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imwrite(str(Path(img_dir) / f"7_floor_ceiling_{p.index}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 85])
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / f"floor_classify_{int(angle)}deg.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], float(a[4]) if len(a) > 4 else 15.0)
