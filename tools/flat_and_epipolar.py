"""(1) Anchors left on flat surfaces after the contrast mask; (2) wrong matches on edges parallel to the
epipolar line (aperture problem), per variant (evaluation only: truth from raycasts).

(1) per raycast pano and surface class (wall / ceiling / floor): anchors, and share of the class's pixels
    within 10 deg of an anchor.
(2) per matched pair of a truth-checked anchor: structure tensor at the keypoint in pano B (9x9 window,
    1920 px): coherence (0 blob/noise .. 1 straight edge) and the angle between the edge direction and
    the epipolar line through it (direction along which A's ray moves in B). Wrong-match rate (> 10 cm)
    for: edge aligned with the epipolar line (coherence > 0.7, angle < 20 deg) / edge crossing it / no edge.

usage: python tools/flat_and_epipolar.py data/T243_9Mjc534HGfP runs/seg/T243 runs/A/raycast runs/Cv2/flat_epipolar.json v0 mask2 ...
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

W0, H0, w, h = 4096, 2048, 1920, 960
CLS = {"wall": (1,), "ceiling": (3,), "floor": (2, 8)}


def main(cap_dir, seg_dir, rc_dir, out_json, names):
    cap = load_capture(cap_dir); P = cap.panos; cen = np.stack([p.center for p in P])
    rcs = {f.stem for f in Path(rc_dir).glob("*.npz")}
    conv = Convention(**json.loads((ROOT / "outputs/T243/phase1/calibration.json").read_text())["calibrated"]["convention"])
    lat = 90 - (np.arange(h // 2) + 0.5) * 180 / (h // 2)
    st_cache = {}
    def tensor(j):
        if j not in st_cache:
            g = cv2.cvtColor(cv2.resize(cv2.imread(str(P[j].image)), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
            a, b, c = cv2.blur(gx * gx, (9, 9)), cv2.blur(gx * gy, (9, 9)), cv2.blur(gy * gy, (9, 9))
            tr = a + c; dt = np.sqrt((a - c) ** 2 + 4 * b * b)
            coh = dt / np.maximum(tr, 1e-6)
            ang = 0.5 * np.arctan2(2 * b, a - c)           # dominant gradient direction; edge runs perpendicular
            st_cache[j] = (coh.astype(np.float32), ang.astype(np.float32))
        return st_cache[j]
    res = {}
    for nm in names:
        sp = np.load(ROOT / f"outputs/T243_Cv2/{nm}/phase2/sparse.npz")
        op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
        # (1) flat surfaces
        flat = {k: {"anchors": 0, "cov": []} for k in CLS}
        for j, p in enumerate(P):
            if p.sweep_id not in rcs:
                continue
            seg = cv2.resize(np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"], (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            k = op == j; ax = np.clip((ox[k, 0] * (w // 2) / W0).astype(int), 0, w // 2 - 1); ay = np.clip((ox[k, 1] * (h // 2) / H0).astype(int), 0, h // 2 - 1)
            img = np.full((h // 2, w // 2), 255, np.uint8); img[ay, ax] = 0
            d = cv2.distanceTransform(np.hstack([img] * 3), cv2.DIST_L2, 5)[:, w // 2:w] * 180.0 / (h // 2)
            for c, ids in CLS.items():
                m = np.isin(seg, ids) & (lat[:, None] > -65)
                flat[c]["anchors"] += int(np.isin(seg[ay, ax], ids).sum())
                if m.sum() > 500:
                    flat[c]["cov"].append(float((d[m] < 10).mean()))
        row = {"flat": {c: {"anchors_seen_22_panos": v["anchors"], "coverage_10deg_pct": round(100 * float(np.mean(v["cov"])), 1)} for c, v in flat.items()}}
        # (2) epipolar-aligned edges
        df = pd.read_csv(ROOT / f"runs/Cv2/{nm}/anchor_errors.csv")
        recs = []
        for _, r in df.iterrows():
            o = int(r.o); ia = int(op[o]); pa = P[ia]
            ra = pixel_to_ray(ox[o:o + 1, 0], ox[o:o + 1, 1], W0, H0, conv, pa.tilt)[0]
            T = pa.center + r.dist * ra; T2 = pa.center + r.dist * 1.05 * ra
            for b in np.where((opt == opt[o]) & (op != ia))[0]:
                jb = int(op[b]); pb = P[jb]
                v1, v2 = T - pb.center, T2 - pb.center
                x1, y1 = ray_to_pixel((v1 / np.linalg.norm(v1))[None], w, h, conv, pb.tilt)
                x2, y2 = ray_to_pixel((v2 / np.linalg.norm(v2))[None], w, h, conv, pb.tilt)
                ex, ey = ((x2 - x1 + w / 2) % w - w / 2)[0], (y2 - y1)[0]
                if np.hypot(ex, ey) < 1e-3:
                    continue
                rb = pixel_to_ray(ox[b:b + 1, 0], ox[b:b + 1, 1], W0, H0, conv, pb.tilt)[0]
                miss = 100 * np.arccos(np.clip(rb @ (v1 / np.linalg.norm(v1)), -1, 1)) * np.linalg.norm(v1)
                xb, yb = int(ox[b, 0] * w / W0) % w, int(np.clip(ox[b, 1] * h / H0, 0, h - 1))
                coh, ang = tensor(jb); edge_dir = ang[yb, xb] + np.pi / 2
                d_ang = np.degrees(abs(((edge_dir - np.arctan2(ey, ex)) + np.pi / 2) % np.pi - np.pi / 2))
                recs.append((coh[yb, xb], d_ang, miss))
        e = pd.DataFrame(recs, columns=["coh", "ang", "miss"]); e["wrong"] = e.miss > 10
        cats = {"edge along epipolar (coh>0.7, <20 deg)": (e.coh > 0.7) & (e.ang < 20), "edge across epipolar (coh>0.7, >=20 deg)": (e.coh > 0.7) & (e.ang >= 20),
                "no clear edge (coh<=0.7)": e.coh <= 0.7}
        row["pairs"] = {k: {"share_pct": round(100 * float(m.mean()), 1), "wrong_pct": round(100 * float(e[m].wrong.mean()), 1),
                            "share_of_all_wrong_pct": round(100 * float((e.wrong & m).sum()) / max(int(e.wrong.sum()), 1), 1)} for k, m in cats.items()}
        row["pairs_total"] = int(len(e)); row["pairs_wrong_pct"] = round(100 * float(e.wrong.mean()), 1)
        res[nm] = row; print(nm, json.dumps(row))
    Path(out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5], sys.argv[5:])
