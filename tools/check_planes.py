"""Do flat components help the depth-to-distance step? Check on a run's metric depth (raycasts only score).

1. Flat components per pano: OneFormer class (wall / floor / ceiling) x normal direction (walls: 10-deg
   azimuth bins; floor up; ceiling down), connected, >= MIN_PIX of the image. Plane fitted to our own 3D
   points; components whose points stray from the plane (median > FLAT of the distance) count as curved.
2. Inside each component: raycast error spread (is part of a flat surface right and part wrong?).
3. Plane from anchors: orientation from our depth (mean normal), position = median of n . X over the
   anchors seen in this pano inside the component (>= MIN_ANCHORS). Every pixel gets the plane depth;
   raycast error before vs after.

usage: python tools/check_planes.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast runs/B/analysis imgs/T243 [show idx ...]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import normals  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

MIN_PIX, FLAT, MIN_ANCHORS = 0.003, 0.015, 15
import os
GATE = os.environ.get("GATE") == "1"; GATE_MAD, GATE_DIS = 0.03, 0.05   # apply only if anchors agree within 3 cm and depth disagrees > 5 %
rng = np.random.default_rng(0)


def flat_components(seg, n, valid):
    h, w = seg.shape
    az = (np.degrees(np.arctan2(n[..., 1], n[..., 0])) + 360) % 360
    key = np.full((h, w), -1, int)
    wall = (seg == 1) & (np.abs(n[..., 2]) < 0.3)
    key[wall] = (az[wall] // 10).astype(int)                     # wall bins 0..35
    key[(seg == 2) & (n[..., 2] > 0.85)] = 100
    key[(seg == 3) & (n[..., 2] < -0.85)] = 101
    key[~valid] = -1
    comps = []
    for k in np.unique(key[key >= 0]):
        lab, m = label(key == k, structure=np.ones((3, 3)))
        for c in range(1, m + 1):
            mask = lab == c
            if mask.mean() >= MIN_PIX:
                comps.append((("wall" if k < 100 else "floor" if k == 100 else "ceiling"), mask))
    return comps


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir, img_dir, show):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp = np.load(out_root / "phase2/sparse.npz")
    comps_all, before, after, cls_ba = [], [], [], {}
    tiles = []
    for f in sorted(Path(rc_dir).glob("*.npz"), key=lambda f: next(q.index for q in cap.panos if q.sweep_id == f.stem)):
        p = next(q for q in cap.panos if q.sweep_id == f.stem); pi = cap.panos.index(p)
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        h, w = D.shape; n = normals(D, rays)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        k = np.where(sp["obs_pano"] == pi)[0]
        ax = np.clip((sp["obs_xy"][k, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((sp["obs_xy"][k, 1] * h / 2048).astype(int), 0, h - 1)
        AX = sp["xyz"][sp["obs_point"][k]].astype(float)
        Dnew = D.copy(); planed = np.zeros((h, w), bool)
        for cls, m in flat_components(seg, n, valid):
            X = p.center + D[m][:, None] * rays[m]
            c0 = X.mean(0); _, _, vt = np.linalg.svd(X - c0, full_matrices=False); nn = vt[2]
            flat_res = float(np.median(np.abs((X - c0) @ nn)) / np.median(D[m]))
            sel = m[yi, xi]
            e = D[yi[sel], xi[sel]] - dr[sel]
            info = {"pano": p.index, "class": cls, "pixels_pct": round(100 * m.mean(), 2), "flat": flat_res < FLAT,
                    "flatness_pct": round(100 * flat_res, 2), "raycast_points": int(sel.sum())}
            if sel.sum() > 200:
                ae = np.abs(e)
                info.update({"err_cm_median": round(100 * float(np.median(ae)), 1), "err_cm_p90": round(100 * float(np.percentile(ae, 90)), 1),
                             "share_gt_10cm": round(100 * float((ae > 0.10).mean()), 1),
                             "err_best_half_cm": round(100 * float(np.median(np.sort(ae)[:len(ae) // 2])), 1)})
            # plane from anchors inside the component
            ina = m[ay, ax]
            info["anchors"] = int(ina.sum())
            if info["flat"] and ina.sum() >= MIN_ANCHORS and sel.sum() > 200:
                nrm = nn if (nn @ (c0 - p.center)) > 0 else -nn          # normal pointing away from the camera
                offs = (AX[ina] - p.center) @ nrm
                off = float(np.median(offs))                              # plane: n . (X - c) = off
                mad = float(np.median(np.abs(offs - off)))                # how tightly the anchors agree on the plane
                den = rays[m] @ nrm
                dp = np.where(den > 0.05, off / np.maximum(den, 1e-6), np.nan)
                ok = np.isfinite(dp) & (dp > 0.2) & (dp < 12)
                disagree = float(np.nanmedian(np.abs(D[m][ok] / dp[ok] - 1))) if ok.any() else 0.0
                info.update({"anchor_mad_cm": round(100 * mad, 1), "depth_vs_plane_pct": round(100 * disagree, 1)})
                if GATE and not (mad < GATE_MAD and disagree > GATE_DIS):
                    ok[:] = False                                         # gated: keep the current depth
                tmp = Dnew[m]; tmp[ok] = dp[ok]; Dnew[m] = tmp; planed[m] = ok | planed[m]
                e2 = Dnew[yi[sel], xi[sel]] - dr[sel]
                info.update({"plane_err_cm_median": round(100 * float(np.median(np.abs(e2))), 1),
                             "plane_err_cm_p90": round(100 * float(np.percentile(np.abs(e2), 90)), 1)})
                before.append(np.abs(e)); after.append(np.abs(e2))
                cls_ba.setdefault(cls, [[], []]); cls_ba[cls][0].append(np.abs(e)); cls_ba[cls][1].append(np.abs(e2))
            comps_all.append(info)
        if p.index in show:
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
            col = np.zeros_like(img); lab = 0
            for cls, m in flat_components(seg, n, valid):
                lab += 1; col[m] = cv2.applyColorMap(np.uint8([[(lab * 47) % 256]]), cv2.COLORMAP_HSV)[0, 0]
            cm = cv2.addWeighted(img, 0.4, col, 0.6, 0)
            def errimg(Dm):
                em = np.full((h, w), np.nan, np.float32); em[yi, xi] = Dm[yi, xi] - dr
                c = np.full((h, w, 3), 40, np.uint8); ok = np.isfinite(em)
                c[ok] = (cv2.applyColorMap(np.uint8(np.clip(em[ok] / 0.3 * 127 + 128, 0, 255))[:, None], cv2.COLORMAP_JET)[:, 0])
                return c
            def lab_(im, t):
                im = np.ascontiguousarray(cv2.resize(im, (960, 480))); cv2.rectangle(im, (0, 0), (960, 28), (0, 0, 0), -1)
                cv2.putText(im, t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1); return im
            tiles.append(np.hstack([lab_(cm, f"#{p.index} {p.room}: flat components (colour = one component)"),
                                    lab_(errimg(D), "error vs raycast BEFORE (blue near, red far, +-30 cm)"),
                                    lab_(errimg(Dnew), "AFTER plane from anchors (only components with >= 15 anchors)")]))
    flat = [c for c in comps_all if c["flat"] and "err_cm_median" in c]
    curved = [c for c in comps_all if not c["flat"]]
    spread = [c for c in flat if c["share_gt_10cm"] > 20 and c["err_best_half_cm"] < 5]
    b, a = np.concatenate(before), np.concatenate(after)
    summ = {"components": len(comps_all), "flat_with_raycast": len(flat), "curved": len(curved),
            "flat_partly_wrong (best half < 5 cm, > 20% of pixels > 10 cm)": len(spread),
            "with_enough_anchors": sum(1 for c in comps_all if "plane_err_cm_median" in c),
            "pixels_in_planed_components_vs_all_flat_pct": round(100 * sum(c["pixels_pct"] for c in comps_all if "plane_err_cm_median" in c)
                                                                 / max(sum(c["pixels_pct"] for c in flat), 1e-6), 1),
            "planed_components_err_before_cm": {"median": round(100 * float(np.median(b)), 1), "p90": round(100 * float(np.percentile(b, 90)), 1)},
            "planed_components_err_after_cm": {"median": round(100 * float(np.median(a)), 1), "p90": round(100 * float(np.percentile(a, 90)), 1)},
            "by_class": {k: {"before_median": round(100 * float(np.median(np.concatenate(v[0]))), 1), "after_median": round(100 * float(np.median(np.concatenate(v[1]))), 1),
                             "before_p90": round(100 * float(np.percentile(np.concatenate(v[0]), 90)), 1), "after_p90": round(100 * float(np.percentile(np.concatenate(v[1]), 90)), 1)}
                         for k, v in cls_ba.items()}}
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / ("planes_gated.json" if GATE else "planes.json")).write_text(json.dumps({"summary": summ, "components": comps_all}, indent=1))
    print(json.dumps(summ, indent=1))
    for c in sorted([c for c in comps_all if "plane_err_cm_median" in c], key=lambda c: -c["err_cm_median"])[:10]:
        print({k: c[k] for k in ("pano", "class", "pixels_pct", "anchors", "err_cm_median", "share_gt_10cm", "plane_err_cm_median", "err_cm_p90", "plane_err_cm_p90")})
    if tiles:
        cv2.imwrite(str(Path(img_dir) / ("12_planes_gated.jpg" if GATE else "12_planes.jpg")), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], a[4], a[5], {int(v) for v in a[6:]})
