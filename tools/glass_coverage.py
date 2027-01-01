"""Does the window mask cover everything seen through the glass, and how inconsistent are through-glass
anchors with the depth map? (evaluation only for the truth columns)

Per pano, each segmentation window component (label 5) -> "opening" = component with holes filled and its
convex hull (the whole window area incl. outdoor things the model labels floor / ceiling / wall behind the
glass). Wall distance of the opening = median depth (B) of the wall ring around it.
A through-glass anchor: inside the opening and > 1.15 x the wall distance from the camera.
Reported: share covered by the raw window mask vs only by the filled opening; and for anchors through glass
vs elsewhere, anchor distance / depth-map distance (B's scaled MoGe) -> the inconsistency the scale fit sees.

usage: python tools/glass_coverage.py data/T243_9Mjc534HGfP outputs/T243_Cv2/mask2_c0.5 runs/seg/T243_v2 runs/Cv2/glass_coverage.json imgs/T243/Cv2/23_glass_coverage.jpg
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention  # noqa: E402
import p2_dense as P2  # noqa: E402

W0, H0, w, h = 4096, 2048, 1920, 960


def openings(seg):
    lab, n = label(seg == 5); out = np.zeros_like(lab)
    for i in range(1, n + 1):
        c = lab == i
        if c.sum() < 400:
            continue
        f = binary_fill_holes(c)
        cnt, _ = cv2.findContours(f.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros(c.shape, np.uint8); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnt))], 1)
        out[(hull > 0) & (out == 0)] = i
    return out


def main(cap_dir, vdir, seg_dir, out_json, out_img):
    cap = load_capture(cap_dir); vdir = Path(vdir)
    conv = Convention(**json.loads((ROOT / "outputs/T243/phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((ROOT / "outputs/T243_B/phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp = np.load(vdir / "phase2/sparse.npz"); op, ox, opt = sp["obs_pano"], sp["obs_xy"], sp["obs_point"]
    tot = {"through_glass_obs": 0, "covered_by_raw_mask": 0, "only_in_filled_opening": 0}
    ratio_glass, ratio_other = [], []; tiles = []
    for j, p in enumerate(cap.panos):
        if p.sweep_id not in scj["params"]:
            continue
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        k = np.where(op == j)[0]
        if not (seg == 5).any() or not len(k):
            continue
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], ROOT / "outputs/T243/phase2/depth", planes=False)
        op_lab = openings(seg)
        ax = np.clip((ox[k, 0] * w / W0).astype(int), 0, w - 1); ay = np.clip((ox[k, 1] * h / H0).astype(int), 0, h - 1)
        da = np.linalg.norm(sp["xyz"][opt[k]] - p.center, axis=1)
        through = np.zeros(len(k), bool)
        for i in np.unique(op_lab[op_lab > 0]):
            m = op_lab == i
            ring = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~m & (seg == 1) & valid
            if ring.sum() < 50:
                continue
            dw = float(np.median(D[ring]))
            through |= m[ay, ax] & (da > 1.15 * dw)
        raw = seg[ay, ax] == 5
        tot["through_glass_obs"] += int(through.sum()); tot["covered_by_raw_mask"] += int((through & raw).sum()); tot["only_in_filled_opening"] += int((through & ~raw).sum())
        r = da / np.maximum(D[ay, ax], 1e-3)
        ratio_glass.append(r[through]); ratio_other.append(r[~through & ~raw & valid[ay, ax]])
        if p.index in (10, 49, 34, 50, 35, 53):
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
            ov = img.copy(); ov[seg == 5] = (0.5 * ov[seg == 5] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
            cnt, _ = cv2.findContours((op_lab > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov, cnt, -1, (255, 255, 255), 2)
            for x, y, t, rr in zip(ax, ay, through, raw):
                if t:
                    cv2.circle(ov, (int(x), int(y)), 3, (0, 0, 255) if rr else (0, 165, 255), -1)
            ov = cv2.resize(ov, (960, 480)); cv2.rectangle(ov, (0, 0), (960, 24), (0, 0, 0), -1)
            cv2.putText(ov, f"#{p.index}: cyan window mask, white = filled opening; through-glass anchors red = in mask, orange = missed", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            tiles.append(ov)
    rg, ro = np.concatenate(ratio_glass), np.concatenate(ratio_other)
    out = {**tot, "covered_pct": round(100 * tot["covered_by_raw_mask"] / max(tot["through_glass_obs"], 1), 1),
           "anchor_over_depthmap": {"through_glass_median": round(float(np.median(rg)), 3), "through_glass_p10_p90": [round(float(np.percentile(rg, 10)), 2), round(float(np.percentile(rg, 90)), 2)],
                                    "through_glass_off_by_more_than_10pct": round(100 * float((np.abs(rg - 1) > 0.1).mean()), 1),
                                    "elsewhere_median": round(float(np.median(ro)), 3), "elsewhere_off_by_more_than_10pct": round(100 * float((np.abs(ro - 1) > 0.1).mean()), 1)}}
    Path(out_json).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    if tiles:
        cv2.imwrite(out_img, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(*sys.argv[1:6])
