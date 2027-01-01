"""Window glass: how big is the problem? (evaluation only: truth from raycasts)

1. anchors on glass: an anchor counts as glass if any of its keypoints falls on the segmentation's window
   class (label 5) in that pano; share of anchors, and how many B's far / outside filter already drops
2. their accuracy: truth-check rows whose truth pixel is window (within 2 %, wrong > 10 cm), and what the
   raycast hits there (distance vs the surrounding wall)
3. segmentation window recall: picture of 6 window-rich panos with the window class overlaid (cyan) and
   the anchors on it (red), for a visual count of missed windows

usage: python tools/glass_measure.py data/T243_9Mjc534HGfP runs/seg/T243 runs/Cv2/glass.json imgs/T243/Cv2/22_glass_segmentation.jpg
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

W0, H0, w, h = 4096, 2048, 1920, 960
WIN = 5


def glass_flags(cap, seg_dir, sp):
    op, ox, opt = sp["obs_pano"], sp["obs_xy"], sp["obs_point"]
    on = np.zeros(len(op), bool)
    for j, p in enumerate(cap.panos):
        s = op == j
        if s.any():
            seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
            on[s] = seg[np.clip((ox[s, 1] * h / H0).astype(int), 0, h - 1), np.clip((ox[s, 0] * w / W0).astype(int), 0, w - 1)] == WIN
    g = np.zeros(len(sp["xyz"]), bool); np.logical_or.at(g, opt, on)
    return g


def main(cap_dir, seg_dir, out_json, out_img):
    cap = load_capture(cap_dir); res = {}
    for name in ("v0", "mask2_c0.5"):
        d = ROOT / f"outputs/T243_Cv2/{name}/phase2"
        raw, flt = np.load(d / "sparse_raw.npz"), np.load(d / "sparse.npz")
        gr, gf = glass_flags(cap, seg_dir, raw), glass_flags(cap, seg_dir, flt)
        df = pd.read_csv(ROOT / f"runs/Cv2/{name}/anchor_errors.csv")
        segs = {p.index: np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"] for p in cap.panos if (df.pano == p.index).any()}
        df["seg"] = [segs[pp][int(yy), int(xx)] for pp, xx, yy in zip(df.pano, df.x, df.y)]     # labels from seg_dir
        gw = df[df.seg == WIN]; ot = df[df.seg != WIN]
        res[name] = {"anchors_before_filter": int(len(gr)), "glass_before_filter": int(gr.sum()), "glass_before_filter_pct": round(100 * float(gr.mean()), 1),
                     "glass_after_filter": int(gf.sum()), "glass_after_filter_pct": round(100 * float(gf.mean()), 1),
                     "filter_dropped_total": int(len(gr) - len(gf)), "filter_dropped_glass": int(gr.sum() - gf.sum()),
                     "truth_rows_on_window": int(len(gw)),
                     "window_within2_pct": round(100 * float((gw.abs_rel < 0.02).mean()), 1) if len(gw) else None,
                     "window_wrong_pct": round(100 * float((gw.miss_cm > 10).mean()), 1) if len(gw) else None,
                     "other_within2_pct": round(100 * float((ot.abs_rel < 0.02).mean()), 1), "other_wrong_pct": round(100 * float((ot.miss_cm > 10).mean()), 1),
                     "window_truth_dist_m_median": round(float(gw.dist.median()), 2) if len(gw) else None,
                     "window_anchor_signed_err_cm_median": round(100 * float(gw.err.median()), 1) if len(gw) else None}
        print(name, json.dumps(res[name]))
    # window share of the image per pano (all 65)
    share = {p.index: round(100 * float((np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"] == WIN).mean()), 2) for p in cap.panos}
    res["window_pixel_share_pct_per_pano"] = share
    Path(out_json).write_text(json.dumps(res, indent=1))
    # picture
    sp = np.load(ROOT / "outputs/T243_Cv2/mask2_c0.5/phase2/sparse.npz"); g = glass_flags(cap, seg_dir, sp)
    tiles = []
    for idx in (20, 26, 49, 34, 55, 62):
        p = [q for q in cap.panos if q.index == idx][0]; j = cap.panos.index(p)
        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        ov = img.copy(); ov[seg == WIN] = (0.4 * ov[seg == WIN] + 0.6 * np.array([255, 255, 0])).astype(np.uint8)
        k = sp["obs_pano"] == j; ax, ay = (sp["obs_xy"][k, 0] * w / W0).astype(int), (sp["obs_xy"][k, 1] * h / H0).astype(int)
        for x, y, gg in zip(ax, ay, g[sp["obs_point"][k]]):
            cv2.circle(ov, (int(x), int(y)), 2, (0, 0, 255) if gg else (0, 200, 0), -1)
        ov = cv2.resize(ov, (960, 480)); cv2.rectangle(ov, (0, 0), (960, 24), (0, 0, 0), -1)
        cv2.putText(ov, f"#{idx} {p.room}: cyan = segmentation window, red = anchors on it, green = other anchors", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(ov)
    Path(out_img).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_img, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 6, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(*sys.argv[1:5])
