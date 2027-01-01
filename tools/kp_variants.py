"""Keypoint variants (C v2) side by side, stages 1-2 only (evaluation: the truth check uses raycasts).

Per variant directory (outputs/T243_Cv2/<name>, after p2_sparse + p2_filter_anchors and
tools/anchor_error_diag.py --recompute into runs/Cv2/<name>):
  anchors            points after the anchor filter, share seen in 3+ panos
  coverage           share of the pano (above the nadir mask) within 10 deg of an anchor, all panos
  truth check        anchors within 2 % of the raycast; wrong-match share (another pano's keypoint > 10 cm
                     from the true spot); imprecise (2-10 cm); per surface class
usage: python tools/kp_variants.py data/T243_9Mjc534HGfP runs/Cv2/summary.json v0=outputs/T243_Cv2/v0 v1=...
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

W, H, NADIR = 720, 360, -65


def coverage(sp, n_panos):
    out = []
    lat = 90 - (np.arange(H) + 0.5) * 180 / H
    for j in range(n_panos):
        k = sp["obs_pano"] == j
        img = np.full((H, W), 255, np.uint8)
        img[np.clip((sp["obs_xy"][k, 1] * H / 2048).astype(int), 0, H - 1), np.clip((sp["obs_xy"][k, 0] * W / 4096).astype(int), 0, W - 1)] = 0
        big = np.hstack([img, img, img])                                    # horizontal wrap
        d = cv2.distanceTransform(big, cv2.DIST_L2, 5)[:, W:2 * W] * 180.0 / H
        m = lat[:, None] > NADIR
        out.append(float((d[np.broadcast_to(m, d.shape)] < 10).mean()))
    return float(np.mean(out))


def main(cap_dir, out_json, variants):
    cap = load_capture(cap_dir); res = {}
    for name, d in variants:
        d = Path(d); sp = np.load(d / "phase2/sparse.npz")
        st = json.loads((d / "phase2/sparse.json").read_text())
        row = {"matches_after_options": st.get("options", {}).get("matches_after_options"), "verified_matches": st["verified_matches"],
               "anchors": int(len(sp["xyz"])), "three_plus_views_pct": round(100 * float((sp["n_panos"] >= 3).mean()), 1),
               "coverage_10deg_pct": round(100 * coverage(sp, len(cap.panos)), 1)}
        ana = ROOT / "runs/Cv2" / name
        if (ana / "anchor_errors.csv").exists():
            df = pd.read_csv(ana / "anchor_errors.csv"); bad = df.abs_rel >= 0.02
            row["truth"] = {"anchors_checked": int(len(df)), "within_2pct": round(100 * float((~bad).mean()), 1),
                            "median_abs_rel_pct": round(100 * float(df.abs_rel.median()), 2),
                            "wrong_match_pct": round(100 * float((df.miss_cm > 10).mean()), 1),
                            "imprecise_pct": round(100 * float(((df.miss_cm > 2) & (df.miss_cm <= 10)).mean()), 1),
                            "wrong_by_class_pct": {nm: round(100 * float((df[df.seg == c].miss_cm > 10).mean()), 1)
                                                   for c, nm in [(1, "wall"), (2, "floor"), (3, "ceiling"), (0, "other"), (6, "door")] if (df.seg == c).any()}}
        res[name] = row
        print(name, json.dumps(row))
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]])
