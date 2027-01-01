"""Do keypoints on blank surfaces (no information) make the wrong matches? (evaluation only)

Per v0 anchor: local contrast at each of its keypoints (grey-level std in a 9x9 window of the 1920x960
pano, ~1.5 deg), weakest over its panos. Wrong-match (> 10 cm) and within-2 % rates by contrast bin, and
what a contrast cut-off would keep / remove, next to the match-confidence cut-off.

usage: python tools/kp_texture_curve.py data/T243_9Mjc534HGfP outputs/T243_Cv2/v0 runs/Cv2/v0 runs/Cv2/threshold_curves.json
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

w, h = 1920, 960


def main(cap_dir, vdir, ana, curves_json):
    cap = load_capture(cap_dir); sp = np.load(Path(vdir) / "phase2/sparse.npz")
    op, opt, ox = sp["obs_pano"], sp["obs_point"], sp["obs_xy"]
    tex = np.zeros(len(op), np.float32)
    for j, p in enumerate(cap.panos):
        s = op == j
        if not s.any():
            continue
        g = cv2.cvtColor(cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        t = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - cv2.blur(g, (9, 9)) ** 2, 0))
        tex[s] = t[np.clip((ox[s, 1] * h / 2048).astype(int), 0, h - 1), np.clip((ox[s, 0] * w / 4096).astype(int), 0, w - 1)]
    tmin = np.full(len(sp["xyz"]), np.inf); np.minimum.at(tmin, opt, tex)
    df = pd.read_csv(Path(ana) / "anchor_errors.csv").drop_duplicates("pt")
    df["tmin"] = tmin[df.pt]; df["wrong"] = df.miss_cm > 10; df["good"] = df.abs_rel < 0.02
    out = {"by_contrast_bin": {}, "cut": []}
    for k, s in df.groupby(pd.cut(df.tmin, [0, 2, 4, 6, 10, 20, 255]), observed=True):
        out["by_contrast_bin"][str(k)] = {"share_pct": round(100 * len(s) / len(df), 1), "wrong_pct": round(100 * float(s.wrong.mean()), 1),
                                          "within2_pct": round(100 * float(s.good.mean()), 1)}
    for c in (2, 3, 4, 6, 8):
        keep = df.tmin >= c
        out["cut"].append({"cut": c, "anchors_kept_pct": round(100 * float(keep.mean()), 1), "kept_wrong_pct": round(100 * float(df[keep].wrong.mean()), 1),
                           "kept_within2_pct": round(100 * float(df[keep].good.mean()), 1),
                           "wrong_removed_pct": round(100 * float((df.wrong & ~keep).sum()) / max(int(df.wrong.sum()), 1), 1)})
    cv = json.loads(Path(curves_json).read_text()); cv["contrast"] = out
    Path(curves_json).write_text(json.dumps(cv, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
