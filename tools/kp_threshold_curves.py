"""How to set the keypoint-score and match-confidence cut-offs (C v2 step 1), from data (evaluation only).

On the v0 anchors (= B) with their truth check (runs/Cv2/v0/anchor_errors.csv): each anchor gets the weakest
SuperPoint score among its keypoints and the weakest LightGlue confidence among its matches. For a sweep of
cut-offs: share of anchors kept, and among kept / dropped the wrong-match rate (> 10 cm) and within-2 % rate.
A good cut-off drops mostly wrong anchors; the knee of the curve is where dropping more stops paying.

usage: python tools/kp_threshold_curves.py outputs/T243_Cv2/v0 outputs/T243_Cv2/raw_scored.npz runs/Cv2/v0 runs/Cv2/threshold_curves.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(vdir, raw, ana, out_json):
    sp = np.load(Path(vdir) / "phase2/sparse.npz"); z = np.load(raw)
    ids = list(sp["pano_ids"]); n = len(ids)
    ks = [z[f"ks_{i}"] for i in range(n)]
    op, ok_, opt = sp["obs_pano"], sp["obs_kp"], sp["obs_point"]
    npt = len(sp["xyz"])
    kmin = np.full(npt, np.inf)
    np.minimum.at(kmin, opt, np.array([ks[p][k] for p, k in zip(op, ok_)]))
    # match confidence per track edge
    conf = {}
    for key in z.files:
        if key.startswith("c_"):
            a, b = key[2:].split("__"); m = z[key[2:]]; c = z[key]
            conf[(ids.index(a), ids.index(b))] = {(int(i), int(j)): float(v) for (i, j), v in zip(m, c)}
    cmin = np.full(npt, np.inf)
    order = np.argsort(opt, kind="stable"); bnd = np.searchsorted(opt[order], np.arange(npt + 1))
    for t in range(npt):
        obs = order[bnd[t]:bnd[t + 1]]
        for x in range(len(obs)):
            for y in range(x + 1, len(obs)):
                pa, pb, ka, kb = op[obs[x]], op[obs[y]], ok_[obs[x]], ok_[obs[y]]
                d = conf.get((pa, pb)); v = d.get((int(ka), int(kb))) if d else None
                if v is None:
                    d = conf.get((pb, pa)); v = d.get((int(kb), int(ka))) if d else None
                if v is not None:
                    cmin[t] = min(cmin[t], v)
    df = pd.read_csv(Path(ana) / "anchor_errors.csv").drop_duplicates("pt")
    df["kmin"] = kmin[df.pt]; df["cmin"] = cmin[df.pt]; df["wrong"] = df.miss_cm > 10; df["good"] = df.abs_rel < 0.02
    out = {"anchors_checked": int(len(df)), "base_wrong_pct": round(100 * float(df.wrong.mean()), 1), "base_within2_pct": round(100 * float(df.good.mean()), 1)}
    for col, cuts in (("kmin", [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]), ("cmin", [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8])):
        rows = []
        for c in cuts:
            keep = df[col] >= c
            rows.append({"cut": c, "anchors_kept_pct": round(100 * float(keep.mean()), 1),
                         "kept_wrong_pct": round(100 * float(df[keep].wrong.mean()), 1), "dropped_wrong_pct": round(100 * float(df[~keep].wrong.mean()), 1) if (~keep).any() else None,
                         "kept_within2_pct": round(100 * float(df[keep].good.mean()), 1),
                         "wrong_removed_pct": round(100 * float((df.wrong & ~keep).sum()) / max(int(df.wrong.sum()), 1), 1)})
        out[col] = rows
    # also on all anchors (not only checked): kept share
    out["all_anchors_kept_pct"] = {col: {str(c): round(100 * float((arr >= c).mean()), 1) for c in cuts}
                                   for col, arr, cuts in (("kmin", kmin, [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]), ("cmin", cmin, [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]))}
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
