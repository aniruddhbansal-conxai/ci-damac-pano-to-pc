"""Run B, stage 2 clean-up: drop anchors that are far off or outside the building (seen through windows),
unless a pano that saw them is outdoors (patio, balcony, garage), where far points are real.

Rule: > FAR m from every camera that saw it, or > HULL_M outside the convex hull of camera positions.
Checked on T243 against the Matterport mesh (evaluation only): flagged anchors were wrong 4x as often.

usage: python scripts/p2_filter_anchors.py data/T243_9Mjc534HGfP <in sparse.npz> <out sparse.npz>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402

FAR, HULL_M = 8.0, 3.0
OUTDOOR = ("Patio", "Balcony", "Garage")


def main(cap_dir, src, dst):
    cap = load_capture(cap_dir); P = cap.panos
    sp = dict(np.load(src))
    X = sp["xyz"].astype(float); op, opn = sp["obs_point"], sp["obs_pano"]
    cen = np.array([p.center for p in P])
    dmin = np.full(len(X), np.inf); np.minimum.at(dmin, op, np.linalg.norm(X[op] - cen[opn], axis=1))
    eq = ConvexHull(cen[:, :2]).equations
    outside = (X[:, :2] @ eq[:, :2].T + eq[:, 2]).max(1) > HULL_M
    outdoor_pano = np.array([any(k in p.room for k in OUTDOOR) for p in P])
    seen_outdoor = np.zeros(len(X), bool); np.logical_or.at(seen_outdoor, op, outdoor_pano[opn])
    drop = ((dmin > FAR) | outside) & ~seen_outdoor
    keep = ~drop
    remap = -np.ones(len(X), int); remap[keep] = np.arange(keep.sum())
    ok = keep[op]
    out = {k: v[keep] for k, v in sp.items() if k in ("xyz", "rgb", "n_obs", "n_panos", "err_px", "parallax_deg")}
    out.update({k: sp[k][ok] for k in ("obs_pano", "obs_kp", "obs_xy", "obs_err_px")})
    out["obs_point"] = remap[op[ok]]
    out["pano_ids"] = sp["pano_ids"]
    np.savez_compressed(dst, **out)
    stats = {"anchors_in": int(len(X)), "dropped": int(drop.sum()), "kept": int(keep.sum()),
             "far": int(((dmin > FAR) & ~seen_outdoor).sum()), "outside_hull": int((outside & ~seen_outdoor).sum()),
             "spared_outdoor_panos": int((((dmin > FAR) | outside) & seen_outdoor).sum())}
    Path(dst).with_name("filter_anchors.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main(*sys.argv[1:4])
