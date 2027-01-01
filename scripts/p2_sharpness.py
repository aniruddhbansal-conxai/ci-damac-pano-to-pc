"""Phase 2.3 review: how sharp are the walls of each dense-cloud variant, and
how much of the reference cloud does it still cover?

Per variant folder (outputs/<capture>/phase2/<name>/ from p2_dense.py):
  wall thickness  band 0.3-2.0 m above each storey level; at 5 cm sample
                  points, PCA of neighbours within 25 cm; for wall-like spots
                  (normal within ~17 deg of horizontal) the std along the
                  normal. Smeared walls = large values. Radius 25 cm: at
                  10 cm each streak of a fan looked flat on its own.
  coverage        share of the reference cloud's 5 cm cells (all heights, and
                  the wall band) with a variant point within 5 cm.
  sparse          sparse-to-dense distance from the variant's dense.json.

usage: python scripts/p2_sharpness.py outputs/T243 <reference> <variant> [<variant> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

BAND = (0.3, 2.0)
SAMPLE_VOXEL = 0.05
RADIUS = 0.25         # wide enough to see 10-30 cm fans as one thick wall
MIN_NB = 20
MAX_NZ = 0.3           # |normal z| below this = wall-like
COVER_DIST = 0.05
MAX_SAMPLES = 60000


def load(path):
    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


def band(pts, level):
    return pts[(pts[:, 2] > level + BAND[0]) & (pts[:, 2] < level + BAND[1])]


def thickness(pts, rng):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    s = np.asarray(pc.voxel_down_sample(SAMPLE_VOXEL).points)
    if len(s) > MAX_SAMPLES:
        s = s[rng.choice(len(s), MAX_SAMPLES, replace=False)]
    tree = cKDTree(pts)
    out = []
    for q, nb in zip(s, tree.query_ball_point(s, RADIUS)):
        if len(nb) < MIN_NB:
            continue
        x = pts[nb] - pts[nb].mean(0)
        w, v = np.linalg.eigh(x.T @ x / len(x))
        if abs(v[2, 0]) < MAX_NZ:
            out.append(np.sqrt(max(w[0], 0)))
    return np.array(out)


def coverage(ref, var):
    r = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref)).voxel_down_sample(SAMPLE_VOXEL).points)
    d, _ = cKDTree(var).query(r, distance_upper_bound=COVER_DIST)
    return float(np.isfinite(d).mean())


def main(out_root, ref_name, *names):
    p2 = Path(out_root) / "phase2"
    rng = np.random.default_rng(0)
    ref_meta = json.loads((p2 / ref_name / "dense.json").read_text())["summary"]
    levels = {f: v["storey_level_z"] for f, v in ref_meta["floors"].items()}
    ref = {f: load(p2 / ref_name / f"dense_floor{f}.ply") for f in levels}
    rows = []
    for name in (ref_name, *names):
        meta = json.loads((p2 / name / "dense.json").read_text())["summary"]
        th, cov_all, cov_band, n = [], [], [], 0
        for f, lv in levels.items():
            pts = ref[f] if name == ref_name else load(p2 / name / f"dense_floor{f}.ply")
            n += len(pts)
            th.append(thickness(band(pts, lv), rng))
            cov_all.append((len(ref[f]), coverage(ref[f], pts)))
            cov_band.append((len(band(ref[f], lv)), coverage(band(ref[f], lv), band(pts, lv))))
        th = np.concatenate(th)
        wavg = lambda c: sum(n_ * v for n_, v in c) / sum(n_ for n_, _ in c)  # noqa: E731
        rows.append({
            "variant": name, "max_dist": meta["params"]["max_dist"], "min_cos": meta["params"].get("min_cos", 0.0),
            "points": n, "wall_samples": int(len(th)),
            "wall_thickness_cm_median": round(100 * float(np.median(th)), 2),
            "wall_thickness_cm_p90": round(100 * float(np.percentile(th, 90)), 2),
            "smeared_pct_over_3cm": round(100 * float((th > 0.03).mean()), 1),
            "smeared_pct_over_5cm": round(100 * float((th > 0.05).mean()), 1),
            "coverage_pct": round(100 * wavg(cov_all), 1), "coverage_wall_band_pct": round(100 * wavg(cov_band), 1),
            "sparse_to_dense_cm_median": meta["sparse_to_dense_cm"]["median"],
            "sparse_to_dense_cm_p90": meta["sparse_to_dense_cm"]["p90"],
        })
        print(rows[-1], flush=True)
    (p2 / "sharpness.json").write_text(json.dumps({"reference": ref_name, "rows": rows}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
