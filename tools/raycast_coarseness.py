"""How coarse is the raycast surface (Matterport viewer mesh), and does it bias the anchor verdicts? (evaluation only)

Per raycast pano, from the hit points alone:
  sampling      spacing between neighbouring hits (cm) vs distance
  flat noise    floor hits (normal up, near the floor level under the camera): spread about a plane (cm),
                and the offset of the mesh floor from the pose floor (camera z - camera height)
  local relief  residual of each hit to a plane through its 16 nearest hits (mm): what fine shape the mesh
                carries; compared between plain plaster (low image texture) and textured walls (stone, tiles),
                where real relief is 1-3 cm
Impact: anchor verdicts (anchor_errors.csv) split by the context of the truth point:
  flat plain      local relief < 3 mm, low image texture, no raycast depth step within 15 px
  flat textured   local relief < 3 mm, high texture (cladding / tiles: real relief the mesh may smooth)
  edge / relief   local relief >= 3 mm or a raycast depth step within 15 px (corners, frames, skirting)
Also: how often the point is hidden in the other pano (anchor_pairs.csv), and errors by view geometry.

usage: python tools/raycast_coarseness.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast runs/B/analysis
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402

w, h = 1920, 960


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root); ana = Path(ana_dir)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    df = pd.read_csv(ana / "anchor_errors.csv"); df["ctx"] = ""
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    samp, floor, relief = [], [], {"plain": [], "textured": []}
    for p in cap.panos:
        if p.sweep_id not in rc:
            continue
        H = np.load(rc[p.sweep_id])["hits"].astype(float); v = H - p.center; dr = np.linalg.norm(v, axis=1)
        keep = dr < 8; H, v, dr = H[keep], v[keep], dr[keep]
        tree = cKDTree(H); dd, nn = tree.query(H, 17)
        samp.append(np.c_[dr, 100 * dd[:, 1]])
        Q = H[nn] - H[nn].mean(1, keepdims=True)
        _, sv, vt = np.linalg.svd(Q, full_matrices=False)
        nrm = vt[:, 2]; res = sv[:, 2] / np.sqrt(17)                       # rms residual to the local plane (m)
        dist_self = np.abs(((H - H[nn].mean(1)) * nrm).sum(1))              # this hit's distance to the plane
        # floor noise
        zf = p.center[2] - p.height
        fl = (np.abs(nrm[:, 2]) > 0.98) & (np.abs(H[:, 2] - zf) < 0.10) & (np.linalg.norm(v[:, :2], axis=1) < 4)
        if fl.sum() > 200:
            A = np.c_[H[fl, :2], np.ones(fl.sum())]; c, *_ = np.linalg.lstsq(A, H[fl, 2], rcond=None)
            floor.append({"pano": p.index, "floor_spread_cm": round(100 * float(np.std(H[fl, 2] - A @ c)), 2),
                          "mesh_minus_pose_floor_cm": round(100 * float(np.median(H[fl, 2]) - 100 * zf / 100), 2)})
        # image texture and segmentation at each hit
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        g = cv2.cvtColor(cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        tex = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - cv2.blur(g, (9, 9)) ** 2, 0))
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        wall = (seg[yi, xi] == 1) & (np.abs(nrm[:, 2]) < 0.2)
        t = tex[yi, xi]
        relief["plain"].append(1000 * dist_self[wall & (t < 4)]); relief["textured"].append(1000 * dist_self[wall & (t > 12)])
        # raycast depth-step map
        R = np.full((h, w), np.nan, np.float32); R[yi, xi] = dr
        Rf = cv2.dilate(np.nan_to_num(R, nan=0), np.ones((3, 3), np.uint8))
        lo = cv2.erode(np.where(np.isfinite(R), R, 99).astype(np.float32), np.ones((31, 31), np.uint8))
        hi = cv2.dilate(np.nan_to_num(R, nan=0).astype(np.float32), np.ones((31, 31), np.uint8))
        step = hi / np.maximum(lo, 1e-3) > 1.10
        # context of each anchor's truth point
        m = df.pano == p.index
        for ii, r in df[m].iterrows():
            ray = pixel_to_ray(np.array([r.x]), np.array([r.y]), w, h, conv, p.tilt)[0]
            _, k = tree.query(p.center + r.dist * ray)
            flat = res[k] < 0.003
            if not flat or step[int(r.y), int(r.x)]:
                df.at[ii, "ctx"] = "edge / relief"
            else:
                df.at[ii, "ctx"] = "flat textured" if tex[int(r.y), int(r.x)] > 12 else ("flat plain" if tex[int(r.y), int(r.x)] < 6 else "flat medium")
        print(f"#{p.index}", flush=True)
    S = np.vstack(samp)
    out = {"hit_spacing_cm_by_distance": {f"{a}-{b} m": round(float(np.median(S[(S[:, 0] >= a) & (S[:, 0] < b), 1])), 1) for a, b in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 8)]},
           "floor": {"spread_cm_median": round(float(np.median([f["floor_spread_cm"] for f in floor])), 2),
                     "mesh_minus_pose_floor_cm_median": round(float(np.median([f["mesh_minus_pose_floor_cm"] for f in floor])), 2),
                     "mesh_minus_pose_floor_cm_range": [round(float(min(f["mesh_minus_pose_floor_cm"] for f in floor)), 1), round(float(max(f["mesh_minus_pose_floor_cm"] for f in floor)), 1)],
                     "per_pano": floor},
           "wall_local_relief_mm": {k: {"median": round(float(np.median(np.concatenate(vv))), 2), "p90": round(float(np.percentile(np.concatenate(vv), 90)), 2)} for k, vv in relief.items()}}
    df["wrong"] = df.miss_cm > 10
    out["anchors_by_context"] = {c: {"n": int(len(s)), "share_pct": round(100 * len(s) / len(df), 1), "within_2pct": round(100 * float(s.good.mean()), 1),
                                     "median_abs_err_cm": round(float(100 * s.err.abs().median()), 1), "wrong_match_pct": round(100 * float(s.wrong.mean()), 1),
                                     "median_signed_err_cm": round(float(100 * s.err.median()), 1)}
                                 for c, s in df.groupby("ctx") if c}
    # hidden in the other view
    pr = pd.read_csv(ana / "anchor_pairs.csv"); pr["bad"] = pr.rel.abs() >= 0.02; pr["wrong"] = pr.miss_cm > 10
    chk = pr[pr.occluded_in_b.notna()]
    out["hidden_in_other_view"] = {"pairs_checkable": int(len(chk)), "hidden_pct": round(100 * float(chk.occluded_in_b.mean()), 1),
                                   "wrong_match_pct_if_hidden": round(100 * float(chk[chk.occluded_in_b == 1].wrong.mean()), 1),
                                   "wrong_match_pct_if_visible": round(100 * float(chk[chk.occluded_in_b == 0].wrong.mean()), 1),
                                   "share_of_wrong_matches_that_are_hidden_pct": round(100 * float(chk[chk.wrong].occluded_in_b.mean()), 1)}
    def tab(col, bins):
        return {str(k): {"n": int(len(s)), "wrong_pct": round(100 * float(s.wrong.mean()), 1), "imprecise_pct": round(100 * float(((s.miss_cm > 2) & (s.miss_cm <= 10)).mean()), 1),
                         "hidden_pct": round(100 * float(s.occluded_in_b.mean()), 1) if s.occluded_in_b.notna().any() else None}
                for k, s in pr.groupby(pd.cut(pr[col], bins), observed=True)}
    pr["dist_ratio"] = np.maximum(pr.dist_b / pr.dist, pr.dist / pr.dist_b)
    out["pairs_by_view_angle_deg"] = tab("view_angle", [0, 10, 20, 40, 60, 90, 180])
    out["pairs_by_distance_ratio"] = tab("dist_ratio", [1, 1.25, 1.5, 2, 3, 100])
    out["pairs_by_baseline_m"] = tab("baseline", [0, 1, 2, 3, 4, 10])
    (ana / "raycast_coarseness.json").write_text(json.dumps(out, indent=1))
    df.to_csv(ana / "anchor_errors.csv", index=False)
    print(json.dumps({k: vv for k, vv in out.items() if k != "floor"}, indent=1)); print(json.dumps({k: vv for k, vv in out["floor"].items() if k != "per_pano"}))


if __name__ == "__main__":
    main(*sys.argv[1:6])
