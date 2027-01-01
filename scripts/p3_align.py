"""Phase 3 + 5: align every synthetic scan B to its scan A and score the result
against the known transform (outputs/<cap>_splits/splits.json, from p5_split.py).

Methods (all solve yaw + x, y, z; X_A = T @ X_B):
  A1      images -> sparse points. DINOv2 retrieval (top 5 A panos per B pano,
          best similarity over all view shifts), SuperPoint + LightGlue across
          scans on all view pairs of equal pitch (a single global view shift
          from retrieval was 180 deg wrong on 2 of 3 low-overlap splits), keypoints
          that are sparse-point observations in both scans -> 3D-3D pairs ->
          2-point RANSAC + least squares.
  A2      images -> rays. B's matched keypoint rays (no depth) to A's sparse
          points; starts from A1, minimises angles.
  B       dense cloud -> dense cloud: wall-map global search (yaw sweep, FFT
          correlation of top-down wall density, floor/ceiling heights for z;
          4 candidates), then robust point-to-plane ICP (3 cm source, 2 cm
          target) from each, best ICP fit kept. FPFH + RANSAC was tried first
          and dropped: 0.01-0.1 % of FPFH matches were correct between scans.
  B06     same on the stricter clouds (agreement tolerance capped at 6 cm).
  C       dollhouse mesh -> mesh: same on points sampled evenly on the meshes.
  A1+ICP, A2+ICP   image result refined by the dense ICP.

Scores: yaw error; error of B's camera centres after alignment (mean, max);
RMS error over B's sparse points; mean vertical error at B's cameras.
Pass: yaw < 0.1 deg and RMS < 2 cm.

usage: python scripts/p3_align.py outputs/T243_splits [--only interleaved/0,area25/1] [--methods A1,A2,B]
writes outputs/<cap>_splits/phase3/results.json and results.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc import align as AL  # noqa: E402
from panopc.data import load_capture  # noqa: E402
from panopc.features import VIEWS, Matcher, yaw_gap  # noqa: E402
from panopc.retrieval import Retriever, global_shift, shifted_similarity  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray  # noqa: E402

METHODS = ["A1", "A2", "B", "B06", "C", "A1+ICP", "A2+ICP"]
TOP_K = 5
KP_TOL_PX = 1.5
RANSAC_M = 0.10
RAY_DEG = 0.3
ICP_SRC_VOXEL, ICP_TGT_VOXEL, ICP_MAX_SRC = 0.03, 0.02, 300_000
MESH_SAMPLE = 0.02
PASS = {"yaw_deg": 0.1, "rmse_cm": 2.0}


class Half:
    def __init__(self, h):
        self.cap = load_capture(ROOT / h["data"], check=False)
        self.out = ROOT / h["out"]
        self.conv = Convention(**json.loads((self.out / "phase1/calibration.json").read_text())["calibrated"]["convention"])
        self.sp = np.load(self.out / "phase2/sparse.npz")
        self.xyz = self.sp["xyz"].astype(np.float64)

    def kp_to_point(self, i, xy):
        """Sparse point id of each keypoint (equirect px) of pano i, -1 if none within KP_TOL_PX."""
        s = self.sp["obs_pano"] == i
        res = np.full(len(xy), -1)
        if s.any() and len(xy):
            d, k = cKDTree(self.sp["obs_xy"][s]).query(xy, distance_upper_bound=KP_TOL_PX)
            ok = np.isfinite(d)
            res[ok] = self.sp["obs_point"][s][k[ok]]
        return res


class Cache(dict):
    def get_or(self, key, fn):
        if key not in self:
            self[key] = fn()
        return self[key]


@torch.inference_mode()
def cross_match(M, fa, fb, shift=None):
    """LightGlue over view pairs of equal pitch; with `shift`, only pairs whose
    yaws agree after it (B yaw = A yaw + 45 shift)."""
    out = []
    for i, va in enumerate(fa.views):
        for j, vb in enumerate(fb.views):
            if VIEWS[i][1] != VIEWS[j][1]:
                continue
            lim = 67.5 if VIEWS[i][1] == 0 else 90.0
            if shift is not None and yaw_gap(VIEWS[i][0] + 45 * shift, VIEWS[j][0]) > lim:
                continue
            if va["keypoints"].shape[1] < 8 or vb["keypoints"].shape[1] < 8:
                continue
            m = M.matcher({"image0": va, "image1": vb})["matches"][0].cpu().numpy()
            if len(m):
                out.append(np.stack([m[:, 0] + fa.offsets[i], m[:, 1] + fb.offsets[j]], 1))
    return np.unique(np.vstack(out), axis=0) if out else np.zeros((0, 2), np.int64)


def methods_A(A, B, M, R, cache):
    t0 = time.time()
    key = lambda p: str(Path(p.image).resolve())  # noqa: E731
    DA = np.stack([cache.get_or(("d", key(p)), lambda p=p: R.describe(p.image)) for p in A.cap.panos])
    DB = np.stack([R.describe(p.image) for p in B.cap.panos])
    S = shifted_similarity(DA, DB)
    k = global_shift(S)          # recorded only: with little overlap it can be 180 deg off (area25 splits)
    Smax = S.max(-1)             # rank A panos by their best similarity over all view shifts
    pairs = [(int(a), b) for b in range(len(B.cap.panos)) for a in np.argsort(-Smax[:, b])[:TOP_K]]
    fA = [cache.get_or(("f", key(p)), lambda p=p: M.extract(p.image)) for p in A.cap.panos]
    fB = [M.extract(p.image) for p in B.cap.panos]
    W, H = fA[0].size
    ptA = [A.kp_to_point(i, f.xy) for i, f in enumerate(fA)]
    ptB = [B.kp_to_point(i, f.xy) for i, f in enumerate(fB)]
    pq, ro, rd, rX, n_raw = [], [], [], [], 0
    for a, b in pairs:
        m = cross_match(M, fA[a], fB[b])
        n_raw += len(m)
        if not len(m):
            continue
        pa, pb = ptA[a][m[:, 0]], ptB[b][m[:, 1]]
        has = pa >= 0
        xy = fB[b].xy[m[has, 1]]
        ro.append(np.repeat(B.cap.panos[b].center[None], has.sum(), 0))
        rd.append(pixel_to_ray(xy[:, 0], xy[:, 1], W, H, B.conv, B.cap.panos[b].tilt))
        rX.append(A.xyz[pa[has]])
        both = has & (pb >= 0)
        pq.append(np.stack([pb[both], pa[both]], 1))
    del fB
    torch.cuda.empty_cache()
    t_match = time.time() - t0
    pq = np.unique(np.vstack(pq), axis=0) if pq else np.zeros((0, 2), int)
    info = {"view_shift_k": k, "pano_pairs": len(pairs), "raw_matches": n_raw, "pairs_3d3d": int(len(pq)),
            "rays": int(sum(len(x) for x in rX)), "match_s": round(t_match, 1)}
    res = {}
    t1 = time.time()
    T1, inl = AL.ransac_4dof(B.xyz[pq[:, 0]], A.xyz[pq[:, 1]], thresh=RANSAC_M) if len(pq) >= 3 else (None, None)
    res["A1"] = (T1, dict(info, inliers=int(inl.sum()) if inl is not None else 0), t_match + time.time() - t1)
    t2 = time.time()
    T2, inl2 = None, None
    if T1 is not None and rX:
        T2, inl2, _ = AL.refine_rays(T1, np.vstack(ro), np.vstack(rd), np.vstack(rX), thresh_deg=RAY_DEG)
    res["A2"] = (T2, dict(info, ray_inliers=int(inl2.sum()) if inl2 is not None else 0),
                 res["A1"][2] + time.time() - t2)
    return res


def cloud(out, name):
    return o3d.io.read_point_cloud(str(out / "phase2" / name / "dense.ply"))


def mesh_cloud(out):
    m = o3d.io.read_triangle_mesh(str(out / "phase2/dense/mesh.ply"))
    m.compute_triangle_normals()
    n = min(int(m.get_surface_area() / MESH_SAMPLE ** 2), 3_000_000)
    return m.sample_points_uniformly(number_of_points=n, use_triangle_normal=True)


def icp(src, tgt_prep, T0, rng, radii=(0.3, 0.15, 0.08, 0.04, 0.03)):
    S = np.asarray(src.voxel_down_sample(ICP_SRC_VOXEL).points)
    if len(S) > ICP_MAX_SRC:
        S = S[rng.choice(len(S), ICP_MAX_SRC, replace=False)]
    return AL.icp_4dof(S, np.asarray(tgt_prep.points), np.asarray(tgt_prep.normals), T0, radii=radii)


def method_cloud(src, tgt, tgt_prep, rng):
    """Wall-map global search (FPFH matches were 0.01-0.1 % correct between
    scans), then ICP from each candidate; keep the candidate ICP fits best."""
    t0 = time.time()
    cands, ginfo = AL.global_wallmap(src, tgt)
    best = None
    for k, Tg in enumerate(cands):                       # coarse ICP to rank candidates
        T, iinfo = icp(src, tgt_prep, Tg, rng, radii=(0.3, 0.15, 0.08))
        f = iinfo.get("inlier_frac", 0)
        if best is None or f > best[2]:
            best = (T, Tg, f, k)
    if best is None:
        return None, dict(ginfo, fail="no wall-map candidate"), time.time() - t0, None
    Tc, Tg, _, k = best
    T, iinfo = icp(src, tgt_prep, Tc, rng, radii=(0.04, 0.03))
    return T, dict(ginfo, chosen_candidate=k, icp=iinfo), time.time() - t0, Tg


def score(T, Tt, B):
    if T is None:
        return {"pass": False, "failed": True}
    dyaw = np.degrees(abs((AL.yaw_of(T) - AL.yaw_of(Tt) + np.pi) % (2 * np.pi) - np.pi))
    C = np.stack([p.center for p in B.cap.panos])
    ec = AL.apply(T, C) - AL.apply(Tt, C)
    ex = np.linalg.norm(AL.apply(T, B.xyz) - AL.apply(Tt, B.xyz), axis=1)
    r = {"yaw_err_deg": round(float(dyaw), 4),
         "cam_err_cm_mean": round(100 * float(np.linalg.norm(ec, axis=1).mean()), 2),
         "cam_err_cm_max": round(100 * float(np.linalg.norm(ec, axis=1).max()), 2),
         "rmse_cm": round(100 * float(np.sqrt((ex ** 2).mean())), 2),
         "z_err_cm": round(100 * float(ec[:, 2].mean()), 2)}
    r["pass"] = bool(r["yaw_err_deg"] < PASS["yaw_deg"] and r["rmse_cm"] < PASS["rmse_cm"])
    return r


def main(split_root, only=None, methods=None):
    split_root = Path(split_root)
    manifest = json.loads((split_root / "splits.json").read_text())
    methods = methods or METHODS
    out = split_root / "phase3"
    out.mkdir(exist_ok=True)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    cache = Cache()
    M = R = None
    rng = np.random.default_rng(0)
    for e in manifest:
        name = f"{e['split']}/{e['seed']}"
        if only and name not in only:
            continue
        if not all((ROOT / e[h]["out"] / "phase2/dense/dense.json").exists() for h in ("A", "B")):
            print(name, "not built yet, skipped", flush=True)
            continue
        A, B = Half(e["A"]), Half(e["B"])
        Tt = np.array(e["T_true_A_from_B"])
        row = results.get(name, {})
        print(f"== {name}: yaw {e['yaw_deg']:.2f}, t {e['t']}", flush=True)
        if any(m.startswith("A") for m in methods):
            if M is None:
                M, R = Matcher("cuda"), Retriever("cuda")
            for m, (T, info, sec) in methods_A(A, B, M, R, cache).items():
                if m in methods:
                    row[m] = {"T": None if T is None else T.tolist(), "info": info, "seconds": round(sec, 1), **score(T, Tt, B)}
        dense_need = {"B": "dense", "B06": "dense_t06", "A1+ICP": "dense", "A2+ICP": "dense"}
        tp = {}
        for m in methods:
            if m in ("A1", "A2"):
                continue
            if m == "C":
                src, tgt = mesh_cloud(B.out), mesh_cloud(A.out)
                tgt_p = AL.prep(tgt, ICP_TGT_VOXEL, 3 * ICP_TGT_VOXEL)
            else:
                nm = dense_need[m]
                src, tgt = cloud(B.out, nm), cloud(A.out, nm)
                if nm not in tp:
                    tp[nm] = cache.get_or(("prep", str(A.out), nm), lambda: AL.prep(tgt, ICP_TGT_VOXEL, 3 * ICP_TGT_VOXEL))
                tgt_p = tp[nm]
            if m in ("A1+ICP", "A2+ICP"):
                base = row.get(m.split("+")[0], {})
                if not base.get("T"):
                    row[m] = {"T": None, "info": {"fail": "no image result to refine"}, "seconds": 0, **score(None, Tt, B)}
                    continue
                t0 = time.time()
                T, info = icp(src, tgt_p, np.array(base["T"]), rng)
                row[m] = {"T": T.tolist(), "info": info, "seconds": round(base["seconds"] + time.time() - t0, 1), **score(T, Tt, B)}
            else:
                T, info, sec, Tg = method_cloud(src, tgt, tgt_p, rng)
                row[m] = {"T": None if T is None else T.tolist(), "info": info, "seconds": round(sec, 1),
                          "global_only": score(Tg, Tt, B) if Tg is not None else None, **score(T, Tt, B)}
        for m in methods:
            r = row.get(m, {})
            print(f"  {m:7s} pass={r.get('pass')} yaw={r.get('yaw_err_deg')} rmse_cm={r.get('rmse_cm')} "
                  f"cam_max_cm={r.get('cam_err_cm_max')} z_cm={r.get('z_err_cm')} s={r.get('seconds')}", flush=True)
        results[name] = row
        res_path.write_text(json.dumps(results, indent=1))
    write_table(results, out / "results.md")


def write_table(results, path):
    lines = ["| split/seed | method | pass | yaw err (deg) | RMS (cm) | camera max (cm) | z (cm) | seconds |",
             "|---|---|---|---|---|---|---|---|"]
    for name, row in results.items():
        for m in METHODS:
            r = row.get(m)
            if r is None:
                continue
            lines.append(f"| {name} | {m} | {'yes' if r.get('pass') else 'NO'} | {r.get('yaw_err_deg', '—')} | "
                         f"{r.get('rmse_cm', '—')} | {r.get('cam_err_cm_max', '—')} | {r.get('z_err_cm', '—')} | {r.get('seconds')} |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    meth = a[a.index("--methods") + 1].split(",") if "--methods" in a else None
    main(a[0], only, meth)
