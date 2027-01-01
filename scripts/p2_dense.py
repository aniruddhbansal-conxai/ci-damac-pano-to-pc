"""Phase 2.3: dense point cloud and dollhouse mesh from scaled MoGe depth.

1. Metric depth per pano: MoGe distance x the scale model (scale / affine /
   sh2, from depth_scale.json) with the lowest held-out error for that pano.
   Dropped: depth edges, nadir (tripod), < 0.2 m, > 8 m.
2. Neighbour cross-check on a stride-2 grid. Each point is projected into up
   to K nearby panos:
     agree      neighbour's depth matches within max(5 %, 3 cm)
     contradict neighbour sees through the point (its surface is farther)
   Kept: agree >= 1 and agree > contradict. Points no neighbour can check
   (agree = contradict = 0) go to dense_unverified.ply for review.
3. Kept points merged per floor, 1 cm voxels -> dense_floor<k>.ply, dense.ply.
4. TSDF dollhouse mesh (Open3D, 2 cm voxels) from 6 cube-face depth images
   per pano, filtered depth only -> mesh_floor<k>.ply, mesh.ply. Per-pano keep / unverified masks -> masks/<sweep>.npz.
5. Review: top-down wall slices per floor (0.3-2.0 m above the storey level)
   with sparse points in red, and distance from sparse points (seen by >= 3
   panos) to the nearest dense point.

World frame: z up, metres (Matterport model frame).

usage: python scripts/p2_dense.py data/T243_9Mjc534HGfP outputs/T243
         [--max-dist 8] [--min-cos 0] [--out dense] [--no-mesh]
  --max-dist  drop depth beyond this range (m)
  --min-cos   drop pixels seen at grazing angles: |cos(ray, surface normal)| below this
              (0.3 = more than ~73 deg from facing)
  --max-tol   cap on the agreement tolerance (m); default none (5 % of depth, >= 3 cm)
  --min-angle a neighbour's agreement counts only if its ray to the point differs
              from this pano's ray by at least this many degrees
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_lonlat, pixel_to_ray, ray_to_pixel  # noqa: E402
from p2_scale import features  # noqa: E402

MODELS = ("scale", "affine", "sh2")
STRIDE = 2                      # point grid on the 1920x960 depth map
MIN_DIST, MAX_DIST = 0.2, 8.0
NADIR_DEG = -65
EDGE_RATIO = 1.04               # 3x3 max/min depth ratio above this = depth edge
REL_TOL, ABS_TOL = 0.05, 0.03
K_NEIGH, NEIGH_RADIUS, NEIGH_DZ = 8, 6.0, 2.0
VOXEL = 0.01
TSDF_VOXEL, TSDF_TRUNC, FACE = 0.02, 0.10, 512
MIN_TRIANGLES = 500
TRUST_MIN_COS = 0.3            # --trust-planes: plane points kept only if the view is not grazing
SLICE = (0.3, 2.0)              # wall slice above storey level (m)
SLICE_RES = 0.02


def incidence_cos(D, rays, step=2):
    """|cos| of the angle between each pixel's ray and the surface normal,
    normal from the depth map (central differences, `step` px). 1 = facing."""
    X = D[..., None] * rays
    du = np.roll(X, -step, axis=1) - np.roll(X, step, axis=1)
    dv = np.zeros_like(X)
    dv[step:-step] = X[2 * step:] - X[:-2 * step]
    n = np.cross(du, dv)
    nn = np.linalg.norm(n, axis=-1)
    c = np.abs((n * rays).sum(-1)) / np.maximum(nn, 1e-12)
    c[:step], c[-step:] = 1, 1
    return c.astype(np.float32)


def metric_depth(p, conv, row, params, depth_dir, max_dist=MAX_DIST, min_cos=0.0, planes=True, refine=True, consensus=True):
    """Metric depth of one pano. Version C, each step applied when its file exists in <phase2>:
      scalemap/<sweep>.npz   local scale correction after the scale fit (p2_refine.py --scalemap; refine=False: off)
      planes/<sweep>.npz     plane depths replace the depth where the mask is set (p2_planes.py; planes=False: off)
      consensus/<sweep>.npz  ratio towards the neighbours' median, not on plane pixels (p2_refine.py --consensus)
      glass/<sweep>.npz      view through window glass invalid (p2_glass.py)
      bounds.json            pixels whose 3D point is outside the villa / plot box invalid (tools/villa_bounds.py)
      depth_rules.json       per-run switches, e.g. {"edge_rule": false} drops the 3x3 depth-edge rule (run E)"""
    z = np.load(depth_dir / f"{p.sweep_id}.npz")
    dist = z["dist"].astype(np.float32)
    h, w = dist.shape
    vv, uu = np.mgrid[0:h, 0:w]
    rays = pixel_to_ray(uu.ravel(), vv.ravel(), w, h, conv, p.tilt).reshape(h, w, 3)
    model = min(MODELS, key=lambda m: row[m]["rel_median_pct"])
    F = features(model, np.log(np.maximum(dist, 1e-6)).ravel(), rays.reshape(-1, 3))
    D = (dist * np.exp(F @ np.array(params[model])).reshape(h, w)).astype(np.float32)
    ph2 = Path(depth_dir).parent
    sf = ph2 / "scalemap" / f"{p.sweep_id}.npz"
    if refine and sf.exists():
        D = (D * np.exp(cv2.resize(np.load(sf)["c"], (w, h), interpolation=cv2.INTER_LINEAR))).astype(np.float32)
    pf = ph2 / "planes" / f"{p.sweep_id}.npz"
    pane, pmask = None, np.zeros((h, w), bool)
    if planes and pf.exists():
        zp = np.load(pf); pmask = zp["mask"]; D = np.where(pmask, zp["depth"].astype(np.float32), D)
        pane = zp["source"] == 7                                         # window pane plane (glass)
    cf = ph2 / "consensus" / f"{p.sweep_id}.npz"
    if planes and refine and consensus and cf.exists():
        ratio = cv2.resize(np.load(cf)["ratio"], (w, h), interpolation=cv2.INTER_LINEAR)
        D = np.where(pmask, D, D * ratio).astype(np.float32)
    rf = ph2 / "depth_rules.json"                                       # per-run switches; absent = all rules on (runs A-D)
    rules = json.loads(rf.read_text()) if rf.exists() else {}
    if rules.get("edge_rule", True):
        k = np.ones((3, 3), np.uint8)
        edge = cv2.dilate(D, k) / np.maximum(cv2.erode(D, k), 1e-6) > EDGE_RATIO
    else:                                                               # run E: the 3x3 ratio also removed smooth grazing surfaces
        edge = np.zeros((h, w), bool)
    _, lat = pixel_lonlat(uu, vv, w, h)
    valid = z["mask"] & ~edge & (D > MIN_DIST) & (D < max_dist) & (np.degrees(lat) > NADIR_DEG)
    if min_cos > 0:
        valid &= incidence_cos(D, rays) >= min_cos
    bf = ph2 / "bounds.json"                                            # villa / plot box (tools/villa_bounds.py, editable)
    if bf.exists():
        bj = json.loads(bf.read_text()); L = bj["limits_rotated_frame_m"]; ang = np.radians(bj["axes_angle_deg"])
        X = p.center + D[..., None] * rays
        u = np.cos(ang) * X[..., 0] + np.sin(ang) * X[..., 1]; v = -np.sin(ang) * X[..., 0] + np.cos(ang) * X[..., 1]
        valid &= (u > L["umin"]) & (u < L["umax"]) & (v > L["vmin"]) & (v < L["vmax"]) & (X[..., 2] > L["zmin"]) & (X[..., 2] < L["zmax"])
    gf = Path(depth_dir).parent / "glass" / f"{p.sweep_id}.npz"            # view through window glass (p2_glass.py)
    if gf.exists():
        g = np.load(gf)["mask"]
        if pane is not None:
            g = g & ~pane                                                # the pane itself stays valid
            valid |= pane & z["mask"] & (D > MIN_DIST) & (D < max_dist)
        valid &= ~g
    return D, valid, rays, model


def to_pcd(pts, col):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    pc.colors = o3d.utility.Vector3dVector(col.astype(np.float64) / 255)
    return pc


def cube_faces():
    """Camera->world rotations (columns: right, down, forward) of 6 cube faces."""
    out = []
    for f in np.concatenate([np.eye(3), -np.eye(3)]):
        up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.5 else np.array([0, 1.0, 0])
        up = up - (up @ f) * f
        down = -up / np.linalg.norm(up)
        out.append(np.stack([np.cross(down, f), down, f], 1))
    return out


def integrate(vol, p, D, keep_full, conv, max_dist=MAX_DIST):
    h, w = D.shape
    img = np.ascontiguousarray(cv2.imread(str(p.image))[..., ::-1])
    H0, W0 = img.shape[:2]
    g = (np.arange(FACE) + 0.5 - FACE / 2) / (FACE / 2)
    cu, cv_ = np.meshgrid(g, g)
    cam = np.stack([cu, cv_, np.ones_like(cu)], -1).reshape(-1, 3)
    norm = np.linalg.norm(cam, axis=1)
    intr = o3d.camera.PinholeCameraIntrinsic(FACE, FACE, FACE / 2, FACE / 2, FACE / 2 - 0.5, FACE / 2 - 0.5)
    for R in cube_faces():
        r = (cam / norm[:, None]) @ R.T
        x, y = ray_to_pixel(r, w, h, conv, p.tilt)
        xi = np.round(x).astype(int) % w
        yi = np.clip(np.round(y).astype(int), 0, h - 1)
        depth = np.where(keep_full[yi, xi], D[yi, xi], 0) / norm
        X, Y = ray_to_pixel(r, W0, H0, conv, p.tilt)
        col = cv2.remap(img, X.reshape(FACE, FACE).astype(np.float32), Y.reshape(FACE, FACE).astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(col)),
            o3d.geometry.Image(depth.reshape(FACE, FACE).astype(np.float32)),
            depth_scale=1.0, depth_trunc=max_dist, convert_rgb_to_intensity=False)
        E = np.eye(4)
        E[:3, :3] = R.T
        E[:3, 3] = -R.T @ p.center
        vol.integrate(rgbd, intr, E)


def clean_mesh(mesh):
    tc, nt, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(nt)[np.asarray(tc)] < MIN_TRIANGLES)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def slice_png(path, pts, sparse, centers, level, headings=None):
    """Wall slice from above; headings (N,3): direction of each pano's image centre, drawn as arrows."""
    lo, hi = level + SLICE[0], level + SLICE[1]
    a = pts[(pts[:, 2] > lo) & (pts[:, 2] < hi), :2]
    s = sparse[(sparse[:, 2] > lo) & (sparse[:, 2] < hi), :2]
    mn = np.minimum(a.min(0), centers[:, :2].min(0)) - 0.5
    mx = np.maximum(a.max(0), centers[:, :2].max(0)) + 0.5
    W, H = (np.ceil((mx - mn) / SLICE_RES).astype(int) + 1)

    def px(q):
        return ((q[:, 0] - mn[0]) / SLICE_RES).astype(int), (H - 1 - (q[:, 1] - mn[1]) / SLICE_RES).astype(int)

    cnt = np.zeros((H, W), np.float32)
    u, v = px(a)
    np.add.at(cnt, (v, u), 1)
    g = 255 - np.clip(255 * np.log1p(cnt) / np.log1p(np.percentile(cnt[cnt > 0], 99)), 0, 255).astype(np.uint8)
    im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    s = s[(s[:, 0] > mn[0]) & (s[:, 0] < mx[0]) & (s[:, 1] > mn[1]) & (s[:, 1] < mx[1])]
    u, v = px(s)
    im[v, u] = (0, 0, 255)
    u, v = px(centers)
    for k, (x, y) in enumerate(zip(u, v)):
        cv2.circle(im, (int(x), int(y)), 5, (255, 120, 0), -1)
        if headings is not None:
            hd = headings[k, :2] / max(np.linalg.norm(headings[k, :2]), 1e-9)
            cv2.arrowedLine(im, (int(x), int(y)), (int(x + 25 * hd[0]), int(y - 25 * hd[1])), (255, 120, 0), 2, tipLength=0.35)
    cv2.putText(im, f"{SLICE_RES * 100:.0f} cm/px; grey = dense, red = sparse, blue = cameras (arrow = pano centre direction)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(path), im)


def main(capture_dir, out_root, max_dist=MAX_DIST, min_cos=0.0, out_name="dense", mesh=True,
         max_tol=np.inf, min_angle=0.0, trust_planes=False):
    t0 = time.time()
    cap = load_capture(capture_dir)
    panos = cap.panos
    out_root = Path(out_root)
    p2 = out_root / "phase2"
    out = p2 / out_name
    out.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((out_root / "phase1" / "calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text())
    rows = {r["index"]: r for r in scj["panos"]}
    skipped = [p.index for p in panos if p.sweep_id not in scj["params"]]
    if skipped:
        print(f"no depth scale (too few sparse points), skipped: {skipped}", flush=True)
        panos = [p for p in panos if p.sweep_id in scj["params"]]

    # 1. metric depth and stride-grid points
    Ds, Vs, P, C, G, PS, model_of = [], [], [], [], [], [], {}
    tag = any((p2 / "consensus" / f"{p.sweep_id}.npz").exists() for p in panos)   # verified / approximate tag
    Dn, Vn, Pn = [], [], []
    for p in panos:
        D, valid, rays, model = metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth",
                                             max_dist, min_cos)
        h, w = D.shape
        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]
        s = (slice(None, None, STRIDE), slice(None, None, STRIDE))
        sel = valid[s]
        P.append(p.center + D[s][sel][:, None] * rays[s][sel])
        C.append(img[s][sel])
        G.append(sel)
        pf = p2 / "planes" / f"{p.sweep_id}.npz"                       # plane source per point (0 = none)
        ps = np.load(pf)["source"][s][sel] if pf.exists() else np.zeros(int(sel.sum()), np.uint8)
        if trust_planes:                                               # not at grazing angles (streaks along rays)
            ps = np.where((incidence_cos(D, rays)[s][sel] >= TRUST_MIN_COS) & (ps != 7), ps, 0)   # not window panes
        PS.append(ps)
        Ds.append(D)
        Vs.append(valid)
        model_of[p.index] = model
        if tag:                                                        # depth without the consensus step
            D0, v0, _, _ = metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth", max_dist, min_cos, consensus=False)
            Dn.append(D0); Vn.append(v0); Pn.append(p.center + D0[s][sel][:, None] * rays[s][sel])
    print(f"depth loaded: {time.time() - t0:.0f}s", flush=True)

    # 2. neighbour cross-check
    cen = np.array([p.center for p in panos])
    keep, unver, stats, approx = [], [], [], []

    def votes(i, nb, X, Dl, Vl):
        agree = np.zeros(len(X), np.int16); contra = np.zeros(len(X), np.int16)
        for j in nb:
            q = panos[j]
            v = X - q.center
            dq = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / dq[:, None], w, h, conv, q.tilt)
            xi = np.round(x).astype(int) % w
            yi = np.clip(np.round(y).astype(int), 0, h - 1)
            Dq, ok = Dl[j][yi, xi], Vl[j][yi, xi]
            tol = np.clip(REL_TOL * Dq, ABS_TOL, max_tol)
            e = dq - Dq
            # a neighbour looking along almost the same ray cannot check depth along that ray
            cos_pq = ((X - panos[i].center) * v).sum(1) / np.maximum(np.linalg.norm(X - panos[i].center, axis=1) * dq, 1e-9)
            wide = cos_pq < np.cos(np.radians(min_angle))
            agree += ok & wide & (np.abs(e) < tol)
            contra += ok & (e < -tol)
        return agree, contra

    for i, p in enumerate(panos):
        dd = np.linalg.norm(cen - cen[i], axis=1)
        cand = np.where((dd < NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < NEIGH_DZ) & (np.arange(len(panos)) != i))[0]
        nb = cand[np.argsort(dd[cand])][:K_NEIGH]
        agree, contra = votes(i, nb, P[i], Ds, Vs)
        k = (agree >= 1) & (agree > contra)
        if trust_planes:                                               # points on a plane (floor / walls / doors)
            k |= PS[i] > 0                                             # are kept even if neighbours disagree
        u = (agree == 0) & (contra == 0) & ~k
        ap = np.zeros(len(k), bool)
        if tag:                                                        # verified = also kept without the consensus
            a0, c0 = votes(i, nb, Pn[i], Dn, Vn)
            k0 = ((a0 >= 1) & (a0 > c0)) | ((PS[i] > 0) if trust_planes else False)
            ap = k & ~k0
        keep.append(k)
        unver.append(u)
        approx.append(ap)
        stats.append({"index": p.index, "room": p.room, "floor": p.floor_seq, "model": model_of[p.index],
                      "neighbours": len(nb), "points": int(len(P[i])), "kept_pct": round(100 * float(k.mean()), 1),
                      "approximate_pct": round(100 * float(ap.mean()), 1),
                      "unverified_pct": round(100 * float(u.mean()), 1),
                      "rejected_pct": round(100 * float((~k & ~u).mean()), 1)})
    print(f"cross-check done: {time.time() - t0:.0f}s", flush=True)
    (out / "masks").mkdir(exist_ok=True)                               # per pano, full resolution: for p3_surface.py
    for i, p in enumerate(panos):
        full = []
        for m in (keep[i], unver[i]):
            g = np.zeros(G[i].shape, bool); g[G[i]] = m
            full.append(cv2.resize(g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) & Vs[i])
        np.savez_compressed(out / "masks" / f"{p.sweep_id}.npz", keep=full[0], unverified=full[1])

    # 3. merge per floor
    floors = sorted({p.floor_seq for p in panos})
    level = {f: float(np.median([p.floor_point[2] for p in panos if p.floor_seq == f and not p.room.startswith("Staircase")]
                                or [p.floor_point[2] for p in panos if p.floor_seq == f])) for f in floors}
    sp = np.load(p2 / "sparse.npz")
    sparse_all = sp["xyz"].astype(np.float64)
    sparse_good = sparse_all[sp["n_panos"] >= 3]
    floor_out, all_pts, all_col = {}, [], []
    for f in floors:
        ii = [i for i, p in enumerate(panos) if p.floor_seq == f]
        pts = np.concatenate([P[i][keep[i]] for i in ii])
        col = np.concatenate([C[i][keep[i]] for i in ii])
        pc = to_pcd(pts, col).voxel_down_sample(VOXEL)
        o3d.io.write_point_cloud(str(out / f"dense_floor{f}.ply"), pc)
        all_pts.append(pts)
        all_col.append(col)
        hdg = np.stack([pixel_to_ray(np.array([w / 2]), np.array([h / 2]), w, h, conv, panos[i].tilt)[0] for i in ii])
        slice_png(out / f"slice_floor{f}.png", np.asarray(pc.points), sparse_all, cen[ii], level[f], hdg)
        floor_out[f] = {"points": len(pc.points), "storey_level_z": round(level[f], 3)}
    dense = to_pcd(np.concatenate(all_pts), np.concatenate(all_col)).voxel_down_sample(VOXEL)
    o3d.io.write_point_cloud(str(out / "dense.ply"), dense)
    uv = to_pcd(np.concatenate([P[i][unver[i]] for i in range(len(panos))]),
                np.concatenate([C[i][unver[i]] for i in range(len(panos))])).voxel_down_sample(2 * VOXEL)
    o3d.io.write_point_cloud(str(out / "dense_unverified.ply"), uv)
    if tag:                                                            # approximate = kept only thanks to the consensus
        apc = to_pcd(np.concatenate([P[i][approx[i]] for i in range(len(panos))]),
                     np.concatenate([C[i][approx[i]] for i in range(len(panos))])).voxel_down_sample(VOXEL)
        o3d.io.write_point_cloud(str(out / "dense_approximate.ply"), apc)
    nn, _ = cKDTree(np.asarray(dense.points)).query(sparse_good)
    print(f"merged: {len(dense.points)} points, {time.time() - t0:.0f}s", flush=True)

    # 4. TSDF mesh per floor
    meshes = []
    for f in floors if mesh else []:
        vol = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=TSDF_VOXEL, sdf_trunc=TSDF_TRUNC, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        for i, p in enumerate(panos):
            if p.floor_seq != f:
                continue
            kg = np.zeros(G[i].shape, bool)
            kg[G[i]] = keep[i]
            kf = cv2.resize(kg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) & Vs[i]
            integrate(vol, p, Ds[i], kf, conv, max_dist)
        m = clean_mesh(vol.extract_triangle_mesh())
        o3d.io.write_triangle_mesh(str(out / f"mesh_floor{f}.ply"), m)
        floor_out[f]["mesh_triangles"] = len(m.triangles)
        meshes.append(m)
        print(f"mesh floor {f}: {len(m.triangles)} triangles, {time.time() - t0:.0f}s", flush=True)
    if meshes:
        combined = meshes[0]
        for m in meshes[1:]:
            combined += m
        o3d.io.write_triangle_mesh(str(out / "mesh.ply"), combined)

    kp = np.array([s["kept_pct"] for s in stats])
    summary = {
        "dense_points": len(dense.points), "unverified_points": len(uv.points), "floors": floor_out,
        "kept_pct_median": float(np.median(kp)), "kept_pct_p10": float(np.percentile(kp, 10)),
        "unverified_pct_median": float(np.median([s["unverified_pct"] for s in stats])),
        "rejected_pct_median": float(np.median([s["rejected_pct"] for s in stats])),
        "approximate_pct_median": float(np.median([s["approximate_pct"] for s in stats])),
        "models_used": {m: sum(v == m for v in model_of.values()) for m in MODELS},
        "sparse_to_dense_cm": {"sparse_points": int(len(sparse_good)), "median": round(100 * float(np.median(nn)), 2),
                               "p90": round(100 * float(np.percentile(nn, 90)), 2),
                               "within_5cm_pct": round(100 * float((nn < 0.05).mean()), 1)},
        "params": {"stride": STRIDE, "max_dist": max_dist, "min_cos": min_cos, "max_tol": float(max_tol),
                   "min_angle": min_angle, "rel_tol": REL_TOL, "abs_tol": ABS_TOL, "k_neigh": K_NEIGH,
                   "voxel": VOXEL, "tsdf_voxel": TSDF_VOXEL, "tsdf_trunc": TSDF_TRUNC},
        "seconds": round(time.time() - t0),
    }
    (out / "dense.json").write_text(json.dumps({"summary": summary, "panos": stats}, indent=1))
    print(json.dumps(summary, indent=1))
    for s in sorted(stats, key=lambda s: s["kept_pct"])[:8]:
        print(s)


if __name__ == "__main__":
    a = sys.argv[1:]

    def opt(name, default, cast):
        return cast(a[a.index(name) + 1]) if name in a else default

    main(a[0], a[1], max_dist=opt("--max-dist", MAX_DIST, float), min_cos=opt("--min-cos", 0.0, float),
         out_name=opt("--out", "dense", str), mesh="--no-mesh" not in a,
         max_tol=opt("--max-tol", np.inf, float), min_angle=opt("--min-angle", 0.0, float),
         trust_planes="--trust-planes" in a)
