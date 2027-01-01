"""Pack pipeline outputs of several runs (MoGe-2 only) for the local 3D viewer (viewer/index.html).

Writes viewer/data/<capture>/:
  meta.json                cameras, runs (name, key, idea, metrics), raycast panos
  anchors_<run>.bin        float32 xyz (N,3) + uint8 rgb (N,3) of the sparse anchors of each run
  obs_<run>.bin            int32 point, int32 pano, float32 x, float32 y (pixels in the 4096 equirect)
  cloud_<run>.bin          dense cloud downsampled to VOXEL (float32 xyz + uint8 rgb)
  mesh_<run>.ply           TSDF mesh decimated to MESH_TRIANGLES (binary PLY with colours)
  depth/<run>/<i>.jpg      metric depth of each raycast pano (turbo, log scale 0.5-10 m)
  err/<run>/<i>.jpg        depth error vs Matterport raycasts at the hits (blue near, red far, +-30 cm), evaluation only
  raycast.bin              Matterport raycast hits (evaluation only), float32 xyz + int32 pano index
  panos/<index>.jpg        2048x1024 panorama thumbnails
  views_<v>.bin            optimal view (scripts/p3_views.py) of variant v: int32 n, float32 xyz (n,3), int16 owner camera
                           (viewer camera i, -1 none), uint8 face, int32 ptr (ncam+1), int32 margin voxel indices per camera
  vp/                      optimal view on the fused E surface mesh + marked 360 deg images: tools/build_views_page.py
  views/<v>/<i>.jpg        the 6 cube faces of camera i, dimmed outside core + margin, margin band yellow

usage: python tools/build_viewer.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 viewer/data/T243
  (360 deg optimal-view images of E_surf_reg: tools/views_equirect.py, copied as views/E_surf_reg/eq_<i>.jpg)
       python tools/build_viewer.py data/T243_9Mjc534HGfP --views-only viewer/data/T243   (only the optimal-view layers)
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

VOXEL = 0.03
MESH_TRIANGLES = 400_000
RAYCAST_PER_PANO = 25_000
VIEWS = [  # key, name, views dir, one-line idea
    ("v0", "v0: cos θ / d", "outputs/T243_D/views", "score |cos incidence| / distance x (cosine to cube-face axis)^4"),
    ("near", "nearest visible", "outputs/T243_D/views_gate_edge0", "score 1 / distance, incidence only as a gate (cos >= 0.5), no face-edge factor"),
    ("dist", "distance only", "outputs/T243_D/views_dist", "score 1 / distance; no incidence, no face-edge factor (face = the one containing the point)"),
    ("dist_ne", "distance only, no edge rule", "outputs/T243_D/views_dist_noedge", "distance only; visibility ignores the 3x3 depth-edge rule (it falsely removes grazing ceilings)"),
    ("E_dist", "run E, distance only", "outputs/T243_E/views", "distance only on run E (no depth-edge rule in cloud, visibility and faces)"),
    ("E_surf", "run E surface, distance only", "outputs/T243_E/views_surface", "distance only on the consistent surface: one fused mesh drawn into every pano as its depth (p3_surface.py)"),
    ("E_surf_reg", "run E surface + superpixel clean-up", "outputs/T243_E/views_surface_reg", "as 'run E surface', then per face: owner label -> majority per superpixel (SLIC), islands and holes < 1 % of the face removed, margin = 8 px band around the cleaned core (face images only; the 3D voxels show the owners before the clean-up)"),
]
FACES = {"front": (180, 0), "right": (270, 0), "back": (0, 0), "left": (90, 0), "up": (0, 90), "down": (0, -90)}
RUNS = [  # key, name, output dir, one-line idea
    ("A", "A", "outputs/T243", "past_overall_plan.md baseline: anchors scale MoGe-2 depth (sh2), neighbour check, TSDF"),
    ("B", "B", "outputs/T243_B", "A + floor / wall planes as virtual anchors in the scale fit, far / outside anchors dropped"),
    ("C2", "C", "outputs/T243_Cg", "B + keypoint correction (contrast mask, match confidence >= 0.5) + window-glass masking (view through glass out of the scale fit and cloud, panes as planes) + plane override after the scale fit (floor at camera height, flat vertical walls / doors)"),
    ("D", "D", "outputs/T243_D", "C + local depth refinement: scale correction map from anchors, cross-view consensus of neighbouring panos (points kept only thanks to it are approximate)"),
    ("E", "E", "outputs/T243_E", "D without the 3x3 depth-edge rule (it also removed smooth grazing surfaces such as ceilings)"),
]
CLASSES = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}


def write_points(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write(np.int32(len(xyz)).tobytes())
        f.write(np.ascontiguousarray(xyz, np.float32).tobytes())
        f.write(np.ascontiguousarray(rgb, np.uint8).tobytes())


def write_obs(path, sp):
    op, opn, oxy = sp["obs_point"].astype(np.int32), sp["obs_pano"].astype(np.int32), sp["obs_xy"].astype(np.float32)
    order = np.argsort(op, kind="stable")
    with open(path, "wb") as f:
        f.write(np.int32(len(op)).tobytes())
        for a in (op[order], opn[order], oxy[order, 0].copy(), oxy[order, 1].copy()):
            f.write(np.ascontiguousarray(a).tobytes())
    return len(op)


def write_views(cap, dst):
    from panopc.sphere import render_view, view_rays
    i_of = {p.index: i for i, p in enumerate(cap.panos)}; out = []
    for key, name, vdir, idea in VIEWS:
        z = np.load(ROOT / vdir / "voxels.npz"); n = len(z["xyz"])
        own = np.array([i_of.get(int(o), -1) if o >= 0 else -1 for o in z["owner"]], np.int16)
        ptr = np.zeros(len(cap.panos) + 1, np.int64); parts = [np.zeros(0, np.int32)] * len(cap.panos)
        for j, pi in enumerate(z["margin_pano"]):
            parts[i_of[int(pi)]] = z["margin_idx"][z["margin_ptr"][j]:z["margin_ptr"][j + 1]]
        ptr[1:] = np.cumsum([len(q) for q in parts])
        with open(dst / f"views_{key}.bin", "wb") as f:
            f.write(np.int32(n).tobytes()); f.write(z["xyz"].astype(np.float32).tobytes()); f.write(own.tobytes())
            f.write(z["face"].astype(np.uint8).tobytes()); f.write(b"\0" * ((-(n * 15)) % 4))          # pad to 4 bytes
            f.write(ptr.astype(np.int32).tobytes()); f.write(np.concatenate(parts).astype(np.int32).tobytes())
        ft = pd.read_csv(ROOT / vdir / "faces_to_process.csv"); summ = json.loads((ROOT / vdir / "summary.json").read_text())
        (dst / "views" / key).mkdir(parents=True, exist_ok=True); per = {}
        for fz in sorted((ROOT / vdir / "faces").glob("*.npz")):
            pidx = int(fz.stem.split("_")[0]); i = i_of[pidx]; m = np.load(fz); eq = cv2.imread(str(cap.panos[i].image)); tiles = []
            for fi, (yaw, pitch) in enumerate(FACES.values()):
                im, _, _ = render_view(eq, view_rays(yaw, pitch, 90.0, 512)); core, marg = m["core"][fi], m["core_margin"][fi]
                ov = im.copy(); ov[~marg] = (ov[~marg] * 0.3).astype(np.uint8); band = marg & ~core
                ov[band] = (0.5 * ov[band] + 0.5 * np.array([0, 200, 255])).astype(np.uint8)
                ov = cv2.resize(ov, (240, 240), interpolation=cv2.INTER_AREA)
                cv2.putText(ov, f"{list(FACES)[fi]} {100 * core.mean():.0f}%", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                tiles.append(ov)
            cv2.imwrite(str(dst / "views" / key / f"{i}.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 78])
            r = ft[ft.pano == pidx]
            per[i] = {"owned_m2": round(float((own == i).sum() * 0.05 ** 2), 1), "faces": [f for f, pr in zip(r.face, r.process) if pr],
                      "core_pct": [float(v) for v in r.core_pct]}
        out.append({"key": key, "name": name, "idea": idea, "per_cam": per, "equirect": (dst / "views" / key / "eq_0.jpg").exists(),
                    "summary": {k: summ[k] for k in ("regions", "faces_to_process", "faces", "core_pct_of_processed_faces_median")}})
        print(f"views {key}: {n} voxels", flush=True)
    return out


def main(cap_dir, rc_dir, seg_dir, dst):
    cap = load_capture(cap_dir); dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "panos").mkdir(parents=True)
    conv = Convention(**json.loads((ROOT / "outputs/T243/phase1/calibration.json").read_text())["calibrated"]["convention"])
    cams = []
    for i, p in enumerate(cap.panos):
        cv2.imwrite(str(dst / "panos" / f"{i}.jpg"), cv2.resize(cv2.imread(str(p.image)), (2048, 1024), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
        hd = pixel_to_ray(np.array([960.0]), np.array([480.0]), 1920, 960, conv, p.tilt)[0]      # pano image centre direction
        cams.append({"i": i, "index": p.index, "id": p.sweep_id, "room": p.room, "floor": p.floor_seq,
                     "c": [round(float(v), 4) for v in p.center], "floor_z": round(float(p.floor_point[2]), 4),
                     "heading": [round(float(v), 4) for v in hd]})
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    rc_idx = [i for i, p in enumerate(cap.panos) if p.sweep_id in rc]
    runs = []
    for key, name, out, idea in RUNS:
        root = ROOT / out
        sp = np.load(root / "phase2/sparse.npz")
        write_points(dst / f"anchors_{key}.bin", sp["xyz"], sp["rgb"]); nobs = write_obs(dst / f"obs_{key}.bin", sp)
        pc = o3d.io.read_point_cloud(str(root / "phase2/dense/dense.ply")).voxel_down_sample(VOXEL)
        write_points(dst / f"cloud_{key}.bin", np.asarray(pc.points), (np.asarray(pc.colors) * 255).astype(np.uint8))
        mesh = o3d.io.read_triangle_mesh(str(root / "phase2/dense/mesh.ply")); n0 = len(mesh.triangles)
        mesh = mesh.simplify_quadric_decimation(MESH_TRIANGLES); mesh.remove_unreferenced_vertices()
        o3d.io.write_triangle_mesh(str(dst / f"mesh_{key}.ply"), mesh, write_ascii=False, write_vertex_normals=False)
        dj = json.loads((root / "phase2/dense/dense.json").read_text())["summary"]
        # depth + error images and metrics on the raycast panos
        scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
        (dst / "depth" / key).mkdir(parents=True); (dst / "err" / key).mkdir(parents=True)
        alle, alld, cls, per = [], [], {c: [] for c in CLASSES}, {}
        for i in rc_idx:
            p = cap.panos[i]
            D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth")
            h, w = D.shape
            t = np.clip((np.log(np.clip(D, 0.5, 10)) - np.log(0.5)) / (np.log(10) - np.log(0.5)), 0, 1)
            dimg = cv2.applyColorMap((255 * t).astype(np.uint8), cv2.COLORMAP_TURBO); dimg[~valid] = (dimg[~valid] * 0.25).astype(np.uint8)
            cv2.imwrite(str(dst / "depth" / key / f"{i}.jpg"), cv2.resize(dimg, (960, 480), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
            hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
            ok = valid[yi, xi] & (dr > 0.3) & (dr < 8); e = D[yi, xi][ok] - dr[ok]
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA); c = (img * 0.3).astype(np.uint8)
            c[yi[ok], xi[ok]] = cv2.applyColorMap(np.uint8(np.clip(e / 0.3 * 127 + 128, 0, 255))[:, None], cv2.COLORMAP_JET)[:, 0]
            c = cv2.dilate(c, np.ones((3, 3), np.uint8))
            cv2.imwrite(str(dst / "err" / key / f"{i}.jpg"), cv2.resize(c, (960, 480), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
            sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"][yi[ok], xi[ok]]
            for k, ids in CLASSES.items():
                cls[k].append(e[np.isin(sg, ids)])
            alle.append(e); alld.append(dr[ok])
            per[i] = {"median_cm": round(100 * float(np.median(np.abs(e))), 1), "p90_cm": round(100 * float(np.percentile(np.abs(e), 90)), 1),
                      "within5_pct": round(100 * float((np.abs(e) < 0.05).mean()), 1)}
        e = np.concatenate(alle); dd = np.concatenate(alld)
        met = {"anchors": int(len(sp["xyz"])), "observations": nobs, "cloud_M": round(dj["dense_points"] / 1e6, 2), "mesh_M": round(n0 / 1e6, 2),
               "kept_pct": dj.get("kept_pct_median"), "rejected_pct": dj.get("rejected_pct_median"), "unchecked_pct": dj.get("unverified_pct_median"),
               "err_median_cm": round(100 * float(np.median(np.abs(e))), 2), "err_p90_cm": round(100 * float(np.percentile(np.abs(e), 90)), 1),
               "within5_pct": round(100 * float((np.abs(e) < 0.05).mean()), 1),
               **{f"{k}_cm": round(100 * float(np.median(np.abs(np.concatenate(v)))), 2) for k, v in cls.items()},
               "far_4_8m_cm": round(100 * float(np.median(np.abs(e[(dd >= 4) & (dd < 8)]))), 1)}
        runs.append({"key": key, "name": name, "idea": idea, "metrics": met, "per_pano": per,
                     "cloud_points": len(pc.points), "mesh_triangles": len(mesh.triangles), "mesh_triangles_full": n0})
        print(f"{name}: anchors {len(sp['xyz'])}, cloud {len(pc.points)}, mesh {n0}->{len(mesh.triangles)}, depth {met['err_median_cm']} cm", flush=True)
    # raycast hits (evaluation only)
    rng = np.random.default_rng(0); rc_xyz, rc_pano = [], []
    for i in rc_idx:
        hh = np.load(rc[cap.panos[i].sweep_id])["hits"]; hh = hh[rng.choice(len(hh), min(RAYCAST_PER_PANO, len(hh)), replace=False)]
        rc_xyz.append(hh); rc_pano.append(np.full(len(hh), i, np.int32))
    xyz = np.concatenate(rc_xyz); pano = np.concatenate(rc_pano)
    with open(dst / "raycast.bin", "wb") as f:
        f.write(np.int32(len(xyz)).tobytes()); f.write(xyz.astype(np.float32).tobytes()); f.write(pano.astype(np.int32).tobytes())
    meta = {"capture": cap.name, "equirect": [4096, 2048], "cameras": cams, "runs": runs, "raycast_panos": rc_idx, "voxel_m": VOXEL,
            "views": write_views(cap, dst), "extra_meshes": write_extra_meshes(dst)}
    (dst / "meta.json").write_text(json.dumps(meta))


EXTRA_MESHES = [  # key, name, mesh file
    ("E_surface", "E consistent surface (fused mesh)", "outputs/T243_E/surface/mesh.ply"),
]


def write_extra_meshes(dst):
    out = []
    for key, name, f in EXTRA_MESHES:
        mesh = o3d.io.read_triangle_mesh(str(ROOT / f)); n0 = len(mesh.triangles)
        mesh = mesh.simplify_quadric_decimation(MESH_TRIANGLES); mesh.remove_unreferenced_vertices()
        o3d.io.write_triangle_mesh(str(dst / f"mesh_{key}.ply"), mesh, write_ascii=False, write_vertex_normals=False)
        out.append({"key": key, "name": name, "triangles_full": n0}); print(f"extra mesh {key}: {n0} -> {len(mesh.triangles)}", flush=True)
    return out


def views_only(cap_dir, dst):
    dst = Path(dst); meta = json.loads((dst / "meta.json").read_text())
    meta["views"] = write_views(load_capture(cap_dir), dst); meta["extra_meshes"] = write_extra_meshes(dst)
    (dst / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    if sys.argv[2] == "--views-only":
        views_only(sys.argv[1], sys.argv[3])
    else:
        main(*sys.argv[1:5])
