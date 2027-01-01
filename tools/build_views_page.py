"""Data for the optimal-view mesh layer of viewer/index.html ("Surface mesh by owning camera"): the fused E surface with every triangle coloured by the camera
that analyses it, and every camera's 360 deg image with its own region marked.

Owner of a triangle = taken from the cleaned (superpixel-regularised) masks of p3_views.py, mapped to the equirect by
tools/views_equirect.py, so the 3D page and the images agree:
  camera k claims a triangle if its centre is visible from k (distance matches k's surface depth, surface/depth/<sweep>.npz)
  and falls in k's core mask; several claims -> the nearest camera; margin-only claims are kept as a second layer;
  no claim -> unassigned (grey).

Writes viewer/data/<capture>/vp/:
  mesh.bin      int32 nv, nf; float32 xyz (nv,3); uint8 rgb (nv,3) + pad; uint32 faces (nf,3); int16 owner (nf), int16 margin owner (nf)
  pick/<i>.png  owner + 1 of the surface seen at each pixel of camera i's pano (512x256; 0 = none)
  eq/<i>.jpg    camera i's pano (2048x1024): own region in full colour with an outline in the camera's colour,
                margin yellow, the rest dimmed
  meta.json     cameras (+ colour, owned area, core %), assignment stats

usage: python tools/build_views_page.py data/T243_9Mjc534HGfP outputs/T243_E imgs/T243/E/views_surface_reg/equirect/masks viewer/data/T243
"""
import colorsys
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

TRIANGLES = 600_000
MAX_D = 8.0
TOL_ABS, TOL_REL = 0.06, 0.03          # visibility: |distance - surface depth| < max(abs, rel * distance)
EQ_W = 2048
PICK_W = 512                           # owner map per pano for clicks in the 360 image (uint8, owner + 1)


def colours(n):
    """n distinct colours; golden-angle hues, alternating lightness so neighbours in index order also differ."""
    out = []
    for i in range(n):
        h = (i * 0.618034) % 1.0; l = (0.55, 0.42, 0.65)[i % 3]; s = (0.85, 0.75)[i % 2]
        out.append([int(255 * v) for v in colorsys.hls_to_rgb(h, l, s)])
    return out


def main(cap_dir, run, mask_dir, dst):
    cap = load_capture(cap_dir); run, mask_dir, dst = ROOT / run, Path(mask_dir), Path(dst) / "vp"
    (dst / "eq").mkdir(parents=True, exist_ok=True); (dst / "pick").mkdir(exist_ok=True)
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    mesh = o3d.io.read_triangle_mesh(str(run / "surface/mesh.ply")); n0 = len(mesh.triangles)
    mesh = mesh.simplify_quadric_decimation(TRIANGLES); mesh.remove_unreferenced_vertices()
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles); rgb = (np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)
    cen = V[F].mean(1); area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    nf = len(F); best_d = np.full(nf, np.inf); owner = np.full(nf, -1, np.int16); nclaim = np.zeros(nf, np.int16)
    mbest = np.full(nf, np.inf); mowner = np.full(nf, -1, np.int16)
    masks = {}
    for f in mask_dir.glob("*.png"):
        masks[f.stem.split("_", 1)[1]] = cv2.imread(str(f), 0)
    for i, p in enumerate(cap.panos):
        if p.sweep_id not in masks:
            continue
        M = masks[p.sweep_id]; mh, mw = M.shape
        D = np.load(run / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; dh, dw = D.shape
        v = cen - p.center; d = np.linalg.norm(v, axis=1); u = v / d[:, None]
        x, y = ray_to_pixel(u, dw, dh, conv, p.tilt)
        dv = D[np.clip(y.astype(int), 0, dh - 1), x.astype(int) % dw]
        vis = (d < MAX_D) & (dv > 0) & (np.abs(d - dv) < np.maximum(TOL_ABS, TOL_REL * d))
        x, y = ray_to_pixel(u, mw, mh, conv, p.tilt); m = M[np.clip(y.astype(int), 0, mh - 1), x.astype(int) % mw]
        core = vis & (m == 255); nclaim += core
        take = core & (d < best_d); owner[take] = i; best_d[take] = d[take]
        mt = vis & (m == 128) & (d < mbest); mowner[mt] = i; mbest[mt] = d[mt]
    A = area.sum()
    stats = {"triangles": int(nf), "triangles_full": int(n0), "area_m2": round(float(A), 1),
             "one_claim_pct": round(100 * area[nclaim == 1].sum() / A, 1), "several_claims_pct": round(100 * area[nclaim > 1].sum() / A, 1),
             "margin_only_pct": round(100 * area[(nclaim == 0) & (mowner >= 0)].sum() / A, 1),
             "unassigned_pct": round(100 * area[(nclaim == 0) & (mowner < 0)].sum() / A, 1)}
    print(stats, flush=True)
    with open(dst / "mesh.bin", "wb") as f:
        f.write(np.int32(len(V)).tobytes()); f.write(np.int32(nf).tobytes()); f.write(V.astype(np.float32).tobytes())
        f.write(rgb.tobytes()); f.write(b"\0" * ((-(3 * len(V))) % 4))
        f.write(F.astype(np.uint32).tobytes()); f.write(owner.tobytes()); f.write(mowner.tobytes())

    tree = cKDTree(cen); ph, pw = PICK_W // 2, PICK_W
    gx, gy = np.meshgrid((np.arange(pw) + 0.5) * 1920 / pw - 0.5, (np.arange(ph) + 0.5) * 960 / ph - 0.5)
    for i, p in enumerate(cap.panos):
        D = np.load(run / "surface/depth" / f"{p.sweep_id}.npz")["depth"]
        r = pixel_to_ray(gx.ravel(), gy.ravel(), 1920, 960, conv, p.tilt); d = D[gy.astype(int).ravel(), gx.astype(int).ravel()]
        dist, j = tree.query(p.center + r * d[:, None]); o = np.where((d > 0) & (dist < 0.1), owner[j] + 1, 0)
        cv2.imwrite(str(dst / "pick" / f"{i}.png"), o.reshape(ph, pw).astype(np.uint8))

    col = colours(len(cap.panos)); cams = []
    for i, p in enumerate(cap.panos):
        c = {"i": i, "index": p.index, "room": p.room, "floor": p.floor_seq, "c": [round(float(t), 3) for t in p.center],
             "floor_z": round(float(p.floor_point[2]), 3), "colour": col[i], "owned_m2": round(float(area[owner == i].sum()), 1)}
        if p.sweep_id in masks:
            M = cv2.resize(masks[p.sweep_id], (EQ_W, EQ_W // 2), interpolation=cv2.INTER_NEAREST); core = M == 255; marg = M == 128
            img = cv2.resize(cv2.imread(str(p.image)), (EQ_W, EQ_W // 2), interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            ov = (0.35 * grey).astype(np.uint8); ov[core] = img[core]
            ov[marg] = (0.45 * img[marg] + 0.55 * np.array([0, 210, 255])).astype(np.uint8)
            edge = core & cv2.dilate((~core).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)   # core pixels next to non-core
            ov[edge] = col[i][::-1]                                                                        # (the image frame is not a border)
            cv2.imwrite(str(dst / "eq" / f"{i}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 84])
            c["core_pct"] = round(100 * float(core.mean()), 1); c["margin_pct"] = round(100 * float(marg.mean()), 1)
        cams.append(c)
    (dst / "meta.json").write_text(json.dumps({"capture": cap.name, "cameras": cams, "stats": stats,
                                               "source": "E surface + superpixel clean-up (outputs/T243_E/views_surface_reg)"}))
    print(f"written to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
