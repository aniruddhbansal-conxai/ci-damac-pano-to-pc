"""Render review images of the dense cloud and dollhouse mesh (Open3D, headless EGL).

Per floor: oblique "dollhouse" view (cut 2.0 m above the storey level, so the
rooms are open from above) and a top-down view, for the cloud and the mesh.
Whole building: oblique exterior view, uncut.

usage: python scripts/p2_render.py outputs/T243 [dense]
writes outputs/<capture>/phase2/<dense>/render/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from open3d.visualization import rendering

W, H = 1800, 1100
CUT = 2.0              # m above storey level
AZIMUTH, ELEVATION = 250.0, 55.0   # look at the long (x) side from -y, from above
BACKGROUND = [0.18, 0.19, 0.21, 1]


def crop_z(geom, zmin, zmax):
    bb = geom.get_axis_aligned_bounding_box()
    lo, hi = bb.min_bound.copy(), bb.max_bound.copy()
    lo[2], hi[2] = max(lo[2], zmin), min(hi[2], zmax)
    return geom.crop(o3d.geometry.AxisAlignedBoundingBox(lo, hi))


def render(geom, path, title, top=False, point_size=3.0):
    r = rendering.OffscreenRenderer(W, H)
    r.scene.set_background(BACKGROUND)
    mat = rendering.MaterialRecord()
    if isinstance(geom, o3d.geometry.TriangleMesh):
        mat.shader = "defaultLit"
        r.scene.scene.set_sun_light([-0.4, 0.3, -1.0], [1, 1, 1], 60000)
        r.scene.scene.enable_sun_light(True)
    else:
        mat.shader = "defaultUnlit"
        mat.point_size = point_size
    r.scene.add_geometry("g", geom, mat)
    bb = geom.get_axis_aligned_bounding_box()
    c = bb.get_center()
    ext = bb.get_extent()
    half_h = np.tan(np.radians(15))            # vertical fov 30 deg
    half_w = half_h * W / H
    if top:
        d = 0.55 * max(ext[0] / half_w, ext[1] / half_h) + ext[2]
        r.setup_camera(30.0, c, c + [0, 0, d], [0, 1, 0])
    else:
        a, e = np.radians(AZIMUTH), np.radians(ELEVATION)
        v = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        d = 0.6 * max(ext[0], ext[1]) / half_w + 0.5 * ext[2]
        r.setup_camera(30.0, c, c + d * v, [0, 0, 1])
    img = cv2.cvtColor(np.asarray(r.render_to_image()), cv2.COLOR_RGB2BGR)
    cv2.putText(img, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(str(path), img)
    print(path, flush=True)


def main(out_root, name="dense"):
    d = Path(out_root) / "phase2" / name
    out = d / "render"
    out.mkdir(exist_ok=True)
    floors = json.loads((d / "dense.json").read_text())["summary"]["floors"]
    pc = o3d.io.read_point_cloud(str(d / "dense.ply"))
    mesh = o3d.io.read_triangle_mesh(str(d / "mesh.ply"))
    mesh.compute_vertex_normals()
    render(pc, out / "building_cloud.png", "Dense cloud, whole building")
    render(mesh, out / "building_mesh.png", "Dollhouse mesh, whole building")
    for f, info in floors.items():
        lv = info["storey_level_z"]
        pf = crop_z(o3d.io.read_point_cloud(str(d / f"dense_floor{f}.ply")), lv - 0.5, lv + CUT)
        mf = o3d.io.read_triangle_mesh(str(d / f"mesh_floor{f}.ply"))
        mf.compute_vertex_normals()
        mf = crop_z(mf, lv - 0.5, lv + CUT)
        render(pf, out / f"floor{f}_cloud.png", f"Floor {f}: dense cloud (cut at {CUT} m)")
        render(mf, out / f"floor{f}_mesh.png", f"Floor {f}: dollhouse mesh (cut at {CUT} m)")
        render(pf, out / f"floor{f}_cloud_top.png", f"Floor {f}: dense cloud, top view", top=True, point_size=2.0)
        render(mf, out / f"floor{f}_mesh_top.png", f"Floor {f}: dollhouse mesh, top view", top=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
