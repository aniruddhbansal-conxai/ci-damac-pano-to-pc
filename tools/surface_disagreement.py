"""Where did the panos disagree with the fused surface? (p3_surface.py mesh; pipeline data only, no raycasts)

For every vertex of the full mesh: the panos that see it (the vertex lies on that pano's surface depth,
within VIS_TOL) and whose own depth is valid there; disagreement = median |own depth - vertex distance| over those
panos. Colours: green < 3 cm, yellow 3-10 cm, red > 10 cm (the fusion overruled views), blue = one pano only (no
cross-check), grey = no pano with valid own depth. Writes the coloured mesh into the webpage data and a summary.

usage: python tools/surface_disagreement.py data/T243_9Mjc534HGfP outputs/T243_E viewer/data/T243 E_surface
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.sphere import ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from p3_surface import load  # noqa: E402

VIS_TOL = 0.03


def main(cap_dir, run, vdir, key):
    cap, conv, scj, rows, panos, p2 = load(cap_dir, run); vdir = Path(vdir)
    mesh = o3d.io.read_triangle_mesh(str(Path(run) / "surface/mesh.ply")); V = np.asarray(mesh.vertices); nv = len(V)   # full mesh
    web = o3d.io.read_triangle_mesh(str(vdir / f"mesh_{key}.ply"))    # decimated webpage copy: colours by nearest full vertex
    vals, cnt = [], np.zeros(nv, int)
    for p in panos:
        D, valid, _, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")
        S = np.load(Path(run) / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; h, w = D.shape
        v = V - p.center; d = np.linalg.norm(v, axis=1); m = (d > 0.3) & (d < 8)
        x, y = ray_to_pixel(v[m] / d[m, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        sees = (np.abs(S[yi, xi] - d[m]) < VIS_TOL) & valid[yi, xi]
        e = np.full(nv, np.nan, np.float32); idx = np.where(m)[0][sees]; e[idx] = D[yi[sees], xi[sees]] - d[idx]
        vals.append(e); cnt += ~np.isnan(e)
    A = np.abs(np.stack(vals, 1)); A[cnt == 0] = 0                    # rows without any view: avoid all-NaN medians
    med = np.where(cnt > 0, np.nanmedian(A, 1), np.nan)
    col = np.tile([0.55, 0.55, 0.55], (nv, 1))
    col[(cnt == 1)] = [0.25, 0.45, 1.0]
    two = cnt >= 2
    col[two & (med < 0.03)] = [0.2, 0.8, 0.3]; col[two & (med >= 0.03) & (med < 0.10)] = [1.0, 0.85, 0.2]; col[two & (med >= 0.10)] = [1.0, 0.2, 0.2]
    _, nn = cKDTree(V).query(np.asarray(web.vertices))
    web.vertex_colors = o3d.utility.Vector3dVector(col[nn])
    o3d.io.write_triangle_mesh(str(vdir / f"mesh_{key}_disagree.ply"), web, write_ascii=False, write_vertex_normals=False)
    tri = np.asarray(mesh.triangles); area = np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1) / 2
    va = np.zeros(nv); np.add.at(va, tri.ravel(), np.repeat(area / 3, 3))
    share = lambda mm: round(100 * float(va[mm].sum() / va.sum()), 1)
    summ = {"area_pct": {"agree_lt3cm": share(two & (med < 0.03)), "3_10cm": share(two & (med >= 0.03) & (med < 0.10)), "gt10cm": share(two & (med >= 0.10)),
                         "one_pano": share(cnt == 1), "no_pano": share(cnt == 0)}, "views_per_vertex_median": float(np.median(cnt[cnt > 0]))}
    print(json.dumps(summ))
    (Path(run) / "surface/disagreement.json").write_text(json.dumps(summ, indent=1))
    meta = json.loads((vdir / "meta.json").read_text()); ex = [x for x in meta.get("extra_meshes", []) if x["key"] != f"{key}_disagree"]
    ex.append({"key": f"{key}_disagree", "name": "E surface coloured by pano disagreement (green <3 cm, yellow 3-10, red >10, blue one pano)"})
    meta["extra_meshes"] = ex; (vdir / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main(*sys.argv[1:5])
