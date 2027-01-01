"""Which camera sees which triangle of a run's fused mesh (optimal view v1 / v2).

load_mesh   the fused mesh (p3_surface.py) decimated to TRIANGLES (cached next to the outputs, ~90 s once), triangle
            areas, centres, adjacency, and normals smoothed over the neighbours: per-triangle normals of the decimated
            TSDF mesh are noisy (neighbours differ by ~27 deg median; ~3 deg after NORMAL_IT rounds, ~10 cm)
visibility  the mesh drawn into every pano at the segmentation's resolution (panopc/raster.py). A camera sees a triangle
            if the triangle is the first hit at a pixel, or (triangles too small to own a pixel centre) its centre agrees
            with the mesh's own z-buffer within max(Z_TOL, 2 pixel footprints): the fused surface is wrinkled, folds of
            a few cm hide valley triangles behind the ridge in front of them. Pixels through window glass (glass mask
            minus the pane plane) and the tripod area (below NADIR_DEG) do not count; a window-class pixel counts only
            if its triangle is itself window (pane or frame), so a missed pane cannot leak the room behind it.
            Closing: a triangle counts as seen when at least half of its neighbours are (CLOSE_IT rounds).
            Triangle class = majority of the segmentation over all cameras that see it.
"""
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.sparse import coo_matrix, identity

from panopc.raster import BIG_BBOX, draw
from panopc.sphere import pixel_lonlat, ray_to_pixel

TRIANGLES, NORMAL_IT, MAX_D, NADIR_DEG = 1_000_000, 10, 8.0, -65.0
Z_TOL, Z_TOL_PX, CLOSE_IT = 0.03, 2.0, 2
WINDOW, DOOR = 5, 6


def tri_graph(F, nv):
    """Pairs of triangles sharing an edge."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e.sort(1)
    key = e[:, 0].astype(np.int64) * nv + e[:, 1]; t = np.tile(np.arange(len(F)), 3)
    o = np.argsort(key, kind="stable"); key, t = key[o], t[o]
    same = key[1:] == key[:-1]
    return np.stack([t[:-1][same], t[1:][same]], 1)


def load_mesh(run, cache_dir):
    run, cache_dir = Path(run), Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    mf, cache = run / "surface/mesh.ply", cache_dir / "mesh_dec.ply"
    if cache.exists() and cache.stat().st_mtime > mf.stat().st_mtime:
        mesh = o3d.io.read_triangle_mesh(str(cache))
    else:
        mesh = o3d.io.read_triangle_mesh(str(mf))
        mesh = mesh.simplify_quadric_decimation(TRIANGLES); mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
        o3d.io.write_triangle_mesh(str(cache), mesh)
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles).astype(np.int64); nf = len(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(2 * area[:, None], 1e-12); cen = (a + b + c) / 3
    E = tri_graph(F, len(V))
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nf, nf)).tocsr()
    n = nrm * area[:, None]
    for _ in range(NORMAL_IT):
        n = (A + identity(nf, format="csr")) @ n
    nrm = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return {"V": V, "F": F, "area": area, "cen": cen, "nrm": nrm, "E": E, "A": A}


def blocked(p, p2, W, H, nadir):
    """Pixels that do not count as a view: tripod area and the view through window glass (minus its pane plane)."""
    block = nadir.copy()
    gf, pf = Path(p2) / "glass" / f"{p.sweep_id}.npz", Path(p2) / "planes" / f"{p.sweep_id}.npz"
    if gf.exists():
        g = np.load(gf)["mask"]
        if pf.exists():
            g = g & ~(np.load(pf)["source"] == 7)
        if g.shape != (H, W):
            import cv2
            g = cv2.resize(g.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        block |= g
    return block


def nadir_mask(W, H):
    _, lat = pixel_lonlat(np.arange(W)[None, :], np.arange(H)[:, None], W, H)
    return np.broadcast_to(np.degrees(lat) < NADIR_DEG, (H, W)).copy()


def visibility(M, panos, conv, p2, seg_dir, dev, log=print):
    """Returns pairs (camera index, triangle) a camera sees, the triangle class, and the GPU mesh tensors."""
    V, F, cen, A = M["V"], M["F"], M["cen"], M["A"]; nf, npn = len(F), len(panos)
    Vt = torch.tensor(V, dtype=torch.float32, device=dev); Ft = torch.tensor(F, dtype=torch.long, device=dev)
    H, W = np.load(Path(seg_dir) / f"{panos[0].sweep_id}.npz")["label"].shape; nadir = nadir_mask(W, H)
    votes = np.zeros(nf * 9, np.int64); P_c, P_t, P_n, P_w = [], [], [], []
    for ci, p in enumerate(panos):
        S, _, T = draw(Vt, Ft, p.center, conv, p.tilt, W, H, MAX_D, ids=True, max_bbox=BIG_BBOX)
        block = blocked(p, p2, W, H, nadir); seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        ok = (T >= 0) & ~block; t = T[ok]; lb = seg[ok].astype(np.int64)
        votes += np.bincount(t * 9 + lb, minlength=nf * 9)
        v = cen - p.center; dd = np.linalg.norm(v, axis=1); x, y = ray_to_pixel(v / dd[:, None], W, H, conv, p.tilt)
        xi, yi = np.round(x).astype(int) % W, np.clip(np.round(y).astype(int), 0, H - 1); z = S[yi, xi]
        zt = np.flatnonzero((dd <= MAX_D) & (z > 0) & (np.abs(dd - z) < np.maximum(Z_TOL, Z_TOL_PX * dd * np.pi / H)) & ~block[yi, xi])
        t = np.r_[t, zt]; lw = np.r_[lb == WINDOW, seg[yi[zt], xi[zt]] == WINDOW]
        u, inv = np.unique(t, return_inverse=True)
        P_c.append(np.full(len(u), ci, np.int16)); P_t.append(u.astype(np.int64))
        P_n.append(np.bincount(inv).astype(np.int32)); P_w.append(np.bincount(inv, lw).astype(np.int32))
    vv = votes.reshape(nf, 9); cls = np.argmax(vv, 1).astype(np.uint8); cls[vv.sum(1) == 0] = 0
    pc, pt, pn, pw = (np.concatenate(x) for x in (P_c, P_t, P_n, P_w))
    keep = (pn - np.where(cls[pt] == WINDOW, 0, pw)) > 0; leak = int((~keep).sum()); pc, pt = pc[keep], pt[keep]
    deg = np.asarray(A.sum(1)).ravel()
    Vis = coo_matrix((np.ones(len(pt), np.float32), (pt, pc.astype(np.int64))), shape=(nf, npn)).tocsr(); n0 = Vis.nnz
    for _ in range(CLOSE_IT):
        Nb = (A @ Vis).tocoo(); add = Nb.data >= 0.5 * np.maximum(deg[Nb.row], 2)
        Vis = (Vis + coo_matrix((np.ones(int(add.sum()), np.float32), (Nb.row[add], Nb.col[add])), shape=(nf, npn))).tocsr(); Vis.data[:] = 1
    Vis = Vis.tocoo(); pt, pc = Vis.row.astype(np.int64), Vis.col.astype(np.int64)
    centers = np.stack([q.center for q in panos]); d = np.linalg.norm(cen[pt] - centers[pc], axis=1)
    inr = d <= MAX_D; pc, pt = pc[inr], pt[inr]
    log(f"visibility: {n0 / 1e6:.2f} M camera-triangle pairs (+closing -> {len(pt) / 1e6:.2f} M), {leak} through-window pairs dropped")
    return pc, pt, cls, Vt, Ft
