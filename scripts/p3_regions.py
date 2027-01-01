"""Optimal view v1: owner camera per triangle of the fused mesh, cleaned in 3D, rendered into every camera as its mask,
covered by angle crops; coverage status and resolution on the surface (GSD) per region.

Overview: docs/optimal_view_pipeline.md. Pipeline-only inputs (no Matterport mesh / raycasts): the run's fused mesh
(p3_surface.py), glass masks and pane planes (p2_glass.py, p2_planes.py), segmentation, poses.

1. visibility   the (decimated) mesh drawn into every pano at the segmentation's resolution (panopc/raster.py): a
                triangle is seen by a camera where it is the first hit, on pixels that are not through-glass (glass mask
                minus its pane plane) and not the tripod area (below NADIR_DEG); a window-class pixel counts only if its
                triangle is itself window (a pane or frame), so a missed pane cannot leak the room behind it
2. owner        nearest camera that sees the triangle with incidence <= GATE_DEG (if none: the nearest that sees it at
                all, flagged grazing); ICM on the triangle graph: data 1 - d_min / d, LAMBDA per neighbour with another
                owner (W_SMOOTH on a smooth surface: same class, normals within ~25 deg; W_EDGE across edges)
3. clean-up     a) window / door components (class 5 / 6, connected) go whole to the camera seeing most of their area
                b) owner patches under MIN_REGION_M2 go to the neighbouring owner with the longest shared border that
                   sees at least half of the patch (rounds until stable); a triangle only ever goes to a camera seeing it
                c) mesh pieces under MIN_REGION_M2 (not connected to the rest): artefact, no owner
4. margin       every camera also gets the triangles within MARGIN_M (along the surface) of its own that it sees
5. regions      connected triangles with one owner; GSD = distance x (2 pi / PANO_W) / cos(incidence) in mm per pano
                pixel, per triangle; per region the median and p90 (area-weighted), cameras that see the region at
                <= 2x the owner's GSD on at least half of its area, and the best of them as backup
6. masks        the mesh drawn into every pano at full resolution: 255 own, 128 margin, 0 other / no surface
7. crops        26 candidate views per camera (90 deg, yaw every 45 deg x pitch -45 / 0 / 45, up, down); greedy: the
                view covering most still-uncovered own + margin pixels, until all are covered; each own pixel goes to
                the chosen view nearest to it; each crop is then re-centred and sized to exactly its pixels (yaw, pitch,
                h_fov, v_fov in the pixel-sphere frame of panopc.sphere.view_rays), plus its lon / lat box on the equirect
8. coverage     area per triangle status: owned, owned at a grazing angle, seen but unowned (must be 0), not seen
                (blind spot), artefact; own + margin pixels outside every crop (must be 0)

outputs: <run>/regions_v1/ tri.npz, regions.csv, crops.csv, masks/<idx>_<sweep>.png, summary.json; pictures in <img_dir>
usage: python scripts/p3_regions.py data/T243_9Mjc534HGfP outputs/T243_G runs/seg/T243_v2 imgs/T243/G/regions_v1
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pandas as pd
import torch
from scipy.sparse import coo_matrix, identity
from scipy.sparse.csgraph import connected_components, dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.crops import choose_crops, crop_frame  # noqa: E402
from panopc.raster import draw  # noqa: E402
from panopc.sphere import pixel_lonlat, ray_to_pixel  # noqa: E402
from panopc.sphere import Convention  # noqa: E402

TRIANGLES, MAX_D, NADIR_DEG, GATE_DEG = 1_000_000, 8.0, -65.0, 70.0
TOPK, LAMBDA, W_SMOOTH, W_EDGE, SMOOTH_COS, ITERS = 6, 0.15, 1.0, 0.2, 0.9, 10
MIN_REGION_M2, MARGIN_M, GOOD_GSD_X = 0.25, 0.10, 2.0
Z_TOL_MIN, Z_TOL_PX, NORMAL_IT = float(os.environ.get("P3R_ZTOL", 0.03)), 2.0, 10   # centre test for sub-pixel triangles; normal smoothing
CLOSE_IT = int(os.environ.get("P3R_CLOSE", 2))                       # visibility closing rounds over the triangle graph
WINDOW, DOOR = 5, 6
CLS_NAMES = ["other", "wall", "floor", "ceiling", "stairs", "window", "door", "sky", "outdoor"]
CROP_W = 1024                                                       # mask resolution used to choose the crops
EXAMPLES = (0, 2, 4, 5, 6, 26, 50, 55, 62, 10, 34, 44)
dev = torch.device("cuda")


def tri_graph(F, nv):
    """Pairs of triangles sharing an edge."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e.sort(1)
    key = e[:, 0].astype(np.int64) * nv + e[:, 1]; t = np.tile(np.arange(len(F)), 3)
    o = np.argsort(key, kind="stable"); key, t = key[o], t[o]
    same = key[1:] == key[:-1]
    return np.stack([t[:-1][same], t[1:][same]], 1)


def components(n, E, keep):
    m = keep[E[:, 0]] & keep[E[:, 1]] if keep.dtype == bool and keep.shape == (n,) else keep
    return connected_components(coo_matrix((np.ones(int(m.sum())), (E[m, 0], E[m, 1])), shape=(n, n)), directed=False)[1]


def main(cap_dir, run, seg_dir, img_dir):
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    cap = load_capture(cap_dir); run = Path(run); p2 = run / "phase2"; od = run / "regions_v1"; (od / "masks").mkdir(parents=True, exist_ok=True)
    img_dir = Path(img_dir); (img_dir / "equirect").mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    panos = list(cap.panos); npn = len(panos); PANO_W = cv2.imread(str(panos[0].image)).shape[1]; ALPHA = 2 * np.pi / PANO_W

    # ---- mesh
    mf, cache = run / "surface/mesh.ply", od / "mesh_dec.ply"            # decimated mesh, cached (decimation ~90 s)
    if cache.exists() and cache.stat().st_mtime > mf.stat().st_mtime:
        mesh = o3d.io.read_triangle_mesh(str(cache)); n0 = -1
    else:
        mesh = o3d.io.read_triangle_mesh(str(mf)); n0 = len(mesh.triangles)
        mesh = mesh.simplify_quadric_decimation(TRIANGLES); mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
        o3d.io.write_triangle_mesh(str(cache), mesh)
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles).astype(np.int64); nf = len(F)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(2 * area[:, None], 1e-12); cen = (a + b + c) / 3
    E = tri_graph(F, len(V)); log(f"mesh {n0} -> {nf} triangles, {area.sum():.0f} m2, {len(E)} adjacent pairs")
    # per-triangle normals of the decimated TSDF mesh are noisy (neighbours differ by 27 deg median): area-weighted
    # average over the neighbours, NORMAL_IT rounds (~10 cm along the surface; neighbours then differ by ~3 deg)
    An = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nf, nf)).tocsr() + identity(nf, format="csr")
    nrm = nrm * area[:, None]
    for _ in range(NORMAL_IT):
        nrm = An @ nrm
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    Vt = torch.tensor(V, dtype=torch.float32, device=dev); Ft = torch.tensor(F, dtype=torch.long, device=dev)

    # ---- 1. visibility (segmentation resolution)
    seg0 = np.load(Path(seg_dir) / f"{panos[0].sweep_id}.npz")["label"]; H, W = seg0.shape
    _, latp = pixel_lonlat(np.arange(W)[None, :], np.arange(H)[:, None], W, H); nadir = np.broadcast_to(np.degrees(latp) < NADIR_DEG, (H, W)).copy()
    votes = np.zeros(nf * 9, np.int64); P_c, P_t, P_n, P_w = [], [], [], []
    for ci, p in enumerate(panos):
        S, _, T = draw(Vt, Ft, p.center, conv, p.tilt, W, H, MAX_D, ids=True)
        block = nadir.copy()
        gf, pf = p2 / "glass" / f"{p.sweep_id}.npz", p2 / "planes" / f"{p.sweep_id}.npz"
        if gf.exists():
            g = np.load(gf)["mask"]
            if pf.exists():
                g = g & ~(np.load(pf)["source"] == 7)                   # the pane plane itself stays visible
            block |= g
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        ok = (T >= 0) & ~block; t = T[ok]; lb = seg[ok].astype(np.int64)
        votes += np.bincount(t * 9 + lb, minlength=nf * 9)
        # triangles too small to own a pixel centre: centre in front of nothing (agrees with the mesh's own z-buffer
        # within 2 pixel footprints) counts as seen too
        v = cen - p.center; dd = np.linalg.norm(v, axis=1); x, y = ray_to_pixel(v / dd[:, None], W, H, conv, p.tilt)
        xi, yi = np.round(x).astype(int) % W, np.clip(np.round(y).astype(int), 0, H - 1); z = S[yi, xi]
        zt = np.flatnonzero((dd <= MAX_D) & (z > 0) & (np.abs(dd - z) < np.maximum(Z_TOL_MIN, Z_TOL_PX * dd * np.pi / H)) & ~block[yi, xi])
        t = np.r_[t, zt]; lw = np.r_[lb == WINDOW, seg[yi[zt], xi[zt]] == WINDOW]
        u, inv = np.unique(t, return_inverse=True)
        P_c.append(np.full(len(u), ci, np.int16)); P_t.append(u.astype(np.int32))
        P_n.append(np.bincount(inv).astype(np.int32)); P_w.append(np.bincount(inv, lw).astype(np.int32))
    cls = np.argmax(votes.reshape(nf, 9), 1).astype(np.uint8); cls[votes.reshape(nf, 9).sum(1) == 0] = 0
    pc, pt, pn, pw = (np.concatenate(x) for x in (P_c, P_t, P_n, P_w))
    neff = pn - np.where(cls[pt] == WINDOW, 0, pw)                     # window pixels count only on window triangles
    keep = neff > 0; leak = int((~keep).sum())
    pc, pt = pc[keep], pt[keep]
    # the fused surface is wrinkled (folds a few cm deep): a camera's first hit can fall on the ridge in front of a
    # valley triangle. Visibility of a surface patch is continuous, so a triangle counts as seen by a camera when at
    # least half of its neighbours are (CLOSE_IT rounds)
    An0 = An - identity(nf, format="csr"); deg = np.asarray(An0.sum(1)).ravel()
    Vis = coo_matrix((np.ones(len(pt), np.float32), (pt, pc.astype(np.int64))), shape=(nf, npn)).tocsr()
    n_before = Vis.nnz
    for _ in range(CLOSE_IT):
        Nb = (An0 @ Vis).tocoo(); add = Nb.data >= 0.5 * np.maximum(deg[Nb.row], 2)
        Vis = (Vis + coo_matrix((np.ones(int(add.sum()), np.float32), (Nb.row[add], Nb.col[add])), shape=(nf, npn))).tocsr(); Vis.data[:] = 1
    Vis = Vis.tocoo(); pt, pc = Vis.row.astype(np.int64), Vis.col.astype(np.int16)
    log(f"visibility closing: {n_before / 1e6:.2f} -> {len(pt) / 1e6:.2f} M camera-triangle pairs")
    centers = np.stack([q.center for q in panos])
    v = cen[pt] - centers[pc]; pdist = np.linalg.norm(v, axis=1); pcos = np.abs((v / pdist[:, None] * nrm[pt]).sum(1))
    inr = pdist <= MAX_D; pc, pt, pdist, pcos = pc[inr], pt[inr], pdist[inr], pcos[inr]
    pgsd = 1000 * pdist * ALPHA / np.maximum(pcos, 0.05)                  # mm per pano pixel
    log(f"visibility: {len(pt) / 1e6:.1f} M camera-triangle pairs, {leak} through-window pairs dropped, "
        f"{100 * area[np.unique(pt)].sum() / area.sum():.1f} % of the area seen")

    # ---- 2. owner: nearest within the gate, else nearest at all (grazing); top-K candidates for ICM
    gate = pcos >= np.cos(np.radians(GATE_DEG))
    has_gate = np.zeros(nf, bool); has_gate[pt[gate]] = True
    use = gate | ~has_gate[pt]                                          # triangles seen only at grazing angles keep those views
    o = np.lexsort((pdist[use], pt[use])); ct, cc, cd = pt[use][o], pc[use][o], pdist[use][o]
    first = np.r_[True, ct[1:] != ct[:-1]]; start = np.flatnonzero(first); rank = np.arange(len(ct)) - np.repeat(start, np.diff(np.r_[start, len(ct)]))
    top = rank < TOPK
    topP = np.full((nf, TOPK), -1, np.int32); topD = np.full((nf, TOPK), np.inf, np.float32)
    topP[ct[top], rank[top]] = cc[top]; topD[ct[top], rank[top]] = cd[top]
    seen = topP[:, 0] >= 0; grazing = seen & ~has_gate
    data = np.where(topP >= 0, 1 - topD[:, :1] / topD, np.inf).astype(np.float32)
    smooth = (cls[E[:, 0]] == cls[E[:, 1]]) & (np.abs((nrm[E[:, 0]] * nrm[E[:, 1]]).sum(1)) > SMOOTH_COS)
    EW = np.where(smooth, W_SMOOTH, W_EDGE).astype(np.float32)
    Wtot = (np.bincount(E[:, 0], EW, nf) + np.bincount(E[:, 1], EW, nf)).astype(np.float32)
    lab = np.where(seen, topP[:, 0], -1).astype(np.int32); rng = np.random.default_rng(0)
    for it in range(2 * ITERS):
        agree = np.zeros((nf, TOPK), np.float32)
        for k in range(TOPK):
            for x, y in ((E[:, 0], E[:, 1]), (E[:, 1], E[:, 0])):
                m = topP[x, k] == lab[y]; agree[:, k] += np.bincount(x[m], EW[m], nf)
        cost = data + LAMBDA * (Wtot[:, None] - agree)
        new = np.take_along_axis(topP, np.argmin(cost, 1)[:, None], 1)[:, 0]; new = np.where(seen, new, -1)
        upd = rng.random(nf) < 0.5; ch = int(((new != lab) & upd).sum()); lab = np.where(upd, new, lab)
        if ch < 0.0002 * nf:
            break
    if os.environ.get("P3R_DUMP"):                                      # diagnostics
        np.savez_compressed(os.environ["P3R_DUMP"], topP=topP, topD=topD, lab=lab, E=E, area=area, cls=cls, cen=cen, nrm=nrm, pc=pc, pt=pt, pdist=pdist, pcos=pcos)
        sys.exit(0)
    log(f"owner: {100 * area[seen].sum() / area.sum():.1f} % seen, {100 * area[grazing].sum() / area.sum():.2f} % only at > {GATE_DEG:.0f} deg; ICM {it + 1} half-sweeps")

    # ---- 3a. windows / doors whole
    op = np.isin(cls, (WINDOW, DOOR)); comp = components(nf, E, op)
    oi = np.flatnonzero(op & seen)
    if len(oi):
        key = comp[oi].astype(np.int64)[:, None] * npn + np.where(topP[oi] >= 0, topP[oi], 0)
        wgt = np.where(topP[oi] >= 0, area[oi, None], 0).ravel()
        uk, inv = np.unique(key.ravel(), return_inverse=True); s = np.bincount(inv, wgt)
        kc, kcam = uk // npn, uk % npn; o2 = np.lexsort((-s, kc)); best = {}
        for k_, cam in zip(kc[o2], kcam[o2]):
            best.setdefault(int(k_), int(cam))
        tgt = np.array([best.get(int(k_), -1) for k_ in comp[oi]])
        ok = (topP[oi] == tgt[:, None]).any(1)
        nmv = int((ok & (lab[oi] != tgt)).sum()); lab[oi[ok]] = tgt[ok]
        log(f"windows / doors: {len(np.unique(comp[oi]))} components, {nmv} triangles moved to the component's main camera")

    # ---- 3c. artefacts: mesh pieces under MIN_REGION_M2
    mc = components(nf, E, np.ones(nf, bool)); marea = np.bincount(mc, area)
    artefact = marea[mc] < MIN_REGION_M2; lab[artefact] = -1

    # ---- 3b. small owner patches -> neighbouring owner (longest border) that sees at least half of the patch
    for rnd in range(6):
        rg = components(nf, E, (lab[E[:, 0]] == lab[E[:, 1]]) & (lab[E[:, 0]] >= 0)); ra = np.bincount(rg, area)
        small = (ra[rg] < MIN_REGION_M2) & (lab >= 0) & ~artefact
        if not small.any():
            break
        bx, by = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]
        bm = small[bx] & (lab[by] >= 0) & (rg[by] != rg[bx])
        isl, cand = rg[bx[bm]], lab[by[bm]]
        if not len(isl):
            break
        k2 = isl.astype(np.int64) * npn + cand; uk, cnt = np.unique(k2, return_counts=True)
        si = np.flatnonzero(small)                                      # seen share per (patch, candidate)
        k3 = (rg[si].astype(np.int64)[:, None] * npn + np.where(topP[si] >= 0, topP[si], 0)).ravel()
        w3 = np.where(topP[si] >= 0, area[si, None], 0).ravel(); u3, inv3 = np.unique(k3, return_inverse=True); s3 = np.bincount(inv3, w3)
        pos = np.searchsorted(u3, uk); pos = np.clip(pos, 0, len(u3) - 1); seen_a = np.where(u3[pos] == uk, s3[pos], 0)
        share = seen_a / ra[uk // npn]; okc = share >= 0.5
        uk, cnt = uk[okc], cnt[okc]
        o3 = np.lexsort((-cnt, uk // npn)); tg = {}
        for k_ in uk[o3]:
            tg.setdefault(int(k_ // npn), int(k_ % npn))
        tgt = np.array([tg.get(int(r), -1) for r in rg[si]]); mv = (tgt >= 0) & (topP[si] == tgt[:, None]).any(1)
        lab[si[mv]] = tgt[mv]
        log(f"  small patches round {rnd + 1}: {len(np.unique(rg[si]))} patches ({area[si].sum():.1f} m2), {int(mv.sum())} triangles moved")
        if not mv.any():
            break

    # ---- regions, GSD
    owned = lab >= 0
    rg = components(nf, E, (lab[E[:, 0]] == lab[E[:, 1]]) & (lab[E[:, 0]] >= 0)); rg = np.where(owned, rg, -1)
    ur, region = np.unique(rg[owned], return_inverse=True); reg = np.full(nf, -1, np.int32); reg[owned] = region; nr = len(ur)
    # owner's distance / incidence per triangle (from the pairs)
    ok_ = owned[pt] & (pc == lab[pt])
    gsd = np.full(nf, np.nan, np.float32); gsd[pt[ok_]] = pgsd[ok_]
    odist = np.full(nf, np.nan, np.float32); odist[pt[ok_]] = pdist[ok_]
    # cameras at <= GOOD_GSD_X x the owner's GSD
    good = owned[pt] & (pgsd <= GOOD_GSD_X * np.nan_to_num(gsd[pt], nan=-1))
    kg = reg[pt[good]].astype(np.int64) * npn + pc[good]; ug, ig = np.unique(kg, return_inverse=True); ga = np.bincount(ig, area[pt[good]])
    gg = np.bincount(ig, area[pt[good]] * pgsd[good]) / np.maximum(ga, 1e-12)
    rarea = np.bincount(reg[owned], area[owned], nr)
    gr, gcam = ug // npn, (ug % npn).astype(int); frac = ga / rarea[gr]
    rows = []
    owner_r = np.zeros(nr, int); owner_r[reg[owned]] = lab[owned]
    clsA = np.zeros((nr, 9)); np.add.at(clsA, (reg[owned], cls[owned]), area[owned])
    cenA = np.stack([np.bincount(reg[owned], area[owned] * cen[owned, k], nr) for k in range(3)], 1) / rarea[:, None]
    o4 = np.argsort(reg[owned], kind="stable"); ti_sorted = np.flatnonzero(owned)[o4]; rs = reg[ti_sorted]; bounds = np.searchsorted(rs, np.arange(nr + 1))

    def wq(vals, w, q):
        o_ = np.argsort(vals); cw = np.cumsum(w[o_]); return float(vals[o_][np.searchsorted(cw, q * cw[-1])])

    for r in range(nr):
        tri = ti_sorted[bounds[r]:bounds[r + 1]]; own_c = owner_r[r]; po = panos[own_c]
        g_ = gsd[tri]; a_ = area[tri]; fin = np.isfinite(g_)
        sel = (gr == r) & (frac >= 0.5); cams = gcam[sel]; alt = sel & (gcam != own_c)
        bk = int(gcam[alt][np.argmax(frac[alt])]) if alt.any() else -1
        ci = tri[np.argmin(np.linalg.norm(cen[tri] - cenA[r], axis=1))]
        rows.append({"region": r, "class": CLS_NAMES[int(np.argmax(clsA[r]))], "storey": po.floor_seq, "area_m2": round(float(rarea[r]), 3),
                     "x": cenA[r, 0], "y": cenA[r, 1], "z": cenA[r, 2], "owner_pano": po.index, "owner_room": po.room,
                     "gsd_p90_mm": round(wq(g_[fin], a_[fin], 0.9), 2) if fin.any() else np.nan,
                     "gsd_median_mm": round(wq(g_[fin], a_[fin], 0.5), 2) if fin.any() else np.nan,
                     "gsd_centre_mm": round(float(gsd[ci]), 2), "dist_median_m": round(float(np.nanmedian(odist[tri])), 2),
                     "cameras_within_2x_gsd": int(len(np.unique(cams))),
                     "backup_pano": panos[bk].index if bk >= 0 else -1,
                     "backup_gsd_mm": round(float(gg[sel & (gcam == bk)][0]), 2) if bk >= 0 else np.nan,
                     "grazing_pct": round(100 * float(a_[grazing[tri]].sum() / a_.sum()), 1)})
    R = pd.DataFrame(rows); R.round(3).to_csv(od / "regions.csv", index=False)
    log(f"regions: {nr}, area median {R.area_m2.median():.2f} m2; GSD p90 median {R.gsd_p90_mm.median():.1f} mm/px")

    # ---- 4. margin along the surface
    el = np.linalg.norm(cen[E[:, 0]] - cen[E[:, 1]], axis=1)
    G = coo_matrix((np.r_[el, el], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nf, nf)).tocsr()
    vis_sets = {}                                                       # camera -> triangles it sees (all views, not only top-K)
    o5 = np.argsort(pc, kind="stable"); pcs, pts_ = pc[o5], pt[o5]; bnd = np.searchsorted(pcs, np.arange(npn + 1))
    margin = {}
    for ci in range(npn):
        core = np.flatnonzero(lab == ci)
        if not len(core):
            continue
        vs = np.zeros(nf, bool); vs[pts_[bnd[ci]:bnd[ci + 1]]] = True; vis_sets[ci] = vs
        d_ = dijkstra(G, indices=core, limit=MARGIN_M, min_only=True)
        margin[ci] = np.isfinite(d_) & vs & (lab != ci)
    log("margins done")

    # ---- 6. masks at full resolution, 7. crops, 8. pixel coverage
    crow, frows = [], []
    for ci, p in enumerate(panos):
        img = cv2.imread(str(p.image)); h, w = img.shape[:2]
        _, _, T = draw(Vt, Ft, p.center, conv, p.tilt, w, h, MAX_D, ids=True)
        block = cv2.resize(nadir.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        gf, pf = p2 / "glass" / f"{p.sweep_id}.npz", p2 / "planes" / f"{p.sweep_id}.npz"
        if gf.exists():
            g = np.load(gf)["mask"]
            if pf.exists():
                g = g & ~(np.load(pf)["source"] == 7)
            block |= cv2.resize(g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        segf = cv2.resize(np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"], (w, h), interpolation=cv2.INTER_NEAREST)
        hit = T >= 0; Tc = np.maximum(T, 0)
        okp = hit & ~block & ~((segf == WINDOW) & (cls[Tc] != WINDOW))
        core = okp & (lab[Tc] == ci); mg = okp & margin.get(ci, np.zeros(nf, bool))[Tc] & ~core
        M = np.zeros((h, w), np.uint8); M[mg] = 128; M[core] = 255
        cv2.imwrite(str(od / "masks" / f"{p.index:02d}_{p.sweep_id}.png"), M)
        # crops on a reduced mask
        sc = CROP_W / w; small = cv2.resize(M, (CROP_W, int(h * sc)), interpolation=cv2.INTER_NEAREST) > 0
        crops, uncovered = choose_crops(small, 1 / sc ** 2)
        for j, cp in enumerate(crops):
            pix = cp.pop("_pix")
            crow.append({"pano": p.index, "room": p.room, "sweep": p.sweep_id, "crop": j, **cp})
        frows.append({"pano": p.index, "room": p.room, "own_pct": round(100 * float(core.mean()), 2), "margin_pct": round(100 * float(mg.mean()), 2),
                      "no_surface_pct": round(100 * float((~hit).mean()), 2), "crops": len(crops), "uncovered_px_small": uncovered,
                      "own_pieces": cv2.connectedComponents(core.astype(np.uint8), connectivity=8)[0] - 1})
        if p.index in EXAMPLES:
            vis = (img * 0.35).astype(np.uint8); vis[core] = img[core]; vis[mg] = (0.5 * img[mg] + 0.5 * np.array([0, 200, 255])).astype(np.uint8)
            for cp in crops:                                            # crop outlines on the equirect
                fw, rt, up = crop_frame(cp["yaw"], cp["pitch"]); tx, ty = np.tan(np.radians(cp["h_fov"]) / 2), np.tan(np.radians(cp["v_fov"]) / 2)
                s_ = np.linspace(-1, 1, 200); border = np.concatenate([np.stack([s_, -np.ones_like(s_)], 1), np.stack([np.ones_like(s_), s_], 1),
                                                                     np.stack([-s_, np.ones_like(s_)], 1), np.stack([-np.ones_like(s_), -s_], 1)])
                r_ = fw[None] + border[:, :1] * tx * rt[None] + border[:, 1:] * ty * up[None]; r_ /= np.linalg.norm(r_, axis=1, keepdims=True)
                lo_, la_ = np.arctan2(r_[:, 1], r_[:, 0]) % (2 * np.pi), np.arcsin(np.clip(r_[:, 2], -1, 1))
                xs_, ys_ = lo_ / (2 * np.pi) * w - 0.5, (0.5 - la_ / np.pi) * h - 0.5
                for k_ in range(len(xs_) - 1):
                    if abs(xs_[k_ + 1] - xs_[k_]) < w / 2:
                        cv2.line(vis, (int(xs_[k_]), int(ys_[k_])), (int(xs_[k_ + 1]), int(ys_[k_ + 1])), (60, 255, 60), 3)
            cv2.putText(vis, f"#{p.index} {p.room}: own {frows[-1]['own_pct']:.0f} %, margin {frows[-1]['margin_pct']:.0f} %, {len(crops)} crops (green)",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
            cv2.imwrite(str(img_dir / "equirect" / f"{p.index:02d}.jpg"), cv2.resize(vis, (w // 2, h // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    C = pd.DataFrame(crow); C.to_csv(od / "crops.csv", index=False); FR = pd.DataFrame(frows)
    log(f"masks and crops: {len(C)} crops ({len(C) / npn:.1f} per camera), uncovered own pixels {int(FR.uncovered_px_small.sum())}")

    # ---- 8. coverage by area
    status = np.full(nf, "blind", object); status[seen] = "seen_unowned"; status[owned] = "owned"; status[owned & grazing] = "owned_grazing"; status[artefact] = "artefact"
    A = area.sum(); cov = {s: round(100 * float(area[status == s].sum() / A), 2) for s in ("owned", "owned_grazing", "seen_unowned", "blind", "artefact")}
    st_code = {"owned": 0, "owned_grazing": 1, "seen_unowned": 2, "blind": 3, "artefact": 4}
    np.savez_compressed(od / "tri.npz", V=V.astype(np.float32), F=F.astype(np.int32), owner=lab.astype(np.int16), region=reg, cls=cls,
                        status=np.array([st_code[s] for s in status], np.uint8), gsd_mm=gsd, area=area.astype(np.float32),
                        pano_index=np.array([q.index for q in panos], np.int16))
    summ = {"triangles": nf, "area_m2": round(float(A), 1), "coverage_pct_of_area": cov, "regions": int(nr),
            "region_area_m2": {"median": round(float(R.area_m2.median()), 2), "p90": round(float(R.area_m2.quantile(0.9)), 2), "max": round(float(R.area_m2.max()), 2)},
            "regions_under_min": int((R.area_m2 < MIN_REGION_M2).sum()),
            "gsd_p90_mm": {"median": round(float(R.gsd_p90_mm.median()), 2), "p90": round(float(R.gsd_p90_mm.quantile(0.9)), 2)},
            "owner_panos": int(R.owner_pano.nunique()), "crops": int(len(C)), "crops_per_camera_median": float(FR.crops.median()),
            "crop_fov_deg": {"h_median": round(float(C.h_fov.median()), 1), "v_median": round(float(C.v_fov.median()), 1)},
            "crops_equirect_box_ok_pct": round(100 * float(C.equirect_box_ok.mean()), 1),
            "own_pixels_outside_crops": int(FR.uncovered_px_small.sum()), "own_pieces_per_camera_median": float(FR.own_pieces.median()),
            "through_window_pairs_dropped": leak,
            "params": {"triangles": TRIANGLES, "max_d": MAX_D, "gate_deg": GATE_DEG, "lambda": LAMBDA, "min_region_m2": MIN_REGION_M2,
                       "margin_m": MARGIN_M, "good_gsd_x": GOOD_GSD_X, "pano_w": PANO_W}, "seconds": round(time.time() - t0)}
    FR.to_csv(od / "per_camera.csv", index=False); (od / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
