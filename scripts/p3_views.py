"""Optimal view per region (v0): which camera and cube face should analyse each part of the surface.

Overview: docs/optimal_view_pipeline.md. Pipeline-only inputs (no Matterport skybox faces, no Matterport mesh): depth of a run
(metric_depth: scale, refinements, planes, glass, villa box), segmentation, poses.

1. visibility cloud  every pano's valid depth pixels (stride STRIDE), voxelised at VOX (the unit): mean position,
                     normal, majority segmentation class
2. visibility/score  per voxel and pano: visible if the pano's depth at the projected pixel matches the distance
                     (max(TOL_ABS, TOL_REL x d)), d <= MAX_D; score = |cos incidence| / d^DIST_P x
                     (cosine to the face axis)^EDGE_P (lower towards cube-face edges); top TOPK panos kept per voxel
3. assignment        ICM on the 6-neighbour voxel graph (checkerboard: half the voxels per step, so it converges): data cost 1 - score / best score; LAMBDA x weight per
                     neighbour with another owner (W_SMOOTH on a smooth surface: same class, normals within ~25 deg;
                     W_EDGE across class / orientation edges); regions = connected voxels with the same owner;
                     regions under MIN_REGION_M2 merged into the neighbouring region they touch most (if that
                     camera sees them); backup = next-best pano
4. margin            a camera also gets the voxels within MARGIN_M (graph distance) of its region that it sees:
                     the shared band, so a snag on a boundary is fully inside at least one view
5. outputs (<run>/views/)  regions.csv, faces_to_process.csv, faces/<pano>.npz (per face: core mask, core+margin
                     mask, region-id map at FACE_PX), voxels.npz (per voxel: position, owner / backup pano index, face,
                     region; margin voxels per pano), summary.json; pictures in <img_dir>

Cube faces (ours): front = pano image centre (pixel-sphere lon 180 deg), right (270), back (0), left (90), up, down;
90 deg each, in the pano's own image frame (as rendered from the equirect).

usage: python scripts/p3_views.py data/T243_9Mjc534HGfP outputs/T243_D runs/seg/T243_v2 imgs/T243/views
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import normals  # noqa: E402
from panopc.sphere import Convention, pixel_lonlat, pixel_to_ray, ray_to_pixel, render_view, view_rays  # noqa: E402
import p2_dense as P2  # noqa: E402

STRIDE, VOX = 3, 0.05
MAX_D, TOL_ABS, TOL_REL, DIST_P, EDGE_P, TOPK = 8.0, 0.05, 0.05, 1, int(os.environ.get("P3_EDGE_P", 4)), 6
LAMBDA, W_SMOOTH, W_EDGE, SMOOTH_COS, ITERS = 0.15, 1.0, 0.2, 0.9, 10
MARGIN_M, FACE_PX, MIN_OWNED, MIN_REGION_M2 = 0.10, 512, 0.02, 0.25
SLIC_STEP, SLIC_M, SP_KNOWN, BAND_PX = 16, 20.0, 0.2, 8   # image-space regularisation (P3_REG=slic)
FRAG_R, HOLE_FRAC = 0.15, 0.01            # speck reassignment radius; face-image holes below this share of the face are filled
NB26 = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)], np.int64)
REG = os.environ.get("P3_REG") == "slic"
EXAMPLES = (26, 50, 10, 20, 3, 13, 34, 44, 55, 62, 30, 6)
FACES = {"front": (180, 0), "right": (270, 0), "back": (0, 0), "left": (90, 0), "up": (0, 90), "down": (0, -90)}
CLS_NAMES = ["other", "wall", "floor", "ceiling", "stairs", "window", "door", "sky", "outdoor"]


def face_axes():
    ax = []
    for yaw, pitch in FACES.values():
        y, p = np.radians(yaw), np.radians(pitch)
        ax.append([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    return np.array(ax)


def fill_holes(m):
    """Fill small holes (pixels not in the mask, enclosed by it, under HOLE_FRAC of the face): only adds coverage."""
    n, cc, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    small = st[:, cv2.CC_STAT_AREA] < HOLE_FRAC * m.size; small[0] = False             # label 0 = the mask itself
    edge = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]]); small[edge] = False   # touching the face border: not enclosed
    return m | small[cc] & ~m


def slic(img, step=SLIC_STEP, compact=SLIC_M, iters=5):
    """Small vectorised SLIC superpixels (k-means on Lab colour + position, each pixel tests the 9 nearest grid
    centres). Returns a label image."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); H, W = lab.shape[:2]
    gy, gx = np.mgrid[step // 2:H:step, step // 2:W:step]; ny, nx = gy.shape
    C = np.concatenate([lab[gy, gx], gy[..., None], gx[..., None]], -1).reshape(-1, 5).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]; cy, cx = np.minimum(yy // step, ny - 1), np.minimum(xx // step, nx - 1)
    cand = np.stack([np.clip(cy + dy, 0, ny - 1) * nx + np.clip(cx + dx, 0, nx - 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], -1)
    F = np.concatenate([lab, yy[..., None], xx[..., None]], -1).astype(np.float32); wxy = (compact / step) ** 2
    for _ in range(iters):
        d = C[cand]; dc = ((F[..., None, :3] - d[..., :3]) ** 2).sum(-1); ds = ((F[..., None, 3:] - d[..., 3:]) ** 2).sum(-1)
        L = np.take_along_axis(cand, np.argmin(dc + wxy * ds, -1)[..., None], -1)[..., 0]
        n = np.bincount(L.ravel(), minlength=len(C)).astype(np.float32)
        for k in range(5):
            C[:, k] = np.where(n > 0, np.bincount(L.ravel(), F[..., k].ravel(), len(C)) / np.maximum(n, 1), C[:, k])
    return L


def regularise(own, sp):
    """Owner label per pixel (-1 unknown) -> majority owner per superpixel (if enough known pixels), then islands of an
    owner under HOLE_FRAC of the face go to the owner around them."""
    out = own.copy(); known = own >= 0; ns = sp.max() + 1
    labs = np.unique(own[known])
    if len(labs) == 0:
        return out
    li = np.searchsorted(labs, own[known]); cnt = np.zeros((ns, len(labs)), np.int32); np.add.at(cnt, (sp[known], li), 1)
    tot = np.bincount(sp.ravel(), minlength=ns); maj = labs[np.argmax(cnt, 1)]; okk = cnt.sum(1) >= SP_KNOWN * np.maximum(tot, 1)
    out = np.where(okk[sp], maj[sp], own)
    for c in np.unique(out[out >= 0]):                                 # small islands of one owner -> surrounding owner
        n, cc, st, _ = cv2.connectedComponentsWithStats((out == c).astype(np.uint8), connectivity=4)
        for j in np.where(st[1:, cv2.CC_STAT_AREA] < HOLE_FRAC * out.size)[0] + 1:
            m = cc == j; ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
            nb = out[ring]; nb = nb[(nb >= 0) & (nb != c)]
            if len(nb):
                out[m] = np.bincount(nb).argmax()
    return out


def encode(k, dims):
    return (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]


def main(cap_dir, run, seg_dir, img_dir):
    t0 = time.time()
    cap = load_capture(cap_dir); run = Path(run); p2 = run / "phase2"; od = run / os.environ.get("P3_OUT", "views"); (od / "faces").mkdir(parents=True, exist_ok=True)
    img_dir = Path(img_dir); img_dir.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]; npn = len(panos)
    AX = face_axes()
    # ---- 1. visibility cloud (5 cm voxels)
    Ds, Vs, pts, nrm, cls, src = [], [], [], [], [], []
    for p in panos:
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")
        if os.environ.get("P3_DEPTH") == "surface":                     # the fused mesh drawn into the pano (p3_surface.py)
            D = np.load(run / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; valid = (D > 0.2) & (D < MAX_D)
        if os.environ.get("P3_VIS_NOEDGE"):                             # diagnostic: visibility ignores the 3x3 depth-edge rule
            er = P2.EDGE_RATIO; P2.EDGE_RATIO = 1e9
            Vvis = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")[1]; P2.EDGE_RATIO = er
        else:
            Vvis = valid
        Ds.append(D); Vs.append(Vvis)
        n = normals(D, rays); seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        s = (slice(None, None, STRIDE), slice(None, None, STRIDE)); m = valid[s]
        pts.append(p.center + D[s][m][:, None] * rays[s][m]); nrm.append(n[s][m]); cls.append(seg[s][m]); src.append(np.full(int(m.sum()), len(Ds) - 1, np.int16))
    P = np.concatenate(pts); N = np.concatenate(nrm).astype(np.float32); K = np.concatenate(cls); S = np.concatenate(src)
    origin = P.min(0) - VOX; kv = np.floor((P - origin) / VOX).astype(np.int64); dims = kv.max(0) + 2
    vk, inv = np.unique(encode(kv, dims), return_inverse=True); nv = len(vk)
    cnt = np.bincount(inv, minlength=nv).astype(np.float64)
    VX = np.stack([np.bincount(inv, P[:, k], nv) for k in range(3)], 1) / cnt[:, None]
    VN = np.stack([np.bincount(inv, N[:, k], nv) for k in range(3)], 1); VN /= np.maximum(np.linalg.norm(VN, axis=1, keepdims=True), 1e-9)
    VK = np.argmax(np.stack([np.bincount(inv, (K == c).astype(float), nv) for c in range(9)], 1), 1).astype(np.uint8)
    vkeys = np.stack([vk // (dims[1] * dims[2]), (vk // dims[2]) % dims[1], vk % dims[2]], 1)
    if os.environ.get("P3_DUMP"):                                       # diagnostics: which panos' points made each voxel
        VSRC = np.argmax(np.stack([np.bincount(inv, (S == c).astype(float), nv) for c in range(npn)], 1), 1).astype(np.int16)
        VNSRC = (np.stack([np.bincount(inv, (S == c).astype(float), nv) for c in range(npn)], 1) > 0).sum(1).astype(np.int16)
    del P, N, K, S, pts, nrm, cls, src, inv
    print(f"visibility cloud: {nv} voxels of {VOX * 100:.0f} cm, {time.time() - t0:.0f}s", flush=True)

    def lookup(keys):
        c = encode(keys, dims); i = np.clip(np.searchsorted(vk, c), 0, nv - 1)
        return np.where(vk[i] == c, i, -1)

    # voxel graph (6 neighbours) with surface-aware weights
    ga, gb = [], []
    for o in np.eye(3, dtype=np.int64):
        j = lookup(vkeys + o); ok = j >= 0; ga.append(np.where(ok)[0]); gb.append(j[ok])
    E = np.stack([np.concatenate(ga), np.concatenate(gb)], 1)
    smooth = (VK[E[:, 0]] == VK[E[:, 1]]) & (np.abs((VN[E[:, 0]] * VN[E[:, 1]]).sum(1)) > SMOOTH_COS)
    EW = np.where(smooth, W_SMOOTH, W_EDGE).astype(np.float32)
    print(f"voxel graph: {len(E)} edges ({100 * smooth.mean():.0f} % on smooth surfaces), {time.time() - t0:.0f}s", flush=True)

    # ---- 2. visibility and score, top-K panos per voxel
    topS = np.zeros((nv, TOPK), np.float32); topP = np.full((nv, TOPK), -1, np.int16); topF = np.zeros((nv, TOPK), np.uint8)
    for c, p in enumerate(panos):
        v = VX - p.center; d = np.linalg.norm(v, axis=1); cand = np.where((d > 0.3) & (d < MAX_D))[0]
        u = v[cand] / d[cand, None]; h, w = Ds[c].shape
        x, y = ray_to_pixel(u, w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        vis = Vs[c][yi, xi] & (np.abs(Ds[c][yi, xi] - d[cand]) < np.maximum(TOL_ABS, TOL_REL * d[cand]))
        lon, lat = pixel_lonlat(x, y, w, h)
        cosf = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1) @ AX.T
        cosi = np.abs((VN[cand] * u).sum(1))
        if os.environ.get("P3_SCORE") == "dist":                       # nearest visible camera only
            sc = 1 / d[cand] * cosf.max(1) ** EDGE_P
        elif os.environ.get("P3_SCORE") == "gate":                       # diagnostic variant: distance only, incidence as a gate
            sc = (cosi >= 0.5) / d[cand] * cosf.max(1) ** EDGE_P
        else:
            sc = cosi / d[cand] ** DIST_P * cosf.max(1) ** EDGE_P
        keep = vis & (sc > 0); idx = cand[keep]; sc = sc[keep].astype(np.float32); fc = np.argmax(cosf[keep], 1).astype(np.uint8)
        # insert into top-K (replace the weakest if better)
        wk = np.argmin(topS[idx], 1); better = sc > topS[idx, wk]
        ii, kk = idx[better], wk[better]; topS[ii, kk] = sc[better]; topP[ii, kk] = c; topF[ii, kk] = fc[better]
    o = np.argsort(-topS, 1); topS = np.take_along_axis(topS, o, 1); topP = np.take_along_axis(topP, o, 1); topF = np.take_along_axis(topF, o, 1)
    seen = topS[:, 0] > 0
    print(f"visibility: {100 * seen.mean():.1f} % of voxels seen, median {float(np.median((topS > 0).sum(1)[seen])):.0f} of the top-{TOPK} slots used, {time.time() - t0:.0f}s", flush=True)

    # ---- 3. assignment (ICM)
    best = np.maximum(topS[:, 0], 1e-12)
    data = np.where(topS > 0, 1 - topS / best[:, None], np.inf).astype(np.float32)
    lab = np.where(seen, topP[:, 0], -1).astype(np.int32)
    Wtot = (np.bincount(E[:, 0], EW, nv) + np.bincount(E[:, 1], EW, nv)).astype(np.float32)
    parity = (vkeys.sum(1) % 2).astype(bool)                           # checkerboard: neighbours never update together
    for it in range(2 * ITERS):
        agree = np.zeros((nv, TOPK), np.float32)
        for k in range(TOPK):
            for a, b in ((E[:, 0], E[:, 1]), (E[:, 1], E[:, 0])):
                m = topP[a, k] == lab[b]; np.add.at(agree[:, k], a[m], EW[m])
        cost = data + LAMBDA * (Wtot[:, None] - agree)
        new = np.take_along_axis(topP, np.argmin(cost, 1)[:, None], 1)[:, 0].astype(np.int32); new = np.where(seen, new, -1)
        upd = parity if it % 2 == 0 else ~parity
        ch = int(((new != lab) & upd).sum()); lab = np.where(upd, new, lab)
        if it % 2 == 1 or ch == 0:
            print(f"  ICM sweep {it // 2 + 1}: {ch} owners changed (half {it % 2})", flush=True)
        if it % 2 == 1 and ch < 0.0002 * nv:
            break
    # merge tiny regions into the neighbouring region they touch most (if that camera sees them)
    min_vox = int(MIN_REGION_M2 / VOX ** 2)
    for rnd in range(3):
        same = (lab[E[:, 0]] == lab[E[:, 1]]) & (lab[E[:, 0]] >= 0)
        _, rg = connected_components(coo_matrix((np.ones(int(same.sum())), (E[same, 0], E[same, 1])), shape=(nv, nv)), directed=False)
        size = np.bincount(rg); small = (size[rg] < min_vox) & (lab >= 0)
        if not small.any():
            break
        cand_lab = np.full(nv, -1, np.int32); cand_w = np.zeros(nv, np.float32)
        for a, b in ((E[:, 0], E[:, 1]), (E[:, 1], E[:, 0])):        # neighbour in a larger region, sees-check
            mk = small[a] & ~small[b] & (lab[b] >= 0) & (topP[a] == lab[b][:, None]).any(1)
            aa, bb = a[mk], b[mk]
            better = size[rg[bb]] > cand_w[aa]; cand_lab[aa[better]] = lab[bb[better]]; cand_w[aa[better]] = size[rg[bb[better]]]
        mv = small & (cand_lab >= 0); lab = np.where(mv, cand_lab, lab)
        print(f"  merge round {rnd + 1}: {int(small.sum())} voxels in tiny regions, {int(mv.sum())} reassigned", flush=True)
    # leftover specks (no larger region touches them): the camera owning most of the surface within FRAG_R that sees them
    same = (lab[E[:, 0]] == lab[E[:, 1]]) & (lab[E[:, 0]] >= 0)
    _, rg = connected_components(coo_matrix((np.ones(int(same.sum())), (E[same, 0], E[same, 1])), shape=(nv, nv)), directed=False)
    small = (np.bincount(rg)[rg] < min_vox) & (lab >= 0); big = np.where((lab >= 0) & ~small)[0]
    if small.any() and len(big):
        _, nn = cKDTree(VX[big]).query(VX[small], k=27, distance_upper_bound=FRAG_R)
        nl = np.where(nn < len(big), lab[big[np.minimum(nn, len(big) - 1)]], -2)
        votes = np.stack([(nl == topP[small, k][:, None]).sum(1) for k in range(TOPK)], 1)
        best_k = np.argmax(votes, 1); has = votes.max(1) > 0
        si = np.where(small)[0]; lab[si[has]] = topP[si[has], best_k[has]]
        print(f"  specks: {int(small.sum())} voxels in isolated tiny regions, {int(has.sum())} given to the main owner around them", flush=True)
    k_of = np.argmax(topP == lab[:, None], 1); face = topF[np.arange(nv), k_of]; score = topS[np.arange(nv), k_of]
    backup = np.where(topP[:, 0] == lab, topP[:, 1], topP[:, 0]).astype(np.int32)
    same = (lab[E[:, 0]] == lab[E[:, 1]]) & (lab[E[:, 0]] >= 0)
    _, reg = connected_components(coo_matrix((np.ones(int(same.sum())), (E[same, 0], E[same, 1])), shape=(nv, nv)), directed=False)
    reg = np.where(lab >= 0, reg, -1); ur, reg2 = np.unique(reg[lab >= 0], return_inverse=True); region = np.full(nv, -1, np.int64); region[lab >= 0] = reg2

    # ---- 4. margin: voxels within MARGIN_M (graph hops) of a camera's region that the camera also sees
    hops = int(round(MARGIN_M / VOX)); margin = {}                    # pano -> boolean voxel mask (core + band)
    adj = coo_matrix((np.ones(2 * len(E), np.float32), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nv, nv)).tocsr()
    for c in range(npn):
        core = lab == c
        if not core.any():
            continue
        grown = core.copy()
        for _ in range(hops):
            grown |= (adj @ grown.astype(np.float32)) > 0
        sees = (topP == c).any(1)
        margin[c] = grown & (core | sees)
    if os.environ.get("P3_DUMP"):
        np.savez_compressed(os.environ["P3_DUMP"], VX=VX, VN=VN, VK=VK, vkeys=vkeys, topS=topS, topP=topP, topF=topF, lab=lab, region=region,
                            VSRC=VSRC, VNSRC=VNSRC, centers=np.array([p.center for p in panos]), idx=np.array([p.index for p in panos]))
    print(f"assignment done: {len(ur)} regions, {time.time() - t0:.0f}s", flush=True)
    pid = np.array([p.index for p in panos]); mlist = [np.where(margin[c])[0] if c in margin else np.zeros(0, np.int64) for c in range(npn)]
    np.savez_compressed(od / "voxels.npz", xyz=VX.astype(np.float32), normal=VN.astype(np.float16), cls=VK,          # 3D index of the assignment
                        owner=np.where(lab >= 0, pid[np.maximum(lab, 0)], -1).astype(np.int16), face=face.astype(np.uint8),
                        backup=np.where(backup >= 0, pid[np.maximum(backup, 0)], -1).astype(np.int16), region=region.astype(np.int32),
                        score=score.astype(np.float32), margin_pano=pid, margin_ptr=np.r_[0, np.cumsum([len(m) for m in mlist])],
                        margin_idx=np.concatenate(mlist).astype(np.int32))

    # ---- 5. outputs
    levels = {f: float(np.median([p.floor_point[2] for p in cap.panos if p.floor_seq == f])) for f in sorted({p.floor_seq for p in cap.panos})}
    m = lab >= 0
    df = pd.DataFrame({"region": region[m], "owner": lab[m], "face": face[m], "backup": backup[m], "cls": VK[m], "x": VX[m, 0], "y": VX[m, 1], "z": VX[m, 2], "score": score[m]})
    R = df.groupby("region").agg(owner=("owner", "first"), face=("face", lambda s: int(s.mode().iloc[0])), cls=("cls", lambda s: int(s.mode().iloc[0])),
                                 n_vox=("x", "size"), x=("x", "mean"), y=("y", "mean"), z=("z", "mean"), score=("score", "median"),
                                 backup=("backup", lambda s: int(s.mode().iloc[0]))).reset_index()
    R["area_m2"] = (R.n_vox * VOX ** 2).round(4)
    R["owner_pano"] = [panos[i].index for i in R.owner]; R["owner_room"] = [panos[i].room for i in R.owner]
    R["owner_face"] = [list(FACES)[i] for i in R.face]; R["backup_pano"] = [panos[i].index if i >= 0 else -1 for i in R.backup]
    R["fragment"] = R.area_m2 < MIN_REGION_M2                         # isolated specks with no larger neighbour
    R["class"] = [CLS_NAMES[c] for c in R.cls]; R["storey"] = [min(levels, key=lambda f: abs(z - levels[f] - 1.3)) for z in R.z]
    R[["region", "class", "storey", "area_m2", "n_vox", "x", "y", "z", "owner_pano", "owner_room", "owner_face", "score", "backup_pano", "fragment"]].round(4).to_csv(od / "regions.csv", index=False)
    eqd = np.zeros((960, 1920), np.uint8); frows = []
    for c, p in enumerate(panos):
        h, w = Ds[c].shape; core_m, marg_m, rid_m = [], [], []
        eqimg = cv2.imread(str(p.image)) if REG else None
        mg = margin.get(c, np.zeros(nv, bool))
        for fi, (yaw, pitch) in enumerate(FACES.values()):
            _, ex, ey = render_view(eqd, view_rays(yaw, pitch, 90.0, FACE_PX))
            xi, yi = np.round(ex).astype(int) % w, np.clip(np.round(ey).astype(int), 0, h - 1)
            r = pixel_to_ray(ex.ravel(), ey.ravel(), w, h, conv, p.tilt).reshape(FACE_PX, FACE_PX, 3)
            X = p.center + Ds[c][yi, xi][..., None] * r
            kx = np.floor((X.reshape(-1, 3) - origin) / VOX).astype(np.int64); vi = lookup(kx)
            for o in NB26:                                             # voxel not sampled (stride): use a neighbour
                miss = vi < 0
                if not miss.any():
                    break
                vi[miss] = lookup(kx[miss] + o)
            vi = vi.reshape(FACE_PX, FACE_PX)
            ok = (vi >= 0) & Vs[c][yi, xi]; vi0 = np.maximum(vi, 0)
            if REG:                                                    # superpixel majority of the owner label
                own = np.where(ok, lab[vi0], -1); fimg, _, _ = render_view(eqimg, view_rays(yaw, pitch, 90.0, FACE_PX))
                own_r = regularise(own, slic(fimg)); core = fill_holes(own_r == c)
                marg = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND_PX + 1,) * 2)).astype(bool)   # band around the cleaned core only
                specks_before = cv2.connectedComponents((ok & (lab[vi0] == c)).astype(np.uint8), connectivity=4)[0] - 1
            else:
                core = fill_holes(ok & (lab[vi0] == c)); marg = fill_holes(ok & mg[vi0]) | core; specks_before = -1
            core_m.append(core); marg_m.append(marg); rid_m.append(np.where(ok, region[vi0], -1).astype(np.int32))
            frows.append({"pano": p.index, "room": p.room, "face": list(FACES)[fi], "core_pct": round(100 * float(core.mean()), 2),
                          "core_margin_pct": round(100 * float(marg.mean()), 2), "mapped_pct": round(100 * float(ok.mean()), 2),
                          "regions": int(len(np.unique(region[vi0][core]))) if core.any() else 0,
                          "core_pieces": cv2.connectedComponents(core.astype(np.uint8), connectivity=4)[0] - 1, "core_pieces_before_reg": specks_before})
        np.savez_compressed(od / "faces" / f"{p.index:02d}_{p.sweep_id}.npz", core=np.stack(core_m), core_margin=np.stack(marg_m), region=np.stack(rid_m), faces=np.array(list(FACES)))
    FT = pd.DataFrame(frows); FT["process"] = FT.core_pct >= 100 * MIN_OWNED; FT.to_csv(od / "faces_to_process.csv", index=False)
    summ = {"voxels": int(nv), "voxels_seen_pct": round(100 * float(seen.mean()), 1), "regions": int((~R.fragment).sum()),
            "fragments": {"count": int(R.fragment.sum()), "area_pct": round(100 * float(R.area_m2[R.fragment].sum() / R.area_m2.sum()), 1)},
            "region_area_m2": {"median": float(R.area_m2[~R.fragment].median()), "p90": float(R.area_m2[~R.fragment].quantile(0.9)), "max": float(R.area_m2.max()), "total": round(float(R.area_m2.sum()), 1)},
            "regions_ge_0.25m2": int((R.area_m2 >= 0.25).sum()), "area_in_regions_ge_0.25m2_pct": round(100 * float(R.area_m2[R.area_m2 >= 0.25].sum() / R.area_m2.sum()), 1),
            "owner_panos": int(R.owner_pano.nunique()), "faces": int(len(FT)), "faces_to_process": int(FT.process.sum()), "faces_skipped": int((~FT.process).sum()),
            "core_pct_of_processed_faces_median": float(FT[FT.process].core_pct.median()),
            "margin_extra_pct_of_processed_faces_median": float((FT[FT.process].core_margin_pct - FT[FT.process].core_pct).median()),
            "params": {"vox": VOX, "max_d": MAX_D, "tol": [TOL_ABS, TOL_REL], "dist_p": DIST_P, "edge_p": EDGE_P, "lambda": LAMBDA,
                       "w_smooth_edge": [W_SMOOTH, W_EDGE], "margin_m": MARGIN_M, "face_px": FACE_PX, "min_owned": MIN_OWNED},
            "seconds": round(time.time() - t0)}
    (od / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    # ---- pictures
    rng = np.random.default_rng(3); pal = rng.integers(40, 230, (npn, 3)).astype(np.uint8)
    for f, lv in levels.items():
        mm = (VX[:, 2] > lv + 0.2) & (VX[:, 2] < lv + 2.4) & (lab >= 0)
        if not mm.any():
            continue
        Q = VX[mm, :2]; lo = Q.min(0) - 0.5; hi = Q.max(0) + 0.5; sc_ = 50
        Wd, Hd = (np.ceil((hi - lo) * sc_).astype(int) + 1); im = np.full((Hd, Wd, 3), 255, np.uint8)
        xs = ((Q[:, 0] - lo[0]) * sc_).astype(int); ys = (Hd - 1 - (Q[:, 1] - lo[1]) * sc_).astype(int)
        im[ys, xs] = pal[lab[mm]]
        for c, p in enumerate(panos):
            if p.floor_seq == f:
                px_, py_ = int((p.center[0] - lo[0]) * sc_), int(Hd - 1 - (p.center[1] - lo[1]) * sc_)
                cv2.circle(im, (px_, py_), 8, (0, 0, 0), -1); cv2.circle(im, (px_, py_), 6, tuple(int(v) for v in pal[c]), -1)
                cv2.putText(im, f"#{p.index}", (px_ + 9, py_), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(im, f"storey {f}: surfaces 0.2-2.4 m above floor, coloured by owning camera (= colour of its dot)", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(str(img_dir / f"owners_storey{f}.png"), im)
    for p in [q for q in panos if q.index in EXAMPLES]:
        z = np.load(od / "faces" / f"{p.index:02d}_{p.sweep_id}.npz"); eq = cv2.imread(str(p.image)); tiles = []
        for fi, (yaw, pitch) in enumerate(FACES.values()):
            im, _, _ = render_view(eq, view_rays(yaw, pitch, 90.0, FACE_PX)); core, marg = z["core"][fi], z["core_margin"][fi]
            ov = im.copy(); ov[~marg] = (ov[~marg] * 0.3).astype(np.uint8)
            band = marg & ~core; ov[band] = (0.5 * ov[band] + 0.5 * np.array([0, 200, 255])).astype(np.uint8)
            cv2.putText(ov, f"#{p.index} {list(FACES)[fi]}: core {100 * core.mean():.0f} %, +margin {100 * marg.mean():.0f} %", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            tiles.append(cv2.resize(ov, (360, 360)))
        cv2.imwrite(str(img_dir / f"faces_{p.index}.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(*sys.argv[1:5])
