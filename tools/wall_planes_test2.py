"""Walls, test 2: region-grown + merged wall components (V1), and constrained planes on them (V1+2).

Components: BFS region growing on a 4-px grid over wall pixels (OneFormer wall, |normal z| < 0.35):
a neighbour joins if its normal is within GROW_DEG of the region's running mean normal and there is no
depth jump. Regions whose planes agree (normals < MERGE_DEG, offsets < MERGE_M) are merged (union-find),
also when they do not touch (doorways, switches). Flat test as before (B's points, < 1.5 % of distance).
Planes per flat merged component:
  V1   free plane: RANSAC on the anchors inside only (>= 3 inliers, not collinear, span >= 0.3 m)
  V1+2 constrained: normal from the depth (mean of component normals); if within VERT_DEG of horizontal
       it is forced horizontal (vertical wall); position = median offset of the anchors inside (>= 3,
       agreeing within 1.5 % of distance), else from the floor-wall edge (floor plane distance at the
       wall's base, columns where the main floor touches the component)
Scored against raycasts (evaluation only), next to B's depth on the same pixels.

usage: python tools/wall_planes_test2.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast runs/B/analysis imgs/T243/B
"""
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import main_floor, normals  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from wall_planes_test import BINS, ransac_plane  # noqa: E402

G, GROW_DEG, MERGE_DEG, MERGE_M, VERT_DEG, MIN_PIX = 4, 8.0, 5.0, 0.06, 5.0, 0.003


def grow_regions(wall, n, D):
    """BFS region growing on the grid; returns label image (0 = none)."""
    h, w = wall.shape
    lab = np.zeros((h, w), np.int32); cg = np.cos(np.radians(GROW_DEG)); k = 0
    order = np.argwhere(wall)
    for sy, sx in order:
        if lab[sy, sx]:
            continue
        k += 1; lab[sy, sx] = k; acc = n[sy, sx].copy(); q = deque([(sy, sx)])
        while q:
            y, x = q.popleft(); mean = acc / np.linalg.norm(acc)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, (x + dx) % w
                if 0 <= yy < h and wall[yy, xx] and not lab[yy, xx] and n[yy, xx] @ mean > cg \
                        and max(D[yy, xx], D[y, x]) / max(min(D[yy, xx], D[y, x]), 1e-6) < 1.05:
                    lab[yy, xx] = k; acc += n[yy, xx]; q.append((yy, xx))
    return lab


def merge_regions(lab, X, min_px):
    """Merge regions on the same plane (union-find). X: grid 3D points (relative to camera)."""
    ids = [i for i in np.unique(lab[lab > 0]) if (lab == i).sum() >= min_px // 4]
    planes = {}
    for i in ids:
        P = X[lab == i]; c = P.mean(0); _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        nn = vt[2] if vt[2] @ c > 0 else -vt[2]; planes[i] = (nn, float(nn @ c))
    parent = {i: i for i in ids}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    cm = np.cos(np.radians(MERGE_DEG))
    for a in ids:
        for b in ids:
            if a < b and planes[a][0] @ planes[b][0] > cm and abs(planes[a][1] - planes[b][1]) < MERGE_M:
                parent[find(a)] = find(b)
    out = np.zeros_like(lab)
    for i in ids:
        out[lab == i] = find(i)
    return out


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root); img_dir = Path(img_dir)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp = np.load(out_root / "phase2/sparse.npz")
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    comps = []
    for p in cap.panos:
        if p.sweep_id not in rc or p.sweep_id not in scj["params"]:
            continue
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        h, w = D.shape
        n = normals(D, rays)
        ns = cv2.blur(n, (9, 9)); ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-9)    # smoothed normals
        sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz"); seg, conf = sg["label"], sg["conf"].astype(np.float32)
        wall = (seg == 1) & valid & (np.abs(ns[..., 2]) < 0.35)
        gw, gn, gD = wall[::G, ::G], ns[::G, ::G], D[::G, ::G]
        lab_g = grow_regions(gw, gn, gD)
        Xg = gD[..., None] * rays[::G, ::G]
        lab_g = merge_regions(lab_g, Xg, int(MIN_PIX * gw.size))
        lab = cv2.resize(lab_g.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32) * wall
        # floor (for the floor-wall edge) and anchors / raycasts
        fmask, hc, _ = main_floor(D, valid, rays, seg, conf, p.height)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); hx, hy = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        k = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        ax = np.clip((sp["obs_xy"][k, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((sp["obs_xy"][k, 1] * h / 2048).astype(int), 0, h - 1)
        AX = sp["xyz"][sp["obs_point"][k]].astype(float)
        err = {key: np.full((h, w), np.nan, np.float32) for key in ("B", "V1", "V12")}
        for cidx in np.unique(lab[lab > 0]):
            comp = lab == cidx
            if comp.mean() < MIN_PIX:
                continue
            X = D[comp][:, None] * rays[comp]
            c0 = X.mean(0); _, _, vt = np.linalg.svd(X - c0, full_matrices=False)
            flat = np.median(np.abs((X - c0) @ vt[2])) / np.median(D[comp]) < 0.015
            inner = binary_erosion(comp, iterations=3)[ay, ax]; A = AX[inner]
            sel = comp[hy, hx] & (dr < 8)
            info = {"pano": p.index, "room": p.room, "pixels_pct": round(100 * float(comp.mean()), 2), "flat": bool(flat), "anchors": int(inner.sum())}
            if not flat or sel.sum() < 200:
                comps.append(info); continue
            rdir = rays[hy[sel], hx[sel]]
            eb = np.abs(D[hy[sel], hx[sel]] - dr[sel]); info["B_err_cm_median"] = round(100 * float(np.median(eb)), 1)
            err["B"][hy[sel], hx[sel]] = D[hy[sel], hx[sel]] - dr[sel]
            def score(nrm, off, key):                                   # plane n . (X - c) = off
                den = rdir @ nrm; dp = off / np.where(np.abs(den) > 1e-6, den, 1e-6)
                ok = (np.abs(den) > 0.1) & (dp > 0.2) & (dp < 15)
                if ok.sum() < 50:
                    return
                e = np.abs(dp - dr[sel])[ok]
                info[f"{key}_err_cm_median"] = round(100 * float(np.median(e)), 1)
                err[key][hy[sel][ok], hx[sel][ok]] = (dp - dr[sel])[ok]
            # V1: free plane on anchors
            fit = ransac_plane(A, 0.02) if len(A) >= 3 else None
            if fit is not None:
                nk, dk, inl, sv = fit
                ext = np.ptp(A[inl] @ np.linalg.svd(A[inl] - A[inl].mean(0))[2][:2].T, axis=0) if inl.sum() >= 3 else np.zeros(2)
                if inl.sum() >= 3 and sv[1] > 0.1 * sv[0] and ext.max() > 0.3:
                    nk = nk if nk @ (A.mean(0) - p.center) > 0 else -nk
                    score(nk, float(nk @ (A[inl].mean(0) - p.center)), "V1")
            # V1+2: constrained plane
            nm = n[comp].mean(0); nm /= np.linalg.norm(nm)
            nm = nm if nm @ c0 > 0 else -nm
            vertical = abs(nm[2]) < np.sin(np.radians(VERT_DEG))
            if vertical:
                nm = np.array([nm[0], nm[1], 0.0]); nm /= np.linalg.norm(nm)
            info["vertical"] = bool(vertical)
            off, src = None, None
            if len(A) >= 3:
                offs = (A - p.center) @ nm; o = float(np.median(offs))
                if np.median(np.abs(offs - o)) < 0.015 * float(np.median(np.linalg.norm(A - p.center, axis=1))):
                    off, src = o, "anchors"
            if off is None and vertical and fmask.any():
                rz = rays[..., 2]; offs = []
                for u in np.unique(np.where(comp)[1])[::4]:
                    cr = np.where(comp[:, u])[0]; fr = np.where(fmask[:, u])[0]
                    if len(cr) and len(fr) and 0 < fr.min() - cr.max() <= 6:    # floor starts right below the wall
                        ve = fr.min(); Xe = hc / -rz[ve, u] * rays[ve, u]       # wall base point (camera-relative)
                        offs.append(float(Xe @ nm))
                if len(offs) >= 5:
                    off, src = float(np.median(offs)), "floor_edge"
            if off is not None:
                info["V12_source"] = src
                score(nm, off, "V12")
            comps.append(info)
        if p.index in (0, 20, 26, 46):
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
            col = np.zeros_like(img)
            for cidx in np.unique(lab[lab > 0]):
                col[lab == cidx] = cv2.applyColorMap(np.uint8([[(int(cidx) * 61) % 256]]), cv2.COLORMAP_HSV)[0, 0]
            def errimg(em):
                c = (img * 0.35).astype(np.uint8); ok = np.isfinite(em)
                c[ok] = cv2.applyColorMap(np.uint8(np.clip(em[ok] / 0.3 * 127 + 128, 0, 255))[:, None], cv2.COLORMAP_JET)[:, 0]
                return cv2.dilate(c, np.ones((3, 3), np.uint8))
            def lab_(im, t):
                im = np.ascontiguousarray(cv2.resize(im, (960, 480))); cv2.rectangle(im, (0, 0), (960, 26), (0, 0, 0), -1)
                cv2.putText(im, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); return im
            cv2.imwrite(str(img_dir / f"15_walls_v12_{p.index}.jpg"), np.vstack([
                np.hstack([lab_(cv2.addWeighted(img, 0.4, col, 0.6, 0), f"#{p.index} {p.room}: region-grown + merged wall components"),
                           lab_(errimg(err["B"]), "B depth error vs raycast (blue near, red far, +-30 cm)")]),
                np.hstack([lab_(errimg(err["V1"]), "V1: free plane on anchors"),
                           lab_(errimg(err["V12"]), "V1+2: vertical where measured, direction from depth, position anchors / floor edge")])]),
                [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(f"#{p.index} done", flush=True)
    flat = [c for c in comps if c["flat"] and "B_err_cm_median" in c]
    tot_pix = sum(c["pixels_pct"] for c in comps)
    summ = {"components": len(comps), "flat_scored": len(flat),
            "wall_pixels_with_plane_pct": {k: round(100 * sum(c["pixels_pct"] for c in flat if f"{k}_err_cm_median" in c) / max(tot_pix, 1e-6), 1) for k in ("V1", "V12")},
            "median_over_components_cm": {k: round(float(np.median([c[f"{k}_err_cm_median"] for c in flat if f"{k}_err_cm_median" in c])), 1)
                                          for k in ("B", "V1", "V12") if any(f"{k}_err_cm_median" in c for c in flat)},
            "V12_by_source": {}, "by_anchor_count": []}
    for src in ("anchors", "floor_edge"):
        s = [c for c in flat if c.get("V12_source") == src and "V12_err_cm_median" in c]
        if s:
            summ["V12_by_source"][src] = {"components": len(s), "V12_cm": round(float(np.median([c["V12_err_cm_median"] for c in s])), 1),
                                          "B_cm": round(float(np.median([c["B_err_cm_median"] for c in s])), 1),
                                          "V12_better_pct": round(100 * float(np.mean([c["V12_err_cm_median"] < c["B_err_cm_median"] for c in s])))}
    for lo, hi in [(0, 2)] + BINS:
        s = [c for c in flat if lo <= c["anchors"] <= hi]
        if s:
            row = {"anchors": f"{lo}-{hi if hi < 10 ** 6 else '+'}", "components": len(s), "B_cm": round(float(np.median([c["B_err_cm_median"] for c in s])), 1)}
            for k in ("V1", "V12"):
                t = [c for c in s if f"{k}_err_cm_median" in c]
                if t:
                    row[f"{k}_cm"] = round(float(np.median([c[f"{k}_err_cm_median"] for c in t])), 1); row[f"{k}_n"] = len(t)
                    row[f"{k}_better_pct"] = round(100 * float(np.mean([c[f"{k}_err_cm_median"] < c["B_err_cm_median"] for c in t])))
            summ["by_anchor_count"].append(row)
    (Path(ana_dir) / "wall_planes_v12.json").write_text(json.dumps({"summary": summ, "components": comps}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
