"""Walls: can anchors alone define a flat wall accurately? (raycasts only score)

Per raycast pano (run B outputs):
  - wall components: OneFormer wall x normal direction (10-deg bins), connected, >= 0.3 % of the image;
    flat / curved by the plane residual of B's own 3D points (< 1.5 % of distance = flat)
  - anchors inside each component (3 px in from its border), from this pano's observations
  - keypoint-only plane: RANSAC plane on the anchors' 3D points (2 cm), refined on inliers; usable if
    >= 3 inliers, not collinear, spanning >= 0.3 m. No depth map involved.
  - truth plane: same fit on the Matterport raycast hits inside the component (evaluation only)
  - errors on raycast pixels: keypoint plane depth vs raycast, B depth vs raycast; normal angle error
  - neighbour-check decision (same rule as p2_dense) for the rejected share
Figures: imgs/<run>/14_walls_<idx>.jpg; numbers: runs/B/analysis/wall_planes.json

usage: python tools/wall_planes_test.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast runs/B/analysis imgs/T243/B
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import normals  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

rng = np.random.default_rng(0)
BINS = [(3, 9), (10, 19), (20, 49), (50, 10 ** 6)]


def ransac_plane(X, thr, iters=300):
    best = None
    if len(X) < 3:
        return None
    for _ in range(iters):
        s = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn; d = n @ s[0]
        inl = np.abs(X @ n - d) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        return None
    Y = X[best]; c = Y.mean(0); _, sv, vt = np.linalg.svd(Y - c, full_matrices=False)
    return vt[2], float(vt[2] @ c), best, sv


def neighbour_kept(i, panos, Ds, Vs, Rs, conv, S=2):
    h, w = Ds[i].shape; p = panos[i]; cen = np.array([q.center for q in panos])
    sel = Vs[i][::S, ::S]
    X = p.center + Ds[i][::S, ::S][sel][:, None] * Rs[i][::S, ::S][sel]
    dd = np.linalg.norm(cen - cen[i], axis=1)
    nb = np.where((dd < P2.NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < P2.NEIGH_DZ) & (np.arange(len(panos)) != i))[0]
    nb = nb[np.argsort(dd[nb])][:P2.K_NEIGH]
    agree = np.zeros(len(X), np.int16); contra = np.zeros(len(X), np.int16)
    for j in nb:
        q = panos[j]; v = X - q.center; dq = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dq[:, None], w, h, conv, q.tilt)
        xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        Dq, ok = Ds[j][yi, xi], Vs[j][yi, xi]
        tol = np.clip(P2.REL_TOL * Dq, P2.ABS_TOL, 0.10); e = dq - Dq
        cos_pq = ((X - p.center) * v).sum(1) / np.maximum(np.linalg.norm(X - p.center, axis=1) * dq, 1e-9)
        agree += ok & (cos_pq < np.cos(np.radians(5))) & (np.abs(e) < tol); contra += ok & (e < -tol)
    st = np.zeros(sel.shape, np.int8)                         # 0 invalid, 1 kept, 2 rejected, 3 unchecked
    k = (agree >= 1) & (agree > contra); u = (agree == 0) & (contra == 0)
    st[sel] = np.where(k, 1, np.where(u, 3, 2))
    return cv2.resize(st, (w, h), interpolation=cv2.INTER_NEAREST)


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root); img_dir = Path(img_dir); img_dir.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    sp = np.load(out_root / "phase2/sparse.npz")
    Ds, Vs, Rs = [], [], []
    for p in panos:
        D, v, r, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        Ds.append(D); Vs.append(v); Rs.append(r)
    h, w = Ds[0].shape
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    comps = []
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        D, valid, rays = Ds[i], Vs[i], Rs[i]; n = normals(D, rays)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        status = neighbour_kept(i, panos, Ds, Vs, Rs, conv)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); hx, hy = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        k = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        ax = np.clip((sp["obs_xy"][k, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((sp["obs_xy"][k, 1] * h / 2048).astype(int), 0, h - 1)
        AX = sp["xyz"][sp["obs_point"][k]].astype(float)
        az = (np.degrees(np.arctan2(n[..., 1], n[..., 0])) + 360) % 360
        wallpix = (seg == 1) & valid
        cand = wallpix & (np.abs(n[..., 2]) < 0.3)
        vis_comp = np.zeros((h, w, 3), np.uint8); flat_m = np.zeros((h, w), bool); curved_m = np.zeros((h, w), bool)
        noanc_m = np.zeros((h, w), bool); err_b = np.full((h, w), np.nan, np.float32); err_k = np.full((h, w), np.nan, np.float32)
        cid = 0
        for b in range(36):
            lab, m = label(cand & ((az // 10) == b), structure=np.ones((3, 3)))
            for c in range(1, m + 1):
                comp = lab == c
                if comp.mean() < 0.003:
                    continue
                cid += 1
                X = p.center + D[comp][:, None] * rays[comp]
                c0 = X.mean(0); _, _, vt = np.linalg.svd(X - c0, full_matrices=False)
                flat = np.median(np.abs((X - c0) @ vt[2])) / np.median(D[comp]) < 0.015
                col = cv2.applyColorMap(np.uint8([[(cid * 53) % 256]]), cv2.COLORMAP_HSV)[0, 0]
                vis_comp[comp] = col; (flat_m if flat else curved_m)[comp] = True
                inner = binary_erosion(comp, iterations=3)[ay, ax]
                A = AX[inner]
                sel = comp[hy, hx] & (dr < 8)
                info = {"pano": p.index, "room": p.room, "pixels_pct": round(100 * float(comp.mean()), 2), "flat_by_depth": bool(flat),
                        "anchors": int(inner.sum()), "raycast_points": int(sel.sum()),
                        "rejected_pct": round(100 * float((status[comp] == 2).mean()), 1), "unchecked_pct": round(100 * float((status[comp] == 3).mean()), 1)}
                if sel.sum() > 200:
                    eb = np.abs(D[hy[sel], hx[sel]] - dr[sel]); info["B_err_cm_median"] = round(100 * float(np.median(eb)), 1)
                    info["B_err_cm_p90"] = round(100 * float(np.percentile(eb, 90)), 1)
                    tr = ransac_plane(hits[sel], 0.01)
                    if tr is not None:
                        Yt = hits[sel][tr[2]]; info["raycast_plane_residual_cm"] = round(100 * float(np.median(np.abs(Yt @ tr[0] - tr[1]))), 2)
                        info["raycast_inlier_pct"] = round(100 * float(tr[2].mean()), 1)
                    err_b[hy[sel], hx[sel]] = D[hy[sel], hx[sel]] - dr[sel]
                fit = ransac_plane(A, 0.02) if len(A) >= 3 else None
                usable = False
                if fit is not None:
                    nk, dk, inl, sv = fit
                    ext = np.ptp(A[inl] @ np.linalg.svd(A[inl] - A[inl].mean(0))[2][:2].T, axis=0) if inl.sum() >= 3 else np.zeros(2)
                    usable = inl.sum() >= 3 and sv[1] > 0.1 * sv[0] and ext.max() > 0.3
                    info.update({"kp_inliers": int(inl.sum()), "kp_usable": bool(usable)})
                if not usable:
                    noanc_m |= comp
                elif sel.sum() > 200:
                    den = rays[hy[sel], hx[sel]] @ nk
                    dpl = (dk - p.center @ nk) / np.where(np.abs(den) > 1e-6, den, 1e-6)
                    ok = (np.abs(den) > 0.1) & (dpl > 0.2) & (dpl < 15)        # plane hit in front of the camera
                    ek = np.abs(dpl - dr[sel])[ok]
                if usable and sel.sum() > 200 and ok.sum() >= 50:
                    info["kp_plane_err_cm_median"] = round(100 * float(np.median(ek)), 1)
                    info["kp_plane_err_cm_p90"] = round(100 * float(np.percentile(ek, 90)), 1)
                    if tr is not None:
                        info["kp_normal_err_deg"] = round(float(np.degrees(np.arccos(min(1, abs(nk @ tr[0]))))), 2)
                    err_k[hy[sel][ok], hx[sel][ok]] = (dpl - dr[sel])[ok]
                comps.append(info)
        if p.index in (0, 19, 20, 26, 46, 50, 55, 62, 10, 34):
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
            def ov(base, mask, col, a=0.6):
                o = base.copy(); o[mask] = col; return cv2.addWeighted(base, 1 - a, o, a, 0)
            p1 = ov(img, wallpix, (60, 140, 230))
            p2 = cv2.addWeighted(img, 0.4, vis_comp, 0.6, 0); p2[curved_m] = (p2[curved_m] * 0.4).astype(np.uint8)
            edge = cv2.dilate(noanc_m.astype(np.uint8), np.ones((5, 5), np.uint8)) - cv2.erode(noanc_m.astype(np.uint8), np.ones((5, 5), np.uint8))
            p2[edge > 0] = (0, 0, 255)
            p3 = img.copy(); p3[wallpix & (status == 1)] = (80, 190, 80); p3[wallpix & (status == 2)] = (40, 40, 220); p3[wallpix & (status == 3)] = (0, 210, 255)
            p3 = cv2.addWeighted(img, 0.4, p3, 0.6, 0)
            def errimg(em):
                c = (img * 0.35).astype(np.uint8); ok = np.isfinite(em)
                c[ok] = cv2.applyColorMap(np.uint8(np.clip(em[ok] / 0.3 * 127 + 128, 0, 255))[:, None], cv2.COLORMAP_JET)[:, 0]
                return cv2.dilate(c, np.ones((3, 3), np.uint8))
            def lab_(im, t):
                im = np.ascontiguousarray(cv2.resize(im, (960, 480))); cv2.rectangle(im, (0, 0), (960, 26), (0, 0, 0), -1)
                cv2.putText(im, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); return im
            grid = np.vstack([np.hstack([lab_(p1, f"#{p.index} {p.room}: walls (segmentation)"),
                                         lab_(p2, "flat wall components (colours), curved (dark), red outline = not enough anchors")]),
                              np.hstack([lab_(p3, "walls: green kept, red rejected, yellow unchecked by neighbour check"),
                                         lab_(errimg(err_b), "B depth error vs raycast on wall components (blue near, red far, +-30 cm)")]),
                              np.hstack([lab_(errimg(err_k), "keypoint-only plane error vs raycast (same colours)"),
                                         lab_(np.full((480, 960, 3), 255, np.uint8), "")])])
            cv2.imwrite(str(img_dir / f"14_walls_{p.index}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
    # summary
    ev = [c for c in comps if "kp_plane_err_cm_median" in c]
    summ = {"wall_components": len(comps), "flat_by_depth": sum(c["flat_by_depth"] for c in comps),
            "usable_keypoint_plane": sum(1 for c in comps if c.get("kp_usable")),
            "wall_pixels_in_usable_components_pct": round(100 * sum(c["pixels_pct"] for c in comps if c.get("kp_usable")) / max(sum(c["pixels_pct"] for c in comps), 1e-6), 1),
            "by_anchor_count": []}
    for lo, hi in BINS:
        s = [c for c in ev if lo <= c["anchors"] <= hi]
        if s:
            summ["by_anchor_count"].append({"anchors": f"{lo}-{hi if hi < 10 ** 6 else '+'}", "components": len(s),
                                            "kp_plane_err_cm_median": round(float(np.median([c["kp_plane_err_cm_median"] for c in s])), 1),
                                            "B_err_cm_median": round(float(np.median([c["B_err_cm_median"] for c in s])), 1),
                                            "kp_better_pct": round(100 * float(np.mean([c["kp_plane_err_cm_median"] < c["B_err_cm_median"] for c in s])), 0),
                                            "normal_err_deg_median": round(float(np.median([c["kp_normal_err_deg"] for c in s if "kp_normal_err_deg" in c])), 2)})
    summ["curved_by_raycast_check"] = {"flat_by_depth_but_raycast_residual_gt_1cm": sum(1 for c in comps if c["flat_by_depth"] and c.get("raycast_plane_residual_cm", 0) > 1.0),
                                        "curved_by_depth_but_raycast_residual_lt_0.5cm": sum(1 for c in comps if not c["flat_by_depth"] and c.get("raycast_plane_residual_cm", 9) < 0.5)}
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / "wall_planes.json").write_text(json.dumps({"summary": summ, "components": comps}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
