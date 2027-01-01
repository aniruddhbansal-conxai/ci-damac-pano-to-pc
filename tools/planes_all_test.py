"""Planes on all flat surfaces (evaluation): why V1+2 loses to B on some walls, why it covers less than V1,
and whether the plane override extends to floors, ceilings, doors / cabinets.

Components: region growing + merging as wall_planes_test2, per surface class:
  wall     segmentation wall, |normal z| < 0.35
  floor    segmentation floor / outdoor ground, |normal z| > 0.9
  ceiling  segmentation ceiling, |normal z| > 0.9
  other    segmentation door or "other" (cabinets, wardrobe doors, furniture), any normal
Flat test as before (B's points, median residual < 1.5 % of distance). Planes on flat components:
  V12      normal from depth, snapped to vertical / horizontal if within 5 deg; position = median anchor offset
           if the anchors agree (MAD < 1.5 % of distance), else floor-wall edge (walls only)  [= wall test 2]
  V12r     same normal; position = largest cluster of anchor offsets (within max(2 cm, 1.5 % of distance)),
           >= 3 anchors and >= 40 % of them; no all-anchors agreement needed
  H        floors only: horizontal plane at the camera height (as B's floor virtual anchors)
Diagnostics from the raycasts (evaluation only): truth plane per component (RANSAC on raycast hits) ->
normal error of the depth normal, position error, and the neighbour-check status of each scored pixel.

usage: python tools/planes_all_test.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast runs/B/analysis imgs/T243/B
"""
import json
import sys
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
from wall_planes_test import BINS, neighbour_kept, ransac_plane  # noqa: E402
from wall_planes_test2 import G, MIN_PIX, VERT_DEG, grow_regions, merge_regions  # noqa: E402

CLASSES = {"wall": ((1,), lambda nz: np.abs(nz) < 0.35), "floor": ((2, 8), lambda nz: np.abs(nz) > 0.9),
           "ceiling": ((3,), lambda nz: np.abs(nz) > 0.9), "other": ((0, 6), lambda nz: np.ones_like(nz, bool))}
SNAP = np.sin(np.radians(VERT_DEG))


def robust_offset(offs, dist):
    tol = max(0.02, 0.015 * dist)
    cnt = (np.abs(offs[:, None] - offs[None, :]) < tol).sum(1)
    b = int(np.argmax(cnt)); inl = np.abs(offs - offs[b]) < tol
    if inl.sum() >= 3 and inl.mean() >= 0.4:
        return float(np.median(offs[inl])), int(inl.sum())
    return None, int(inl.sum())


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root); img_dir = Path(img_dir)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    sp = np.load(out_root / "phase2/sparse.npz")
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    Ds, Vs, Rs = [], [], []
    for p in panos:
        D, v, r, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        Ds.append(D); Vs.append(v); Rs.append(r)
    comps, tiles = [], []
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        D, valid, rays = Ds[i], Vs[i], Rs[i]; h, w = D.shape
        status = neighbour_kept(i, panos, Ds, Vs, Rs, conv)            # 1 kept, 2 rejected, 3 unchecked
        n = normals(D, rays)
        ns = cv2.blur(n, (9, 9)); ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-9)
        sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz"); seg, conf = sg["label"], sg["conf"].astype(np.float32)
        fmask, hc, _ = main_floor(D, valid, rays, seg, conf, p.height)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); vv = hits - p.center; dr = np.linalg.norm(vv, axis=1)
        x, y = ray_to_pixel(vv / dr[:, None], w, h, conv, p.tilt)
        hx, hy = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        k = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        ax = np.clip((sp["obs_xy"][k, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((sp["obs_xy"][k, 1] * h / 2048).astype(int), 0, h - 1)
        AX = sp["xyz"][sp["obs_point"][k]].astype(float)
        img = None
        for cname, (labels, nrule) in CLASSES.items():
            mask = np.isin(seg, labels) & valid & nrule(ns[..., 2])
            gw = mask[::G, ::G]
            lab_g = merge_regions(grow_regions(gw, ns[::G, ::G], D[::G, ::G]), D[::G, ::G][..., None] * rays[::G, ::G], int(MIN_PIX * gw.size))
            lab = cv2.resize(lab_g.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32) * mask
            for cidx in np.unique(lab[lab > 0]):
                comp = lab == cidx
                if comp.mean() < MIN_PIX:
                    continue
                X = D[comp][:, None] * rays[comp]; c0 = X.mean(0)
                _, _, vt = np.linalg.svd(X - c0, full_matrices=False)
                dmed = float(np.median(D[comp]))
                flat = np.median(np.abs((X - c0) @ vt[2])) / dmed < 0.015
                inner = binary_erosion(comp, iterations=3)[ay, ax]; A = AX[inner] - p.center
                sel = comp[hy, hx] & (dr < 8)
                info = {"pano": p.index, "room": p.room, "class": cname, "pixels_pct": round(100 * float(comp.mean()), 2),
                        "flat": bool(flat), "anchors": int(inner.sum()), "dist_m": round(dmed, 2)}
                if not flat or sel.sum() < 200:
                    comps.append(info); continue
                rdir, dtrue = rays[hy[sel], hx[sel]], dr[sel]
                st = status[hy[sel], hx[sel]]; rej = st == 2
                info["rejected_pct"] = round(100 * float(rej.mean()), 1)
                eB = D[hy[sel], hx[sel]] - dtrue
                info["B"] = round(100 * float(np.median(np.abs(eB))), 1)
                if rej.sum() >= 50:
                    info["B_rej"] = round(100 * float(np.median(np.abs(eB[rej]))), 1)
                # truth plane from raycast hits (evaluation only)
                T = dtrue[:, None] * rdir; tf = ransac_plane(T, 0.02)
                if tf is not None:
                    nt, ot, inl_t, _ = tf
                    if ot < 0: nt, ot = -nt, -ot
                    info["truth_plane_share"] = round(float(inl_t.mean()), 2)
                # depth normal, snapped
                nm = n[comp].mean(0); nm /= np.linalg.norm(nm); nm = nm if nm @ c0 > 0 else -nm
                snap = "none"
                if abs(nm[2]) < SNAP:
                    nm = np.array([nm[0], nm[1], 0.0]); nm /= np.linalg.norm(nm); snap = "vertical"
                elif abs(nm[2]) > np.cos(np.radians(VERT_DEG)):
                    nm = np.array([0.0, 0.0, np.sign(nm[2])]); snap = "horizontal"
                info["snap"] = snap
                if tf is not None:
                    info["normal_err_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(nm @ nt), -1, 1)))), 2)
                    info["true_offset_along_n"] = round(float(np.median(T[inl_t] @ nm)), 3)
                plane_err = {}
                def score(nrm, off, key):
                    den = rdir @ nrm; dp = off / np.where(np.abs(den) > 1e-6, den, 1e-6)
                    ok = (np.abs(den) > 0.1) & (dp > 0.2) & (dp < 15)
                    if ok.sum() < 50:
                        return
                    e = dp - dtrue; e[~ok] = np.nan; plane_err[key] = e
                    info[key] = round(100 * float(np.nanmedian(np.abs(e))), 1)
                    info[f"{key}_offset"] = round(off, 3)
                    if (rej & ok).sum() >= 50:
                        info[f"{key}_rej"] = round(100 * float(np.nanmedian(np.abs(e[rej & ok]))), 1)
                # V12 (wall test 2)
                off = None
                if len(A) >= 3:
                    offs = A @ nm; o = float(np.median(offs))
                    info["anchor_mad_pct"] = round(100 * float(np.median(np.abs(offs - o))) / float(np.median(np.linalg.norm(A, axis=1))), 2)
                    if tf is not None:
                        ot_n = T[inl_t] @ nm; info["anchors_on_truth_plane_pct"] = round(100 * float(np.mean(np.abs(offs - np.median(ot_n)) < max(0.02, 0.015 * dmed))))
                    if info["anchor_mad_pct"] < 1.5:
                        off, info["V12_source"] = o, "anchors"
                if off is None and cname == "wall" and snap == "vertical" and fmask.any():
                    rz = rays[..., 2]; eo = []
                    for u in np.unique(np.where(comp)[1])[::4]:
                        cr = np.where(comp[:, u])[0]; fr = np.where(fmask[:, u])[0]
                        if len(cr) and len(fr) and 0 < fr.min() - cr.max() <= 6:
                            ve = fr.min(); eo.append(float((hc / -rz[ve, u] * rays[ve, u]) @ nm))
                    if len(eo) >= 5:
                        off, info["V12_source"] = float(np.median(eo)), "floor_edge"
                if off is not None:
                    score(nm, off, "V12")
                # V12r: robust anchor position
                if len(A) >= 3:
                    o, ninl = robust_offset(A @ nm, dmed); info["V12r_inliers"] = ninl
                    if o is not None:
                        score(nm, o, "V12r")
                # H: floor at camera height
                if cname == "floor" and snap == "horizontal" and nm[2] < 0:
                    score(nm, hc, "H")
                comps.append(info)
                # loss tiles (walls, V12 worse than B by > 1 cm)
                if cname == "wall" and "V12" in info and info["V12"] - info["B"] > 1.0:
                    if img is None:
                        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
                    tiles.append((info["V12"] - info["B"], dict(info), img, comp, hy[sel], hx[sel], eB, plane_err["V12"], A, nm, rays, conv, p))
        print(f"#{p.index} done ({len(comps)} components)", flush=True)
    make_tiles(tiles, img_dir / "16_v12_losses.jpg", w, h, ax_conv=conv)
    for t in tiles:
        t[1]["reason"] = reason(t[1])
    summ = summarise(comps, tiles)
    out = {"summary": summ, "losses": [t[1] for t in sorted(tiles, key=lambda t: -t[0])], "components": comps}
    (Path(ana_dir) / "planes_all.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))


def reason(c):
    if c.get("truth_plane_share", 1) < 0.8:
        return "surface not one plane (truth)"
    if c.get("normal_err_deg", 0) > 1.5:
        return f"normal off {c['normal_err_deg']:.1f} deg"
    if "true_offset_along_n" in c and abs(c["V12_offset"] - c["true_offset_along_n"]) > 0.02:
        return f"position off {100 * (c['V12_offset'] - c['true_offset_along_n']):+.0f} cm ({c.get('V12_source')})"
    return "small (<2 cm) normal / position error"


def make_tiles(tiles, path, w, h, ax_conv=None):
    tiles = sorted(tiles, key=lambda t: -t[0])[:12]
    rows = []
    for gap, info, img, comp, py, px, eB, eV, A, nm, rays, conv, p in tiles:
        info["reason"] = reason(info)
        ys, xs = np.where(comp)
        shift = w // 2 - int(np.median(xs))                            # centre the component (wrap)
        im = np.roll(img, shift, 1); cm = np.roll(comp, shift, 1); px2 = (px + shift) % w
        ys, xs = np.where(cm); y0, y1 = max(ys.min() - 40, 0), min(ys.max() + 40, h); x0, x1 = max(xs.min() - 60, 0), min(xs.max() + 60, w)
        def err_im(e):
            c = (im * 0.35).astype(np.uint8); ok = np.isfinite(e)
            c[py[ok], px2[ok]] = cv2.applyColorMap(np.uint8(np.clip(e[ok] / 0.3 * 127 + 128, 0, 255))[:, None], cv2.COLORMAP_JET)[:, 0]
            c = cv2.dilate(c, np.ones((3, 3), np.uint8))
            cnt, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(c, cnt, -1, (255, 255, 255), 1); return c
        a = im.copy(); cnt, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(a, cnt, -1, (0, 255, 255), 2)
        # anchors inside (green)
        if len(A):
            u, v = ray_to_pixel(A / np.linalg.norm(A, axis=1, keepdims=True), w, h, conv, p.tilt)
            for uu, vv in zip((np.round(u).astype(int) + shift) % w, np.round(v).astype(int)):
                cv2.circle(a, (int(uu), int(vv)), 3, (0, 255, 0), -1)
        def fit(im_, t):
            im_ = im_[y0:y1, x0:x1]; s = 300 / im_.shape[0]; im_ = cv2.resize(im_, (min(int(im_.shape[1] * s), 520), 300))
            im_ = np.ascontiguousarray(np.pad(im_, ((26, 0), (0, 520 - im_.shape[1]), (0, 0))))
            cv2.putText(im_, t, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1); return im_
        rows.append(np.hstack([fit(a, f"#{info['pano']} {info['room'][:16]} anchors {info['anchors']} ({info.get('V12_source')})"),
                               fit(err_im(eB), f"B {info['B']} cm (rejected {info['rejected_pct']}%)"),
                               fit(err_im(eV), f"V1+2 {info['V12']} cm: {info['reason']}")]))
    if rows:
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def summarise(comps, tiles):
    flat = [c for c in comps if c["flat"] and "B" in c]
    tot = {k: sum(c["pixels_pct"] for c in comps if c["class"] == k) for k in CLASSES}
    s = {"by_class": {}, "wall_losses": {}, "wall_V12_missing": {}}
    for k in CLASSES:
        f = [c for c in flat if c["class"] == k]
        row = {"components": sum(c["class"] == k for c in comps), "flat_scored": len(f),
               "flat_pixels_pct_of_class": round(100 * sum(c["pixels_pct"] for c in f) / max(tot[k], 1e-6), 1),
               "rejected_pct_median": round(float(np.median([c["rejected_pct"] for c in f])), 1) if f else None}
        for m in ("V12", "V12r", "H"):
            t = [c for c in f if m in c]
            if t:
                row[m] = {"n": len(t), "coverage_pct_of_class": round(100 * sum(c["pixels_pct"] for c in t) / max(tot[k], 1e-6), 1),
                          "B_cm": round(float(np.median([c["B"] for c in t])), 1), "plane_cm": round(float(np.median([c[m] for c in t])), 1),
                          "plane_better_pct": round(100 * float(np.mean([c[m] < c["B"] for c in t])))}
                r = [c for c in t if f"{m}_rej" in c and "B_rej" in c]
                if r:
                    row[m]["on_rejected_pixels"] = {"n": len(r), "B_cm": round(float(np.median([c["B_rej"] for c in r])), 1),
                                                    "plane_cm": round(float(np.median([c[f"{m}_rej"] for c in r])), 1)}
        s["by_class"][k] = row
    walls = [c for c in flat if c["class"] == "wall" and "V12" in c]
    worse = [c for c in walls if c["V12"] > c["B"]]
    s["wall_losses"] = {"V12_scored": len(walls), "B_better": len(worse),
                        "B_better_by_under_1cm": sum(c["V12"] - c["B"] <= 1.0 for c in worse),
                        "reasons_over_1cm": {}}
    for t in tiles:
        r = t[1]["reason"].split(" off")[0] if " off" in t[1]["reason"] else t[1]["reason"]
        s["wall_losses"]["reasons_over_1cm"][r] = s["wall_losses"]["reasons_over_1cm"].get(r, 0) + 1
    miss = [c for c in flat if c["class"] == "wall" and "V12" not in c and c["anchors"] >= 3]
    s["wall_V12_missing"] = {"components_with_3plus_anchors": len(miss),
                             "pixels_pct_of_walls": round(100 * sum(c["pixels_pct"] for c in miss) / max(tot["wall"], 1e-6), 1),
                             "anchor_mad_pct_median": round(float(np.median([c["anchor_mad_pct"] for c in miss if "anchor_mad_pct" in c])), 2) if miss else None,
                             "anchors_on_truth_plane_pct_median": round(float(np.median([c["anchors_on_truth_plane_pct"] for c in miss if "anchors_on_truth_plane_pct" in c])), 1) if miss else None,
                             "normal_err_deg_median": round(float(np.median([c["normal_err_deg"] for c in miss if "normal_err_deg" in c])), 2) if miss else None,
                             "recovered_by_V12r": sum("V12r" in c for c in miss)}
    return s


if __name__ == "__main__":
    main(*sys.argv[1:7])
