"""Version C: replace the metric depth of planar surfaces by their plane (after the scale fit).

  floor    main floor (panopc/floor.py v4, stairs gate): horizontal plane at the camera height,
           distance = h / -ray_z
  walls, doors / cabinets   flat vertical components (panopc/planes.py): plane from the wall-floor line,
           the anchors spanning the wall, or the depth direction + agreeing anchors
Guard: a component's plane is used only if its median distance agrees with the depth before within
COMP_TOL, and per pixel only where they agree within max(PIX_ABS, PIX_REL x distance) (objects in front
of a wall keep their depth). Everything else keeps the depth before.

Writes <out>/phase2/planes/<sweep>.npz (depth, mask, source: 1 floor, 2 edge, 3 anchors_line, 4 anchors, 8-10 ceiling (edge, anchors, depth),
5 floor_edge, 6 edge_depth) and planes.json. p2_dense.metric_depth applies them when present.

--ceiling: also ceiling planes (horizontal components, height from the wall-ceiling line / anchors / level depth);
off by default (under test)

usage: python scripts/p2_planes.py data/T243_9Mjc534HGfP outputs/T243_C runs/seg/T243 [--ceiling]
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import main_floor, normals  # noqa: E402
from panopc import planes as PL  # noqa: E402
from panopc.sphere import pixel_to_ray  # noqa: E402
import p2_dense as P2  # noqa: E402

COMP_TOL, PIX_ABS, PIX_REL = 0.04, 0.06, 0.06
SOURCES = {"floor": 1, "edge": 2, "anchors_line": 3, "anchors": 4, "floor_edge": 5, "edge_depth": 6, "glass": 7,
           "ceiling_edge": 8, "ceiling_anchors": 9, "ceiling_depth": 10}
CLASSES = {"wall": (1,), "door_cabinet": (0, 6)}


def glass_plane(hull, gm, seg, D, valid, rays, ring_px=15):
    """Vertical plane of a window opening: from its pixels at frame / pane distance (window segment, not seen
    through: not in the glass mask), else from the wall ring around it."""
    frame = hull & valid & (seg == 5) & ~gm
    ring = cv2.dilate(hull.astype(np.uint8), np.ones((ring_px, ring_px), np.uint8)).astype(bool) & ~hull & valid & (seg == 1)
    ref = frame if frame.sum() >= 200 else ring
    if ref.sum() < 50:
        return None
    X = D[ref][:, None] * rays[ref]; c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False); n = vt[2]
    if abs(n[2]) > 0.3:
        return None
    n = np.array([n[0], n[1], 0.0]); n /= np.linalg.norm(n); n = n if n @ c > 0 else -n
    return n, float(np.median(X @ n))


def main(cap_dir, out_root, seg_dir, with_ceiling=False):
    t0 = time.time()
    cap = load_capture(cap_dir); out_root = Path(out_root); p2 = out_root / "phase2"
    conv_d = json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"]
    from panopc.sphere import Convention
    conv = Convention(**conv_d)
    scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp = np.load(p2 / "sparse.npz")
    od = p2 / "planes"; od.mkdir(exist_ok=True)
    report = []
    for p in cap.panos:
        if p.sweep_id not in scj["params"]:
            continue
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth", planes=False)
        h, w = D.shape
        n = normals(D, rays)
        ns = cv2.blur(n, (9, 9)); ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-9)
        sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz"); seg, conf = sg["label"], sg["conf"].astype(np.float32)
        out_d = np.zeros((h, w), np.float32); out_m = np.zeros((h, w), bool); src = np.zeros((h, w), np.uint8)
        tol = np.maximum(PIX_ABS, PIX_REL * D)
        # floor
        fmask, hc, _ = main_floor(D, valid, rays, seg, conf, p.height)
        rz = rays[..., 2]; Dh = np.where(rz < -0.05, hc / np.maximum(-rz, 1e-6), 0)
        fm = fmask & (rz < -0.05) & (np.abs(Dh - D) < tol)
        out_d[fm] = Dh[fm]; out_m |= fm; src[fm] = SOURCES["floor"]
        rec = {"pano": p.index, "room": p.room, "floor_pix_pct": round(100 * float(fm.mean()), 2), "components": []}
        walls = []                                                     # (component, normal, offset) of applied wall planes
        # anchors seen in this pano (camera-relative), at 1920x960
        k = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        ax = np.clip((sp["obs_xy"][k, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((sp["obs_xy"][k, 1] * h / 2048).astype(int), 0, h - 1)
        AX = sp["xyz"][sp["obs_point"][k]].astype(float) - p.center
        for cname, labels in CLASSES.items():
            mask = np.isin(seg, labels) & valid & (np.abs(ns[..., 2]) < 0.35) & ~out_m
            g = PL.G; gm = mask[::g, ::g]
            lab_g = PL.merge_regions(PL.grow_regions(gm, ns[::g, ::g], D[::g, ::g]), D[::g, ::g][..., None] * rays[::g, ::g],
                                     int(PL.MIN_PIX * gm.size))
            lab = cv2.resize(lab_g.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32) * mask
            for cidx in np.unique(lab[lab > 0]):
                comp = lab == cidx
                if comp.mean() < PL.MIN_PIX:
                    continue
                X = D[comp][:, None] * rays[comp]; c0 = X.mean(0)
                _, _, vt = np.linalg.svd(X - c0, full_matrices=False)
                dmed = float(np.median(D[comp]))
                info = {"class": cname, "pix_pct": round(100 * float(comp.mean()), 2), "dist_m": round(dmed, 2)}
                if np.median(np.abs((X - c0) @ vt[2])) / dmed >= PL.FLAT_REL:
                    info["result"] = "not flat"; rec["components"].append(info); continue
                inner = binary_erosion(comp, iterations=6)[ay, ax]
                res = PL.component_plane(comp, D, n, rays, AX[inner], fmask, hc, use_edge=(cname == "wall"),
                                         ray_fn=lambda u, v: pixel_to_ray(u, v, w, h, conv, p.tilt))
                if res is None:
                    info["result"] = "no plane"; rec["components"].append(info); continue
                nm, off, s = res
                den = (rays[comp] * nm).sum(1); Dp = np.where(den > 0.1, off / np.maximum(den, 1e-6), 0)
                okd = den > 0.1
                agree = float(np.median(np.abs(Dp[okd] - D[comp][okd]) / D[comp][okd])) if okd.any() else 1.0
                info.update({"source": s, "median_rel_diff_pct": round(100 * agree, 2)})
                if agree >= COMP_TOL:
                    info["result"] = "rejected (disagrees with depth)"; rec["components"].append(info); continue
                pix = okd & (np.abs(Dp - D[comp]) < tol[comp])
                yy, xx = np.where(comp); yy, xx = yy[pix], xx[pix]
                out_d[yy, xx] = Dp[pix]; out_m[yy, xx] = True; src[yy, xx] = SOURCES[s]
                if cname == "wall":
                    walls.append((comp, nm, off))
                info["result"] = "applied"; info["applied_pix_pct"] = round(100 * float(pix.mean()), 1)
                rec["components"].append(info)
        # ceilings: horizontal components (bulkhead soffits / levels stay separate: merged only within MERGE_M)
        cmask = (seg == 3) & valid & (np.abs(ns[..., 2]) > 0.9) & ~out_m & with_ceiling
        g = PL.G; gm = cmask[::g, ::g]
        lab_g = PL.merge_regions(PL.grow_regions(gm, ns[::g, ::g], D[::g, ::g]), D[::g, ::g][..., None] * rays[::g, ::g], int(PL.MIN_PIX * gm.size))
        lab = cv2.resize(lab_g.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32) * cmask
        for cidx in np.unique(lab[lab > 0]):
            comp = lab == cidx
            if comp.mean() < PL.MIN_PIX:
                continue
            X = D[comp][:, None] * rays[comp]; dmed = float(np.median(D[comp]))
            info = {"class": "ceiling", "pix_pct": round(100 * float(comp.mean()), 2), "dist_m": round(dmed, 2)}
            if np.median(np.abs(X[:, 2] - np.median(X[:, 2]))) / dmed >= PL.FLAT_REL:
                info["result"] = "not flat"; rec["components"].append(info); continue
            zc, s = None, None
            # 1. wall-ceiling line: ray at the boundary hits an applied wall plane -> ceiling height
            zs = []
            for wcomp, wn, wo in walls:
                for u in np.unique(np.where(comp)[1])[::2]:
                    wr = np.where(wcomp[:, u])[0]; cr = np.where(comp[:, u])[0]
                    if len(wr) and len(cr):
                        cr = cr[cr < wr.min()]
                        if len(cr) and wr.min() - cr.max() <= PL.EDGE_GAP_PX:
                            v = 0.5 * (cr.max() + wr.min()); r = pixel_to_ray(np.array([float(u)]), np.array([v]), w, h, conv, p.tilt)[0]
                            if r @ wn > 0.1:
                                zs.append(float((wo / (r @ wn)) * r[2]))
            if len(zs) >= 10:
                zc, s = float(np.median(zs)), "ceiling_edge"
            # 2. agreeing anchors on the component
            if zc is None:
                inner = binary_erosion(comp, iterations=6)[ay, ax]
                if inner.sum() >= 5:
                    r_ = PL.robust_offset(AX[inner][:, 2], dmed)
                    if r_ is not None:
                        zc, s = r_[0], "ceiling_anchors"
            # 3. the component's own depth, made level
            if zc is None:
                zc, s = float(np.median(X[:, 2])), "ceiling_depth"
            if zc <= 0.3:
                info["result"] = "no plane"; rec["components"].append(info); continue
            rzc = rays[comp][:, 2]; okd = rzc > 0.1
            Dp = np.where(okd, zc / np.maximum(rzc, 1e-6), 0)
            agree = float(np.median(np.abs(Dp[okd] - D[comp][okd]) / D[comp][okd])) if okd.any() else 1.0
            info.update({"source": s, "height_above_camera_m": round(zc, 3), "median_rel_diff_pct": round(100 * agree, 2)})
            if agree >= COMP_TOL:
                info["result"] = "rejected (disagrees with depth)"; rec["components"].append(info); continue
            pix = okd & (np.abs(Dp - D[comp]) < tol[comp])
            yy, xx = np.where(comp); yy, xx = yy[pix], xx[pix]
            out_d[yy, xx] = Dp[pix]; out_m[yy, xx] = True; src[yy, xx] = SOURCES[s]
            info["result"] = "applied"; info["applied_pix_pct"] = round(100 * float(pix.mean()), 1)
            rec["components"].append(info)
        # window glass (p2_glass.py): a flat pane per opening instead of a hole / the view through it
        gf = p2 / "glass" / f"{p.sweep_id}.npz"
        if gf.exists():
            zg = np.load(gf); gm, olab = zg["mask"], zg["openings"]
            for k in np.unique(olab[olab > 0]):
                hull = olab == k
                pl = glass_plane(hull, gm, seg, D, valid, rays)
                if pl is None:
                    continue
                nm, off = pl; den = rays @ nm
                pane = hull & gm & (den > 0.1)
                Dp = off / np.maximum(den, 1e-6)
                out_d[pane] = Dp[pane]; out_m |= pane; src[pane] = SOURCES["glass"]
                rec["components"].append({"class": "glass", "pix_pct": round(100 * float(pane.mean()), 2), "result": "applied", "source": "glass"})
        np.savez_compressed(od / f"{p.sweep_id}.npz", depth=out_d.astype(np.float16), mask=out_m, source=src)
        rec["override_pix_pct"] = round(100 * float((out_m & valid).sum()) / max(int(valid.sum()), 1), 1)
        report.append(rec)
        print(f"#{p.index} {p.room}: override {rec['override_pix_pct']}% of valid pixels, "
              f"{sum(c.get('result') == 'applied' for c in rec['components'])} planes", flush=True)
    comps = [c for r in report for c in r["components"]]
    summ = {"panos": len(report), "override_pix_pct_median": float(np.median([r["override_pix_pct"] for r in report])),
            "components": len(comps), "results": {}, "applied_by_source": {}, "seconds": round(time.time() - t0)}
    for c in comps:
        summ["results"][c["result"]] = summ["results"].get(c["result"], 0) + 1
        if c["result"] == "applied":
            summ["applied_by_source"][c["source"]] = summ["applied_by_source"].get(c["source"], 0) + 1
    (p2 / "planes.json").write_text(json.dumps({"summary": summ, "params": {"comp_tol": COMP_TOL, "pix_abs": PIX_ABS, "pix_rel": PIX_REL,
                                                                          "edge_gap_px": PL.EDGE_GAP_PX, "anchor_span_m": PL.ANCHOR_SPAN_M,
                                                                          "pos_se_m": PL.POS_SE_M}, "panos": report}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4], with_ceiling="--ceiling" in sys.argv)
