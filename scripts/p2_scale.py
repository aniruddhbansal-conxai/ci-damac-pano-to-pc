"""Phase 2.2b: give each pano's MoGe depth a metric scale using the sparse
3D points (triangulated with Matterport poses), and measure the result.

For every sparse observation in pano p:  d_true = |X - c_p|,  d_pred = MoGe
distance sampled at the observation pixel (skipped near depth edges).
Models fitted on log(d_true / d_pred), robustly, on even point ids and
evaluated on odd point ids (held out):
  scale   log s                                 (1 parameter)
  affine  a + (b - 1) * log d_pred              (2)
  sh2     log s + real spherical harmonics deg<=2 of the ray direction (9)

Also checks the floor: scaled floor pixels (latitude < -50 deg) vs Matterport
floor point.

usage: python scripts/p2_scale.py data/T243_9Mjc534HGfP outputs/T243
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_lonlat, pixel_to_ray  # noqa: E402

EDGE_RATIO = 1.04      # skip samples where the 5x5 depth neighbourhood varies more than this
MIN_OBS = 40
WINDOW_M = 0.25        # floor check: search window around Matterport's floor point


def sh2(d):
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    return np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def features(model, logp, dirs):
    if model == "scale":
        return np.ones((len(logp), 1))
    if model == "affine":
        return np.stack([np.ones_like(logp), logp], 1)
    return sh2(dirs)


def robust_fit(F, y, wt=None):
    sw = np.ones(len(y)) if wt is None else np.sqrt(wt)
    r = least_squares(lambda w: (F @ w - y) * sw, np.zeros(F.shape[1]), loss="huber", f_scale=0.02)
    return r.x


def sample(dist, xy_full, W, H):
    h, w = dist.shape
    u = ((xy_full[:, 0] + 0.5) * w / W - 0.5).astype(np.float32)
    v = ((xy_full[:, 1] + 0.5) * h / H - 0.5).astype(np.float32)
    d = cv2.remap(dist, u[:, None], v[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[:, 0]
    k = np.ones((5, 5), np.uint8)
    hi = cv2.dilate(dist, k)
    lo = cv2.erode(dist, k)
    ratio = cv2.remap(hi / np.maximum(lo, 1e-6), u[:, None], v[:, None], cv2.INTER_NEAREST)[:, 0]
    return d, ratio < EDGE_RATIO


def floor_samples(p, z, dist, conv, seg_dir, d_true, d_pred, W, H, stride=6, opts=None, anc_xyz=None, anc_xy=None):
    """Virtual anchors (run B and variants). Groups, each with its true distance per sampled pixel:
      floor     main-floor pixels, distance from the floor plane under the camera
      wall_edge wall pixels above each column's floor edge: horizontal wall distance from the floor plane
      planes    flat wall components whose position comes from the anchors inside them
    opts: storey_z (dict floor -> z: camera height from the storey level), wall_edge, planes (bools)."""
    from panopc.floor import NADIR_DEG, REEST, main_floor, normals
    opts = opts or {}
    f = Path(seg_dir) / f"{p.sweep_id}.npz"
    if not f.exists():
        return None
    sg = np.load(f); seg, conf = sg["label"], sg["conf"].astype(np.float32)
    h, w = dist.shape
    s0 = float(np.exp(np.median(np.log(d_true) - np.log(d_pred))))        # first-pass single scale from anchors
    vv, uu = np.mgrid[0:h, 0:w]
    rays = pixel_to_ray(uu.ravel(), vv.ravel(), w, h, conv, p.tilt).reshape(h, w, 3)
    _, lat = pixel_lonlat(uu, vv, w, h)
    D0 = dist * s0
    k = np.ones((5, 5), np.uint8)
    flat = cv2.dilate(dist, k) / np.maximum(cv2.erode(dist, k), 1e-6) < EDGE_RATIO
    valid = z["mask"] & flat & (D0 > 0.2) & (D0 < 8) & (np.degrees(lat) > NADIR_DEG)
    cam_h, reest_m = p.height, REEST
    if opts.get("storey_z") is not None and p.floor_seq in opts["storey_z"]:
        cam_h, reest_m = p.center[2] - opts["storey_z"][p.floor_seq], np.inf     # shared storey level, no depth-based re-estimate
    main_m, hc, reest = main_floor(D0, valid, rays, seg, conf, cam_h, reest_m=reest_m)
    rz = rays[..., 2]
    out = {"cam_height": hc, "reestimated": reest, "groups": {}}
    sel = np.zeros_like(main_m); sel[::stride, ::stride] = True; sel &= main_m
    out["groups"]["floor"] = (hc / -rz[sel], dist[sel], rays[sel])
    n = normals(D0, rays) if (opts.get("wall_edge") or opts.get("planes")) else None
    if opts.get("wall_edge") and main_m.any():
        dt, dp, dr = [], [], []
        hor = np.sqrt(np.maximum(1 - rz ** 2, 1e-9))
        for u in range(0, w, stride):
            rows_f = np.where(main_m[:, u])[0]
            if not len(rows_f):
                continue
            ve = rows_f.min()                                             # floor edge in this column
            if ve < 6 or not (seg[ve - 5:ve - 1, u] == 1).all():           # a wall must start right above it
                continue
            r = hc / -rz[ve, u] * hor[ve, u]                              # horizontal distance to the wall base
            v = ve - 3
            while v > 0 and seg[v, u] == 1 and abs(n[v, u, 2]) < 0.35 and valid[v, u]:
                if (ve - v) % stride == 0:
                    dt.append(r / hor[v, u]); dp.append(dist[v, u]); dr.append(rays[v, u])
                v -= 1
        if len(dt) > 30:
            out["groups"]["wall_edge"] = (np.array(dt), np.array(dp), np.array(dr))
    if opts.get("planes") and anc_xyz is not None:
        from scipy.ndimage import binary_erosion, label as cc_label
        ax = np.clip((anc_xy[:, 0] * w / W).astype(int), 0, w - 1); ay = np.clip((anc_xy[:, 1] * h / H).astype(int), 0, h - 1)
        az = (np.degrees(np.arctan2(n[..., 1], n[..., 0])) + 360) % 360
        wall = (seg == 1) & (np.abs(n[..., 2]) < 0.3) & valid
        dt, dp, dr = [], [], []
        for b in range(36):
            lab, m = cc_label(wall & ((az // 10) == b), structure=np.ones((3, 3)))
            for c in range(1, m + 1):
                comp = lab == c
                if comp.mean() < 0.003:
                    continue
                X0 = D0[comp][:, None] * rays[comp]                        # shape only: orientation is scale-free
                c0 = X0.mean(0); _, _, vt = np.linalg.svd(X0 - c0, full_matrices=False); nn = vt[2]
                if np.median(np.abs((X0 - c0) @ nn)) / np.median(D0[comp]) > 0.015:
                    continue                                              # curved: skip
                nn = nn if nn @ c0 > 0 else -nn
                inner = binary_erosion(comp, iterations=3)[ay, ax]
                if inner.sum() < 5:
                    continue
                offs = (anc_xyz[inner] - p.center) @ nn
                off = float(np.median(offs)); mad = float(np.median(np.abs(offs - off)))
                if mad > 0.015 * float(np.median(np.linalg.norm(anc_xyz[inner] - p.center, axis=1))):
                    continue                                              # anchors disagree: not a reliable plane
                cs = np.zeros_like(comp); cs[::stride, ::stride] = True; cs &= comp
                den = rays[cs] @ nn; good = den > 0.1
                dt.append(off / den[good]); dp.append(dist[cs][good]); dr.append(rays[cs][good])
        if dt:
            out["groups"]["planes"] = (np.concatenate(dt), np.concatenate(dp), np.concatenate(dr))
    return out


def main(capture_dir, out_root, seg_dir=None, floor_weight=1.0, opts=None, weights=None):
    cap = load_capture(capture_dir)
    out_root = Path(out_root)
    p2 = out_root / "phase2"
    conv = Convention(**json.loads((out_root / "phase1" / "calibration.json").read_text())["calibrated"]["convention"])
    sp = np.load(p2 / "sparse.npz")
    xyz = sp["xyz"].astype(np.float64)
    W, H = 4096, 2048
    models = ("scale", "affine", "sh2")
    params, rows = {}, []
    all_err = {m: [] for m in models}
    for pi, p in enumerate(cap.panos):
        f = p2 / "depth" / f"{p.sweep_id}.npz"
        s = sp["obs_pano"] == pi
        if not f.exists() or s.sum() < MIN_OBS:
            rows.append({"index": p.index, "room": p.room, "status": "no depth or too few sparse obs", "obs": int(s.sum())})
            continue
        z = np.load(f)
        dist = z["dist"].astype(np.float32)
        pt, xy = sp["obs_point"][s], sp["obs_xy"][s]
        d_true = np.linalg.norm(xyz[pt] - p.center, axis=1)
        d_pred, flat = sample(dist, xy, W, H)
        ok = flat & (d_pred > 0) & (d_true > 0.3)
        pt, xy, d_true, d_pred = pt[ok], xy[ok], d_true[ok], d_pred[ok]
        dirs = pixel_to_ray(xy[:, 0], xy[:, 1], W, H, conv, p.tilt)
        y = np.log(d_true) - np.log(d_pred)
        logp = np.log(d_pred)
        fit, ev = pt % 2 == 0, pt % 2 == 1
        if fit.sum() < MIN_OBS // 2 or ev.sum() < MIN_OBS // 2:
            rows.append({"index": p.index, "room": p.room, "status": "too few usable obs", "obs": int(ok.sum())})
            continue
        row = {"index": p.index, "room": p.room, "floor": p.floor_seq, "obs": int(ok.sum())}
        fs = floor_samples(p, z, dist, conv, seg_dir, d_true, d_pred, W, H, opts=opts, anc_xyz=xyz[pt], anc_xy=xy) if seg_dir else None
        yf = lpf = None
        if fs is not None:
            weights = weights or {}
            ys, lps, drs, wts = [], [], [], []
            for g, (gt, gp, gd) in fs["groups"].items():
                if len(gt) <= 50:
                    continue
                gw = weights.get(g, floor_weight if g == "floor" else 0.5)  # each group together weighs gw x anchors
                ys.append(np.log(gt) - np.log(gp)); lps.append(np.log(gp)); drs.append(gd); wts.append(np.full(len(gt), gw / len(gt)))
                row[f"{g}_samples"] = int(len(gt))
            row.update({"floor_cam_height": round(fs["cam_height"], 3), "floor_reestimated": fs["reestimated"]})
            if ys:
                yf, lpf = np.concatenate(ys), np.concatenate(lps)
                fs["dirs"] = np.concatenate(drs); wrel = np.concatenate(wts)
                wf = wrel * fit.sum()
        params[p.sweep_id] = {}
        for m in models:
            F = features(m, logp, dirs)
            if yf is not None:
                Ff = features(m, lpf, fs["dirs"])
                w = robust_fit(np.vstack([F[fit], Ff]), np.r_[y[fit], yf], np.r_[np.ones(fit.sum()), wf])
            else:
                w = robust_fit(F[fit], y[fit])
            rel = np.abs(np.exp(F[ev] @ w - y[ev]) - 1)          # |d_scaled / d_true - 1|
            cm = np.abs(np.exp(F[ev] @ w) * d_pred[ev] - d_true[ev]) * 100
            row[m] = {"rel_median_pct": round(100 * float(np.median(rel)), 2),
                      "rel_p90_pct": round(100 * float(np.percentile(rel, 90)), 2),
                      "cm_median": round(float(np.median(cm)), 2)}
            all_err[m].append(rel)
            if yf is not None:   # final fit on all anchors + floor samples
                params[p.sweep_id][m] = robust_fit(np.vstack([F, Ff]), np.r_[y, yf], np.r_[np.ones(len(y)), wrel * len(y)]).tolist()
            else:
                params[p.sweep_id][m] = (robust_fit(F, y)).tolist()   # final fit on all obs
        row["scale_factor"] = round(float(np.exp(params[p.sweep_id]["scale"][0])), 4)
        # floor check with the sh2 model, same rule as Phase 1 check C: points
        # within 2.5 m horizontally, inside +-25 cm of Matterport's floor point,
        # floor = densest 2 cm band (ignores counters, beds, bathtubs).
        if not p.room.startswith("Staircase"):
            h, w_ = dist.shape
            vv, uu = np.mgrid[0:h, 0:w_]
            _, lat = pixel_lonlat(uu, vv, w_, h)
            sel = (np.degrees(lat) < -30) & z["mask"]
            r = pixel_to_ray(uu[sel], vv[sel], w_, h, conv, p.tilt)
            X = p.center + (np.exp(sh2(r) @ np.array(params[p.sweep_id]["sh2"])) * dist[sel])[:, None] * r
            fz = X[(np.hypot(*(X[:, :2] - p.center[:2]).T) < 2.5) & (np.abs(X[:, 2] - p.floor_point[2]) < WINDOW_M), 2]
            if len(fz) >= 50:
                centres = np.arange(p.floor_point[2] - WINDOW_M, p.floor_point[2] + WINDOW_M, 0.0025)
                fz = np.sort(fz)
                counts = np.searchsorted(fz, centres + 0.01) - np.searchsorted(fz, centres - 0.01)
                c = centres[counts.argmax()]
                row["floor_from_depth_cm"] = round(100 * float(np.median(fz[np.abs(fz - c) < 0.01]) - p.floor_point[2]), 2)
        rows.append(row)

    summary = {}
    for m in models:
        e = np.concatenate(all_err[m])
        summary[m] = {"held_out_obs": int(len(e)), "rel_median_pct": round(100 * float(np.median(e)), 2),
                      "rel_p90_pct": round(100 * float(np.percentile(e, 90)), 2)}
    fl = np.array([r["floor_from_depth_cm"] for r in rows if "floor_from_depth_cm" in r])
    summary["floor_from_depth_cm"] = {"median": round(float(np.median(fl)), 2),
                                      "abs_median": round(float(np.median(np.abs(fl))), 2),
                                      "abs_p90": round(float(np.percentile(np.abs(fl), 90)), 2)}
    sc = np.array([r["scale_factor"] for r in rows if "scale_factor" in r])
    summary["scale_spread"] = {"median": round(float(np.median(sc)), 3), "p10": round(float(np.percentile(sc, 10)), 3),
                               "p90": round(float(np.percentile(sc, 90)), 3)}
    summary["skipped"] = [r for r in rows if "status" in r]
    (p2 / "depth_scale.json").write_text(json.dumps({"summary": summary, "panos": rows, "params": params}, indent=1))
    print(json.dumps(summary, indent=1))
    worst = sorted([r for r in rows if "sh2" in r], key=lambda r: -r["sh2"]["rel_median_pct"])[:8]
    for r in worst:
        print(r["index"], r["room"], "obs", r["obs"], {m: r[m]["rel_median_pct"] for m in models}, "floor", r.get("floor_from_depth_cm"))
    print("worst floor:")
    for r in sorted([r for r in rows if "floor_from_depth_cm" in r], key=lambda r: -abs(r["floor_from_depth_cm"]))[:8]:
        print(r["index"], r["room"], "floor", r["floor_from_depth_cm"], "sh2", r["sh2"]["rel_median_pct"])


if __name__ == "__main__":
    a = sys.argv[1:]
    seg = a[a.index("--seg") + 1] if "--seg" in a else None              # run B: floor-plane virtual anchors
    fw = float(a[a.index("--floor-weight") + 1]) if "--floor-weight" in a else 1.0
    opts, weights = {}, {}
    if "--storey" in a:                                                   # variant 4: shared floor height per storey
        cap0 = load_capture(a[0])
        opts["storey_z"] = {f: float(np.median([q.floor_point[2] for q in cap0.panos if q.floor_seq == f and "Stair" not in q.room]))
                            for f in {q.floor_seq for q in cap0.panos}}
    if "--wall-edge" in a:                                                # variant 3: walls from the floor edge
        opts["wall_edge"] = True; weights["wall_edge"] = float(a[a.index("--wall-edge") + 1])
    if "--planes" in a:                                                   # variant P: planes positioned by anchors
        opts["planes"] = True; weights["planes"] = float(a[a.index("--planes") + 1])
    main(a[0], a[1], seg, fw, opts, weights)
