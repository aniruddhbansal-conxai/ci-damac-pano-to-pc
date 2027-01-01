"""Quick test: a spatially varying scale correction per pano, interpolated from the anchors (evaluation).

For each pano: anchor log-ratios r_i = log(anchor distance / depth at its pixel) (depth after the scale fit,
before planes; |r| > OUTLIER treated as wrong anchors), spread over the pano by an edge-aware kernel:
  w_i(q) = exp(-angle(q, i)^2 / 2 SIG_DEG^2) * exp(-(log D(q) - log D(i))^2 / 2 SIG_LOGD^2)
  c(q)   = sum_i w_i r_i / (sum_i w_i + LAMBDA)        (shrinks to 0 where anchors are few)
Corrected depth D' = D exp(c); then the run's planes are reapplied (as p2_dense does).
Uses only anchors (pipeline-legal); raycasts (evaluation only) score it:
  depth error vs raycast on the same valid pixels outside glass, by class and by distance to the nearest anchor;
  held-out anchors (field from even anchor ids, tested on odd ids);
  neighbour-check status with all panos corrected.

usage: python tools/scale_field_test.py data/T243_9Mjc534HGfP outputs/T243_Cg runs/A/raycast runs/seg/T243 runs/C/metrics/scale_field.json
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from wall_planes_test import neighbour_kept  # noqa: E402

# knobs (env overrides for the knob-removal test); the +-20 % cap was dropped: with anchors limited to
# +-OUTLIER the weighted average can never exceed OUTLIER, so the cap never applied
SIG_DEG = float(os.environ.get("SF_SIG_DEG", 6.0))
SIG_LOGD = float(os.environ.get("SF_SIG_LOGD", 0.10))        # inf: no depth-similarity weight
LAMBDA = float(os.environ.get("SF_LAMBDA", 1.0))              # 0: no shrink where anchors are few
OUTLIER = float(os.environ.get("SF_OUTLIER", 0.15))           # inf: no wrong-anchor limit
GW, GH = 240, 120
CLS = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}


def field(D, rays_g, Dg, A_dir, A_r, A_logd):
    """Correction on the GW x GH grid. rays_g (GH,GW,3), Dg grid depth, anchors: unit dirs, log-ratios, log depth."""
    q = rays_g.reshape(-1, 3); lq = np.log(np.maximum(Dg.reshape(-1), 1e-3))
    num = np.zeros(len(q)); den = np.zeros(len(q))
    s2a, s2d = 2 * np.radians(SIG_DEG) ** 2, 2 * SIG_LOGD ** 2
    for k in range(0, len(A_r), 512):
        cosang = np.clip(q @ A_dir[k:k + 512].T, -1, 1); ang = np.arccos(cosang)
        wgt = np.exp(-ang ** 2 / s2a)
        if np.isfinite(SIG_LOGD):
            wgt = wgt * np.exp(-(lq[:, None] - A_logd[None, k:k + 512]) ** 2 / s2d)
        num += wgt @ A_r[k:k + 512]; den += wgt.sum(1)
    return (num / (den + LAMBDA + 1e-9)).reshape(Dg.shape)


def corrected_depths(cap, root, conv, verbose=True):
    """C depth with planes (Dc) and with the scale correction map + planes (Dn), validity, rays, held-out stats."""
    scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp = np.load(root / "phase2/sparse.npz"); op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    Dc, Dn, Vs, Rs, ho = [], [], [], [], {"before": [], "after": []}
    for p in panos:
        j = cap.panos.index(p)
        D0, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth", planes=False)
        h, w = D0.shape
        k = np.where(op == j)[0]
        ax, ay = np.clip((ox[k, 0] * w / 4096).astype(int), 0, w - 1), np.clip((ox[k, 1] * h / 2048).astype(int), 0, h - 1)
        da = np.linalg.norm(sp["xyz"][opt[k]] - p.center, axis=1); dd = D0[ay, ax]
        ok = valid[ay, ax] & (dd > 0.2)
        r = np.log(da / np.maximum(dd, 1e-3)); ok &= np.abs(r) < OUTLIER
        A_dir = pixel_to_ray(ox[k[ok], 0], ox[k[ok], 1], 4096, 2048, conv, p.tilt); A_r = r[ok]; A_logd = np.log(dd[ok])
        gy, gx = np.mgrid[0:GH, 0:GW]
        rays_g = pixel_to_ray((gx.ravel() + 0.5) * w / GW, (gy.ravel() + 0.5) * h / GH, w, h, conv, p.tilt).reshape(GH, GW, 3)
        Dg = cv2.resize(D0, (GW, GH), interpolation=cv2.INTER_AREA)
        c = field(D0, rays_g, Dg, A_dir, A_r, A_logd) if ok.sum() >= 5 else np.zeros((GH, GW))
        C = cv2.resize(c.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        D1 = D0 * np.exp(C)
        # held-out anchors: field from even ids, tested on odd ids
        ids = opt[k[ok]]; ev, od = ids % 2 == 0, ids % 2 == 1
        if ev.sum() >= 5 and od.sum() >= 5:
            ce = field(D0, rays_g, Dg, A_dir[ev], A_r[ev], A_logd[ev])
            Ce = cv2.resize(ce.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            ax_o, ay_o = ax[ok][od], ay[ok][od]
            ho["before"].append(np.abs(A_r[od])); ho["after"].append(np.abs(A_r[od] - Ce[ay_o, ax_o]))
        # planes reapplied as in p2_dense
        _, validC, _, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth")
        pf = root / "phase2/planes" / f"{p.sweep_id}.npz"
        if pf.exists():
            zp = np.load(pf); pm = zp["mask"]; Dpl = zp["depth"].astype(np.float32)
            D0p = np.where(pm, Dpl, D0); D1p = np.where(pm, Dpl, D1)
        else:
            D0p, D1p, pm = D0, D1, np.zeros_like(valid)
        Dc.append(D0p.astype(np.float32)); Dn.append(D1p.astype(np.float32)); Vs.append(validC); Rs.append(rays)
        if verbose:
            print(f"#{p.index}: {int(ok.sum())} anchors, correction median |c| {100 * float(np.median(np.abs(c))):.1f} %", flush=True)
    PM = [np.load(root / "phase2/planes" / f"{p.sweep_id}.npz")["mask"] if (root / "phase2/planes" / f"{p.sweep_id}.npz").exists() else np.zeros(Vs[0].shape, bool) for p in panos]
    return panos, Dc, Dn, Vs, Rs, PM, ho, sp, scj, rows


def main(cap_dir, root, rc_dir, seg_dir, out_json):
    cap = load_capture(cap_dir); root = Path(root)
    conv = Convention(**json.loads((root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    panos, Dc, Dn, Vs, Rs, PM, ho, sp, scj, rows = corrected_depths(cap, root, conv)
    op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    acc = {"C": {}, "C+field": {}}; stat = {"C": [], "C+field": []}
    def add(key, name, e):
        acc[key].setdefault(name, []).append(e)
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        h, w = Dc[i].shape
        g = np.load(root / "phase2/glass" / f"{p.sweep_id}.npz")["mask"] if (root / "phase2/glass" / f"{p.sweep_id}.npz").exists() else np.zeros((h, w), bool)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        j = cap.panos.index(p); k = np.where(op == j)[0]
        anc = np.full((h // 4, w // 4), 255, np.uint8)
        anc[np.clip((ox[k, 1] * (h // 4) / 2048).astype(int), 0, h // 4 - 1), np.clip((ox[k, 0] * (w // 4) / 4096).astype(int), 0, w // 4 - 1)] = 0
        adist = cv2.resize(cv2.distanceTransform(anc, cv2.DIST_L2, 5) * 180.0 / (h // 4), (w, h), interpolation=cv2.INTER_NEAREST)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = Vs[i][yi, xi] & ~g[yi, xi] & (dr > 0.3) & (dr < 8)
        sg, ad = seg[yi, xi][ok], adist[yi, xi][ok]
        for key, Dl in (("C", Dc), ("C+field", Dn)):
            e = np.abs(Dl[i][yi, xi] - dr)[ok]
            add(key, "all", e)
            for nm, ids in CLS.items():
                add(key, nm, e[np.isin(sg, ids)])
            for lo, hi in ((0, 5), (5, 15), (15, 999)):
                add(key, f"anchor_{lo}-{hi}deg", e[(ad >= lo) & (ad < hi)])
        for key, Dl in (("C", Dc), ("C+field", Dn)):
            st = neighbour_kept(i, panos, Dl, Vs, Rs, conv)
            stat[key].append(st[Vs[i] & ~g])
        print(f"eval #{p.index}", flush=True)
    out = {"params": {"sig_deg": SIG_DEG, "sig_logd": SIG_LOGD, "lambda": LAMBDA, "outlier": OUTLIER}}
    for key in acc:
        out[key] = {nm: {"median_cm": round(100 * float(np.median(np.concatenate(v))), 2), "p90_cm": round(100 * float(np.percentile(np.concatenate(v), 90)), 1),
                         "within5_pct": round(100 * float((np.concatenate(v) < 0.05).mean()), 1)} for nm, v in acc[key].items()}
        s = np.concatenate(stat[key]); out[key]["status_pct"] = {"kept": round(100 * float((s == 1).mean()), 1), "rejected": round(100 * float((s == 2).mean()), 1), "unchecked": round(100 * float((s == 3).mean()), 1)}
    out["held_out_anchor_abs_logratio_median_pct"] = {"C": round(100 * float(np.median(np.concatenate(ho["before"]))), 2),
                                                      "C+field": round(100 * float(np.median(np.concatenate(ho["after"]))), 2)}
    Path(out_json).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
