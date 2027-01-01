"""Local depth refinement after the scale fit (version C).

--scalemap   (after p2_scale, before p2_planes) per pano a local scale correction from its anchors:
             r_i = log(anchor distance / depth at its pixel), anchors with |r_i| > OUTLIER ignored (wrong
             anchors); c(q) = sum_i w_i r_i / sum_i w_i with
             w_i = exp(-angle(q, i)^2 / 2 SIG_DEG^2) * exp(-(log D(q) - log D(i))^2 / 2 SIG_LOGD^2)
             (nearby anchors at a similar depth count most); stored on a GW x GH grid in
             phase2/scalemap/<sweep>.npz; metric_depth multiplies the depth by exp(c).
--consensus  (after p2_planes) per pano the median of its own depth and its neighbours' depths of the same
             surface (|d_j - D| < SAME x D; nearest surface per pixel, 960x480), plane pixels unchanged;
             stored as a ratio map in phase2/consensus/<sweep>.npz, applied by metric_depth after the planes.
Knobs kept by the knob-removal test (runs/C/metrics/knobs): OUTLIER, SIG_LOGD, SAME (essential); the shrink
towards 0 where anchors are few and a +-20 % cap were dropped (no gain / never applied).

usage: python scripts/p2_refine.py data/T243_9Mjc534HGfP outputs/T243_Cr --scalemap
       python scripts/p2_refine.py data/T243_9Mjc534HGfP outputs/T243_Cr --consensus
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

SIG_DEG, SIG_LOGD, OUTLIER = 6.0, 0.10, 0.15
SAME = 0.20
GW, GH = 240, 120
LW, LH = 960, 480


def scale_map(D, valid, conv, tilt, A_pix, A_dist):
    h, w = D.shape
    ax = np.clip((A_pix[:, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((A_pix[:, 1] * h / 2048).astype(int), 0, h - 1)
    dd = D[ay, ax]; ok = valid[ay, ax] & (dd > 0.2)
    r = np.log(A_dist / np.maximum(dd, 1e-3)); ok &= np.abs(r) < OUTLIER
    if ok.sum() < 5:
        return np.zeros((GH, GW), np.float32), int(ok.sum())
    adir = pixel_to_ray(A_pix[ok, 0], A_pix[ok, 1], 4096, 2048, conv, tilt); ar, ald = r[ok], np.log(dd[ok])
    gy, gx = np.mgrid[0:GH, 0:GW]
    q = pixel_to_ray((gx.ravel() + 0.5) * w / GW, (gy.ravel() + 0.5) * h / GH, w, h, conv, tilt)
    lq = np.log(np.maximum(cv2.resize(D, (GW, GH), interpolation=cv2.INTER_AREA).ravel(), 1e-3))
    num = np.zeros(len(q)); den = np.zeros(len(q))
    for k in range(0, len(ar), 512):
        ang = np.arccos(np.clip(q @ adir[k:k + 512].T, -1, 1))
        wgt = np.exp(-ang ** 2 / (2 * np.radians(SIG_DEG) ** 2)) * np.exp(-(lq[:, None] - ald[None, k:k + 512]) ** 2 / (2 * SIG_LOGD ** 2))
        num += wgt @ ar[k:k + 512]; den += wgt.sum(1)
    return (num / np.maximum(den, 1e-9)).reshape(GH, GW).astype(np.float32), int(ok.sum())


def main(cap_dir, out_root, mode):
    cap = load_capture(cap_dir); out_root = Path(out_root); p2 = out_root / "phase2"
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    rep = []
    if mode == "--scalemap":
        sp = np.load(p2 / "sparse.npz"); op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
        od = p2 / "scalemap"; od.mkdir(exist_ok=True)
        for p in panos:
            D, valid, _, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth", planes=False, refine=False)
            k = np.where(op == cap.panos.index(p))[0]
            c, n = scale_map(D, valid, conv, p.tilt, ox[k], np.linalg.norm(sp["xyz"][opt[k]] - p.center, axis=1))
            np.savez_compressed(od / f"{p.sweep_id}.npz", c=c)
            rep.append({"pano": p.index, "anchors_used": n, "abs_correction_median_pct": round(100 * float(np.median(np.abs(c))), 2),
                        "abs_correction_p90_pct": round(100 * float(np.percentile(np.abs(c), 90)), 2)})
    elif mode == "--consensus":
        Ds, Vs, Rs, PM = [], [], [], []
        for p in panos:
            D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth", consensus=False)
            pf = p2 / "planes" / f"{p.sweep_id}.npz"
            Ds.append(D); Vs.append(valid); Rs.append(rays); PM.append(np.load(pf)["mask"] if pf.exists() else np.zeros(D.shape, bool))
        od = p2 / "consensus"; od.mkdir(exist_ok=True); cen = np.array([p.center for p in panos])
        for i, p in enumerate(panos):
            dd = np.linalg.norm(cen - cen[i], axis=1)
            nb = np.where((dd < P2.NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < P2.NEIGH_DZ) & (np.arange(len(panos)) != i))[0]
            nb = nb[np.argsort(dd[nb])][:P2.K_NEIGH]
            own = cv2.resize(Ds[i], (LW, LH), interpolation=cv2.INTER_NEAREST); stack = [own]
            for j in nb:
                s = (slice(None, None, 2), slice(None, None, 2)); sel = Vs[j][s]
                X = panos[j].center + Ds[j][s][sel][:, None] * Rs[j][s][sel]; v = X - p.center; d = np.linalg.norm(v, axis=1)
                x, y = ray_to_pixel(v / d[:, None], LW, LH, conv, p.tilt)
                xi, yi = np.round(x).astype(int) % LW, np.clip(np.round(y).astype(int), 0, LH - 1)
                zb = np.full(LH * LW, np.inf, np.float32); np.minimum.at(zb, yi * LW + xi, d.astype(np.float32)); zb = zb.reshape(LH, LW)
                stack.append(np.where(np.isfinite(zb) & (np.abs(zb - own) < SAME * own), zb, np.nan))
            ratio = (np.nanmedian(np.stack(stack), 0) / np.maximum(own, 1e-3)).astype(np.float32)
            ratio = np.where(np.isfinite(ratio), ratio, 1.0).astype(np.float32)
            np.savez_compressed(od / f"{p.sweep_id}.npz", ratio=ratio)
            rep.append({"pano": p.index, "neighbours": int(len(nb)), "abs_change_median_pct": round(100 * float(np.median(np.abs(ratio - 1))), 2)})
            print(f"consensus #{p.index}", flush=True)
    else:
        raise SystemExit("mode: --scalemap or --consensus")
    (p2 / f"refine_{mode.strip('-')}.json").write_text(json.dumps({"params": {"sig_deg": SIG_DEG, "sig_logd": SIG_LOGD, "outlier": OUTLIER, "same": SAME}, "panos": rep}, indent=1))
    print(json.dumps(rep[:5]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
