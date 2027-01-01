"""Quick test: cross-view consensus on top of the scale correction map (evaluation).

For each pano i: its up-to-8 neighbours' depth (after the scale correction map + planes) is projected into i
(z-buffer at 960x480: nearest surface per pixel). At each pixel the corrected depth is the median of i's own
depth and the neighbour depths that see the same surface (within +-SAME of i's own); plane pixels stay fixed
(they feed the neighbours). Then the neighbour check is rerun.
Scored against raycasts (evaluation only, outside glass): error, kept / rejected / unchecked, per pano.

usage: python tools/crossview_test.py data/T243_9Mjc534HGfP outputs/T243_Cg runs/A/raycast runs/C/metrics/crossview.json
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
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from scale_field_test import corrected_depths  # noqa: E402
from wall_planes_test import neighbour_kept  # noqa: E402

SAME = float(os.environ.get("CV_SAME", 0.20))                   # inf: no same-surface rule
LW, LH, STR = 960, 480, 2


def consensus(panos, Ds, Vs, Rs, PM, conv):
    cen = np.array([p.center for p in panos]); out = []
    for i, p in enumerate(panos):
        h, w = Ds[i].shape
        dd = np.linalg.norm(cen - cen[i], axis=1)
        nb = np.where((dd < P2.NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < P2.NEIGH_DZ) & (np.arange(len(panos)) != i))[0]
        nb = nb[np.argsort(dd[nb])][:P2.K_NEIGH]
        own = cv2.resize(Ds[i], (LW, LH), interpolation=cv2.INTER_NEAREST)
        stack = [own]
        for j in nb:
            s = (slice(None, None, STR), slice(None, None, STR)); sel = Vs[j][s]
            X = panos[j].center + Ds[j][s][sel][:, None] * Rs[j][s][sel]
            v = X - p.center; d = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / d[:, None], LW, LH, conv, p.tilt)
            xi, yi = np.round(x).astype(int) % LW, np.clip(np.round(y).astype(int), 0, LH - 1)
            zb = np.full(LH * LW, np.inf, np.float32); np.minimum.at(zb, yi * LW + xi, d.astype(np.float32))
            zb = zb.reshape(LH, LW)
            zb = np.where(np.isfinite(zb) & (np.abs(zb - own) < SAME * own), zb, np.nan) if np.isfinite(SAME) else np.where(np.isfinite(zb), zb, np.nan)
            stack.append(zb)
        med = np.nanmedian(np.stack(stack), axis=0)
        ratio = cv2.resize((med / np.maximum(own, 1e-3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        Dnew = np.where(PM[i], Ds[i], Ds[i] * ratio)
        out.append(Dnew.astype(np.float32))
        print(f"consensus #{p.index}: neighbours {len(nb)}, median change {100 * float(np.nanmedian(np.abs(ratio - 1))):.2f} %", flush=True)
    return out


def main(cap_dir, root, rc_dir, out_json):
    cap = load_capture(cap_dir); root = Path(root)
    conv = Convention(**json.loads((root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    panos, Dc, Dn, Vs, Rs, PM, _, _, _, _ = corrected_depths(cap, root, conv, verbose=False)
    Dx = consensus(panos, Dn, Vs, Rs, PM, conv)
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    runs = {"C": Dc, "C+field": Dn, "C+field+consensus": Dx}
    E = {k: [] for k in runs}; S = {k: [] for k in runs}; per = {}
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        h, w = Dc[i].shape
        gf = root / "phase2/glass" / f"{p.sweep_id}.npz"
        g = np.load(gf)["mask"] if gf.exists() else np.zeros((h, w), bool)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = Vs[i][yi, xi] & ~g[yi, xi] & (dr > 0.3) & (dr < 8)
        row = {}
        for k, Dl in runs.items():
            e = np.abs(Dl[i][yi, xi] - dr)[ok]; E[k].append(e)
            st = neighbour_kept(i, panos, Dl, Vs, Rs, conv)[Vs[i] & ~g]; S[k].append(st)
            row[k] = (round(100 * float(np.median(e)), 1), round(100 * float((st == 2).mean()), 1))
        per[p.index] = row
        print(f"eval #{p.index}: " + ", ".join(f"{k} {v[0]} cm / rej {v[1]} %" for k, v in row.items()), flush=True)
    import scale_field_test as SF
    out = {"params": {"same": SAME, "sig_deg": SF.SIG_DEG, "sig_logd": SF.SIG_LOGD, "lambda": SF.LAMBDA, "outlier": SF.OUTLIER}, "per_pano_median_cm_rejected_pct": per}
    for k in runs:
        e = np.concatenate(E[k]); s = np.concatenate(S[k])
        out[k] = {"median_cm": round(100 * float(np.median(e)), 2), "p90_cm": round(100 * float(np.percentile(e, 90)), 1), "within5_pct": round(100 * float((e < 0.05).mean()), 1),
                  "kept_pct": round(100 * float((s == 1).mean()), 1), "rejected_pct": round(100 * float((s == 2).mean()), 1), "unchecked_pct": round(100 * float((s == 3).mean()), 1)}
    Path(out_json).write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "per_pano_median_cm_rejected_pct"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
