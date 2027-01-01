"""Are the pixels the scale correction map + cross-view consensus add (rejected in C, kept after) noisy or
inconsistent? And what is still rejected? (evaluation only: errors from raycasts)

  added pixels   error vs raycast (vs pixels kept in C); multi-view spread after consensus (median absolute
                 deviation of own + neighbour depths at the pixel, in % of depth: consistency); local roughness
                 (|depth - 5x5 median| in %: noise)
  still rejected by class and plane status (flat walls / ceilings without a plane -> shared villa-wide planes
                 would help; "other" -> fusion / MVS)

usage: python tools/crossview_check.py data/T243_9Mjc534HGfP outputs/T243_Cg runs/A/raycast runs/seg/T243 runs/C/metrics/crossview_check.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import normals  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from crossview_test import consensus  # noqa: E402
from scale_field_test import corrected_depths  # noqa: E402
from wall_planes_test import neighbour_kept  # noqa: E402

CLS = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}


def spread_map(i, panos, Ds, Vs, Rs, conv, LW=960, LH=480):
    """Median absolute deviation (% of depth) of own + neighbour depths per pixel (same surface only)."""
    p = panos[i]; cen = np.array([q.center for q in panos]); h, w = Ds[i].shape
    dd = np.linalg.norm(cen - cen[i], axis=1)
    nb = np.where((dd < P2.NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < P2.NEIGH_DZ) & (np.arange(len(panos)) != i))[0]
    nb = nb[np.argsort(dd[nb])][:P2.K_NEIGH]
    own = cv2.resize(Ds[i], (LW, LH), interpolation=cv2.INTER_NEAREST); st = [own]
    for j in nb:
        s = (slice(None, None, 2), slice(None, None, 2)); sel = Vs[j][s]
        X = panos[j].center + Ds[j][s][sel][:, None] * Rs[j][s][sel]; v = X - p.center; d = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / d[:, None], LW, LH, conv, p.tilt); xi, yi = np.round(x).astype(int) % LW, np.clip(np.round(y).astype(int), 0, LH - 1)
        zb = np.full(LH * LW, np.inf, np.float32); np.minimum.at(zb, yi * LW + xi, d.astype(np.float32)); zb = zb.reshape(LH, LW)
        st.append(np.where(np.isfinite(zb) & (np.abs(zb - own) < 0.2 * own), zb, np.nan))
    S = np.stack(st); med = np.nanmedian(S, 0); mad = np.nanmedian(np.abs(S - med), 0) / np.maximum(med, 1e-3)
    n = np.sum(np.isfinite(S), 0)
    return cv2.resize(np.where(n >= 2, mad, np.nan).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)


def main(cap_dir, root, rc_dir, seg_dir, out_json):
    cap = load_capture(cap_dir); root = Path(root)
    conv = Convention(**json.loads((root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    panos, Dc, Dn, Vs, Rs, PM, _, _, _, _ = corrected_depths(cap, root, conv, verbose=False)
    Dx = consensus(panos, Dn, Vs, Rs, PM, conv)
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    A = {k: [] for k in ("err_added", "err_keptC", "spread_added", "spread_keptC", "rough_added", "rough_keptC", "err_still_rej", "cls_still", "plane_still", "flat_still")}
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        h, w = Dc[i].shape
        gf = root / "phase2/glass" / f"{p.sweep_id}.npz"; g = np.load(gf)["mask"] if gf.exists() else np.zeros((h, w), bool)
        st0 = neighbour_kept(i, panos, Dc, Vs, Rs, conv); st1 = neighbour_kept(i, panos, Dx, Vs, Rs, conv)
        added = (st0 == 2) & (st1 == 1) & ~g; keptC = (st0 == 1) & ~g; still = (st1 == 2) & ~g
        spr = spread_map(i, panos, Dx, Vs, Rs, conv)
        rough = np.abs(Dx[i] - cv2.medianBlur(Dx[i], 5)) / np.maximum(Dx[i], 1e-3)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        n = normals(Dx[i], Rs[i]); flat_like = ((seg == 1) & (np.abs(n[..., 2]) < 0.35)) | ((seg == 3) & (np.abs(n[..., 2]) > 0.9))
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = Vs[i][yi, xi] & (dr > 0.3) & (dr < 8); e = np.abs(Dx[i][yi, xi] - dr)
        for nm, m in (("added", added), ("keptC", keptC)):
            mm = ok & m[yi, xi]; A[f"err_{nm}"].append(e[mm])
            A[f"spread_{nm}"].append(spr[m]); A[f"rough_{nm}"].append(rough[m])
        ms = ok & still[yi, xi]; A["err_still_rej"].append(e[ms]); A["cls_still"].append(seg[yi, xi][ms])
        A["plane_still"].append(PM[i][yi, xi][ms]); A["flat_still"].append(flat_like[yi, xi][ms])
        print(f"#{p.index}: added {100 * float(added[Vs[i]].mean()):.1f} % of valid pixels, still rejected {100 * float(still[Vs[i]].mean()):.1f} %", flush=True)
    C = {k: np.concatenate(v) for k, v in A.items()}
    def es(e):
        return {"n": int(len(e)), "median_cm": round(100 * float(np.median(e)), 2), "p90_cm": round(100 * float(np.percentile(e, 90)), 1),
                "good_lt5cm_pct": round(100 * float((e < 0.05).mean()), 1), "bad_gt10cm_pct": round(100 * float((e > 0.10).mean()), 1)}
    def pm(x):
        x = x[np.isfinite(x)]; return {"median_pct": round(100 * float(np.median(x)), 2), "p90_pct": round(100 * float(np.percentile(x, 90)), 2)}
    out = {"added_pixels": {"error_vs_raycast": es(C["err_added"]), "multiview_spread": pm(C["spread_added"]), "local_roughness": pm(C["rough_added"])},
           "kept_in_C": {"error_vs_raycast": es(C["err_keptC"]), "multiview_spread": pm(C["spread_keptC"]), "local_roughness": pm(C["rough_keptC"])},
           "still_rejected": {"error_vs_raycast": es(C["err_still_rej"]), "by_class_pct": {}, "flat_wall_or_ceiling_without_plane_pct": None}}
    cs, pl, fl = C["cls_still"], C["plane_still"], C["flat_still"]
    for nm, ids in CLS.items():
        m = np.isin(cs, ids); out["still_rejected"]["by_class_pct"][nm] = round(100 * float(m.mean()), 1)
    out["still_rejected"]["flat_wall_or_ceiling_without_plane_pct"] = round(100 * float((fl & ~pl).mean()), 1)
    out["still_rejected"]["on_a_plane_pct"] = round(100 * float(pl.mean()), 1)
    Path(out_json).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
