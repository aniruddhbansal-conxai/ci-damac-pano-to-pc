"""Why are anchors off? (evaluation only: raycasts are the truth)

For every anchor observation in a raycast pano A: truth point T = raycast distance at the keypoint pixel
(5x5 window, skipped at depth edges) along A's ray. Then:
  depth error       |anchor distance - truth| / truth, per anchor
  ray residuals     for each pano B observing the point: angle (px) between B's keypoint ray and the
                    direction from B to T. Small (<~1.5 px) in every pano -> keypoints are right, the
                    error comes from the geometry (small parallax, pose / stitching); one pano large and
                    along its epipolar line -> wrong match there (the epipolar check cannot see this)
  per-pano bias     signed median depth error of each pano A (a pose / centre offset shows as a bias)
Tables by distance, views, parallax, reprojection error, surface class; figure of anchors on walls
coloured by error with the reason.

usage: python tools/anchor_error_diag.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast runs/B/analysis imgs/T243/B
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402

W0, H0 = 4096, 2048           # keypoint pixel frame
PX = W0 / 360.0
C_WRONG = "wrong match (keypoint in another pano > 10 cm from the true spot)"
C_FEW = "imprecise match (2-10 cm off)"
C_PAR = "keypoints within 3 px, small parallax amplifies"
C_OTHER = "keypoints on the right spot (<2 cm): pose / pano-centre / truth noise"


def ang_px(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1))) * PX


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    sp = np.load(out_root / "phase2/sparse.npz")
    P = cap.panos; cen = np.stack([p.center for p in P])
    op, ox, opt = sp["obs_pano"], sp["obs_xy"].astype(float), sp["obs_point"]
    oray = np.zeros((len(op), 3))
    for j in range(len(P)):
        s = op == j
        oray[s] = pixel_to_ray(ox[s, 0], ox[s, 1], W0, H0, conv, P[j].tilt)
    by_pt = {}
    order = np.argsort(opt, kind="stable"); bounds = np.searchsorted(opt[order], np.arange(len(sp["xyz"]) + 1))
    rows = []
    w, h = 1920, 960
    csv = Path(ana_dir) / "anchor_errors.csv"
    if csv.exists() and "--recompute" not in sys.argv:
        import pandas as pd
        return finish(pd.read_csv(csv), cap, conv, ana_dir, img_dir, rc_dir)
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    RM = {}                                                              # raycast distance maps
    for j, p in enumerate(P):
        if p.sweep_id in rc:
            hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt)
            Rj = np.full((h, w), np.nan, np.float32); Rj[np.clip(np.round(y).astype(int), 0, h - 1), np.round(x).astype(int) % w] = dr
            RM[j] = Rj
    pairs = []
    for ia, p in enumerate(P):
        if ia not in RM:
            continue
        R = RM[ia]
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        k = np.where(op == ia)[0]
        for o in k:
            xx, yy = int(ox[o, 0] * w / W0) % w, int(np.clip(ox[o, 1] * h / H0, 0, h - 1))
            win = R[max(yy - 2, 0):yy + 3, [(xx + d) % w for d in range(-2, 3)]]
            win = win[np.isfinite(win)]
            if len(win) < 3 or win.max() / win.min() > 1.05:            # no truth or depth edge
                continue
            t = float(np.median(win)); T = p.center + t * oray[o]
            pt = opt[o]; X = sp["xyz"][pt].astype(float); da = float(np.linalg.norm(X - p.center))
            obs = order[bounds[pt]:bounds[pt + 1]]
            others = obs[op[obs] != ia]
            # residual of every other observation w.r.t. the truth point
            vb = T - cen[op[others]]; vb /= np.linalg.norm(vb, axis=1, keepdims=True)
            res = ang_px(oray[others], vb)
            dB = np.linalg.norm(T - cen[op[others]], axis=1)
            miss = 100 * np.radians(res / PX) * dB                       # cm at the point, seen from B
            da_ = float(np.linalg.norm(X - p.center)); rel_ = (da_ - t) / t
            for b, mb, db_, vb_ in zip(others, miss, dB, vb):
                jb = int(op[b]); occ = np.nan
                if jb in RM:                                             # is T visible from B? (raycast of B)
                    cx, cy = ray_to_pixel(vb_[None], w, h, conv, P[jb].tilt)
                    cxi, cyi = int(round(cx[0])) % w, int(np.clip(round(cy[0]), 0, h - 1))
                    wb = RM[jb][max(cyi - 2, 0):cyi + 3, [(cxi + d) % w for d in range(-2, 3)]]; wb = wb[np.isfinite(wb)]
                    if len(wb) >= 3:
                        occ = float(np.median(wb) < db_ * 0.95 - 0.03)
                va = T - p.center
                pairs.append({"pano": p.index, "pano_b": P[jb].index, "pt": int(pt), "seg": int(seg[yy, xx]), "dist": t, "dist_b": float(db_),
                              "rel": rel_, "miss_cm": float(mb), "occluded_in_b": occ, "baseline": float(np.linalg.norm(cen[jb] - p.center)),
                              "view_angle": float(np.degrees(np.arccos(np.clip(va @ (T - cen[jb]) / (np.linalg.norm(va) * db_), -1, 1)))),
                              "n_panos": int(sp["n_panos"][pt])})
            # own-pano residuals vs the triangulated point (as the pipeline sees them)
            rows.append({"pano": p.index, "o": int(o), "pt": int(pt), "x": xx, "y": yy, "seg": int(seg[yy, xx]), "dist": t,
                         "err": da - t, "rel": (da - t) / t, "n_panos": int(sp["n_panos"][pt]), "par": float(sp["parallax_deg"][pt]),
                         "reproj": float(sp["err_px"][pt]), "res_max": float(res.max()) if len(res) else np.nan,
                         "res_med": float(np.median(res)) if len(res) else np.nan,
                         "miss_cm": float(miss.max()) if len(miss) else np.nan})
        print(f"#{p.index}: {sum(r['pano'] == p.index for r in rows)} anchors with truth", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.DataFrame(pairs).to_csv(Path(ana_dir) / "anchor_pairs.csv", index=False)
    return finish(df, cap, conv, ana_dir, img_dir, rc_dir)


def finish(df, cap, conv, ana_dir, img_dir, rc_dir):
    import pandas as pd; df["abs_rel"] = df.rel.abs()
    df["good"] = df.abs_rel < 0.02
    # expected error from geometry alone for 1 px keypoint noise: ~ d * (1 px angle) / sin(parallax)
    df["geom_rel"] = np.radians(1 / PX) / np.sin(np.radians(df.par.clip(0.5)))
    summ = {"anchors_with_truth": len(df), "median_abs_rel_pct": round(100 * df.abs_rel.median(), 2),
            "within_2pct": round(100 * df.good.mean(), 1)}
    def tab(col, bins, labels):
        g = df.groupby(pd.cut(df[col], bins, labels=labels), observed=True)
        return {str(kk): {"n": int(len(s)), "median_abs_rel_pct": round(100 * s.abs_rel.median(), 2), "within_2pct": round(100 * s.good.mean(), 1)}
                for kk, s in g}
    summ["by_distance_m"] = tab("dist", [0, 1, 2, 3, 5, 8, 50], ["<1", "1-2", "2-3", "3-5", "5-8", ">8"])
    summ["by_parallax_deg"] = tab("par", [0, 5, 10, 20, 40, 180], ["2-5", "5-10", "10-20", "20-40", ">40"])
    summ["by_views"] = tab("n_panos", [1, 2, 3, 100], ["2", "3", "4+"])
    summ["by_reproj_px"] = tab("reproj", [-1, 0.5, 1, 2, 3.1], ["<0.5", "0.5-1", "1-2", "2-3"])
    summ["by_residual_vs_truth_px"] = tab("res_max", [-1, 1.5, 3, 10, 50, 1e9], ["<1.5", "1.5-3", "3-10", "10-50", ">50"])
    df["abs_cm"] = 100 * df.err.abs()
    summ["abs_err_cm_by_distance"] = {str(kk): round(float(s_.abs_cm.median()), 1) for kk, s_ in df.groupby(pd.cut(df.dist, [0, 1, 2, 3, 5, 8, 50]), observed=True)}
    summ["residual_px_median_by_distance"] = {str(kk): round(float(s_.res_max.median()), 1) for kk, s_ in df.groupby(pd.cut(df.dist, [0, 1, 2, 3, 5, 8, 50]), observed=True)}
    summ["by_class"] = {nm: {"n": int((df.seg == c).sum()), "median_abs_rel_pct": round(100 * df[df.seg == c].abs_rel.median(), 2),
                             "within_2pct": round(100 * df[df.seg == c].good.mean(), 1)} for c, nm in [(1, "wall"), (2, "floor"), (3, "ceiling"), (0, "other"), (6, "door"), (5, "window")] if (df.seg == c).sum()}
    # per-pano bias
    bias = df.groupby("pano").rel.median()
    summ["per_pano_signed_bias_pct"] = {int(kk): round(100 * vv, 2) for kk, vv in bias.items()}
    df["rel_debiased"] = df.rel - df.pano.map(bias)
    summ["after_removing_pano_bias"] = {"median_abs_rel_pct": round(100 * df.rel_debiased.abs().median(), 2),
                                       "within_2pct": round(100 * (df.rel_debiased.abs() < 0.02).mean(), 1)}
    # cause buckets for bad anchors (> 2 %)
    bad = df[~df.good]
    # miss of the worst other-pano keypoint, in cm at the point (px -> angle x distance)
    bad = df[~df.good]
    cause = np.where(bad.miss_cm > 10, C_WRONG, np.where(bad.miss_cm > 2, C_FEW, C_OTHER))
    summ["bad_anchor_causes_pct"] = {c: round(100 * float(np.mean(cause == c)), 1) for c in np.unique(cause)}
    df.loc[~df.good, "cause"] = cause
    (Path(ana_dir) / "anchor_errors.json").write_text(json.dumps(summ, indent=1))
    df.to_csv(Path(ana_dir) / "anchor_errors.csv", index=False)
    print(json.dumps(summ, indent=1))
    figure(cap, df, Path(img_dir), rc_dir, conv)


def figure(cap, df, img_dir, rc_dir, conv):
    """Walls of a few panos: anchors coloured by error; ring colour = cause for bad ones."""
    w, h = 1920, 960
    col = {"good": (0, 220, 0), C_WRONG: (0, 0, 255), C_FEW: (0, 200, 255), C_OTHER: (255, 0, 255)}
    tiles = []
    for idx in (20, 49, 6, 10):
        p = [q for q in cap.panos if q.index == idx][0]
        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
        d = df[(df.pano == idx) & (df.seg == 1) & (df.dist < 4)]
        a = (img * 0.55).astype(np.uint8)
        for _, r in d.iterrows():
            c = col["good"] if r.good else col[r.cause]
            cv2.circle(a, (int(r.x), int(r.y)), 4 if r.good else 6, c, -1)
        # crop to the anchor area (wrap-aware)
        if len(d):
            sh = w // 2 - int(np.median(d.x)); a = np.roll(a, sh, 1)
            xs = (d.x.values + sh) % w; x0, x1 = max(int(xs.min()) - 80, 0), min(int(xs.max()) + 80, w)
            y0, y1 = max(int(d.y.min()) - 80, 0), min(int(d.y.max()) + 80, h)
            a = a[y0:y1, x0:x1]
        a = cv2.resize(a, (900, int(900 * a.shape[0] / a.shape[1])))
        a = np.ascontiguousarray(np.pad(a, ((30, 0), (0, 0), (0, 0))))
        n = len(d); g = int(d.good.sum())
        cv2.putText(a, f"#{idx} {p.room}: wall anchors <4 m: {n}, within 2% of truth: {g} ({100 * g / max(n, 1):.0f}%)", (6, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(a)
    leg = np.zeros((115, 900, 3), np.uint8)
    for i, (k, c) in enumerate(col.items()):
        cv2.circle(leg, (14, 16 + 26 * i), 7, c, -1)
        cv2.putText(leg, "within 2% of raycast" if k == "good" else "off > 2%: " + k, (30, 21 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    tiles.append(leg)
    cv2.imwrite(str(img_dir / "17_anchor_errors.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    main(*sys.argv[1:7])
