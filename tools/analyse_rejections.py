"""Stage 4 failure analysis: which dense points does the neighbour cross-check reject, and why?

Re-runs p2_dense steps 1-2 with the baseline settings (--max-tol 0.10 --min-angle 5), keeps the
decision of every point (kept / rejected / unchecked; dropped before the check), and relates it to
point properties. Also: anchor residuals against the fitted depth, by number of views.

Outputs (<out>/analysis/rejections/ and imgs/<capture>/):
  stats.json                 rejection rates by factor, raycast error by decision, anchor residuals
  5_rejections_<idx>.jpg     pano with decisions, texture, anchor distance (selected panos)
  5_rejections_summary.jpg   bar charts of rejection rate by factor
  rejected.ply               rejected points (red) + unchecked (yellow), 3 cm, for 3D inspection

usage: python tools/analyse_rejections.py data/T243_9Mjc534HGfP outputs/T243 imgs/T243 [idx ...]
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from p2_scale import features  # noqa: E402

MAX_TOL, MIN_ANGLE = 0.10, 5.0
KEPT, REJ, UNV, DROP = 1, 2, 3, 0
NAMES = {KEPT: "kept", REJ: "rejected", UNV: "unchecked"}


def texture_energy(img_gray):
    lap = np.abs(cv2.Laplacian(img_gray.astype(np.float32), cv2.CV_32F, ksize=3))
    return cv2.blur(lap, (9, 9))


def main(cap_dir, out_root, img_dir, show):
    cap = load_capture(cap_dir); out_root = Path(out_root); p2 = out_root / "phase2"
    out = out_root / "analysis/rejections"; out.mkdir(parents=True, exist_ok=True)
    img_dir = Path(img_dir); img_dir.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text())
    rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    sp = np.load(p2 / "sparse.npz")
    S = P2.STRIDE

    # 1. metric depth (same as p2_dense) + per-pixel properties
    Ds, Vs, R, props = [], [], [], []
    for p in panos:
        D, valid, rays, model = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth", P2.MAX_DIST, 0.0)
        h, w = D.shape
        gray = cv2.cvtColor(cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        tex = texture_energy(gray)
        inc = P2.incidence_cos(D, rays)
        anc = np.full((h, w), 255, np.uint8)                       # distance to nearest anchor observation (deg)
        m = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        ax = np.clip((sp["obs_xy"][m, 0] * w / 4096).astype(int), 0, w - 1); ay = np.clip((sp["obs_xy"][m, 1] * h / 2048).astype(int), 0, h - 1)
        anc[ay, ax] = 0
        adist = cv2.distanceTransform(anc, cv2.DIST_L2, 5) * 180.0 / h
        lat = (0.5 - (np.arange(h)[:, None] + 0.5) / h) * 180 * np.ones((1, w))
        Ds.append(D); Vs.append(valid); R.append(rays)
        props.append(dict(tex=tex, inc=inc, adist=adist, lat=lat, model=model))

    # 2. neighbour cross-check (same rule as p2_dense with --max-tol 0.10 --min-angle 5)
    cen = np.array([p.center for p in panos]); h, w = Ds[0].shape
    status = []
    for i, p in enumerate(panos):
        sel = Vs[i][::S, ::S]
        X = p.center + Ds[i][::S, ::S][sel][:, None] * R[i][::S, ::S][sel]
        dd = np.linalg.norm(cen - cen[i], axis=1)
        cand = np.where((dd < P2.NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < P2.NEIGH_DZ) & (np.arange(len(panos)) != i))[0]
        nb = cand[np.argsort(dd[cand])][:P2.K_NEIGH]
        agree = np.zeros(len(X), np.int16); contra = np.zeros(len(X), np.int16)
        for j in nb:
            q = panos[j]; v = X - q.center; dq = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / dq[:, None], w, h, conv, q.tilt)
            xi = np.round(x).astype(int) % w; yi = np.clip(np.round(y).astype(int), 0, h - 1)
            Dq, ok = Ds[j][yi, xi], Vs[j][yi, xi]
            tol = np.clip(P2.REL_TOL * Dq, P2.ABS_TOL, MAX_TOL); e = dq - Dq
            cos_pq = ((X - p.center) * v).sum(1) / np.maximum(np.linalg.norm(X - p.center, axis=1) * dq, 1e-9)
            agree += ok & (cos_pq < np.cos(np.radians(MIN_ANGLE))) & (np.abs(e) < tol)
            contra += ok & (e < -tol)
        st = np.full(sel.shape, DROP, np.uint8)
        k = (agree >= 1) & (agree > contra); u = (agree == 0) & (contra == 0)
        st[sel] = np.where(k, KEPT, np.where(u, UNV, REJ))
        status.append(st)

    # 3. collect point table (stride grid)
    tab = {k: [] for k in ("st", "dist", "lat", "tex", "inc", "adist", "pano", "rc_err")}
    rc_dir = out_root / "raycast"
    for i, p in enumerate(panos):
        st = status[i]; m = st != DROP
        g = lambda a: a[::S, ::S][m]
        tab["st"].append(st[m]); tab["dist"].append(g(Ds[i])); tab["lat"].append(g(props[i]["lat"]))
        tab["tex"].append(g(props[i]["tex"])); tab["inc"].append(g(props[i]["inc"])); tab["adist"].append(g(props[i]["adist"]))
        tab["pano"].append(np.full(m.sum(), i))
        rc = np.full(m.sum(), np.nan, np.float32)
        f = rc_dir / f"{p.sweep_id}.npz"
        if f.exists():
            hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt)
            rcmap = np.full((h, w), np.nan, np.float32)
            rcmap[np.clip(np.round(y).astype(int), 0, h - 1), np.round(x).astype(int) % w] = dr
            rcmap = rcmap[::S, ::S][m]
            rc = g(Ds[i]) - rcmap
        tab["rc_err"].append(rc)
    T = {k: np.concatenate(v) for k, v in tab.items()}
    tex_q = np.percentile(T["tex"], [33, 66])

    def rates(mask_fn, bins, labels):
        out = []
        for (a, b), lab in zip(bins, labels):
            s = mask_fn(a, b)
            n = int(s.sum())
            out.append({"bin": lab, "points": n, **{NAMES[c]: round(100 * float((T["st"][s] == c).mean()), 1) if n else None for c in NAMES}})
        return out

    stats = {
        "overall": {NAMES[c]: round(100 * float((T["st"] == c).mean()), 1) for c in NAMES},
        "by_distance": rates(lambda a, b: (T["dist"] >= a) & (T["dist"] < b), [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8)],
                             ["0-1 m", "1-2 m", "2-3 m", "3-4 m", "4-6 m", "6-8 m"]),
        "by_direction": rates(lambda a, b: (T["lat"] >= a) & (T["lat"] < b), [(-90, -30), (-30, 30), (30, 90)],
                              ["down (floor)", "horizon (walls)", "up (ceiling)"]),
        "by_texture": rates(lambda a, b: (T["tex"] >= a) & (T["tex"] < b), [(-1, tex_q[0]), (tex_q[0], tex_q[1]), (tex_q[1], 1e9)],
                            ["plain (lowest third)", "medium", "textured (highest third)"]),
        "by_viewing_angle": rates(lambda a, b: (T["inc"] >= a) & (T["inc"] < b), [(0, 0.3), (0.3, 0.6), (0.6, 1.01)],
                                  ["grazing (>73 deg)", "oblique", "facing (<53 deg)"]),
        "by_anchor_distance": rates(lambda a, b: (T["adist"] >= a) & (T["adist"] < b), [(0, 2), (2, 5), (5, 10), (10, 20), (20, 180)],
                                    ["< 2 deg", "2-5 deg", "5-10 deg", "10-20 deg", "> 20 deg"]),
    }
    # raycast error by decision (6 sampled panos)
    rcs = {}
    for c in NAMES:
        e = T["rc_err"][(T["st"] == c) & np.isfinite(T["rc_err"])]
        if len(e):
            rcs[NAMES[c]] = {"points": int(len(e)), "abs_err_cm_median": round(100 * float(np.median(np.abs(e))), 1),
                             "abs_err_cm_p90": round(100 * float(np.percentile(np.abs(e), 90)), 1),
                             "within_5cm_pct": round(100 * float((np.abs(e) < 0.05).mean()), 1)}
    stats["raycast_error_by_decision"] = rcs
    # per room
    room = np.array([panos[i].room for i in T["pano"]])
    stats["by_room"] = sorted([{"room": r, "points": int((room == r).sum()),
                                "rejected": round(100 * float((T["st"][room == r] == REJ).mean()), 1),
                                "unchecked": round(100 * float((T["st"][room == r] == UNV).mean()), 1)} for r in set(room)],
                              key=lambda d: -d["rejected"])

    # 4. anchor residuals vs fitted depth, by number of views
    res, nv = [], []
    npan = sp["n_panos"]
    for i, p in enumerate(panos):
        k = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        pt = sp["obs_point"][k]; xy = sp["obs_xy"][k]
        d_true = np.linalg.norm(sp["xyz"][pt] - p.center, axis=1)
        x = np.clip((xy[:, 0] * w / 4096).astype(int), 0, w - 1); y = np.clip((xy[:, 1] * h / 2048).astype(int), 0, h - 1)
        ok = Vs[i][y, x]
        res.append(np.log(Ds[i][y, x][ok] / d_true[ok])); nv.append(npan[pt][ok])
    res, nv = np.abs(np.concatenate(res)), np.concatenate(nv)
    stats["anchor_residual_vs_fitted_depth"] = [
        {"views": lab, "observations": int(s.sum()), "median_pct": round(100 * float(np.median(res[s])), 2),
         "p90_pct": round(100 * float(np.percentile(res[s], 90)), 2), "over_20pct": round(100 * float((res[s] > 0.18).mean()), 1)}
        for lab, s in (("2 panos", nv == 2), ("3 panos", nv == 3), ("4-5 panos", (nv >= 4) & (nv <= 5)), ("6+ panos", nv >= 6))]
    (out / "stats.json").write_text(json.dumps(stats, indent=1))

    # 5. figures: per pano overlays
    colours = {DROP: (90, 90, 90), KEPT: (60, 200, 60), REJ: (40, 40, 230), UNV: (0, 210, 255)}   # BGR
    for idx in show:
        i = next(k for k, p in enumerate(panos) if p.index == idx); p = panos[i]
        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
        st = cv2.resize(status[i], (w, h), interpolation=cv2.INTER_NEAREST)
        ov = img.copy()
        for c, col in colours.items(): ov[st == c] = col
        a = cv2.addWeighted(img, 0.45, ov, 0.55, 0)
        tex = props[i]["tex"]; t = (np.clip((tex - tex_q[0]) / (tex_q[1] * 2 - tex_q[0] + 1e-6), 0, 1) * 255).astype(np.uint8)
        tb = cv2.applyColorMap(t, cv2.COLORMAP_VIRIDIS)
        ad = (np.clip(props[i]["adist"] / 20, 0, 1) * 255).astype(np.uint8); adb = cv2.applyColorMap(ad, cv2.COLORMAP_MAGMA)
        m = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        for x_, y_ in sp["obs_xy"][m]: cv2.circle(adb, (int(x_ * w / 4096), int(y_ * h / 2048)), 1, (255, 255, 255), -1)
        def lab(im, s):
            im = np.ascontiguousarray(im); cv2.rectangle(im, (0, 0), (len(s) * 15 + 20, 40), (0, 0, 0), -1)
            cv2.putText(im, s, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2); return im
        rej = 100 * (status[i] == REJ).sum() / max((status[i] != DROP).sum(), 1)
        grid = np.vstack([np.hstack([lab(img, f"pano #{p.index} {p.room}"),
                                     lab(a, f"green kept, red rejected ({rej:.0f}%), yellow unchecked, grey dropped")]),
                          np.hstack([lab(tb, "texture energy (dark = plain)"), lab(adb, "distance to nearest anchor: black 0 - bright 20+ deg; white = anchors")])])
        cv2.imwrite(str(img_dir / f"5_rejections_{p.index}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # summary chart
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), dpi=100)
    for ax, key, title in zip(axes.ravel()[:5], ["by_distance", "by_direction", "by_texture", "by_viewing_angle", "by_anchor_distance"],
                              ["distance from camera", "looking direction", "image texture", "viewing angle", "distance to nearest anchor"]):
        rr = stats[key]; x = np.arange(len(rr)); bottom = np.zeros(len(rr))
        for c, col in (("kept", "#3cc83c"), ("rejected", "#e62828"), ("unchecked", "#ffd200")):
            v = np.array([r[c] or 0 for r in rr]); ax.bar(x, v, bottom=bottom, color=col, label=c); bottom += v
        ax.set_xticks(x, [r["bin"] for r in rr], rotation=20, fontsize=8); ax.set_ylim(0, 100); ax.set_title(f"share of points by {title}")
        for xi, r in zip(x, rr): ax.text(xi, 101, f"n={r['points'] // 1000}k", ha="center", fontsize=7)
    axes[0, 0].legend(loc="lower left")
    ax = axes[1, 2]
    if rcs:
        labs = list(rcs); ax.bar(labs, [rcs[k]["abs_err_cm_median"] for k in labs], color=["#3cc83c", "#e62828", "#ffd200"][:len(labs)])
        for i_, k in enumerate(labs): ax.text(i_, rcs[k]["abs_err_cm_median"], f"p90 {rcs[k]['abs_err_cm_p90']} cm", ha="center", va="bottom", fontsize=8)
        ax.set_title("error vs Matterport raycasts (6 panos), median |cm|")
    fig.tight_layout(); fig.savefig(img_dir / "5_rejections_summary.jpg"); plt.close(fig)

    # 3D: rejected + unchecked points
    pts, cols = [], []
    for i, p in enumerate(panos):
        sel = status[i]
        for c, col in ((REJ, [1, 0.15, 0.15]), (UNV, [1, 0.85, 0])):
            m = sel == c
            X = p.center + Ds[i][::S, ::S][m][:, None] * R[i][::S, ::S][m]
            pts.append(X); cols.append(np.tile(col, (len(X), 1)))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(pts)))
    pc.colors = o3d.utility.Vector3dVector(np.concatenate(cols)); pc = pc.voxel_down_sample(0.03)
    o3d.io.write_point_cloud(str(out / "rejected.ply"), pc)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4:]])
