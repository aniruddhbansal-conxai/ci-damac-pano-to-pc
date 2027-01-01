"""Where does a run fail, and which stage is to blame? (evaluation only: Matterport raycasts as reference)

For every raycast pano, each evaluated pixel gets one category from the run's final depth error and the
neighbour check's decision (same rule as p2_dense, --max-tol 0.10 --min-angle 5):
  good-kept        |err| < 5 cm, kept                        fine
  good-discarded   |err| < 5 cm, rejected or unchecked       stage 4 throws away good geometry (hole)
  bad-discarded    |err| > 10 cm, rejected or unchecked      stage 3 error, caught by stage 4 (hole)
  bad-kept         |err| > 10 cm, kept                       stage 3 error that reaches the cloud/mesh
  (5-10 cm: middling, shown grey)
Cause of each bad pixel: window/glass (segmentation), depth edge, no anchor within 10 deg (stage 2
coverage), else near anchors (depth model / scale).

Outputs: <img>/13_failures_<idx>.jpg (pano + category map + cause map), <img>/13_failures_summary.jpg,
<out>/analysis/failures.json, <out>/analysis/failures.ply (points of the evaluated panos, coloured by category).

usage: python tools/failure_map.py data/T243_9Mjc534HGfP outputs/T243_B runs/seg/T243 runs/A/raycast imgs/T243/B [idx ...]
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
from panopc.sphere import Convention, ray_to_pixel, render_view, view_rays  # noqa: E402
import p2_dense as P2  # noqa: E402

S = 2
CATS = ["good-kept", "good-discarded", "middling", "bad-discarded", "bad-kept"]
CCOL = {"good-kept": (80, 190, 80), "good-discarded": (230, 160, 40), "middling": (150, 150, 150),
        "bad-discarded": (40, 140, 255), "bad-kept": (40, 40, 220)}                       # BGR
CAUSES = ["window/glass", "depth edge", "no anchor near (stage 2)", "near anchors (stage 3)"]
KCOL = {"window/glass": (255, 255, 0), "depth edge": (255, 0, 255), "no anchor near (stage 2)": (0, 165, 255), "near anchors (stage 3)": (0, 0, 255)}


def fill_gaps(lab, region, iters=3):
    """Fill pixels between raycast samples with the nearest label (only inside the evaluated region)."""
    out = lab.copy(); k = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        empty = (out < 0) & region
        if not empty.any():
            break
        for c in np.unique(out[out >= 0]):
            grow = cv2.dilate((out == c).astype(np.uint8), k) > 0
            out[empty & grow & (out < 0)] = c
    return out


# yaw 180 = centre of the equirect image (pixel longitude 0 is its left edge)
FACES = [("up", 180, 90), ("left", 90, 0), ("front", 180, 0), ("right", 270, 0), ("back", 0, 0), ("down", 180, -90)]
CROSS = {"up": (0, 1), "left": (1, 0), "front": (1, 1), "right": (1, 2), "back": (1, 3), "down": (2, 1)}


def cube_cross(eq, size=240):
    """Unfolded cube (cross layout) of an equirect image: 90-degree pinhole faces."""
    out = np.full((3 * size, 4 * size, 3), 255, np.uint8)
    for name, yaw, pitch in FACES:
        face, _, _ = render_view(eq, view_rays(yaw, pitch, 90.0, size))
        r, c = CROSS[name]
        face = np.ascontiguousarray(face); cv2.putText(face, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.rectangle(face, (0, 0), (size - 1, size - 1), (90, 90, 90), 1)
        out[r * size:(r + 1) * size, c * size:(c + 1) * size] = face
    return out


def main(cap_dir, out_root, seg_dir, rc_dir, img_dir, show):
    cap = load_capture(cap_dir); out_root = Path(out_root); img_dir = Path(img_dir); img_dir.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    sp = np.load(out_root / "phase2/sparse.npz")
    Ds, Vs, Rs = [], [], []
    for p in panos:
        D, v, r, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        Ds.append(D); Vs.append(v); Rs.append(r)
    h, w = Ds[0].shape; cen = np.array([p.center for p in panos])
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    total = {c: 0 for c in CATS}; causes_tot = {k: 0 for k in CAUSES}; per = {}; pts, cols = [], []
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        # neighbour check decision on the stride grid (as p2_dense)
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
        kept = np.zeros(sel.shape, bool); kept[sel] = (agree >= 1) & (agree > contra)
        # raycast error per grid pixel
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w // S, h // S, conv, p.tilt)
        gx, gy = np.round(x).astype(int) % (w // S), np.clip(np.round(y).astype(int), 0, h // S - 1)
        rmap = np.full(sel.shape, np.nan, np.float32); rmap[gy, gx] = dr
        err = np.abs(Ds[i][::S, ::S] - rmap); ev = sel & np.isfinite(err) & (rmap < 8)
        cat = np.full(sel.shape, -1, int)
        cat[ev & (err < 0.05) & kept] = 0; cat[ev & (err < 0.05) & ~kept] = 1
        cat[ev & (err >= 0.05) & (err < 0.10)] = 2
        cat[ev & (err >= 0.10) & ~kept] = 3; cat[ev & (err >= 0.10) & kept] = 4
        cat_vis = fill_gaps(cat, sel, iters=4)          # for pictures only; statistics use cat
        # causes of bad pixels
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"][::S, ::S]
        k = np.ones((3, 3), np.uint8); Dg = Ds[i][::S, ::S]
        edge = cv2.dilate(Dg, k) / np.maximum(cv2.erode(Dg, k), 1e-6) > 1.08
        anc = np.full(sel.shape, 255, np.uint8)
        m = np.where(sp["obs_pano"] == cap.panos.index(p))[0]
        anc[np.clip((sp["obs_xy"][m, 1] * (h // S) / 2048).astype(int), 0, h // S - 1), np.clip((sp["obs_xy"][m, 0] * (w // S) / 4096).astype(int), 0, w // S - 1)] = 0
        adist = cv2.distanceTransform(anc, cv2.DIST_L2, 5) * 180.0 / (h // S)
        bad = cat >= 3
        cause = np.full(sel.shape, -1, int)
        cause[bad & (adist >= 10)] = 2; cause[bad & (adist < 10)] = 3
        cause[bad & edge] = 1; cause[bad & (seg == 5)] = 0
        cause_vis = fill_gaps(cause, cat_vis >= 3)
        n_ev = int((cat >= 0).sum())
        row = {"room": p.room, "evaluated": n_ev, **{c: round(100 * float((cat == ci).sum()) / max(n_ev, 1), 1) for ci, c in enumerate(CATS)},
               "bad_causes_pct": {kk: round(100 * float((cause == ki).sum()) / max(int(bad.sum()), 1), 1) for ki, kk in enumerate(CAUSES)}}
        per[p.index] = row
        for ci, c in enumerate(CATS): total[c] += int((cat == ci).sum())
        for ki, kk in enumerate(CAUSES): causes_tot[kk] += int((cause == ki).sum())
        # 3D points of this pano coloured by category
        Xg = p.center + Dg[..., None] * Rs[i][::S, ::S]
        for ci, c in enumerate(CATS):
            mm = cat == ci
            pts.append(Xg[mm]); cols.append(np.tile(np.array(CCOL[c][::-1]) / 255.0, (mm.sum(), 1)))
        if not show or p.index in show:
            img = cv2.resize(cv2.imread(str(p.image)), (w // S, h // S), interpolation=cv2.INTER_AREA)
            a = img.copy(); b = (img * 0.35).astype(np.uint8)
            for ci, c in enumerate(CATS): a[cat_vis == ci] = CCOL[c]
            for ki, kk in enumerate(CAUSES): b[cause_vis == ki] = KCOL[kk]
            a = cv2.addWeighted(img, 0.35, a, 0.65, 0)
            def lab(im, t):
                im = np.ascontiguousarray(im); cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
                cv2.putText(im, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); return im
            top = f"#{p.index} {p.room}: good-kept {row['good-kept']}%  good-discarded {row['good-discarded']}%  bad-discarded {row['bad-discarded']}%  bad-kept {row['bad-kept']}%"
            left = np.vstack([lab(img, top), lab(a, "green good-kept | orange good, discarded (stage 4) | light blue bad, discarded (stage 3, caught) | red bad, kept (stage 3, in mesh) | grey 5-10 cm"),
                              lab(b, "cause of bad: cyan window | magenta depth edge | orange no anchor within 10 deg (stage 2) | red near anchors (stage 3)")])
            ca, cb = cube_cross(a), cube_cross(b)                         # 720 x 960 each
            right = np.vstack([lab(ca, "categories, cube faces"), lab(cb, "causes, cube faces")])
            right = cv2.resize(right, (int(right.shape[1] * left.shape[0] / right.shape[0]), left.shape[0]))
            cv2.imwrite(str(img_dir / f"13_failures_{p.index}.jpg"), np.hstack([left, np.full((left.shape[0], 10, 3), 255, np.uint8), right]),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    n = sum(total.values()); nb_ = sum(causes_tot.values())
    summ = {"evaluated_pixels": n, **{c: round(100 * total[c] / n, 1) for c in CATS},
            "bad_causes_pct": {k: round(100 * v / max(nb_, 1), 1) for k, v in causes_tot.items()}}
    (out_root / "analysis").mkdir(exist_ok=True)
    (out_root / "analysis/failures.json").write_text(json.dumps({"summary": summ, "panos": per}, indent=1))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(pts))); pc.colors = o3d.utility.Vector3dVector(np.concatenate(cols))
    o3d.io.write_point_cloud(str(out_root / "analysis/failures.ply"), pc.voxel_down_sample(0.02))
    # summary chart: stacked categories per pano
    order = sorted(per, key=lambda k: -(per[k]["bad-kept"] + per[k]["bad-discarded"]))
    fig, ax = plt.subplots(figsize=(14, 6), dpi=100); bottom = np.zeros(len(order))
    for c in CATS:
        vals = np.array([per[k][c] for k in order]); ax.bar(range(len(order)), vals, bottom=bottom, color=np.array(CCOL[c][::-1]) / 255, label=c); bottom += vals
    ax.set_xticks(range(len(order)), [f"#{k} {per[k]['room'][:12]}" for k in order], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("% of evaluated pixels"); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Where it fails, per pano (sorted by bad share)", pad=30)
    fig.tight_layout(); fig.savefig(img_dir / "13_failures_summary.jpg"); plt.close(fig)
    print(json.dumps(summ, indent=1))
    for k in order[:6]: print(k, per[k])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], a[4], {int(v) for v in a[5:]})
