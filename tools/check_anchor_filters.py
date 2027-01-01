"""Check two anchor filters against an independent truth (Matterport raycasts, evaluation only).

Truth: an anchor is WRONG if its distance from a raycast pano differs from the raycast distance at the
same pixel by > 10 % (pixels at raycast depth jumps skipped).

Filter 1, far / through windows: > FAR m from every camera that saw it, or > 3 m outside the convex
hull of the camera positions.
Filter 2, ambiguity (repeated patterns): the 15x15 patch at the anchor in pano A is compared (NCC) with
patches along the epipolar curve of that ray in pano B (depths 0.3-30 m). If a second peak more than
10 px from the best one reaches AMBIG of the best score, the match is ambiguous.

usage: python tools/check_anchor_filters.py data/T243_9Mjc534HGfP outputs/T243 runs/A/raycast runs/A/analysis imgs/T243
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402

W, H = 4096, 2048
FAR, HULL_M, AMBIG, PATCH, WRONG = 8.0, 3.0, 0.9, 7, 0.10
rng = np.random.default_rng(0)


def hull_distance(pts2d, hull_pts):
    """Signed distance outside the convex hull (positive = outside)."""
    hull = ConvexHull(hull_pts); eq = hull.equations          # a x + b y + c <= 0 inside
    return (pts2d @ eq[:, :2].T + eq[:, 2]).max(1)


def raycast_depth_map(p, conv, hits, w=1024, h=512):
    v = hits - p.center; d = np.linalg.norm(v, axis=1)
    x, y = ray_to_pixel(v / d[:, None], w, h, conv, p.tilt)
    m = np.full((h, w), np.nan, np.float32)
    m[np.clip(np.round(y).astype(int), 0, h - 1), np.round(x).astype(int) % w] = d
    lo = cv2.erode(np.nan_to_num(m, nan=99), np.ones((5, 5), np.uint8)); hi = cv2.dilate(np.nan_to_num(m, nan=0), np.ones((5, 5), np.uint8))
    m[(hi / np.maximum(lo, 1e-3)) > 1.08] = np.nan           # skip depth jumps
    return m


def patch(img, x, y):
    x, y = int(round(x)) % W, int(round(y))
    if y < PATCH or y >= H - PATCH:
        return None
    xs = (np.arange(x - PATCH, x + PATCH + 1)) % W
    p = img[y - PATCH:y + PATCH + 1][:, xs].astype(np.float32)
    s = p.std()
    return None if s < 2 else (p - p.mean()) / s


def ambiguity(imgA, imgB, A, B, xa, conv):
    ref = patch(imgA, *xa)
    if ref is None:
        return np.nan, None
    r = pixel_to_ray(np.array([xa[0]]), np.array([xa[1]]), W, H, conv, A.tilt)[0]
    t = np.geomspace(0.3, 30, 700)
    pts = A.center + t[:, None] * r
    v = pts - B.center; d = np.linalg.norm(v, axis=1)
    xb, yb = ray_to_pixel(v / d[:, None], W, H, conv, B.tilt)
    scores = np.full(len(t), -1.0)
    for k in range(len(t)):
        q = patch(imgB, xb[k], yb[k])
        if q is not None:
            scores[k] = (ref * q).mean()
    if scores.max() < 0.5:
        return np.nan, None
    b = int(scores.argmax())
    far = np.hypot(np.minimum(np.abs(xb - xb[b]), W - np.abs(xb - xb[b])), yb - yb[b]) > 10
    second = scores[far].max() if far.any() else -1
    return float(second / scores[b]), (xb, yb, scores, b)


def main(cap_dir, out_root, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); P = cap.panos; out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    sp = np.load(out_root / "phase2/sparse.npz")
    X = sp["xyz"].astype(float); op, opn, oxy = sp["obs_point"], sp["obs_pano"], sp["obs_xy"]
    cen = np.array([p.center for p in P])
    dmin = np.full(len(X), np.inf); np.minimum.at(dmin, op, np.linalg.norm(X[op] - cen[opn], axis=1))
    outside = hull_distance(X[:, :2], cen[:, :2]) > HULL_M
    far_flag = (dmin > FAR) | outside

    # truth from raycasts
    truth = {}                                                 # point -> (relative error, pano, obs index)
    rc_panos = {}
    for f in sorted(Path(rc_dir).glob("*.npz")):
        pi = next(i for i, p in enumerate(P) if p.sweep_id == f.stem)
        rc_panos[pi] = raycast_depth_map(P[pi], conv, np.load(f)["hits"].astype(float))
    for k in np.where(np.isin(opn, list(rc_panos)))[0]:
        pt, pi = op[k], opn[k]; m = rc_panos[pi]; h, w = m.shape
        dr = m[min(int(oxy[k, 1] * h / H), h - 1), int(oxy[k, 0] * w / W) % w]
        if np.isfinite(dr) and pt not in truth:
            da = np.linalg.norm(X[pt] - P[pi].center)
            truth[pt] = (abs(da - dr) / dr, pi, k)
    tp = np.array(list(truth)); terr = np.array([truth[t][0] for t in tp]); wrong = terr > WRONG

    def report(flag):
        f = flag[tp]
        return {"flagged": int(f.sum()), "of_checked": int(len(tp)),
                "wrong_among_flagged_pct": round(100 * float(wrong[f].mean()), 1) if f.any() else None,
                "wrong_among_unflagged_pct": round(100 * float(wrong[~f].mean()), 1),
                "share_of_all_wrong_caught_pct": round(100 * float(f[wrong].mean()), 1)}
    stats = {"checked_anchors": int(len(tp)), "wrong_pct": round(100 * float(wrong.mean()), 1),
             "far_or_outside": {"total_flagged": int(far_flag.sum()), **report(far_flag)}}

    # ambiguity on a sample of checked anchors (pano A = raycast pano, B = another pano that saw it)
    imgs = {}
    gray = lambda i: imgs.setdefault(i, cv2.cvtColor(cv2.imread(str(P[i].image)), cv2.COLOR_BGR2GRAY))
    sample = rng.choice(len(tp), min(3000, len(tp)), replace=False)
    amb = np.full(len(X), np.nan); examples = []
    for s in sample:
        pt = tp[s]; _, pa, ka = truth[pt]
        others = [k for k in np.where(op == pt)[0] if opn[k] != pa]
        if not others:
            continue
        kb = others[0]
        ratio, curve = ambiguity(gray(pa), gray(opn[kb]), P[pa], P[opn[kb]], oxy[ka], conv)
        amb[pt] = ratio
        if curve is not None and ratio > AMBIG and len(examples) < 6:
            examples.append((pt, pa, ka, opn[kb], kb, curve))
    have = np.isfinite(amb[tp])
    flag_amb = np.zeros(len(X), bool); flag_amb[np.isfinite(amb)] = amb[np.isfinite(amb)] > AMBIG
    sub = tp[have]; w_sub = wrong[have]
    stats["ambiguity"] = {"sampled": int(have.sum()), "ambiguous_pct": round(100 * float(flag_amb[sub].mean()), 1),
                          "wrong_among_ambiguous_pct": round(100 * float(w_sub[flag_amb[sub]].mean()), 1) if flag_amb[sub].any() else None,
                          "wrong_among_clear_pct": round(100 * float(w_sub[~flag_amb[sub]].mean()), 1),
                          "by_ratio": [{"ratio": f"{a:.2f}-{b:.2f}", "anchors": int(((amb[sub] >= a) & (amb[sub] < b)).sum()),
                                        "wrong_pct": round(100 * float(w_sub[(amb[sub] >= a) & (amb[sub] < b)].mean()), 1)}
                                       for a, b in [(0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]
                                       if ((amb[sub] >= a) & (amb[sub] < b)).sum() > 20]}
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / "anchor_filters.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))

    # figures: far-flagged crops, ambiguity examples
    def crop(i, x, y, s=120, colour=(0, 0, 255)):
        img = cv2.imread(str(P[i].image))
        c = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_WRAP)[int(y):int(y) + 2 * s, int(x):int(x) + 2 * s].copy()
        cv2.circle(c, (s, s), 10, colour, 2); return c
    ff = np.where(far_flag)[0]; ff = ff[rng.choice(len(ff), min(12, len(ff)), replace=False)]
    tiles = []
    for pt in ff:
        k = np.where(op == pt)[0][0]; c = cv2.resize(crop(opn[k], *oxy[k]), (240, 240))
        cv2.rectangle(c, (0, 0), (240, 24), (0, 0, 0), -1)
        cv2.putText(c, f"#{P[opn[k]].index} {dmin[pt]:.1f} m", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1); tiles.append(c)
    if tiles:
        cv2.imwrite(str(Path(img_dir) / "9_far_anchors.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles) - 5, 6)]))
    rows = []
    for pt, pa, ka, pb, kb, (xb, yb, sc, b) in examples:
        ca = cv2.resize(crop(pa, *oxy[ka]), (300, 300))
        imgB = cv2.imread(str(P[pb].image)); x0, y0 = oxy[kb]; s = 220
        cb = cv2.copyMakeBorder(imgB, s, s, s, s, cv2.BORDER_WRAP)[int(y0):int(y0) + 2 * s, int(x0):int(x0) + 2 * s].copy()
        for k in range(len(xb)):
            dx = (xb[k] - x0 + W / 2) % W - W / 2; dy = yb[k] - y0
            if abs(dx) < s and abs(dy) < s:
                col = (0, int(255 * max(sc[k], 0)), int(255 * (1 - max(sc[k], 0))))
                cv2.circle(cb, (int(s + dx), int(s + dy)), 2, col, -1)
        dxb = (xb[b] - x0 + W / 2) % W - W / 2
        cv2.circle(cb, (int(s + dxb), int(s + yb[b] - y0)), 12, (255, 0, 255), 2)
        cv2.circle(cb, (s, s), 16, (0, 0, 255), 2)
        cb = cv2.resize(cb, (300, 300)); err = truth[pt][0]
        for c, t in ((ca, f"A #{P[pa].index}: anchor"), (cb, f"B #{P[pb].index}: curve, err {100 * err:.0f}%")):
            cv2.rectangle(c, (0, 0), (300, 24), (0, 0, 0), -1); cv2.putText(c, t, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        rows.append(np.hstack([ca, cb, np.full((300, 10, 3), 255, np.uint8)]))
    if rows:
        cv2.imwrite(str(Path(img_dir) / "9_ambiguous_matches.jpg"), np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows) - 1, 2)]))


if __name__ == "__main__":
    main(*sys.argv[1:6])
