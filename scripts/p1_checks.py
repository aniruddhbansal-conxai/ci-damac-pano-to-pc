"""Phase 1 review checks for the pixel->ray model.

A. Old vs new model: the same features' epipolar curves in B, drawn with the
   prior model (top) and the calibrated one (bottom), plus full-res zooms.
B. Three-pano transfer: triangulate a feature from A + B, draw the predicted
   point as a dot in a third pano C, next to a crop of the feature in A.
   Also: transfer error wherever C has its own match for the same feature.
C. Floor height: triangulate floor features near each pano and compare their
   height with Matterport's floor point under the camera.

usage: python scripts/p1_checks.py data/T243_9Mjc534HGfP outputs/T243/phase1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import PRIOR, Convention, pixel_lonlat, pixel_to_ray, ray_to_pixel  # noqa: E402

rng = np.random.default_rng(3)
WINDOW_M = 0.25  # floor-height check: search window around Matterport's floor point
FONT = cv2.FONT_HERSHEY_SIMPLEX


def colour(k):
    return tuple(int(c) for c in cv2.applyColorMap(np.uint8([[(k * 37) % 256]]), cv2.COLORMAP_HSV)[0, 0])


def triangulate(cA, rA, cB, rB):
    """Midpoint triangulation. Returns points, depths along rA/rB, parallax (deg)."""
    t = cB - cA
    a, b, c = (rA * rA).sum(1), (rA * rB).sum(1), (rB * rB).sum(1)
    d, e = rA @ t, rB @ t
    den = a * c - b * b
    sA = (d * c - b * e) / den
    sB = (b * d - a * e) / den
    X = 0.5 * (cA + sA[:, None] * rA + cB + sB[:, None] * rB)
    return X, sA, sB, np.degrees(np.arccos(np.clip(b, -1, 1)))


def crop(img, x, y, half, scale=2):
    h, w = img.shape[:2]
    xs = (np.arange(int(x) - half, int(x) + half)) % w
    ys = np.clip(np.arange(int(y) - half, int(y) + half), 0, h - 1)
    c = img[np.ix_(ys, xs)].copy()
    return cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def draw_curve(img, pts, col, W, thick=3):
    for p0, p1 in zip(pts[:-1], pts[1:]):
        if abs(p0[0] - p1[0]) < W / 2:
            cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), col, thick)


def curve_points(A, B, rA_world, conv, tiltB, W, H):
    s = np.geomspace(0.3, 40, 600)
    X = A.center + s[:, None] * rA_world
    xs, ys = ray_to_pixel(X - B.center, W, H, conv, tiltB)
    return np.stack([xs, ys], 1)


def label(img, text, y=60, size=1.6):
    cv2.putText(img, text, (20, y), FONT, size, (0, 0, 0), 9)
    cv2.putText(img, text, (20, y), FONT, size, (255, 255, 255), 3)


# ---------------------------------------------------------------------------
# A. old vs new
# ---------------------------------------------------------------------------

def check_a(pairs, W, H, conv, out, n_feat=8, zoom_half=60):
    paths = []
    for A, B, m in pairs:
        imgB = cv2.imread(str(B.image))
        ok = (m[:, 1] > H * 0.3) & (m[:, 1] < H * 0.7)   # mid-latitudes: clearer zooms
        idx = rng.choice(np.where(ok)[0], min(n_feat, ok.sum()), replace=False)
        rows, zooms = [], []
        for name, cv, use_tilt in (("OLD model (earlier repo)", PRIOR, False), ("NEW model (calibrated)", conv, True)):
            img = imgB.copy()
            rA = pixel_to_ray(m[idx, 0], m[idx, 1], W, H, cv, A.tilt if use_tilt else None)
            zrow = []
            for k, i in enumerate(idx):
                pts = curve_points(A, B, rA[k], cv, B.tilt if use_tilt else None, W, H)
                draw_curve(img, pts, colour(k), W)
                cv2.circle(img, (int(m[i, 2]), int(m[i, 3])), 16, colour(k), 4)
                z = imgB.copy()
                draw_curve(z, pts, colour(k), W, thick=1)
                cv2.drawMarker(z, (int(m[i, 2]), int(m[i, 3])), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
                zc = crop(z, m[i, 2], m[i, 3], zoom_half, scale=2)
                cv2.rectangle(zc, (0, 0), (zc.shape[1] - 1, zc.shape[0] - 1), colour(k), 6)
                zrow.append(zc)
            label(img, f"{name}: B = #{B.index} {B.room}; curves of A = #{A.index} {A.room}'s features")
            rows.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            zs = np.hstack(zrow)
            zs = cv2.resize(zs, (rows[-1].shape[1], int(zs.shape[0] * rows[-1].shape[1] / zs.shape[1])))
            label(zs, f"{name}: 2x zooms around the matched point (x). Curve must pass through the same physical point.", 40, 0.8)
            zooms.append(zs)
        sheet = np.vstack([rows[0], zooms[0], rows[1], zooms[1]])
        p = out / f"A_old_vs_new_{A.index:03d}_{B.index:03d}.jpg"
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------
# B. three-pano transfer
# ---------------------------------------------------------------------------

def match_lookup(verified, ids, a, b):
    """Matches of pano a -> b as (xa, ya, xb, yb), whichever way they were stored."""
    k1, k2 = f"{a}__{b}", f"{b}__{a}"
    if k1 in verified:
        return verified[k1]
    if k2 in verified:
        m = verified[k2]
        return m[:, [2, 3, 0, 1]]
    return None


def transfer(A, B, C, mAB, W, H, conv):
    rA = pixel_to_ray(mAB[:, 0], mAB[:, 1], W, H, conv, A.tilt)
    rB = pixel_to_ray(mAB[:, 2], mAB[:, 3], W, H, conv, B.tilt)
    X, sA, sB, par = triangulate(A.center, rA, B.center, rB)
    good = (sA > 0.3) & (sB > 0.3) & (sA < 10) & (par > 4)
    xc, yc = ray_to_pixel(X - C.center, W, H, conv, C.tilt)
    return X, np.stack([xc, yc], 1), good


def tracks(A, B, C, verified, ids, W, H, conv):
    """Features of A matched in both B and C. Returns A-B matches, predicted
    C positions, C's own matched positions, parallax, validity mask."""
    mAB = match_lookup(verified, ids, A.sweep_id, B.sweep_id)
    mAC = match_lookup(verified, ids, A.sweep_id, C.sweep_id)
    if mAB is None or mAC is None:
        return None
    keyAC = {(round(float(x), 1), round(float(y), 1)): j for j, (x, y) in enumerate(mAC[:, :2])}
    ia, ic = [], []
    for j, (x, y) in enumerate(mAB[:, :2]):
        k = keyAC.get((round(float(x), 1), round(float(y), 1)))
        if k is not None:
            ia.append(j)
            ic.append(k)
    if not ia:
        return None
    m = mAB[ia]
    rA = pixel_to_ray(m[:, 0], m[:, 1], W, H, conv, A.tilt)
    rB = pixel_to_ray(m[:, 2], m[:, 3], W, H, conv, B.tilt)
    X, sA, sB, par = triangulate(A.center, rA, B.center, rB)
    xc, yc = ray_to_pixel(X - C.center, W, H, conv, C.tilt)
    good = (sA > 0.3) & (sB > 0.3) & (sA < 10)
    return m, np.stack([xc, yc], 1), mAC[ic, 2:], par, good


def px_dist(p, q, W):
    dx = (p[:, 0] - q[:, 0] + W / 2) % W - W / 2
    return np.hypot(dx, p[:, 1] - q[:, 1])


def transfer_errors(cap, verified, W, H, conv):
    """Transfer error for every (A, B, C) neighbour triple, with parallax."""
    ids = cap.by_id()
    errs, pars = [], []
    for A in cap.panos:
        nb = [n for n in A.neighbors if n in ids]
        for b in nb:
            for c in nb:
                if c == b:
                    continue
                t = tracks(A, ids[b], ids[c], verified, ids, W, H, conv)
                if t is None:
                    continue
                m, pc, mc, par, good = t
                errs.append(px_dist(pc[good], mc[good], W))
                pars.append(par[good])
    return np.concatenate(errs), np.concatenate(pars)


SKIP_ROOMS = ("Balcony", "Patio", "Staircase", "Garage", "UNLABELLED")


def check_b(cap, verified, W, H, conv, out, n_triplets=3, n_feat=10, half=50):
    """Triples inside one room (no stone/glass/stairs), features C also matched."""
    ids = cap.by_id()
    cands = []
    for A in cap.panos:
        if A.room.startswith(SKIP_ROOMS):
            continue
        nb = [ids[n] for n in A.neighbors if n in ids and ids[n].room == A.room]
        for B in nb:
            for C in nb:
                if B is C:
                    continue
                t = tracks(A, B, C, verified, ids, W, H, conv)
                if t is None:
                    continue
                m, pc, mc, par, good = t
                ok = good & (par > 10) & (m[:, 1] > H * 0.25) & (m[:, 1] < H * 0.75)
                if ok.sum() >= n_feat:
                    cands.append((ok.sum(), A, B, C, t, ok))
    cands.sort(key=lambda r: -r[0])
    chosen, rooms = [], set()
    for row in cands:
        if row[1].room not in rooms:
            chosen.append(row)
            rooms.add(row[1].room)
        if len(chosen) == n_triplets:
            break
    paths = []
    for _, A, B, C, (m, pc, mc, par, good), ok in chosen:
        cand = np.where(ok)[0]
        # spread the shown features across the panorama
        cand = cand[np.argsort(m[cand, 0])]
        idx = cand[np.linspace(0, len(cand) - 1, min(n_feat, len(cand))).astype(int)]
        imgA, imgC = cv2.imread(str(A.image)), cv2.imread(str(C.image))
        fullA, fullC = imgA.copy(), imgC.copy()
        pairs = []
        for k, i in enumerate(idx):
            cv2.circle(fullA, (int(m[i, 0]), int(m[i, 1])), 18, colour(k), 5)
            cv2.circle(fullC, (int(pc[i, 0]), int(pc[i, 1])), 18, colour(k), 5)
            za = crop(imgA, m[i, 0], m[i, 1], half)
            zc = crop(imgC, pc[i, 0], pc[i, 1], half)
            cv2.drawMarker(za, (half * 2, half * 2), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
            cv2.drawMarker(zc, (half * 2, half * 2), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
            dx = (mc[i, 0] - pc[i, 0] + W / 2) % W - W / 2
            gx, gy = int(half * 2 + 2 * dx), int(half * 2 + 2 * (mc[i, 1] - pc[i, 1]))
            cv2.drawMarker(zc, (gx, gy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
            e = float(px_dist(pc[i:i + 1], mc[i:i + 1], W)[0])
            cv2.putText(zc, f"{e:.1f}px", (6, zc.shape[0] - 10), FONT, 0.7, (0, 0, 0), 4)
            cv2.putText(zc, f"{e:.1f}px", (6, zc.shape[0] - 10), FONT, 0.7, (255, 255, 255), 2)
            for z in (za, zc):
                cv2.rectangle(z, (0, 0), (z.shape[1] - 1, z.shape[0] - 1), colour(k), 6)
            pairs.append(np.vstack([za, zc]))
        label(fullA, f"A = #{A.index} {A.room}: features (triangulated with B = #{B.index})")
        label(fullC, f"C = #{C.index} {C.room}: PREDICTED positions of the same features (from A+B only)")
        top = cv2.resize(np.vstack([fullA, fullC]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        strip = np.hstack(pairs)
        strip = cv2.resize(strip, (top.shape[1], int(strip.shape[0] * top.shape[1] / strip.shape[1])))
        label(strip, "Top: feature in A. Bottom: red + = predicted in C, green x = C's own detection.", 35, 0.75)
        p = out / f"B_three_pano_{A.index:03d}_{B.index:03d}_{C.index:03d}.jpg"
        cv2.imwrite(str(p), np.vstack([top, strip]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------
# C. floor height
# ---------------------------------------------------------------------------

def check_c(cap, verified, W, H, conv, out):
    ids = cap.by_id()
    per = {p.sweep_id: [] for p in cap.panos}
    for k, m in verified.items():
        a, b = k.split("__")
        for A, B, mm in ((ids[a], ids[b], m), (ids[b], ids[a], m[:, [2, 3, 0, 1]])):
            _, lat = pixel_lonlat(mm[:, 0], mm[:, 1], W, H)
            rA = pixel_to_ray(mm[:, 0], mm[:, 1], W, H, conv, A.tilt)
            rB = pixel_to_ray(mm[:, 2], mm[:, 3], W, H, conv, B.tilt)
            X, sA, sB, par = triangulate(A.center, rA, B.center, rB)
            horiz = np.hypot(*(X[:, :2] - A.center[:2]).T)
            sel = (np.degrees(lat) < -30) & (sA > 0) & (sB > 0) & (par > 8) & (horiz < 2.5)
            per[A.sweep_id].extend(X[sel, 2].tolist())
    # consensus floor level per storey: median Matterport floor point of non-stair panos
    level = {}
    for fs in {p.floor_seq for p in cap.panos}:
        zs = [p.floor_point[2] for p in cap.panos if p.floor_seq == fs and not p.room.startswith("Staircase")]
        level[fs] = float(np.median(zs))
    rows = []
    for p in cap.panos:
        z = np.array(per[p.sweep_id])
        # Search only within +-25 cm of Matterport's floor point: excludes
        # counters (~0.87 m up) and most reflections in glossy tiles. Inside
        # the window the floor is the densest 2 cm band.
        z = z[np.abs(z - p.floor_point[2]) < WINDOW_M]
        if len(z) < 10:
            continue
        centres = np.arange(p.floor_point[2] - WINDOW_M, p.floor_point[2] + WINDOW_M, 0.0025)
        counts = np.array([(np.abs(z - c) < 0.01).sum() for c in centres])
        near = z[np.abs(z - centres[counts.argmax()]) < 0.01]
        if len(near) < 8:
            continue
        floor_z = float(np.median(near))
        rows.append({"index": p.index, "room": p.room, "floor": p.floor_seq, "n": int(len(near)),
                     "triangulated_floor_z": round(floor_z, 4), "matterport_floor_z": round(float(p.floor_point[2]), 4),
                     "storey_level_z": round(level[p.floor_seq], 4),
                     "diff_cm": round(100 * (floor_z - p.floor_point[2]), 2),
                     "diff_vs_storey_cm": round(100 * (floor_z - level[p.floor_seq]), 2),
                     "stairs": p.room.startswith("Staircase")})
    rows_ns = [r for r in rows if not r["stairs"]]
    d = np.array([r["diff_cm"] for r in rows_ns])
    summary = {"panos_checked": len(rows_ns), "stairs_excluded": len(rows) - len(rows_ns), "of": len(cap.panos),
               "diff_cm_median": float(np.median(d)), "abs_diff_cm_median": float(np.median(np.abs(d))),
               "abs_diff_cm_p90": float(np.percentile(np.abs(d), 90)), "abs_diff_cm_max": float(np.abs(d).max()),
               "within_1cm": float((np.abs(d) < 1).mean()), "within_2cm": float((np.abs(d) < 2).mean()),
               "outliers_gt_5cm": [r for r in rows_ns if abs(r["diff_cm"]) > 5]}
    rows = rows_ns
    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    order = np.argsort([r["index"] for r in rows])
    ax.bar([rows[i]["index"] for i in order], [rows[i]["diff_cm"] for i in order],
           color=["#3b7dd8" if rows[i]["floor"] == 0 else "#d8833b" for i in order])
    ax.axhline(0, color="black", lw=0.8)
    for y in (-2, 2):
        ax.axhline(y, color="grey", lw=0.6, ls="--")
    ax.set_xlabel("pano index (blue = floor 1, orange = floor 2)")
    ax.set_ylabel("triangulated floor − Matterport floor (cm)")
    ax.set_title(f"Floor height (stairs excluded, ±25 cm window): median |diff| "
                 f"{summary['abs_diff_cm_median']:.1f} cm, {100 * summary['within_2cm']:.0f}% within 2 cm (dashed)")
    fig.tight_layout()
    p = out / "C_floor_height.png"
    fig.savefig(p)
    return summary, rows, str(p)


def main(capture_dir, out_dir):
    cap = load_capture(capture_dir)
    ids = cap.by_id()
    base = Path(out_dir)
    out = base / "checks"
    out.mkdir(exist_ok=True)
    cal = json.loads((base / "calibration.json").read_text())
    conv = Convention(**cal["calibrated"]["convention"])
    v = np.load(base / "verified.npz")
    verified = {k: v[k] for k in v.files}
    W, H = 4096, 2048

    by_index = {p.index: p for p in cap.panos}
    a_pairs = []
    for ia, ib in ((3, 2), (19, 26)):
        A, B = by_index[ia], by_index[ib]
        a_pairs.append((A, B, match_lookup(verified, ids, A.sweep_id, B.sweep_id)))
    report = {"A_images": check_a(a_pairs, W, H, conv, out)}
    report["B_images"] = check_b(cap, verified, W, H, conv, out)
    te, par = transfer_errors(cap, verified, W, H, conv)
    report["B_transfer_error_px"] = {}
    for lo, hi in ((2, 5), (5, 10), (10, 20), (20, 180)):
        s = (par >= lo) & (par < hi)
        e = te[s]
        report["B_transfer_error_px"][f"parallax {lo}-{hi} deg"] = {
            "n": int(s.sum()), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "frac_lt_2px": float((e < 2).mean()), "frac_lt_5px": float((e < 5).mean())}
    summary, rows, plot = check_c(cap, verified, W, H, conv, out)
    report["C_floor_height"] = summary
    report["C_plot"] = plot
    report["C_per_pano"] = rows
    (out / "checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "C_per_pano"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
