"""Phase 1: calibrate the pixel->ray model against Matterport positions,
measure per-pano pose consistency, and draw review overlays.

1. Verify matches per neighbour pair with a metadata-free relative-pose RANSAC
   (spherical 8-point), which removes mismatches on repeated patterns/glass.
2. Compare candidate ray models on the verified matches: for a neighbour pair
   (A, B) a correct model puts each matched ray pair in the epipolar plane
   through the known baseline cB - cA.
3. Fine-tune lon0 / lat0.
4. Fit a small extra rotation per pano: its size measures how consistent the
   Matterport poses + ray model are.
5. Draw overlays: neighbour cameras (o) and floor points (+) in A; epipolar
   curves of A's features in B.

usage: python scripts/p1_calibrate.py data/T243_9Mjc534HGfP outputs/T243/phase1
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import MIRRORED, PRIOR, Convention, pixel_to_ray, ray_to_pixel  # noqa: E402

rng = np.random.default_rng(0)
VERIFY_THR_DEG = 0.25
MIN_VERIFIED = 30
FIT_PER_PAIR = 300


# ---------------------------------------------------------------------------
# 1. metadata-free verification
# ---------------------------------------------------------------------------

def _essentials(a, b):
    """Batched spherical 8-point: a, b (K, 8, 3) -> E (K, 3, 3)."""
    A = np.einsum("kni,knj->knij", b, a).reshape(a.shape[0], a.shape[1], 9)
    E = np.linalg.svd(A)[2][:, -1].reshape(-1, 3, 3)
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def _epi_err(E, a, b):
    """Angle of b from the epipolar plane E a. E (K,3,3), a/b (N,3) -> (K,N)."""
    n = np.einsum("kij,nj->kni", E, a)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return np.abs(np.arcsin(np.clip(np.einsum("kni,ni->kn", n, b), -1, 1)))


def verify(ra, rb, thr=np.radians(VERIFY_THR_DEG), iters=1000, chunk=250):
    best = None
    for _ in range(iters // chunk):
        s = np.stack([rng.choice(len(ra), 8, replace=False) for _ in range(chunk)])
        inl = _epi_err(_essentials(ra[s], rb[s]), ra, rb) < thr
        k = inl.sum(1).argmax()
        if best is None or inl[k].sum() > best.sum():
            best = inl[k]
    for _ in range(2):
        best = _epi_err(_essentials(ra[best][None], rb[best][None]), ra, rb)[0] < thr
    return best


def load_verified(cap, out: Path):
    cache = out / "verified.npz"
    z = np.load(out / "matches.npz")
    W, H = int(z["width"]), int(z["height"])
    if cache.exists():
        v = np.load(cache)
        return {k: v[k] for k in v.files}, W, H, len([k for k in z.files if "__" in k])
    verified = {}
    for k in z.files:
        if "__" not in k or len(z[k]) < MIN_VERIFIED:
            continue
        m = z[k]
        ra = pixel_to_ray(m[:, 0], m[:, 1], W, H, MIRRORED)
        rb = pixel_to_ray(m[:, 2], m[:, 3], W, H, MIRRORED)
        inl = verify(ra, rb)
        if inl.sum() >= MIN_VERIFIED:
            verified[k] = m[inl]
    np.savez_compressed(cache, **verified)
    return verified, W, H, len([k for k in z.files if "__" in k])


# ---------------------------------------------------------------------------
# 2-4. model evaluation and fitting
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Pair:
    a: object
    b: object
    m: np.ndarray


def epipolar(rA, rB, cA, cB):
    n = np.cross(cB - cA, rA)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return np.arcsin(np.clip((n * rB).sum(1), -1, 1))


def pair_errors(pairs, W, H, conv, use_tilt=True, extra=None):
    """Per-pair epipolar errors in pixels. `extra`: sweep_id -> 3x3 applied after tilt."""
    px = W / 360.0
    out = []
    for p in pairs:
        ta = p.a.tilt if use_tilt else None
        tb = p.b.tilt if use_tilt else None
        rA = pixel_to_ray(p.m[:, 0], p.m[:, 1], W, H, conv, ta)
        rB = pixel_to_ray(p.m[:, 2], p.m[:, 3], W, H, conv, tb)
        if extra is not None:
            rA, rB = rA @ extra[p.a.sweep_id].T, rB @ extra[p.b.sweep_id].T
        out.append(np.abs(np.degrees(epipolar(rA, rB, p.a.center, p.b.center))) * px)
    return out


def stats(errs):
    e = np.concatenate(errs)
    pm = np.array([np.median(x) for x in errs])
    return {"median_px": float(np.median(e)), "p90_px": float(np.percentile(e, 90)),
            "frac_lt_1px": float((e < 1).mean()), "frac_lt_3px": float((e < 3).mean()),
            "pair_median_px": {"median": float(np.median(pm)), "p90": float(np.percentile(pm, 90)),
                               "max": float(pm.max())}}


def refine_lon_lat(pairs, W, H, conv):
    sub = [Pair(p.a, p.b, p.m[rng.choice(len(p.m), min(FIT_PER_PAIR, len(p.m)), replace=False)]) for p in pairs]

    def f(x):
        c = Convention(conv.lon_sign, x[0], x[1])
        return np.concatenate(pair_errors(sub, W, H, c))
    r = least_squares(f, [conv.lon0_deg, conv.lat0_deg], loss="cauchy", f_scale=1.0, diff_step=1e-5)
    return Convention(conv.lon_sign, float(r.x[0]), float(r.x[1]))


def per_pano_rotations(cap, pairs, W, H, conv):
    """Small extra world-frame rotation per pano that best explains its
    verified matches, given positions. ~0 for consistent poses + model."""
    order = [p.sweep_id for p in cap.panos]
    col = {s: i for i, s in enumerate(order)}
    rays = []
    for p in pairs:
        m = p.m[rng.choice(len(p.m), min(FIT_PER_PAIR, len(p.m)), replace=False)]
        rays.append((col[p.a.sweep_id], col[p.b.sweep_id], p.a.center, p.b.center,
                     pixel_to_ray(m[:, 0], m[:, 1], W, H, conv, p.a.tilt),
                     pixel_to_ray(m[:, 2], m[:, 3], W, H, conv, p.b.tilt)))
    nres = sum(len(r[4]) for r in rays)
    npar = 3 * len(order)

    def f(x):
        R = Rotation.from_rotvec(x.reshape(-1, 3)).as_matrix()
        res = [epipolar(rA @ R[i].T, rB @ R[j].T, cA, cB) for i, j, cA, cB, rA, rB in rays]
        return np.concatenate(res + [1e-3 * x])

    S = lil_matrix((nres + npar, npar), dtype=int)
    r0 = 0
    for i, j, *_, rA, _rB in rays:
        S[r0:r0 + len(rA), 3 * i:3 * i + 3] = 1
        S[r0:r0 + len(rA), 3 * j:3 * j + 3] = 1
        r0 += len(rA)
    for k in range(npar):
        S[nres + k, k] = 1
    r = least_squares(f, np.zeros(npar), jac_sparsity=S, loss="cauchy",
                      f_scale=np.radians(0.1), x_scale=np.radians(0.2))
    return {s: r.x[3 * col[s]:3 * col[s] + 3] for s in order}


# ---------------------------------------------------------------------------
# 5. overlays
# ---------------------------------------------------------------------------

def draw_overlays(cap, pairs, W, H, conv, out_dir, n_panos=4, scale=0.5):
    ids = cap.by_id()
    by_a = {}
    for p in pairs:
        by_a.setdefault(p.a.sweep_id, []).append(p)
    chosen, seen = [], set()
    for pano in sorted(cap.panos, key=lambda q: -len(by_a.get(q.sweep_id, []))):
        key = (pano.floor_seq, pano.room)
        if pano.sweep_id in by_a and key not in seen:
            chosen.append(pano)
            seen.add(key)
        if len(chosen) == n_panos:
            break
    paths = []
    for A in chosen:
        imgA = cv2.imread(str(A.image))
        for nid in A.neighbors:
            if nid not in ids:
                continue
            N = ids[nid]
            for pt, mark in ((N.center, "o"), (N.floor_point, "+")):
                x, y = ray_to_pixel((pt - A.center)[None], W, H, conv, A.tilt)
                x, y = int(x[0]), int(y[0])
                if mark == "o":
                    cv2.circle(imgA, (x, y), 16, (0, 0, 255), 5)
                else:
                    cv2.drawMarker(imgA, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 40, 6)
            cv2.putText(imgA, f"#{N.index} {N.room} {np.linalg.norm(N.center - A.center):.1f}m",
                        (x + 20, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 4)
        p = max(by_a[A.sweep_id], key=lambda q: len(q.m))
        B, m = p.b, p.m
        rA = pixel_to_ray(m[:, 0], m[:, 1], W, H, conv, A.tilt)
        imgB = cv2.imread(str(B.image))
        pick = rng.choice(len(m), min(16, len(m)), replace=False)
        for k, i in enumerate(pick):
            colr = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[k * 16]]), cv2.COLORMAP_HSV)[0, 0])
            s = np.geomspace(0.3, 40, 400)
            X = A.center + s[:, None] * rA[i]
            xs, ys = ray_to_pixel(X - B.center, W, H, conv, B.tilt)
            pts = np.stack([xs, ys], 1)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                if abs(p0[0] - p1[0]) < W / 2:
                    cv2.line(imgB, tuple(p0.astype(int)), tuple(p1.astype(int)), colr, 3)
            cv2.circle(imgB, (int(m[i, 2]), int(m[i, 3])), 14, colr, 4)
            cv2.circle(imgA, (int(m[i, 0]), int(m[i, 1])), 14, colr, 4)
        sheet = cv2.resize(np.vstack([imgA, imgB]), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.putText(sheet, f"A: #{A.index} {A.room} (floor {A.floor_seq})  o = neighbour camera, + = its floor point",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.putText(sheet, f"B: #{B.index} {B.room}  - curves: where A's circled features must lie in B",
                    (20, sheet.shape[0] // 2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        path = Path(out_dir) / f"overlay_{A.index:03d}_{B.index:03d}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(str(path))
    return paths


def main(capture_dir, out_dir):
    cap = load_capture(capture_dir)
    ids = cap.by_id()
    out = Path(out_dir)
    for old in out.glob("overlay_*.jpg"):
        old.unlink()
    verified, W, H, n_pairs = load_verified(cap, out)
    pairs = [Pair(ids[k.split("__")[0]], ids[k.split("__")[1]], m) for k, m in verified.items()]
    report = {"capture": cap.name, "pairs": n_pairs, "verified_pairs": len(pairs),
              "verified_matches": int(sum(len(p.m) for p in pairs))}

    report["candidates"] = {
        "prior (lon_sign +1, no tilt)": stats(pair_errors(pairs, W, H, PRIOR, use_tilt=False)),
        "mirrored, no tilt": stats(pair_errors(pairs, W, H, MIRRORED, use_tilt=False)),
        "mirrored + quaternion tilt": stats(pair_errors(pairs, W, H, MIRRORED, use_tilt=True)),
    }
    conv = refine_lon_lat(pairs, W, H, MIRRORED)
    report["calibrated"] = {"convention": conv.as_dict(), **stats(pair_errors(pairs, W, H, conv))}

    rot = per_pano_rotations(cap, pairs, W, H, conv)
    mats = {k: Rotation.from_rotvec(v).as_matrix() for k, v in rot.items()}
    deg = {k: np.degrees(v) for k, v in rot.items()}
    yaw = np.array([abs(v[2]) for v in deg.values()])
    tilt = np.array([np.hypot(v[0], v[1]) for v in deg.values()])
    report["per_pano_correction_deg"] = {
        "yaw_median": float(np.median(yaw)), "yaw_p90": float(np.percentile(yaw, 90)), "yaw_max": float(yaw.max()),
        "tilt_median": float(np.median(tilt)), "tilt_p90": float(np.percentile(tilt, 90)), "tilt_max": float(tilt.max()),
        "largest": [{"index": ids[k].index, "room": ids[k].room, "floor": ids[k].floor_seq,
                     "yaw": round(float(v[2]), 3), "tilt": round(float(np.hypot(v[0], v[1])), 3)}
                    for k, v in sorted(deg.items(), key=lambda kv: -np.linalg.norm(kv[1]))[:8]],
    }
    report["after_per_pano_correction"] = stats(pair_errors(pairs, W, H, conv, extra=mats))

    errs = pair_errors(pairs, W, H, conv)
    worst = sorted(zip(pairs, errs), key=lambda t: -np.median(t[1]))[:8]
    report["worst_pairs"] = [{"a": p.a.index, "b": p.b.index, "rooms": f"{p.a.room} / {p.b.room}",
                              "dist_m": round(float(np.linalg.norm(p.b.center - p.a.center)), 2),
                              "matches": len(p.m), "median_px": round(float(np.median(e)), 2)} for p, e in worst]

    report["overlays"] = draw_overlays(cap, pairs, W, H, conv, out)
    (out / "calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
