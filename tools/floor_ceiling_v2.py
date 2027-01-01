"""Floor / ceiling pixels, v2: orientation + height consistency + connectivity + cleanup (no semantics).

Floor   : looks down, normal within ANG of up, depth within TOL of the floor-plane depth (camera height
          from Matterport's floor point), connected to the floor right under the camera, no blown-out
          pixels, pieces < MIN_PIX removed, margins eroded.
Ceiling : looks up, normal within ANG of down, implied height (depth x ray z) near one of the pano's
          ceiling levels (peaks of the implied-height histogram), pieces < MIN_PIX removed.
v1 (orientation only) is reported for comparison.
Truth (raycasts, evaluation only): floor = hit within 3 cm of the floor height; ceiling = up-looking hit
within 3 cm of a ceiling level found from the raycast heights themselves.

usage: python tools/floor_ceiling_v2.py data/T243_9Mjc534HGfP outputs/T243 runs/A/raycast runs/A/analysis imgs/T243
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

ANG, TOL, MIN_PIX, ERODE = 20.0, 0.06, 0.002, 2


def normals(D, rays, step=3):
    X = D[..., None] * rays
    du = np.roll(X, -step, axis=1) - np.roll(X, step, axis=1)
    dv = np.zeros_like(X); dv[step:-step] = X[2 * step:] - X[:-2 * step]
    n = np.cross(du, dv); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return n * -np.sign((n * rays).sum(-1, keepdims=True))


def components(mask, keep_fn):
    """Label with horizontal wrap-around; keep components for which keep_fn(component mask) is True."""
    h, w = mask.shape
    big = np.hstack([mask, mask[:, :w // 4]])
    lab, n = label(big, structure=np.ones((3, 3)))
    # merge labels across the seam
    a, b = lab[:, :w // 4], lab[:, w:w + w // 4]
    remap = np.arange(n + 1)
    for x, y in set(zip(b[(a > 0) & (b > 0)].tolist(), a[(a > 0) & (b > 0)].tolist())):
        remap[remap == x] = remap[y]
    lab = remap[lab][:, :w]
    out = np.zeros_like(mask)
    for k in np.unique(lab[lab > 0]):
        m = lab == k
        if keep_fn(m):
            out |= m
    return out


def peaks(values, lo, hi, step=0.02, min_frac=0.05):
    if len(values) < 100:
        return []
    hist, edges = np.histogram(values, bins=np.arange(lo, hi, step))
    hs = np.convolve(hist, [1, 2, 1], "same")
    pk = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hist[i - 1:i + 2].sum() > min_frac * len(values)]
    return [float((edges[i] + edges[i + 1]) / 2) for i in pk]


def classify(p, D, valid, rays, img):
    h, w = D.shape
    n = normals(D, rays)
    lat = (0.5 - (np.arange(h)[:, None] + 0.5) / h) * 180 * np.ones((1, w))
    cz = np.cos(np.radians(ANG))
    bright = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 245
    hcam = p.center[2] - p.floor_point[2]
    v1_floor = (lat < -5) & (n[..., 2] > cz) & (lat > P2.NADIR_DEG)
    v1_ceil = (lat > 5) & (n[..., 2] < -cz)
    # floor v2
    rz = rays[..., 2]
    dplane = np.where(rz < -0.02, hcam / np.maximum(-rz, 1e-6), np.inf)
    cand = (lat < -3) & (lat > P2.NADIR_DEG) & (n[..., 2] > cz) & valid & ~bright & (np.abs(D / dplane - 1) < TOL)
    seed = (lat > P2.NADIR_DEG) & (lat < P2.NADIR_DEG + 6)
    floor = components(cand, lambda m: (m & seed).any() and m.mean() > MIN_PIX)
    floor = cv2.erode(floor.astype(np.uint8), np.ones((2 * ERODE + 1, 2 * ERODE + 1), np.uint8)) > 0
    # ceiling v2: implied height above the camera = D * ray z
    hz = D * rz
    cc = (lat > 3) & (n[..., 2] < -cz) & valid & ~bright
    levels = peaks(hz[cc], 0.3, 4.0)
    ceil = np.zeros_like(cc)
    for L in levels:
        ceil |= cc & (np.abs(hz / L - 1) < TOL)
    ceil = components(ceil, lambda m: m.mean() > MIN_PIX)
    ceil = cv2.erode(ceil.astype(np.uint8), np.ones((2 * ERODE + 1, 2 * ERODE + 1), np.uint8)) > 0
    return dict(v1_floor=v1_floor, v1_ceil=v1_ceil, floor=floor, ceil=ceil, levels=[round(L + hcam, 2) for L in levels], lat=lat)


def main(cap_dir, out_root, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    res, tiles = {}, []
    tot = {k: np.zeros(3, int) for k in ("v1_floor", "floor", "v1_ceil", "ceil")}
    for f in sorted(Path(rc_dir).glob("*.npz"), key=lambda f: next(q.index for q in cap.panos if q.sweep_id == f.stem)):
        p = next(q for q in cap.panos if q.sweep_id == f.stem)
        if p.sweep_id not in scj["params"]:
            continue
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        h, w = D.shape
        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
        c = classify(p, D, valid, rays, img)
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1); r = v / dr[:, None]
        x, y = ray_to_pixel(r, w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        inside = c["lat"][yi, xi] > P2.NADIR_DEG
        t_floor = np.abs(hits[:, 2] - p.floor_point[2]) < 0.03
        up = r[:, 2] > 0.1
        rc_levels = peaks(hits[up, 2] - p.floor_point[2], 1.5, 6.0, min_frac=0.08)
        t_ceil = up & np.any([np.abs(hits[:, 2] - p.floor_point[2] - L) < 0.03 for L in rc_levels], axis=0) if rc_levels else np.zeros(len(hits), bool)
        row = {"room": p.room, "ceiling_levels_ours_m": c["levels"], "ceiling_levels_raycast_m": [round(L, 2) for L in rc_levels]}
        for k, t in (("v1_floor", t_floor), ("floor", t_floor), ("v1_ceil", t_ceil), ("ceil", t_ceil)):
            pr = c[k][yi, xi] & inside
            tp, fp, fn = int((pr & t).sum()), int((pr & ~t).sum()), int((~pr & t & inside).sum())
            tot[k] += (tp, fp, fn)
            row[k] = {"precision": round(100 * tp / max(tp + fp, 1), 1), "recall": round(100 * tp / max(tp + fn, 1), 1)}
        res[f"#{p.index}"] = row
        # overlay tile: green floor ok, red floor wrong, blue ceiling ok, magenta ceiling wrong
        ov = img.copy(); ov[c["floor"]] = (60, 200, 60); ov[c["ceil"]] = (230, 150, 40)
        bad_f = np.zeros((h, w), bool); bad_f[yi[c["floor"][yi, xi] & ~t_floor & inside], xi[c["floor"][yi, xi] & ~t_floor & inside]] = True
        bad_c = np.zeros((h, w), bool); bad_c[yi[c["ceil"][yi, xi] & ~t_ceil], xi[c["ceil"][yi, xi] & ~t_ceil]] = True
        ov[cv2.dilate(bad_f.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
        ov[cv2.dilate(bad_c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 0, 255)
        t_ = cv2.resize(cv2.addWeighted(img, 0.4, ov, 0.6, 0), (960, 480))
        cv2.rectangle(t_, (0, 0), (960, 30), (0, 0, 0), -1)
        cv2.putText(t_, f"#{p.index} {p.room}: floor P/R {row['floor']['precision']:.0f}/{row['floor']['recall']:.0f}  ceiling P/R "
                        f"{row['ceil']['precision']:.0f}/{row['ceil']['recall']:.0f}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(t_)
        print(f"#{p.index:2d} {p.room:20s} floor v1 {row['v1_floor']} v2 {row['floor']} | ceil v1 {row['v1_ceil']} v2 {row['ceil']} "
              f"| levels ours {c['levels']} raycast {row['ceiling_levels_raycast_m']}", flush=True)
    res["_total"] = {k: {"precision": round(100 * v[0] / max(v[0] + v[1], 1), 1), "recall": round(100 * v[0] / max(v[0] + v[2], 1), 1)} for k, v in tot.items()}
    print("TOTAL", res["_total"])
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / "floor_ceiling_v2.json").write_text(json.dumps(res, indent=1))
    for i in range(0, len(tiles), 8):
        g = tiles[i:i + 8]
        while len(g) % 2: g.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(Path(img_dir) / f"7_floor_ceiling_v2_{i // 8 + 1}.jpg"), np.vstack([np.hstack(g[j:j + 2]) for j in range(0, len(g), 2)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    main(*sys.argv[1:6])
