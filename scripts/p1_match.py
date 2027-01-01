"""Phase 1: match features between walk-graph neighbours of one capture.

Each pano is cut into 12 perspective views (8 at the horizon, 4 looking 45deg
down). SuperPoint keypoints are matched with LightGlue between view pairs whose
yaw differs by <= 90deg. Matches are stored as equirect pixel coordinates, so
they don't depend on the pixel->ray convention being calibrated afterwards.

usage: python scripts/p1_match.py data/T243_9Mjc534HGfP outputs/T243/phase1
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import pixel_lonlat, render_view, view_rays  # noqa: E402

VIEWS = [(y, 0.0) for y in range(0, 360, 45)] + [(y, -45.0) for y in range(0, 360, 90)]
FOV, SIZE = 90.0, 1024
NADIR_MASK_DEG = -65.0  # tripod / blurred area below this latitude


def view_to_equirect(kp: np.ndarray, ex: np.ndarray, ey: np.ndarray) -> np.ndarray:
    """Sub-pixel view keypoints -> equirect (x, y), bilinear on the lookup
    tables. Assumes the view does not straddle the 0/360 seam in x, which
    holds except within a pixel of it (those few points are dropped)."""
    if not len(kp):
        return np.zeros((0, 2), np.float32)
    mx, my = kp[:, :1], kp[:, 1:]
    x = cv2.remap(ex, mx, my, cv2.INTER_LINEAR)[:, 0]
    y = cv2.remap(ey, mx, my, cv2.INTER_LINEAR)[:, 0]
    xi = ex[np.clip(my.astype(int)[:, 0], 0, SIZE - 1), np.clip(mx.astype(int)[:, 0], 0, SIZE - 1)]
    x = np.where(np.abs(x - xi) > 2, np.nan, x)  # interpolated across the seam
    return np.stack([x, y], 1)


def yaw_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


@torch.inference_mode()
def extract(cap, extractor, dev):
    rays = [view_rays(y, p, FOV, SIZE) for y, p in VIEWS]
    feats = {}
    for pano in tqdm(cap.panos, desc="extract"):
        eq = cv2.cvtColor(cv2.imread(str(pano.image)), cv2.COLOR_BGR2GRAY)
        h, w = eq.shape
        per_view = []
        for r in rays:
            img, ex, ey = render_view(eq, r)
            t = torch.from_numpy(img).float()[None, None].to(dev) / 255.0
            f = extractor.extract(t)
            kp = f["keypoints"][0].cpu().numpy().astype(np.float32)
            exy = view_to_equirect(kp, ex, ey)
            _, lat = pixel_lonlat(exy[:, 0], exy[:, 1], w, h)
            keep = (np.degrees(lat) > NADIR_MASK_DEG) & np.isfinite(exy[:, 0])
            km = torch.from_numpy(keep).to(dev)
            f = {k: (v if k == "image_size" else v[:, km]) for k, v in f.items()}
            per_view.append((f, exy[keep]))
        feats[pano.sweep_id] = (per_view, (w, h))
    return feats


@torch.inference_mode()
def match_pair(fa, fb, matcher):
    out = []
    for i, (va, ea) in enumerate(fa):
        for j, (vb, eb) in enumerate(fb):
            if yaw_gap(VIEWS[i][0], VIEWS[j][0]) > 90 or len(ea) < 8 or len(eb) < 8:
                continue
            m = matcher({"image0": va, "image1": vb})["matches"][0].cpu().numpy()
            if len(m):
                out.append(np.hstack([ea[m[:, 0]], eb[m[:, 1]]]))
    if not out:
        return np.zeros((0, 4), np.float32)
    allm = np.vstack(out)
    # overlapping views give duplicates: keep one per (rounded) pixel pair
    _, u = np.unique(np.round(allm).astype(np.int32), axis=0, return_index=True)
    return allm[np.sort(u)].astype(np.float32)


def main(capture_dir: str, out_dir: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = load_capture(capture_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extractor = SuperPoint(max_num_keypoints=2048).eval().to(dev)
    matcher = LightGlue(features="superpoint").eval().to(dev)
    feats = extract(cap, extractor, dev)
    pairs = cap.neighbor_pairs()
    store = {}
    for a, b in tqdm(pairs, desc="match"):
        store[f"{a}__{b}"] = match_pair(feats[a][0], feats[b][0], matcher)
    w, h = next(iter(feats.values()))[1]
    np.savez_compressed(out / "matches.npz", width=w, height=h, **store)
    n = [len(v) for v in store.values()]
    print(f"{len(pairs)} pairs, matches/pair median {int(np.median(n))}, min {min(n)}, total {sum(n)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
