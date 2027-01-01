"""Phase 5.1: synthetic re-scans. Split one capture into two pano sets A and B,
move B into its own frame with a known transform, and lay out capture and
output folders so each half can be processed on its own by the Phase 2 scripts.

Splits (panos ranked along the building's long axis, r in [0, 1]):
  interleaved   A = even capture index, B = odd. Same rooms, different spots.
  area50        A only for r < 0.25, B only for r > 0.75, the middle 50 %
                of the building interleaved (shared area, different spots).
  area25        A only for r < 0.375, B only for r > 0.625, middle 25 % shared.
No pano is in both halves.

Transform of B (per seed): rotation about z, uniform 0-360 deg (rounded to
whole image pixels, 360/4096 deg); translation x, y uniform +-20 m, z uniform
+-0.5 m. Applied to B's positions, floor points and rotations. Ground truth
for alignment: X_A = T_true @ X_B with T_true = inverse(T_B).

Matterport equirects are rendered in their scan's heading (the ray model
applies only the tilt), so a real re-scan's images are rotated by its frame's
heading. B therefore gets copies of its images rolled by that heading
(exact, whole pixels), depth maps rolled the same way (linear interpolation
for the fractional pixel at 1920 px), and cached keypoints shifted to match.

Per half:
  data_splits/<cap>/<split>/<half>/panos.json, capture_meta.json, equirect -> original
  outputs/<cap>_splits/<split>/<half>/phase1/calibration.json (copy)
                                     /phase2/depth -> original depth maps
                                     /phase2/raw_matches.npz (this half's pairs only)
Image matches and depth maps depend only on the images, not on the frame,
and only pairs inside a half are kept, so nothing passes between halves.

usage: python scripts/p5_split.py data/T243_9Mjc534HGfP outputs/T243 [--seeds 3]
writes outputs/<cap>_splits/splits.json
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture, quat_matrix  # noqa: E402
from p2_sparse import pano_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"interleaved": None, "area50": 0.25, "area25": 0.375}


def rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def mat_quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w)
    y = (R[0, 2] - R[2, 0]) / (4 * w)
    z = (R[1, 0] - R[0, 1]) / (4 * w)
    q = np.array([x, y, z, w]) / np.linalg.norm([x, y, z, w])
    return dict(zip("xyzw", map(float, q)))


def world_to_sdk(X):
    return {"x": float(X[0]), "y": float(X[2]), "z": float(-X[1])}


def sdk_to_world(p):
    return np.array([p["x"], -p["z"], p["y"]], float)


def assign(cap, split):
    idx = [p.index for p in cap.panos]
    if split == "interleaved":
        return {i: ("A" if i % 2 == 0 else "B") for i in idx}
    c = np.array([p.center[:2] for p in cap.panos])
    axis = np.linalg.svd(c - c.mean(0))[2][0]                 # long axis of the camera layout
    t = (c - c.mean(0)) @ axis
    r = np.argsort(np.argsort(t)) / (len(t) - 1)
    lo = SPLITS[split]
    out, k = {}, 0
    for p, ri in sorted(zip(cap.panos, r), key=lambda x: x[1]):
        if ri < lo:
            out[p.index] = "A"
        elif ri > 1 - lo:
            out[p.index] = "B"
        else:
            out[p.index] = "AB"[k % 2]
            k += 1
    return out


def roll_x(a, s):
    """a(x - s) along axis 1 (wraps), linear interpolation for fractional s."""
    i = int(np.floor(s))
    f = s - i
    r0 = np.roll(a, i, axis=1).astype(np.float32)
    return r0 if f == 0 else (1 - f) * r0 + f * np.roll(a, i + 1, axis=1).astype(np.float32)


def write_half(cap, meta, records, half_dir, out_dir, src_out, T=None):
    half_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    keep = {r["sweep_id"] for r in records}
    for r in records:
        r = json.loads(json.dumps(r))
        r["neighbors"] = [n for n in r["neighbors"] if n in keep]
        if T is not None:
            R, t = T[:3, :3], T[:3, 3]
            r["position"] = world_to_sdk(R @ sdk_to_world(r["position"]) + t)
            r["puck_position"] = world_to_sdk(R @ sdk_to_world(r["puck_position"]) + t)
            r["rotation_quaternion"] = mat_quat(R @ quat_matrix(r["rotation_quaternion"]))
        recs.append(r)
    m = dict(meta, panos=recs, count=len(recs), capture=f"{meta['capture']}/{half_dir.parent.name}/{half_dir.name}")
    (half_dir / "panos.json").write_text(json.dumps(m, indent=1))
    (half_dir / "capture_meta.json").write_text(json.dumps({"panos": {}}))
    (out_dir / "phase1").mkdir(parents=True, exist_ok=True)
    shutil.copy(src_out / "phase1" / "calibration.json", out_dir / "phase1" / "calibration.json")
    (out_dir / "phase2").mkdir(parents=True, exist_ok=True)
    eq, dl = half_dir / "equirect", out_dir / "phase2" / "depth"
    for p in (eq, dl):
        if p.is_symlink():
            p.unlink()
    delta, shift_px = 0.0, 0
    if T is None:
        eq.symlink_to((cap.root / "equirect").resolve())
        dl.symlink_to((src_out / "phase2" / "depth").resolve())
    else:
        lon_sign = json.loads((src_out / "phase1" / "calibration.json").read_text())["calibrated"]["convention"]["lon_sign"]
        delta = lon_sign * np.degrees(np.arctan2(T[1, 0], T[0, 0]))      # image longitude shift (deg)
        eq.mkdir(exist_ok=True)
        dl.mkdir(exist_ok=True)
        for r in records:
            img = cv2.imread(str(cap.root / r["image"]))
            W = img.shape[1]
            shift_px = int(round(delta / 360 * W))
            assert abs(shift_px - delta / 360 * W) < 1e-6, "yaw must be a whole number of image pixels"
            cv2.imwrite(str(half_dir / r["image"]), np.roll(img, shift_px, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 97])
            z = np.load(src_out / "phase2" / "depth" / f"{r['sweep_id']}.npz")
            sd = delta / 360 * z["dist"].shape[1]
            np.savez_compressed(dl / f"{r['sweep_id']}.npz", dist=roll_x(z["dist"], sd).astype(np.float16),
                                mask=np.roll(z["mask"], int(round(sd)), axis=1), model=z["model"])

    # this half's raw matches, cut from the full cache
    half = load_capture(half_dir, check=False)
    full = np.load(src_out / "phase2" / "raw_matches.npz")
    full_col = {p.sweep_id: i for i, p in enumerate(cap.panos)}
    pairs = pano_pairs(half)
    have = set(full.files)
    raw = {f"{a}__{b}": full[f"{a}__{b}"] for a, b in pairs if f"{a}__{b}" in have}
    W = int(full["width"])
    kp = {}
    for i, p in enumerate(half.panos):
        k = full[f"kp_{full_col[p.sweep_id]}"].copy()
        k[:, 0] = (k[:, 0] + shift_px) % W
        kp[f"kp_{i}"] = k
    np.savez_compressed(out_dir / "phase2" / "raw_matches.npz", width=full["width"], height=full["height"], **raw, **kp)
    return len(pairs), len(raw)


def main(capture_dir, out_root, seeds=3):
    cap = load_capture(capture_dir)
    src_out = Path(out_root)
    name = src_out.name
    meta = json.loads((cap.root / "panos.json").read_text())
    rec_of = {r["sweep_id"]: r for r in meta["panos"]}
    data_root = ROOT / "data_splits" / name
    out_split = ROOT / "outputs" / f"{name}_splits"
    rng = np.random.default_rng(243)
    manifest = []
    for split in SPLITS:
        a = assign(cap, split)
        recA = [rec_of[p.sweep_id] for p in cap.panos if a[p.index] == "A"]
        recB = [rec_of[p.sweep_id] for p in cap.panos if a[p.index] == "B"]
        nA = write_half(cap, meta, recA, data_root / split / "A", out_split / split / "A", src_out)
        for s in range(seeds):
            yaw = float(rng.uniform(0, 360))
            yaw = round(yaw / (360 / 4096)) * (360 / 4096)    # whole image pixels: exact image roll
            t = np.array([rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-0.5, 0.5)])
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rz(yaw), t
            hb = f"B_s{s}"
            nB = write_half(cap, meta, recB, data_root / split / hb, out_split / split / hb, src_out, T)
            manifest.append({
                "split": split, "seed": s, "yaw_deg": round(yaw, 4), "t": t.round(4).tolist(),
                "T_B_from_orig": T.tolist(), "T_true_A_from_B": np.linalg.inv(T).tolist(),
                "A": {"data": str((data_root / split / "A").relative_to(ROOT)), "out": str((out_split / split / "A").relative_to(ROOT)),
                      "panos": [p.index for p in cap.panos if a[p.index] == "A"], "pairs": nA[0], "pairs_cached": nA[1]},
                "B": {"data": str((data_root / split / hb).relative_to(ROOT)), "out": str((out_split / split / hb).relative_to(ROOT)),
                      "panos": [p.index for p in cap.panos if a[p.index] == "B"], "pairs": nB[0], "pairs_cached": nB[1]},
            })
            print(split, s, f"A {len(recA)} panos / {nA[1]} pairs, B {len(recB)} panos / {nB[1]} pairs, yaw {yaw:.1f}, t {t.round(2)}")
    (out_split / "splits.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[a.index("--seeds") + 1]) if "--seeds" in a else 3)
