"""Score panopc.floor.main_floor versions against Matterport raycasts (evaluation only).

Truth: raycast hit within 3 cm of the floor height, which is itself taken from the raycasts (most common
height of hits steeply below the camera). Depth: a run's metric depth (default run A).

usage: python tools/eval_floor.py data/T243_9Mjc534HGfP outputs/T243 runs/seg/T243 runs/A/raycast imgs/T243 v3 v4
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.floor import NADIR_DEG, main_floor  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402


def main(cap_dir, out_root, seg_dir, rc_dir, img_dir, versions):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    tot = {v: np.zeros(3, int) for v in versions}; tiles = []
    for f in sorted(Path(rc_dir).glob("*.npz"), key=lambda f: next(q.index for q in cap.panos if q.sweep_id == f.stem)):
        p = next(q for q in cap.panos if q.sweep_id == f.stem)
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        h, w = D.shape
        sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz"); seg, conf = sg["label"], sg["conf"].astype(np.float32)
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1); r = v / dr[:, None]
        x, y = ray_to_pixel(r, w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        lat = (0.5 - (yi + 0.5) / h) * 180; inside = lat > NADIR_DEG
        steep = r[:, 2] < -0.6
        vals, cnt = np.unique(np.round((hits[steep, 2] - p.center[2]) / 0.01) * 0.01, return_counts=True)
        fz = p.center[2] + float(vals[cnt.argmax()])
        truth = np.abs(hits[:, 2] - fz) < 0.03
        line = f"#{p.index:2d} {p.room:19s}"; masks = {}
        for ver in versions:
            m, hc, re = main_floor(D, valid, rays, seg, conf, p.center[2] - p.floor_point[2], version=ver)
            pr = m[yi, xi] & inside
            tp, fp, fn = int((pr & truth).sum()), int((pr & ~truth).sum()), int((~pr & truth & inside).sum())
            tot[ver] += (tp, fp, fn); masks[ver] = m
            line += f" | {ver} P/R {100 * tp / max(tp + fp, 1):5.1f}/{100 * tp / max(tp + fn, 1):5.1f}"
        print(line, flush=True)
        if len(versions) == 2:
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA); ov = img.copy()
            a, b = masks[versions[0]], masks[versions[1]]
            ov[a & b] = (60, 200, 60); ov[b & ~a] = (255, 200, 0); ov[a & ~b] = (0, 0, 255)
            t = cv2.resize(cv2.addWeighted(img, 0.45, ov, 0.55, 0), (960, 480))
            cv2.rectangle(t, (0, 0), (960, 28), (0, 0, 0), -1)
            cv2.putText(t, f"#{p.index} {p.room}: green both, cyan only {versions[1]}, red only {versions[0]}", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            tiles.append(t)
    print("TOTAL " + " | ".join(f"{v} P/R {100 * t[0] / max(t[0] + t[1], 1):.1f}/{100 * t[0] / max(t[0] + t[2], 1):.1f}" for v, t in tot.items()))
    for i in range(0, len(tiles), 8):
        g = tiles[i:i + 8]
        while len(g) % 2: g.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(Path(img_dir) / f"11_floor_{versions[0]}_{versions[1]}_{i // 8 + 1}.jpg"),
                    np.vstack([np.hstack(g[j:j + 2]) for j in range(0, len(g), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], a[4], a[5:])
